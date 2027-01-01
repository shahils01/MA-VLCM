"""Common reward contract, progress potential and outcome-time (hazard) heads.

One contract for every task, in continuous time so that 10 Hz and 20 Hz data
discount the same physical interval:

    G_c(t) = exp(-rho * tau) * R[o] - c * (1 - exp(-rho * tau)) / rho

where tau is the time until the episode's terminal event o, R[o] its terminal
reward, c a time cost per second and rho = -ln(gamma) * gamma_reference_hz.
Timeouts are not terminal events: they are right-censored at the episode end.

The progress potential is Phi(s) = -k * (1 - p(s)), with p the recorded team
progress in [0, 1]. Potential-based shaping, r' = r + gamma*Phi(s') - Phi(s)
with Phi(terminal) = 0, has the value V'(s) = V_c(s) - Phi(s). Phi is known
exactly from the simulator, so the critic only has to learn V_c. Failure must
stay worse than any shaping refund: |failure_reward| > k (checked below).

The outcome-time head predicts a discrete-time competing-risks distribution:
for every time bin b, a softmax over (no event, success, collision, ...). Then

    P(o, bin b) = S(b-1) * h_o(b),   S(b) = prod_{j<=b} h_none(j),

and V_c is a fixed formula of those probabilities, shared by every task.
"""

from dataclasses import asdict, dataclass
import math

import torch
import torch.nn.functional as F

OUTCOMES = ("success", "collision", "out_of_bounds", "other_failure")
CENSORED_REASONS = {"timeout", "max_steps", "truncated"}
REASON_ALIASES = {
    "success": "success",
    "collision": "collision", "collided": "collision", "robot_collision": "collision",
    "out_of_bounds": "out_of_bounds", "oob": "out_of_bounds", "boundary": "out_of_bounds",
    "out_of_bound": "out_of_bounds",
}
# Fine bins where discounting changes fastest, coarser later; the last bin is open-ended.
DEFAULT_BIN_EDGES = tuple([round(.25 * i, 2) for i in range(40)] + [float(s) for s in range(10, 61)])


@dataclass
class RewardContract:
    success_reward: float = 1.
    failure_reward: float = -2.
    time_cost_per_s: float = .1
    shaping_scale: float = 1.
    gamma: float = .99
    gamma_reference_hz: float = 20.

    def __post_init__(self):
        if not 0 < self.gamma < 1:
            raise ValueError("The contract needs 0 < gamma < 1")
        if -self.failure_reward <= self.shaping_scale:
            raise ValueError("Use |failure_reward| > shaping_scale so failure never pays through Phi(terminal)=0")

    @property
    def rho(self):
        return -math.log(self.gamma) * self.gamma_reference_hz

    def terminal_rewards(self, device=None):
        return torch.tensor([self.success_reward] + [self.failure_reward] * (len(OUTCOMES) - 1),
                            dtype=torch.float32, device=device)

    def outcome_return(self, tau, reward):
        """Contract return for a terminal event with reward `reward` after `tau` seconds."""
        discount = torch.exp(-self.rho * tau)
        return discount * reward - self.time_cost_per_s * (1 - discount) / self.rho

    def potential(self, progress):
        return -self.shaping_scale * (1 - progress.clamp(0, 1))

    def to_dict(self):
        return asdict(self)


def outcome_index(reason):
    """Index into OUTCOMES, or -1 for a right-censored (timeout) episode."""
    reason = str(reason).strip().lower()
    if reason in CENSORED_REASONS:
        return -1
    return OUTCOMES.index(REASON_ALIASES.get(reason, "other_failure"))


def episode_labels(episode, indices, contract):
    """Per selected frame: time to the end, event, contract return, progress, Phi."""
    times = episode["timestamps"][indices].double()
    end = float(episode["timestamps"][-1])
    tau = (end - times).float()
    event = outcome_index(episode["termination_reason"])
    if event >= 0 and episode["termination_reason"] == "success" and not episode["success"]:
        raise ValueError(f"Success reason without success flag in {episode['path']}")
    progress = episode["team_progress"][indices].float()
    if event >= 0:
        reward = contract.terminal_rewards()[event]
        returns = contract.outcome_return(tau, reward)
    else:
        returns = torch.full_like(tau, float("nan"))
    return dict(tau=tau, event=torch.full_like(tau, event, dtype=torch.long),
                contract_return=returns, progress=progress, potential=contract.potential(progress))


def bin_index(tau, edges):
    edges = torch.as_tensor(edges, dtype=tau.dtype, device=tau.device)
    return (torch.bucketize(tau, edges, right=True) - 1).clamp(0, len(edges) - 1)


def hazard_nll(logits, tau, event, edges):
    """Competing-risks discrete-time NLL; censored rows (event=-1) only survive.

    logits: (B, nbins, 1 + K). An event in bin j contributes log S(j-1) + log h_o(j).
    A row censored at tau contributes log S(j-1) for the bin j containing tau: it is
    known to survive every bin that ends before tau, and nothing about bin j itself.
    """
    log_h = F.log_softmax(logits.float(), dim=-1)
    j = bin_index(tau, edges)
    log_survive = torch.cumsum(log_h[..., 0], dim=1)
    before = torch.where(j > 0, log_survive.gather(1, (j - 1).clamp_min(0)[:, None]).squeeze(1),
                         torch.zeros_like(tau))
    observed = event >= 0
    event_term = log_h[torch.arange(len(j), device=j.device), j, (event + 1).clamp_min(1)]
    return -(before + torch.where(observed, event_term, torch.zeros_like(event_term)))


def collision_bin_weights(edges, weight, window, capture_hz=10.):
    """How much more often training drew the clips of each time bin if their episode ends in a collision.

    --collision-weight draws clips at most `window` seconds before a collision `weight` times as often.
    Clips lie on the recording's time grid, so a bin across the window's edge gets the mean of its clips.
    """
    taus = torch.arange(1, round((edges[-1] + 1) * capture_hz) + 1, dtype=torch.float64) / capture_hz
    drawn = 1 + (weight - 1) * (taus <= window + 1e-6).double()
    bins = bin_index(taus + 1e-9, edges)
    return tuple(float(drawn[bins == b].mean()) if (bins == b).any() else 1. for b in range(len(edges)))


def undo_collision_sampling(logits, weights):
    """Logits without the extra collision clips of training: P(collision, bin) / weight, renormalized.

    Oversampling by w(outcome, bin) teaches P'(o, b | x) = w P(o, b | x) / Z(x). The inputs of a clip do not
    enter w, so dividing by w and renormalizing gives P back. Returned as log-hazards: same use as the logits.
    """
    log_h = F.log_softmax(logits.double(), dim=-1)
    log_survive = torch.cumsum(log_h[..., 0], dim=1)
    before = torch.cat((torch.zeros_like(log_survive[:, :1]), log_survive[:, :-1]), dim=1)
    joint = before[..., None] + log_h[..., 1:]                 # log P'(o, bin b): (B, nbins, K)
    shift = torch.zeros_like(joint[0])
    shift[:, OUTCOMES.index("collision")] = torch.as_tensor(weights, dtype=joint.dtype, device=joint.device).log()
    joint = joint - shift
    # Probability left at the start of each bin: its own and all later events, or no event at all.
    parts = torch.cat((torch.logsumexp(joint, dim=-1), log_survive[:, -1:]), dim=1)
    left = torch.logcumsumexp(parts.flip(1), dim=1).flip(1)
    none = (left[:, 1:] - left[:, :-1])[..., None]
    return torch.cat((none, joint - left[:, :-1, None]), dim=-1).to(logits.dtype if logits.dtype == torch.float64 else torch.float32)


def hazard_readout(logits, edges, contract):
    """Probabilities, timing and the analytic contract value from hazard logits."""
    h = F.softmax(logits.float(), dim=-1)
    survive = torch.cumprod(h[..., 0], dim=1)
    before = torch.cat((torch.ones_like(survive[:, :1]), survive[:, :-1]), dim=1)
    joint = before[..., None] * h[..., 1:]                     # P(o, bin b): (B, nbins, K)
    edges_t = torch.as_tensor(edges, dtype=torch.float32, device=logits.device)
    widths = torch.cat((edges_t[1:] - edges_t[:-1], edges_t[-1:] - edges_t[-2:-1]))
    mid = edges_t + widths / 2
    rewards = contract.terminal_rewards(logits.device)
    per_bin = contract.outcome_return(mid[None, :, None], rewards[None, None, :])
    tail = survive[:, -1]                                      # no event inside the modeled horizon
    value = (joint * per_bin).sum((1, 2)) + tail * (-contract.time_cost_per_s / contract.rho)
    prob = joint.sum(1)
    success = joint[..., 0]
    success_time = (success * mid).sum(1) / success.sum(1).clamp_min(1e-8)
    return dict(value=value, outcome_prob=prob, no_event_prob=tail,
                expected_success_time=success_time,
                expected_event_time=(joint.sum(-1) * mid).sum(1) + tail * edges_t[-1])
