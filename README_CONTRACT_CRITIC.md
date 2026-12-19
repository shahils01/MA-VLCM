# Common reward contract and outcome-time critic

`train_contract_h200_palmetto.sbatch` trains four critics on formation control and
many-agent go-to-goal (3–6 robots) on one H200. The frozen SmolVLM-500M features
are cached once, and all four critics share the same scenario-level split manifest.

| Case | Target | Head | Timeout episodes |
|---|---|---|---|
| `native_shared` | Native rewards, per-task z-normalized | One scalar | Excluded |
| `native_task` | Native rewards, per-task z-normalized | One scalar per task | Excluded |
| `contract_scalar` | Common contract return | One shared scalar | Excluded |
| `contract_outcome` | Common contract | Shared outcome-time heads + progress head | Censored |

## The contract (`contract.py`)

Every task uses the same terminal outcomes, rewards and time cost. Time is continuous,
so 10 Hz and 20 Hz data discount the same interval:

```
G_c(t) = exp(-rho*tau) * R[o] - c * (1 - exp(-rho*tau)) / rho
R[success] = +1, R[collision | out_of_bounds | other] = -2, c = 0.1 / s
rho = -ln(0.99) * 20  (gamma = 0.99 per 1/20 s)
```

- `tau` is the time to the terminal event `o`.
- Timeouts are not outcomes: their event time is right-censored at the episode end.
- **Progress potential:** `Phi(s) = -k (1 - p(s))` with `k = 1`. `p` is the recorded team progress.
- **Shaping:** the reward `r + gamma*Phi(s') - Phi(s)` with `Phi(terminal) = 0` has the value
  `V'(s) = V_c(s) - Phi(s)`. `Phi` is computed exactly from the simulator, so the critic
  only learns `V_c`.
- **Constraint:** `|R_failure| > k` is enforced, so failure never pays through the
  shaping refund.

## Outcome-time heads

The head outputs logits of shape `(time bins, 1 + outcomes)`.

- **Bins:** 0.25 s wide up to 10 s, then 1 s wide up to 60 s. The last bin is open-ended.
- **Distribution:** each bin gives a softmax over "no event yet" and each outcome. This is a
  discrete-time competing-risks model.
- **Loss:** negative log-likelihood. A censored row only has to survive the bins that end
  before its censoring time.
- **Readout:** `P(outcome)`, the expected time to success, and
  `V_c = sum_{o,b} P(o, b) G_c(mid_b, o)` with no task-specific parameters.
- **Progress head:** an auxiliary sigmoid head regresses `p(s)` (loss weight 0.5), so that
  progress can be estimated when no simulator is available.

Every output of the outcome-time heads is in common units, so a new task described only in
text needs no new head.

## Metrics

Each run writes `after_test_metrics.json` and `after_test_predictions.csv`.
`comparison.md` puts the four cases side by side:

- **Success AUROC of the value:** completed episodes only. It is unit-free, so native and
  contract critics can be compared.
- **Spearman correlation of the value with the contract return:** unit-free.
- **`contract_outcome` also reports:**
  - outcome NLL;
  - P(success) Brier score and AUROC;
  - contract-value MAE and R² (completed episodes);
  - time-to-success MAE;
  - progress MAE.

  Each is broken down by task, stage, team size, noise and termination reason.
- **Checkpoint selection:** `contract_outcome` uses the validation macro-task NLL; the
  others use the macro normalized MSE.

## Submit

```bash
mkdir -p logs
CONDA_ENV=internvl sbatch train_contract_h200_palmetto.sbatch
```

- **Datasets:** `FORMATION_DATASET` and `GOTOGOAL_DATASET` default to
  `/home/anshuln/Dataset/polygon_formation_python_env` and
  `/scratch/anshuln/manyagent_gotogoal_10ft_vlcm_3000`.
- **Outputs and cache:** `/scratch/$USER/ma_vlcm/`.
- **Contract settings:** override them with `SUCCESS_REWARD`, `FAILURE_REWARD`,
  `TIME_COST_PER_S`, `SHAPING_SCALE` and `PROGRESS_LOSS_WEIGHT`.
- **Not yet supported:** `utils/evaluate.py` and the MAPPO critic wrapper read only
  scalar-value checkpoints. Use the run's own metrics for `contract_outcome`.
