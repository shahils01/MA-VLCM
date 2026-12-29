# MA-VLCM critic: training ablations in order

How the critic was built and tested, from the first joint critic (November 2026) to the version
trained on crossing episodes (29 December 2026): the maths, each step, what worked and what did not.
What happened when these critics were frozen and used to train actors is in
`README_MARL_EXPERIMENTS.md` in the MARL_data_collection repository.

## 1. Where things stand

| Question | Answer |
|---|---|
| Best design so far | One shared outcome-time head on the common reward contract (`contract_outcome`) |
| Does SmolVLM-500M improve the value when robot states are given? | **Not measurably.** `state_only` matches `vlm_state` on both tasks |
| Can images and text alone estimate the value? | Partly: R² 0.59 on formation and 0.40 on navigation, against 0.77 and 0.70 with states |
| Does reading the 8×8 image tokens help? | **No,** not in this form: it overfits and is less accurate |
| What fixed the critic's blindness to collisions? | **The data.** Crossing episodes raised the collision test from 10% to about 80% for every critic that gets robot states |
| Does any critic pass the 90% collision rule? | No |
| Known gap | It does not see robots leaving the arena; only 1.4% of its navigation episodes end that way |

**For the paper:** these results do not yet support the claim that the foundation model improves value
estimation. Section 6 lists experiments that could show it.

## 2. The maths

### 2.1 Target: one reward contract for every task

$$G_c(t) = e^{-\rho\tau}R(o) - \frac{c}{\rho}\big(1 - e^{-\rho\tau}\big)$$

τ is the time until the episode ends with outcome o; R(success) = +1, R(any failure) = −2;
c = 0.1 per second; ρ = −ln(0.99)·20 per second. Time is continuous, so 10 Hz and 20 Hz data are
discounted the same way. A timeout is not an outcome.

### 2.2 Head: when and how will the episode end?

For each time bin b (0.25 s wide up to 10 s, then 1 s up to 60 s; 91 bins) the head gives a softmax over
{no event, success, collision, out of bounds, other failure}, written h(b):

$$S(b) = \prod_{j\le b} h_{\text{none}}(j), \qquad P(o,b) = S(b-1)\,h_o(b)$$

### 2.3 Loss

For an episode that ends with outcome o in bin b, and for a timeout in bin b:

$$\mathcal{L}_{\text{end}} = -\log S(b-1) - \log h_o(b), \qquad \mathcal{L}_{\text{timeout}} = -\log S(b-1)$$

A timeout only says that nothing had happened before that bin. An extra head predicts team progress p
(squared error, weight 0.5).

### 2.4 Value

$$V_c(s) = \sum_{o,b} P(o,b)\,G_c(t_b, o) - \frac{c}{\rho}\,S(\text{last})$$

This formula has no trainable part and is the same for every task. Because V_c is built from outcomes,
the expected cost of failure can also be read out on its own:
F(s) = Σ P(fail, b)·e^{−ρt_b}·(−2). A critic that outputs a single number cannot do this.

### 2.5 Network

```text
image + instruction -> SmolVLM-500M (frozen) -> last token, 960 -> 128 --+
robot states (10 numbers each) -> 1 graph-attention layer -> 128 --------+-> join -> 1 temporal
                                                                             transformer layer over
                                                                             8 frames (10 Hz) -> heads
```

`vlm_state`, the design used in MARL, has 591,304 trainable weights. SmolVLM's features are computed
once and stored, so only this small part is trained. The 10 robot numbers are: position, sin and cos
of heading, velocity, vector to the goal, goal distance, and distance to the nearest robot.

### 2.6 Collision test

From one start, one run drives straight and crashes, the other steers around. For 80 unseen layouts,
count how often the crashing run gets the **lower** value. The rule set before the runs: at least 90%
at 1 s before contact. The test is `frozen_marl/collision_probe.py` in the MARL repository.

## 3. The experiments in order

All scores are on held-out test episodes unless stated. Splits are by whole scenario.

### 3.1 One critic for two tasks, native rewards (November)

Each task's own return was normalised by its mean and standard deviation, z = (G − μ_task)/σ_task.
Teams of 3 and 5 robots:

| Training data | Formation R² | Navigation R² |
|---|---|---|
| Formation only | **0.80** | – |
| Both, navigation without obstacles | 0.71 | 0.22 |
| Both, navigation with obstacles | 0.75 | 0.20 |

**Did not work well:** joint training cost some accuracy on formation, and navigation stayed poor.

### 3.2 One head or one head per task (24 November, 3–6 robots)

| Head | Formation MAE / R² | Navigation MAE / R² |
|---|---|---|
| Shared | 5.39 / 0.62 | 7.23 / 0.33 |
| One per task | 5.12 / 0.66 | 7.20 / 0.33 |

**Little difference** (one seed). A head per task also cannot cover a new task without a new head.

### 3.3 LoRA on SmolVLM (24 November)

Two runs were started and both crashed before giving a result. When the backbone is trained, its
features can no longer be computed once and stored: one epoch took about 4 hours on 16,000 clips.
**No conclusion.** Whether LoRA helps is still open.

### 3.4 Common contract and outcome-time head (19 December, job 22405585)

| Critic | Target | Rank correlation with the contract return, formation / navigation | Success AUROC, formation / navigation |
|---|---|---|---|
| `native_shared` | native, shared head | 0.54 / 0.70 | 0.91 / 0.92 |
| `native_task` | native, head per task | 0.52 / 0.72 | 0.91 / 0.92 |
| `contract_scalar` | contract, one number | 0.88 / **0.88** | **0.95** / 0.92 |
| **`contract_outcome`** | contract, outcome-time head | **0.89** / **0.88** | 0.94 / **0.93** |

**Worked.** The common contract is the large gain. The outcome-time head matches the single number, and
also uses timeouts and explains its value. This critic (epoch 30, one seed) was frozen for the first
MARL runs.

**Its weakness:** from the first frame, no critic could tell which navigation episodes would crash
(AUROC about 0.4–0.6), and in some collisions the value stayed high until just before contact.

### 3.5 Extra low-progress episodes (27 December, job 22571175)

MARL starts with robots that make no progress, which the critic had rarely seen. 1,200 episodes were
added: random actions, driving then random actions, and noisy driving.

| Start progress | 0% | 25% | 50% | 75% |
|---|---|---|---|---|
| Ranks the run that ends closer higher, before | 45% | 47% | 56% | 63% |
| After | 51% | 48% | 58% | 63% |

Chance is 50%. **Did not work:** early progress is still judged at chance level.

### 3.6 Is the VLM used at all? (28 December)

On 48 navigation clips, swapping one input between clips changed the value by:

| Swapped | Mean change in value | Correlation with the original value |
|---|---|---|
| Image and text features | 0.03 | 0.996 |
| Robot states | 0.57 | −0.08 |

The critic used in MARL was in effect a state critic. That led to a proper retrained ablation.

### 3.7 VLM ablation: five inputs, three seeds (28 December, commit c7187c7)

Same data, split and settings; only the inputs change. Mean ± standard deviation:

| Critic | Inputs | Formation MAE | Formation R² | Navigation MAE | Navigation R² | Trainable weights |
|---|---|---|---|---|---|---|
| `state_only` | states | **0.200 ± 0.003** | **0.772** | 0.235 ± 0.003 | 0.696 | 450,248 |
| `vlm_state` | SmolVLM + states | 0.205 ± 0.003 | 0.767 | **0.232 ± 0.003** | **0.700** | 591,304 |
| `cnn_state` | small CNN + states | 0.242 ± 0.008 | 0.742 | 0.285 ± 0.007 | 0.600 | 822,536 |
| `vlm_only` | SmolVLM | 0.361 ± 0.001 | 0.589 | 0.389 ± 0.003 | 0.398 | 490,568 |
| `cnn_only` | small CNN | 0.407 ± 0.021 | 0.509 | 0.511 ± 0.001 | 0.003 | 721,800 |

- **The VLM adds nothing measurable when states are given.** The states already hold everything the
  value needs: positions, velocities, goals and the nearest distance.
- **`vlm_only` carries real information,** but much less than the states.
- **Do not claim "VLM beats CNN" from this table.** Both CNN critics overfit within a few epochs
  (navigation validation loss was best by epoch 3 and then rose), so that comparison is not fair.

### 3.8 What does the VLM see? (28 December)

A linear readout from features of 1,600 rendered scenes, R²:

| Features | Map of robot positions | Closest gap |
|---|---|---|
| Last token (used so far) | 0.23 | 0.62 |
| Average of the image tokens | 0.33 | 0.77 |
| 8×8 image tokens | 0.75 | 0.82 |
| Vision encoder's own grid | 0.83 | 0.88 |

The last token throws away most of the layout. Two more limits:

- The instruction is fixed for each task and team size, so language carries almost no information.
- The image came before the text, so the image tokens could not depend on the instruction.

### 3.9 Image grid and crossing episodes (28–29 December, commit 2e67513, three seeds)

Two changes:

1. **Image grid** (`grid_state`, `grid_only`): the instruction goes first; the 64 image tokens are
   shortened from 960 to 256 numbers with a fixed PCA projection, x̃ = (x − μ)·B; and a small attention
   reader with one learned query collects them into one vector.
2. **Crossing data:** 500 layouts where driving straight crashes and steering around works, each driven
   four ways (straight, early avoidance, late avoidance, trained actor): 2,000 episodes.

| Critic | Collision test at 2 s | **At 1 s** | At 0.5 s | Formation MAE | Navigation MAE |
|---|---|---|---|---|---|
| Used before (no crossing data) | 49% | **10%** | 0% | – | – |
| `vlm_state` | 65% | **80%** | 96% | 0.199 | 0.293 |
| `state_only` | 57% | **81%** | 97% | 0.199 | 0.293 |
| `grid_state` | 63% | **79%** | 88% | 0.214 | 0.325 |
| `grid_only` | 50% | **60%** | 64% | 0.343 | 0.471 |

- **Worked: the crossing data.** All three critics with states went from 10% to about 80%.
- **Did not work: the image grid.** Navigation validation loss was best around epoch 6–8 (about 40 for
  the others) and rose after that, while training loss kept falling. That is overfitting.
- **No critic passed the 90% rule** on all 80 layouts. On the 40 layouts with 1.0 m goals, `vlm_state`
  scored 90%, 97% and 85%, and `state_only` scored 100%, 90% and 85%.
- Navigation MAE here cannot be compared with section 3.7: the test set now includes the harder
  crossing episodes.

`vlm_state` seed 42 was frozen for the next MARL runs. It was chosen for its validation loss and because
the project is about using the VLM, not because it beat `state_only`.

### 3.10 The new critic on new actors (29 December)

Value before each kind of ending, for the actors trained with per-robot credit (10 episodes each):

| Ending | 3 s before | 0.1 s before | Verdict |
|---|---|---|---|
| Success | +0.19 | +0.94 | correct |
| Collision | −0.81 | −0.96 | low, but barely falls |
| Leaves the arena | −0.71 | −0.69 | **not seen** |

P(out of bounds) stayed near 10% up to the exit. The critic passes offline tests on the kinds of episode
it was trained on, and misses behaviour that the new actors invented.

## 4. Data

| Set | Episodes | Content | Used in |
|---|---|---|---|
| Formation | 3,000 | naive, intermediate and successful policies | all contract critics |
| Navigation, original | 3,000 | 1,000 each: naive, intermediate, successful | all contract critics |
| Navigation, low progress | 1,200 | random, drive-then-random, noisy | 3.5 only |
| Navigation, crossing | 2,000 | 500 each: straight, early, late, trained actor | 3.9 only |

The navigation set of 3.9 (original + crossing, 5,000 episodes) ends in 47.6% success, 39.8% collision,
11.2% timeout and 1.4% out of bounds, with 1,250 episodes per team size. Both tasks are sampled equally
in training.

## 5. What worked and what did not

| Change | Verdict |
|---|---|
| Common reward contract instead of native rewards | Worked: rank correlation 0.52–0.72 → 0.88 |
| Outcome-time head | Worked: as accurate as one number, uses timeouts, separates the cost of failure |
| A head per task | Little difference |
| LoRA | No result (runs crashed) |
| Low-progress episodes | Did not fix early ranking |
| SmolVLM's last token, with states | No measurable gain |
| SmolVLM alone | Partial: R² 0.59 / 0.40 |
| Small CNN | Overfit; not a fair comparison yet |
| 8×8 image tokens | Overfit; less accurate |
| Crossing episodes | Worked: collision test 10% → 80% |

## 6. What to try next

1. **Data first.** Add episodes from the current MARL actors, with arena exits and wandering, plus the
   1,200 low-progress ones. Add an exit test next to the collision test.
2. **Test the VLM where states do not hold the answer.** If the 10 robot numbers already contain
   everything, no image model can add value. Fair tests are obstacles that appear only in the image,
   instructions that change the goal or the rules, and unseen scenes or tasks.
3. **Regularise the grid reader:** a smaller reader, more dropout, image augmentation, or an extra loss
   that makes it predict robot positions.
4. **Repeat the CNN comparison** with augmentation, so that VLM against CNN is fair.
5. **LoRA** only after step 2 shows a task where the image matters, on a smaller set of clips.

## 7. Files and runs

| Experiment | Script | Results | W&B project (`i2rLAB/`) |
|---|---|---|---|
| 3.1 Joint critics | `train_35_experiments.sh` | `outputs/ckpts/critic35_sequential/` | `ma-vlcm-35` |
| 3.2 Heads | `train_joint_ablation.sh` | `outputs/VLCM_shared_independent_heads/` | `ma-vlcm-value-heads` |
| 3.3 LoRA | `train_joint_ablation_lora.sh` | none | `ma-vlcm-joint-heads` |
| 3.4 Contract | `train_contract_h200_palmetto.sbatch` | `outputs/palmetto/contract_h200_22405585/` | `ma-vlcm-contract` |
| 3.5 Low progress | same, `GOTOGOAL_DATASET=..._combined_4200` | Palmetto `contract_h200_22571175` | `ma-vlcm-contract` |
| 3.7 VLM ablation | `submit_vlm_ablation.sh` | Palmetto `vlm_ablation_20261228/comparison.md` | `ma-vlcm-vlm-ablation` |
| 3.9 Grid and crossing | `submit_grid_critic.sh` | Palmetto `grid_critic_20261228/comparison.md` | `ma-vlcm-grid-critic` |

Palmetto results are under `/scratch/anshuln/ma_vlcm/`. The main code is `contract.py` (contract, loss,
value), `model.py` (network and the seven input choices), `data_utils.py` and `train_multitask.py`.

Settings for 3.7 and 3.9: AdamW, learning rate 1e-4, batch 1,024 × 4 accumulation steps, up to 60
epochs, early stopping after 10 epochs without improvement, seeds 42–44, split seed 42. For 3.4 and
3.5: batch 4,096, up to 30 epochs, seed 42.
