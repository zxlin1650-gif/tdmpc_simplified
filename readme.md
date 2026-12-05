# Simplified TD-MPC-Style Control on Pendulum

A learning-oriented implementation of latent model-based reinforcement
learning for continuous control.

The system learns latent dynamics, reward predictions, and action values,
then selects actions using random-shooting model predictive control.

This project is inspired by TD-MPC and TD-MPC2. It is a simplified
implementation, not a reproduction of TD-MPC2.

## Task

- Environment: Gymnasium Pendulum-v1
- Observation: 3 dimensions — cos(angle), sin(angle), angular velocity
- Action: 1-dimensional torque in [-2, 2]
- Latent representation: 16 dimensions
- Episode time limit: 200 steps

## System

```mermaid
flowchart TD
    O["Real observation: 3 dimensions"] --> E["Encoder"]
    E --> Z["Current latent: 16 dimensions"]
    A["256 candidate action sequences"] --> R
    Z --> R["Latent dynamics and reward rollout: H=5"]
    R --> S["Discounted predicted rewards + terminal Q"]
    S --> B["Select highest-scoring sequence"]
    B --> U["Execute first action"]
    U --> ENV["Real environment"]
    ENV --> O
```

```text
Observation
    |
    v
Encoder
    |
    v
Current latent
    |
    +---- Candidate action sequences
    |              |
    v              v
Latent dynamics and reward rollout
    |
    v
Discounted predicted rewards + terminal Q
    |
    v
Select the highest-scoring sequence
    |
    v
Execute its first action in the real environment
    |
    v
Observe the next state and replan
```

The encoder, dynamics, reward model, and Q model use MLPs with
64-unit hidden layers and ELU activations.

The encoder maps observations to 16-dimensional latents. The dynamics
model directly predicts the next latent from the current latent and
action.

## Learning

Training uses contiguous replay segments and three objectives:

- Latent consistency against a target encoder.
- Prediction of observed one-step rewards.
- Q regression against bootstrapped TD targets.

The total loss is:

```text
loss = 2 * consistency_loss + reward_loss + 0.1 * q_loss
```

Target networks are updated with an exponential moving average.

The TD bootstrap uses real next observations encoded by the target
encoder. Candidate actions approximate maximization over continuous
actions.

True terminations stop bootstrapping. Time-limit truncations retain
bootstrapping under a continuing-task interpretation. Replay segments
never cross environment resets.

## Planning

Random shooting samples 256 candidate sequences with a planning
horizon of 5.

Each candidate contains 5 rollout actions and one additional action
for terminal Q evaluation:

```text
score = sum(gamma^t * predicted_reward_t)
        + gamma^H * Q(predicted_latent_H, terminal_action)
```

Only the first action of the selected sequence is executed.
Planning is repeated after receiving the next real observation.

## Files

| File | Purpose |
| --- | --- |
| replay_buffer.py | Ring buffer and contiguous segment sampling |
| encoder.py | Observation-to-latent mapping |
| dynamics.py | Latent transition prediction |
| reward_model.py | One-step reward prediction |
| value_model.py | Action-value prediction Q(z, a) |
| rollout.py | Recursive latent prediction |
| planner.py | Random-shooting MPC |
| train_tdmpc_simplified.py | Data collection and model updates |
| evaluate_tdmpc_simplified.py | Checkpoint loading and evaluation |
| plot_results.py | Original seed-0 diagnostic plots |
| summarize_results.py | Final evaluation aggregation |
| results/final_results.csv | Per-training-seed test summaries |
| results/final_results.md | Evaluation protocol and statistics |

## Software and Hardware

Training environment:

- Ubuntu 24.04
- Python 3.12.3
- NVIDIA RTX 4090, 24 GB VRAM
- PyTorch 2.7.0a0+7c8ec84dab.nv25.03
- NumPy 1.26.4
- Gymnasium 1.0.0

Final evaluation was performed on a local Windows CPU environment
with standard PyTorch 2.7.0.

CPU and GPU execution may produce different sampled actions and
numerical results even when using the same seed.

## Local CPU Setup

The commands below use Windows PowerShell and Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4 "gymnasium[classic-control]==1.0.0" matplotlib
```

No desktop rendering service or CUDA installation is required for
CPU evaluation.

## Module Checks

```powershell
.\.venv\Scripts\python.exe encoder.py
.\.venv\Scripts\python.exe dynamics.py
.\.venv\Scripts\python.exe reward_model.py
.\.venv\Scripts\python.exe value_model.py
.\.venv\Scripts\python.exe rollout.py
.\.venv\Scripts\python.exe planner.py
```

These checks verify shapes, numerical validity, gradient flow, and
selected deterministic toy examples. They do not establish learned
prediction accuracy or policy performance.

## Training

A short pipeline check:

```powershell
.\.venv\Scripts\python.exe train_tdmpc_simplified.py --steps 300 --start-steps 200 --batch-size 32 --num-samples 64 --target-actions 16 --eval-every 300 --eval-episodes 1 --device cpu --out runs/local_smoke
```

The final configuration uses:

```powershell
.\.venv\Scripts\python.exe -u train_tdmpc_simplified.py --steps 20000 --seed 0 --lr 1e-4 --out runs/lr1e-4_seed0
```

Repeat with training seeds 1 and 2 and separate output directories.

Main settings:

| Setting | Value |
| --- | --- |
| Environment steps per training seed | 20,000 |
| Initial random interaction steps | 1,000 |
| Replay capacity | 100,000 |
| Batch size | 64 |
| Training rollout horizon | 3 |
| Planning horizon | 5 |
| Planning candidates | 256 |
| TD target action candidates | 32 |
| Discount factor | 0.99 |
| Target EMA rate | 0.01 |
| Learning rate | 1e-4 |
| Optimizer | Adam |
| Gradient norm clipping | 10 |

Checkpoints contain model parameters, configuration, training step,
and selection evaluation return. They support evaluation, but not
exact training resumption.

## Final Evaluation Protocol

- Training seeds: 0, 1, 2.
- Each training run collects 20,000 environment steps.
- Each best checkpoint is selected using its training-time
  evaluation returns.
- Training-time evaluation uses 3 episodes with seeds starting at
  10000 + training_seed.
- Final evaluation uses 30 new episode seeds, 30000–30029.
- All models use the same final evaluation initial conditions.
- Random and learned policies use paired environment seeds.
- Evaluation runs on CPU with terminal Q enabled.
- Checkpoints and settings are fixed before final testing.

Example:

```powershell
.\.venv\Scripts\python.exe -u evaluate_tdmpc_simplified.py --checkpoint runs/lr1e-4_seed0/best.pt --episodes 30 --seed 30000 --device cpu --out runs/lr1e-4_seed0/final_cpu_seed30000_n30.csv
```

Repeat for training seeds 1 and 2, then aggregate:

```powershell
.\.venv\Scripts\python.exe summarize_results.py
```

## Final Results

Returns are undiscounted episode reward sums. Higher is better.

| Training seed | Selected checkpoint step | Mean return | Episode standard deviation | Mean improvement over random |
| --- | --- | --- | --- | --- |
| 0 | 14,000 | -219.8 | 151.3 | +988.8 |
| 1 | 12,000 | -372.9 | 281.0 | +835.7 |
| 2 | 20,000 | -213.1 | 185.7 | +995.5 |
| Random baseline | — | -1208.6 | 260.0 | — |

Across the three training-seed means:

**-268.59 ± 90.39**

Here, 90.39 is the sample standard deviation across the three
training-seed means (ddof=1).

Episode standard deviations in the table use ddof=0, matching the
evaluation script. Neither statistic is a confidence interval.

There are three training runs, each evaluated for 30 episodes,
rather than 90 independent training runs.

Exact aggregated values are saved in results/final_results.csv.

## Diagnostic Experiments

The following results use the earlier diagnostic episode seeds
20000–20009 and GPU evaluation. They are separate from the final
CPU test results.

### Terminal-Q Ablation

For the original learning rate of 3e-4 and training seed 0:

| Checkpoint | With terminal Q | Without terminal Q |
| --- | --- | --- |
| Best, step 6,000 | -248.6 | -1461.4 |
| Last, step 20,000 | -921.6 | -1320.3 |

Terminal Q improved average performance at the tested planning
horizon of 5. Removing it did not resolve the late-training
performance degradation.

This ablation does not establish the root cause of degradation.

### Learning-Rate Comparison

For training seed 0 on the same diagnostic initial conditions:

| Learning rate | Best checkpoint return | Last checkpoint return |
| --- | --- | --- |
| 3e-4 | -248.6 | -921.6 |
| 1e-4 | -209.8 | -243.2 |

The smaller learning rate improved late-training performance in
this training seed. The original learning rate was not tested across
multiple training seeds, so this is not evidence of a general
cross-seed advantage.

With learning rate 1e-4, training seed 1 still showed degradation
between its best and last checkpoints.

## Limitations

- Evaluation is limited to a simple state-based control environment.
- This is not a reproduction of TD-MPC2.
- Random shooting provides a limited search over action sequences.
- A single Q model and sampled maximization may introduce value
  estimation errors.
- Latent consistency loss does not directly measure physical-state
  prediction accuracy.
- Training loss reductions do not necessarily improve control.
- Training variability and late-stage degradation remain.
- Three training seeds provide limited evidence about robustness.

## References

- TD-MPC: https://arxiv.org/abs/2203.04955
- TD-MPC2: https://arxiv.org/abs/2310.16828
- Official TD-MPC2 repository: https://github.com/nicklashansen/tdmpc2
- Gymnasium Pendulum: https://gymnasium.farama.org/environments/classic_control/pendulum/

## Training Flow and Experiment Report

- [Training flow diagram and gradient boundaries](docs/training_flow.md)
- [Detailed experiment report (Chinese)](docs/experiment_report.md)
- [Exact evaluation environment snapshot](docs/evaluation_environment.json)
- [Input data and source provenance](docs/report_provenance.json)

![Training flow](docs/figures/training_flow.png)

![Final CPU evaluation](docs/figures/final_evaluation.png)

The report separates checkpoint-selection episodes, diagnostic episodes, and the final CPU test. Episode standard deviations and variability across training seeds are reported separately.
