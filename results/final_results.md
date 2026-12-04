# Final evaluation results

- Environment: Pendulum-v1
- Training device: NVIDIA RTX 4090
- Evaluation device: CPU
- Learning rate: 1e-4
- Training steps per seed: 20,000
- Training seeds: 0, 1, 2
- Evaluation seeds: 30000–30029
- Planning horizon: 5
- Candidate sequences: 256
- Terminal Q: enabled
- Checkpoint: best selected by training-time evaluation

| Training seed | Planner mean | Episode std | Random mean | Mean paired difference |
| --- | --- | --- | --- | --- |
| 0 | -219.78 | 151.27 | -1208.56 | +988.78 |
| 1 | -372.89 | 281.04 | -1208.56 | +835.67 |
| 2 | -213.10 | 185.72 | -1208.56 | +995.46 |

Mean return across training seeds: -268.59

Sample standard deviation across training-seed means: 90.39

Episode std uses population standard deviation (ddof=0), matching the evaluation script. Across-seed std uses sample standard deviation (ddof=1). Neither is a confidence interval.

All three models use the same evaluation initial conditions. These are three training runs, not 90 independent training runs.
