# Run the A/B comparison

Run these commands from the repository root. Every reported run comes from the same machine (an M3 Max), so device differences can't affect the comparison.

## Get the environment

```bash
git pull --ff-only origin main
uv sync
uv run pytest
```

## The plan: 10 training runs

| Training pairs | Training seeds | Runs (A and B) |
|---|---|---|
| 250 | 42 | 2 |
| 500 | 42 | 2 |
| 735 | 42, 43, 44 | 6 |

- Every run uses sample seed 42, so A, B and every training seed see the same pairs, and smaller samples are prefixes of larger ones.
- The extra seeds at 735 pairs show how much the full-data A-vs-B comparison depends on training randomness (initialisation, dropout, order). The 250 and 500 points give the learning curve.
- Each run: three epochs, learning rate 2e-4, LoRA rank 16 / alpha 32 / dropout 0.05 on q/k/v/o, fp32, micro-batch 1 × 16 accumulation steps. The best validation epoch is kept.

To write the plan and the commands to `outputs/plans/` without loading a model:

```bash
uv run python scripts/prepare_comparison_runs.py
```

## Run it

First the 250-pair pilot, A and B (about 11 minutes on an M3 Max):

```bash
uv run python scripts/prepare_comparison_runs.py --sizes 250 --seeds 42 --run
```

Then the remaining eight runs (about 1.6 hours):

```bash
uv run python scripts/prepare_comparison_runs.py --skip_completed --run
```

- Tracked code must be committed first, so each run records the commit it ran.
- The script stops if a run fails. It refuses to overwrite a run or adapter folder: `--skip_completed` skips runs that finished, and an interrupted run's folders have to be removed before it can run again.
- `--multi_seed_sizes 250 500 735` gives every size all three seeds (18 runs).
- On a laptop with little memory, add `--gradient_checkpointing` (less memory, about 35% slower) and, if needed, `--device cpu`. Use these to check the code, not for reported results.

## Check the outputs

Each run writes:

- `outputs/runs/<name>/train_sample.json`: ordered claim/document IDs, sample seed and checksums.
- `run_info.json`: training configuration, sample hash, best epoch, timings and environment.
- `train_log.jsonl`, `val_predictions.jsonl`, `val_metrics.json`.
- `outputs/adapters/<name>/`: the selected LoRA adapter.

At each size, every run must have the same `training_sample_sha256`. Compare each seed separately before averaging over seeds.

These commands never touch the test split. Don't run `predict --split test --final` until the models, prompts, parser and scoring choices are frozen.
