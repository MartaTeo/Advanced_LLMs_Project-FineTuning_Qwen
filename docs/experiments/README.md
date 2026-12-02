# Prepare and run the next comparison

Run these commands from the repository root. They use the corrected training loop on `main`. The original pilot files remain in place. Training uses `Qwen/Qwen2.5-0.5B-Instruct` with chat-formatted prompts; runs made before that switch used the base model and are not comparable.

## Get the environment

```bash
git pull --ff-only origin main
uv sync
uv run pytest
```

## Prepare a plan without training

```bash
uv run python scripts/prepare_comparison_runs.py
```

This writes a JSON plan and readable commands in `outputs/plans/`. It does not import a model or start training.

The full plan has 18 runs: 250 / 500 / 735 pairs × training seeds 42 / 43 / 44 × formats A / B. All use sample seed 42, so training samples match across A and B and across training seeds. Smaller samples are prefixes of larger samples. Each run uses three epochs, learning rate 2e-4, LoRA rank 16 / alpha 32 / dropout 0.05, fp32, micro-batch 1, accumulation 16 and gradient checkpointing. The best validation epoch is retained for each run.

## Start a smaller comparison when ready

On this 8 GB Mac, use CPU rather than the GPU configuration that caused heavy swapping during review. Training may be slow. This first command starts two full 250-pair runs, not a smoke test:

```bash
uv run python scripts/prepare_comparison_runs.py --device cpu --sizes 250 --seeds 42 --tag corrected_pilot_cpu --run
```

On another machine with enough GPU memory, automatic device selection chooses CUDA, then MPS, then CPU:

```bash
uv run python scripts/prepare_comparison_runs.py --sizes 250 --seeds 42 --tag corrected_pilot --run
```

Choose one command according to the machine; do not mix both as if they were the same recorded run.

## Start the full planned matrix when ready

For a machine with enough GPU memory:

```bash
uv run python scripts/prepare_comparison_runs.py --tag corrected_full --run
```

For CPU explicitly:

```bash
uv run python scripts/prepare_comparison_runs.py --device cpu --tag corrected_full_cpu --run
```

The script prints each run as it starts and stops if training fails. It refuses to overwrite an existing run or adapter folder. Use a fresh tag for a new attempt. Tracked code changes must be committed before execution so the saved code commit identifies what was run. After an interrupted matrix, the prepared command file lets you run individual unfinished commands; preserve the completed outputs.

## Check the outputs

Each run writes:

- `outputs/runs/<name>/train_sample.json`: ordered claim/document IDs, sample seed and checksums.
- `run_info.json`: training configuration, sample hash, best epoch, timings and environment.
- `train_log.jsonl`, `val_predictions.jsonl`, `val_metrics.json`.
- `outputs/adapters/<name>/`: the selected LoRA adapter.

For every size and seed, A and B must have the same `training_sample_sha256`. The hash should also remain the same across training seeds at a fixed size, because sample seed stays 42. Compare each seed separately before aggregating scores.

Notebook 03 currently selects the five original pilot runs explicitly. It will not silently replace them with new results. Add the new run names and labels to its settings for a separate corrected-run analysis, and update its snapshot provenance deliberately. The fixed pilot review notes apply to those original predictions, not automatically to new models.

These commands never select the final-test split. Do not run `predict --split test --final` until the models, prompts, parser and scoring choices have been frozen.
