"""Prepare the matched A/B training runs. Add --run only when ready to start training.

Default plan, 10 runs: A and B at 250 and 500 pairs with training seed 42, and at all
735 pairs with seeds 42, 43 and 44. Every run uses sample seed 42, so A, B and every
training seed see the same pairs, and smaller samples are prefixes of larger ones.

    uv run python scripts/prepare_comparison_runs.py                                   # plan only
    uv run python scripts/prepare_comparison_runs.py --sizes 250 --seeds 42 --run      # pilot: 2 runs
    uv run python scripts/prepare_comparison_runs.py --skip_completed --run            # the rest

The 1.5B experiment: A and B at 735 pairs, seeds 42 / 43 / 44, with gradient checkpointing:

    uv run python scripts/prepare_comparison_runs.py --model 1.5b --tag v1_15b --sizes 735 --gradient_checkpointing --run
"""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

PROJECT_FOLDER = Path(__file__).resolve().parents[1]
DEFAULT_SIZES = [250, 500, 735]
DEFAULT_SEEDS = [42, 43, 44]
FORMATS = ["verdict", "evidence"]
SAMPLE_SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--model", choices=["0.5b", "1.5b"], default="0.5b", help="Qwen2.5-Instruct size")
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--multi_seed_sizes", nargs="+", type=int, default=None,
                        help="sizes trained with every seed; the others use only the first seed (default: the largest size)")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="less memory, about 35%% slower, same results; needed for --model 1.5b on a 36 GB machine")
    parser.add_argument("--skip_completed", action="store_true", help="skip runs that already wrote run_info.json")
    parser.add_argument("--run", action="store_true", help="execute the prepared commands sequentially")
    args = parser.parse_args()
    if not args.tag or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.tag):
        parser.error("tag must contain only letters, numbers, underscores or hyphens")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.seeds)) != len(args.seeds):
        parser.error("sizes and seeds must not contain duplicates")
    if any(size < 1 or size > 735 for size in args.sizes):
        parser.error("sizes must be between 1 and 735")
    multi_seed_sizes = [max(args.sizes)] if args.multi_seed_sizes is None else args.multi_seed_sizes
    if not set(multi_seed_sizes) <= set(args.sizes):
        parser.error("multi_seed_sizes must be among --sizes")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_FOLDER, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_FOLDER, text=True).strip()
    if args.run and dirty:
        parser.error("commit tracked code changes before starting the recorded experiment")

    planned_runs, skipped = [], []
    for size in args.sizes:
        seeds = args.seeds if size in multi_seed_sizes else args.seeds[:1]
        for seed in seeds:
            for output_format in FORMATS:
                name = f"{args.tag}_{output_format}_n{size}_s{seed}_sample{SAMPLE_SEED}"
                # "python" keeps local paths out of the saved plan; --run substitutes this interpreter
                command = [
                    "python", "-m", "scifact_lora.train",
                    "--format", output_format, "--n_train", str(size),
                    "--seed", str(seed), "--sample_seed", str(SAMPLE_SEED),
                    "--device", args.device,
                ]
                if args.model != "0.5b":
                    command += ["--model", args.model]
                if args.gradient_checkpointing:
                    command.append("--gradient_checkpointing")
                command += ["--name", name]
                run_folder = PROJECT_FOLDER / "outputs" / "runs" / name
                adapter_folder = PROJECT_FOLDER / "outputs" / "adapters" / name
                if args.skip_completed and (run_folder / "run_info.json").exists():
                    skipped.append(name)
                    continue
                if run_folder.exists() or adapter_folder.exists():
                    parser.error(f"{name} already has an output folder; choose a fresh --tag to preserve its files, "
                                 "or remove the folders of an interrupted run")
                planned_runs.append({"name": name, "format": output_format, "size": size, "seed": seed, "command": command})

    plan_folder = PROJECT_FOLDER / "outputs" / "plans"
    plan_folder.mkdir(parents=True, exist_ok=True)
    plan_path = plan_folder / f"{args.tag}.json"
    plan = {
        "code_commit": commit, "tracked_code_dirty": bool(dirty), "sample_seed": SAMPLE_SEED, "device": args.device, "model": args.model,
        "gradient_checkpointing": args.gradient_checkpointing, "runs": planned_runs, "skipped_completed": skipped,
    }
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    commands_path = plan_folder / f"{args.tag}_commands.txt"
    commands_path.write_text("".join("uv run " + shlex.join(run["command"]) + "\n" for run in planned_runs))
    print(f"Prepared {len(planned_runs)} training runs ({len(skipped)} completed runs skipped). "
          f"Sample seed stays {SAMPLE_SEED}; all seeds {args.seeds} at sizes {sorted(multi_seed_sizes)}.")
    print("Plan:", plan_path.relative_to(PROJECT_FOLDER))
    print("Commands:", commands_path.relative_to(PROJECT_FOLDER))
    if not args.run:
        print("No model was loaded or trained. Add --run when you are ready.")
        return

    environment = os.environ.copy()
    if args.device == "cpu":
        environment.setdefault("OMP_NUM_THREADS", "2")
        environment.setdefault("MKL_NUM_THREADS", "2")
    for run in planned_runs:
        print("Starting:", run["name"], flush=True)
        subprocess.run([sys.executable] + run["command"][1:], cwd=PROJECT_FOLDER, env=environment, check=True)
    print("All planned runs completed. Analyse validation results before any final test.")


if __name__ == "__main__":
    main()
