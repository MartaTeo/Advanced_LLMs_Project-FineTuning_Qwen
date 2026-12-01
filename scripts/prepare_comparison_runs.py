"""Prepare matched A/B commands. Add --run only when ready to start training."""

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="corrected_v1")
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--run", action="store_true", help="execute the prepared commands sequentially")
    args = parser.parse_args()
    if not args.tag or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in args.tag):
        parser.error("tag must contain only letters, numbers, underscores or hyphens")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.seeds)) != len(args.seeds):
        parser.error("sizes and seeds must not contain duplicates")
    if any(size < 1 or size > 735 for size in args.sizes):
        parser.error("sizes must be between 1 and 735")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_FOLDER, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_FOLDER, text=True).strip()
    if args.run and dirty:
        parser.error("commit tracked code changes before starting the recorded experiment")

    planned_runs = []
    for size in args.sizes:
        for seed in args.seeds:
            for output_format in FORMATS:
                name = f"{args.tag}_{output_format}_n{size}_s{seed}_sample{SAMPLE_SEED}"
                command = [
                    sys.executable, "-m", "scifact_lora.train",
                    "--format", output_format, "--n_train", str(size),
                    "--seed", str(seed), "--sample_seed", str(SAMPLE_SEED),
                    "--device", args.device, "--gradient_checkpointing",
                    "--name", name,
                ]
                run_folder = PROJECT_FOLDER / "outputs" / "runs" / name
                adapter_folder = PROJECT_FOLDER / "outputs" / "adapters" / name
                if run_folder.exists() or adapter_folder.exists():
                    parser.error(f"{name} already has an output folder; choose a fresh --tag to preserve its files")
                planned_runs.append({"name": name, "format": output_format, "size": size, "seed": seed, "command": command})

    plan_folder = PROJECT_FOLDER / "outputs" / "plans"
    plan_folder.mkdir(parents=True, exist_ok=True)
    plan_path = plan_folder / f"{args.tag}.json"
    plan = {"code_commit": commit, "tracked_code_dirty": bool(dirty), "sample_seed": SAMPLE_SEED, "device": args.device, "runs": planned_runs}
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    commands_path = plan_folder / f"{args.tag}_commands.txt"
    commands_path.write_text("\n".join(shlex.join(run["command"]) for run in planned_runs) + "\n")
    print(f"Prepared {len(planned_runs)} training runs. Sample seed stays {SAMPLE_SEED}; training seeds are {args.seeds}.")
    print("Plan:", plan_path)
    print("Commands:", commands_path)
    if not args.run:
        print("No model was loaded or trained. Add --run when you are ready.")
        return

    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "2")
    environment.setdefault("MKL_NUM_THREADS", "2")
    for run in planned_runs:
        print("Starting:", run["name"], flush=True)
        subprocess.run(run["command"], cwd=PROJECT_FOLDER, env=environment, check=True)
    print("All planned runs completed. Analyse validation results before any final test.")


if __name__ == "__main__":
    main()
