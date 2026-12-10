"""The final evaluation: every system on the test set, once.

Scores the 3 baselines, and for each model size (0.5B and 1.5B) the untuned model in its 3 modes
and its fine-tuned adapters (10 for 0.5B, 6 for 1.5B), on the 339 test pairs, with the same decoding settings as validation. Each system writes
outputs/runs/<name>/test_predictions.jsonl and test_metrics.json, next to its validation files,
and outputs/runs/test_pass.json records when and from which commit the pass ran.

    uv run python scripts/run_test_pass.py --dry_run              # checks only; opens no test data
    uv run python scripts/run_test_pass.py --check_on_val 8       # the whole flow on 8 val pairs, into outputs/smoke/
    uv run python scripts/run_test_pass.py --final                # the real thing

Before it opens the test set it checks that every adapter exists, that no system already has test
results and that the code has no uncommitted changes. It never overwrites a test result: after a
crash, --resume skips the systems that finished. Rerun notebooks/analysis.ipynb afterwards.
"""

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone

from scifact_lora.baselines import score_all
from scifact_lora.data import REPO_ROOT, load_split
from scifact_lora.evaluate import evidence_metrics, summarise
from scifact_lora.modeling import MODELS, environment_info, get_device, load_model, load_tokenizer
from scifact_lora.predict import run_inference, write_jsonl
from scifact_lora.results import FORMAT, MODEL_SIZES, RUNS_DIR, fine_tuned_runs

BATCH_SIZE = 8  # as in validation during training and the untuned validation runs
PRECISION = "fp32"
ADAPTERS_DIR = REPO_ROOT / "outputs/adapters"
BASELINES = ["baseline_majority", "baseline_claim_only", "baseline_tfidf_top3"]
UNTUNED = [  # (output folder, format, mode)
    ("zeroshot_verdict_generate", "verdict", "generate"),
    ("zeroshot_verdict_score", "verdict", "score"),
    ("zeroshot_evidence_generate", "evidence", "generate"),
]


def model_systems() -> list[dict]:
    systems = []
    for size in MODEL_SIZES:
        prefix = "zeroshot_" if size == "0.5b" else "zeroshot_15b_"
        systems += [{"name": name.replace("zeroshot_", prefix), "model": size, "format": fmt, "mode": mode, "adapter": None}
                    for name, fmt, mode in UNTUNED]
        systems += [{"name": name, "model": size, "format": FORMAT[a], "mode": "generate", "adapter": ADAPTERS_DIR / name}
                    for a, _, _, name in fine_tuned_runs(size)]
    return systems


def git_dirty() -> bool:
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                            capture_output=True, text=True, check=True).stdout
    return bool(status.strip())


def write(out_dir, split: str, records: list[dict], metrics: dict, extra: dict | None = None) -> None:
    write_jsonl(out_dir / f"{split}_predictions.jsonl", records)
    (out_dir / f"{split}_metrics.json").write_text(json.dumps({"metrics": metrics, **(extra or {})}, indent=2) + "\n")


def summary_line(name: str, metrics: dict) -> str:
    if "verdict" in metrics:
        v = metrics["verdict"]
        line = f"{name:34s} macro-F1 {v['macro_f1']:.3f}  accuracy {v['accuracy']:.3f}  valid {v['valid_rate']:.0%}"
    else:
        line = f"{name:34s}"
    if "evidence" in metrics:
        line += f"  evidence F1 {metrics['evidence']['evidence_pairs_sentence_f1']:.3f}"
    return line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--final", action="store_true", help="run the final evaluation on the test set")
    mode.add_argument("--dry_run", action="store_true", help="run the checks and print the plan; open no test data")
    mode.add_argument("--check_on_val", type=int, metavar="N", help="run everything on the first N validation pairs, "
                      "writing to outputs/smoke/test_pass_check/")
    parser.add_argument("--resume", action="store_true", help="skip systems that already have test results")
    args = parser.parse_args()

    check = args.check_on_val is not None
    split = "val" if check else "test"
    out_root = REPO_ROOT / "outputs/smoke/test_pass_check" if check else RUNS_DIR
    systems = model_systems()
    names = BASELINES + [s["name"] for s in systems]

    # Checks, before any test data is read.
    missing = [str(s["adapter"].relative_to(REPO_ROOT)) for s in systems
               if s["adapter"] and not (s["adapter"] / "adapter_model.safetensors").exists()]
    if missing:
        raise SystemExit("missing adapters:\n  " + "\n  ".join(missing))
    done = [n for n in names if not check and (out_root / n / f"{split}_predictions.jsonl").exists()]
    if done and not args.resume:
        raise SystemExit(f"{len(done)} systems already have test results (e.g. {done[0]}). The test pass runs once; "
                         "use --resume only to finish an interrupted pass.")
    if not check and git_dirty():
        raise SystemExit("commit your changes first: the test results must point to the exact code that made them")

    todo = [n for n in names if n not in done]
    print(f"{len(names)} systems, {len(todo)} to run on {split}" + (f" ({args.check_on_val} pairs)" if check else ""))
    if args.dry_run:
        print("\n".join(f"  {n}" for n in todo))
        print("checks passed; nothing was run")
        return

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = []
    if any(n in todo for n in BASELINES):
        for name, (records, metrics) in score_all(split).items():
            if check:  # baselines are cheap, but keep the check to N pairs like the models
                records = records[: args.check_on_val]
                metrics = summarise(records, "verdict") if "verdict" in metrics else {"evidence": evidence_metrics(records)}
            if name in todo:
                write(out_root / name, split, records, metrics)
                lines.append(summary_line(name, metrics))
                print(lines[-1])

    pairs = load_split(split)[: args.check_on_val]
    device = get_device()
    for s in [s for s in systems if s["name"] in todo]:
        model_name, model_revision = MODELS[s["model"]]
        tokenizer = load_tokenizer(model_name, model_revision)
        model = load_model(model_name, precision=PRECISION, device=device, revision=model_revision,
                           adapter=str(s["adapter"]) if s["adapter"] else None)
        start = time.time()
        records = run_inference(model, tokenizer, pairs, s["format"], s["mode"], BATCH_SIZE)
        seconds = round(time.time() - start, 1)
        metrics = summarise(records, s["format"])
        config = {"split": split, "model": s["model"], "format": s["format"], "mode": s["mode"], "batch_size": BATCH_SIZE, "precision": PRECISION,
                  "adapter": str(s["adapter"].relative_to(REPO_ROOT)) if s["adapter"] else None}
        write(out_root / s["name"], split, records, metrics,
              {"args": config, "inference_seconds": seconds,
               "environment": environment_info(device, model_name, model_revision)})
        lines.append(summary_line(s["name"], metrics) + f"  ({seconds:.0f}s)")
        print(lines[-1])
        del model

    environment = {k: v for k, v in environment_info(device).items() if k not in ("model", "model_revision")}
    record = {"split": split, "started": started, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "models": MODELS, "environment": environment, "systems": names, "resumed": bool(done)}
    (out_root / f"{split}_pass.json" if check else out_root / "test_pass.json").write_text(json.dumps(record, indent=2) + "\n")
    print("done; now rerun notebooks/analysis.ipynb" if not check else f"check done: {out_root.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
