"""Predict verdicts (and evidence) for a split, with the untuned model or a trained adapter.

Untuned (zero-shot) model on validation:
    uv run python -m scifact_lora.predict --name zeroshot_verdict_generate --format verdict
    uv run python -m scifact_lora.predict --name zeroshot_verdict_score --format verdict --mode score
    uv run python -m scifact_lora.predict --name zeroshot_evidence_generate --format evidence

The test set needs --final, and is only for the final evaluation:
    uv run python -m scifact_lora.predict --name <run> --format evidence \\
        --adapter outputs/adapters/<run> --split test --final

Writes outputs/runs/<name>/<split>_predictions.jsonl and <split>_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scifact_lora.data import REPO_ROOT, load_split
from scifact_lora.evaluate import make_record, summarise
from scifact_lora.modeling import MODELS, environment_info, generate, get_device, load_model, load_tokenizer, score_candidates
from scifact_lora.prompts import FORMATS, build_prompt, parse_output, verdict_candidates

# Room for any valid answer: the longest abstract has 42 sentences, and an untuned model
# may list them all, so a tight limit would cut it off and count that as invalid.
MAX_NEW_TOKENS = {"verdict": 24, "evidence": 128}


def run_inference(model, tokenizer, pairs: list[dict], fmt: str, mode: str = "generate",
                  batch_size: int = 8, max_new_tokens: int | None = None) -> list[dict]:
    """Prediction records for `pairs`.

    generate  greedy decoding, then parse the first JSON object
    score     pick the verdict whose complete answer has the highest log-probability
              (format "verdict" only; the output is always valid)
    """
    prompts = [build_prompt(tokenizer, p, fmt) for p in pairs]
    if mode == "generate":
        outputs = generate(model, tokenizer, prompts, max_new_tokens or MAX_NEW_TOKENS[fmt], batch_size)
        return [make_record(p, parse_output(o, fmt), o) for p, o in zip(pairs, outputs)]
    if mode == "score":
        if fmt != "verdict":
            raise ValueError("score mode needs format 'verdict'")
        records = []
        for pair, scores in zip(pairs, score_candidates(model, tokenizer, prompts, verdict_candidates())):
            best = max(scores, key=scores.get)
            parsed = {"verdict": best, "evidence": None, "valid": True}
            records.append(make_record(pair, parsed, "", {"logprobs": scores}))
        return records
    raise ValueError(f"mode must be 'generate' or 'score', got {mode!r}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="output folder under outputs/runs/")
    parser.add_argument("--format", required=True, choices=FORMATS)
    parser.add_argument("--mode", default="generate", choices=["generate", "score"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--final", action="store_true", help="required for --split test")
    parser.add_argument("--model", default="0.5b", choices=list(MODELS), help="Qwen2.5-Instruct size")
    parser.add_argument("--adapter", default=None, help="path to a trained LoRA adapter (default: the untuned model)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N pairs (for quick checks)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--out_root", default="outputs/runs")
    args = parser.parse_args()

    if args.split == "test" and not args.final:
        parser.error("the test set is held out until the final evaluation: add --final to use it")

    pairs = load_split(args.split)[: args.limit]
    device = get_device()
    model_name, model_revision = MODELS[args.model]
    tokenizer = load_tokenizer(model_name, model_revision)
    model = load_model(model_name, precision=args.precision, device=device, adapter=args.adapter, revision=model_revision)

    start = time.time()
    records = run_inference(model, tokenizer, pairs, args.format, args.mode, args.batch_size)
    elapsed = time.time() - start

    out_dir = REPO_ROOT / args.out_root / args.name
    write_jsonl(out_dir / f"{args.split}_predictions.jsonl", records)
    metrics = {
        "metrics": summarise(records, args.format),
        "args": vars(args),
        "inference_seconds": round(elapsed, 1),
        "environment": environment_info(device, model_name, model_revision),
    }
    (out_dir / f"{args.split}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    v = metrics["metrics"]["verdict"]
    print(f"{args.name} on {args.split} ({v['n']} pairs, {elapsed:.0f}s): macro-F1 {v['macro_f1']:.3f}, "
          f"accuracy {v['accuracy']:.3f}, valid {v['valid_rate']:.0%}")
    print("predicted share:", {k: round(x, 2) for k, x in v["predicted_share"].items()})
    if "evidence" in metrics["metrics"]:
        e = metrics["metrics"]["evidence"]
        print(f"evidence: sentence F1 {e['sentence_f1']:.3f}, label + rationale {e['label_and_rationale_accuracy']:.3f}")
    print("wrote", out_dir.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
