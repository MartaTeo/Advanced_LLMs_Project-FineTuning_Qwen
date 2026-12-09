"""Is approach B held back by its own evidence? Give it the gold evidence and see.

For each trained B adapter, on validation only, the evidence part of the answer is fixed
and the model only chooses the verdict: each of the three complete answers
{"evidence": [...], "verdict": <label>} is scored by log-probability, and the most likely
verdict is kept. Two conditions:

    own   B's own predicted evidence, from its saved val predictions: a check that scoring
          reproduces B's normal (greedy) verdicts
    gold  the gold evidence sentences, in the format B was trained on

If B's verdicts with gold evidence match or beat A, B's gap to A comes from evidence errors
carrying into the verdict, not from asking for evidence as such.

    uv run python scripts/run_gold_evidence.py                 # all B runs at 735 pairs, both sizes
    uv run python scripts/run_gold_evidence.py --limit 8 --runs v1_evidence_n735_s42_sample42

Writes outputs/gold_evidence/<run>/val_{own,gold}_predictions.jsonl and
outputs/gold_evidence/summary.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scifact_lora.data import LABELS, REPO_ROOT, load_split
from scifact_lora.evaluate import macro_f1, summarise
from scifact_lora.modeling import MODELS, environment_info, get_device, load_model, load_tokenizer, score_candidates
from scifact_lora.predict import write_jsonl
from scifact_lora.prompts import build_prompt
from scifact_lora.results import SEEDS, TAG, load_records, run_name

OUT_DIR = REPO_ROOT / "outputs/gold_evidence"
CONDITIONS = ("own", "gold")


def default_runs() -> list[tuple[str, str]]:
    """(model size, run name) for every B run at 735 pairs."""
    return [(model, run_name("B", 735, seed, model)) for model in TAG for seed in SEEDS]


def score_with_evidence(model, tokenizer, pairs: list[dict], evidence: list[list[int]]) -> list[dict[str, float]]:
    """Log-probability of each verdict's complete answer, with the evidence part fixed per pair."""
    scores = []
    for pair, ev in zip(pairs, evidence):
        candidates = {label: json.dumps({"evidence": ev, "verdict": label}) for label in LABELS}
        scores += score_candidates(model, tokenizer, [build_prompt(tokenizer, pair, "evidence")], candidates)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="*", default=None, help="run names (default: every B run at 735 pairs)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N val pairs (for a quick check)")
    parser.add_argument("--out_dir", default=str(OUT_DIR))
    args = parser.parse_args()

    runs = default_runs()
    if args.runs:
        runs = [(m, n) for m, n in runs if n in args.runs]
    out_dir = Path(args.out_dir)
    device = get_device()
    pairs = load_split("val")[: args.limit]
    summary = {"split": "val", "n": len(pairs), "runs": {}}

    for model_size, name in runs:
        saved = {(r["claim_id"], r["doc_id"]): r for r in load_records(name, "val")}
        saved = [saved[(p["claim_id"], p["doc_id"])] for p in pairs]
        evidence = {"own": [r["pred_evidence"] or [] for r in saved], "gold": [p["evidence"] for p in pairs]}

        model_name, revision = MODELS[model_size]
        tokenizer = load_tokenizer(model_name, revision)
        model = load_model(model_name, device=device, adapter=str(REPO_ROOT / "outputs/adapters" / name), revision=revision)

        result = {"model": model_size, "model_name": model_name, "model_revision": revision, "generated_macro_f1": macro_f1(saved)}
        for condition in CONDITIONS:
            start = time.time()
            scores = score_with_evidence(model, tokenizer, pairs, evidence[condition])
            records = []
            for r, ev, s in zip(saved, evidence[condition], scores):
                records.append({**{k: r[k] for k in ("claim_id", "doc_id", "gold_verdict", "gold_evidence", "gold_evidence_sets")},
                                "pred_verdict": max(s, key=s.get), "pred_evidence": ev, "valid": True,
                                "generated_verdict": r["pred_verdict"], "logprobs": s})
            write_jsonl(out_dir / name / f"val_{condition}_predictions.jsonl", records)
            v = summarise(records, "verdict")["verdict"]
            agree = sum(r["pred_verdict"] == r["generated_verdict"] for r in records) / len(records)
            result[condition] = {"macro_f1": v["macro_f1"], "accuracy": v["accuracy"], "f1_per_class": v["f1_per_class"],
                                 "confusion": v["confusion"], "agrees_with_generated": agree,
                                 "seconds": round(time.time() - start, 1)}
            print(f"{name} [{condition}]: macro-F1 {v['macro_f1']:.3f} (generated {result['generated_macro_f1']:.3f}), "
                  f"REFUTES F1 {v['f1_per_class']['REFUTES']:.3f}, agrees with generated {agree:.0%}", flush=True)
        summary["runs"][name] = result
        del model

    env = environment_info(device)
    summary["environment"] = {k: v for k, v in env.items() if k not in ("model", "model_revision")}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("wrote", out_dir.relative_to(REPO_ROOT) if out_dir.is_relative_to(REPO_ROOT) else out_dir)


if __name__ == "__main__":
    main()
