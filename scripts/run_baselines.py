"""Score the non-model baselines on a split. Writes outputs/runs/baseline_<name>/<split>_*.

    uv run python scripts/run_baselines.py                      # validation
    uv run python scripts/run_baselines.py --split test --final # final evaluation only
"""

import argparse
import json

from scifact_lora.baselines import claim_only, majority, tfidf_top_k
from scifact_lora.data import REPO_ROOT, load_corpus, load_split
from scifact_lora.evaluate import evidence_metrics, summarise


def write(name: str, split: str, records: list[dict], metrics: dict) -> None:
    out = REPO_ROOT / "outputs/runs" / f"baseline_{name}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{split}_predictions.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    (out / f"{split}_metrics.json").write_text(json.dumps({"metrics": metrics}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--final", action="store_true", help="required for --split test")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test set is held out until the final evaluation: add --final to use it")

    train, pairs = load_split("train"), load_split(args.split)
    for name, records in [("majority", majority(train, pairs)), ("claim_only", claim_only(train, pairs))]:
        metrics = summarise(records, "verdict")
        write(name, args.split, records, metrics)
        print(f"{name}: macro-F1 {metrics['verdict']['macro_f1']:.3f}, accuracy {metrics['verdict']['accuracy']:.3f}")

    records = tfidf_top_k(load_corpus(), pairs)
    metrics = {"evidence": evidence_metrics(records)}
    write("tfidf_top3", args.split, records, metrics)
    e = metrics["evidence"]
    print(f"tfidf_top3: evidence F1 {e['evidence_pairs_sentence_f1']:.3f} on SUPPORTS / REFUTES pairs, "
          f"{e['sentence_f1']:.3f} on all pairs")


if __name__ == "__main__":
    main()
