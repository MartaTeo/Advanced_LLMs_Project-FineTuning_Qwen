"""Score the non-model baselines on a split. Writes outputs/runs/baseline_<name>/<split>_*.

    uv run python scripts/run_baselines.py                      # validation
    uv run python scripts/run_baselines.py --split test --final # final evaluation only (run_test_pass.py does this)
"""

import argparse
import json

from scifact_lora.baselines import score_all
from scifact_lora.data import REPO_ROOT
from scifact_lora.predict import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--final", action="store_true", help="required for --split test")
    args = parser.parse_args()
    if args.split == "test" and not args.final:
        parser.error("the test set is held out until the final evaluation: add --final to use it")

    for name, (records, metrics) in score_all(args.split).items():
        out = REPO_ROOT / "outputs/runs" / name
        write_jsonl(out / f"{args.split}_predictions.jsonl", records)
        (out / f"{args.split}_metrics.json").write_text(json.dumps({"metrics": metrics}, indent=2) + "\n")
        if "verdict" in metrics:
            print(f"{name}: macro-F1 {metrics['verdict']['macro_f1']:.3f}, accuracy {metrics['verdict']['accuracy']:.3f}")
        else:
            e = metrics["evidence"]
            print(f"{name}: evidence F1 {e['evidence_pairs_sentence_f1']:.3f} on SUPPORTS / REFUTES pairs, "
                  f"{e['sentence_f1']:.3f} on all pairs")


if __name__ == "__main__":
    main()
