"""Write the fixed train / val / test split files to data/splits/.

The files are committed, so there is no need to run this. Re-running it
reproduces them exactly: `git diff data/splits` should then be empty.

    uv run python scripts/make_splits.py
"""

from collections import Counter

from scifact_lora.data import (
    LABELS,
    build_pairs,
    claim_abstract_groups,
    load_claims,
    load_corpus,
    make_grouped_split,
    write_split_ids,
)


def main() -> None:
    corpus = load_corpus()
    pool = build_pairs(load_claims("train"), corpus)
    train_idx, val_idx = make_grouped_split(pool)
    splits = {
        "train": [pool[i] for i in train_idx],
        "val": [pool[i] for i in val_idx],
        "test": build_pairs(load_claims("dev"), corpus),
    }

    groups = claim_abstract_groups(pool)
    assert not {groups[i] for i in train_idx} & {groups[i] for i in val_idx}, "a group crosses train/val"

    # Test verdicts are not printed: the test set stays unseen until the final evaluation.
    print(f"{'split':<6}{'pairs':>7}" + "".join(f"{lab:>17}" for lab in LABELS))
    for name, pairs in splits.items():
        path = write_split_ids(name, pairs)
        if name == "test":
            cells = "".join(f"{'-':>17}" for _ in LABELS)
        else:
            counts = Counter(p["verdict"] for p in pairs)
            cells = "".join(f"{counts[lab]:>17}" for lab in LABELS)
        print(f"{name:<6}{len(pairs):>7}{cells}   -> {path.name}")


if __name__ == "__main__":
    main()
