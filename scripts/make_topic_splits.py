"""Build grouped, topic-aware internal splits from the labeled SciFact training pool.

Run from the repository root with `uv run python scripts/make_topic_splits.py`.
Outputs go to data/topic_data/ by default. The official development and test
files are kept outside this pool.
"""

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scifact_lora.data import (
    DATA_DIR,
    LABELS,
    build_pairs,
    claim_abstract_groups,
    load_claims,
    load_corpus,
    load_jsonl,
)

SPLITS = ("train", "val", "test")
FRACTIONS = np.array([0.70, 0.15, 0.15])
SEED = 42


def normalized_claim(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def load_groups():
    claims = load_claims("train")
    classified = load_jsonl(DATA_DIR / "claims_train_classified.jsonl")
    original = {claim["id"]: claim for claim in claims}
    topic_by_claim = {}
    for entry in classified:
        claim = {key: value for key, value in entry.items() if key != "topic"}
        claim_id = claim["id"]
        if (claim != original.get(claim_id) or claim_id in topic_by_claim
                or not isinstance(entry.get("topic"), str) or not entry["topic"].strip()):
            raise ValueError(f"Invalid classified training claim {claim_id}")
        topic_by_claim[claim_id] = entry["topic"].strip()
    if topic_by_claim.keys() != original.keys():
        raise ValueError("Classified and original training claims must cover the same IDs")

    pairs = build_pairs(claims, load_corpus())
    canonical_ids = {}
    linked_pairs = []
    for pair in pairs:
        text = normalized_claim(pair["claim"])
        canonical_id = canonical_ids.setdefault(text, pair["claim_id"])
        linked_pairs.append({**pair, "claim_id": canonical_id})
        pair["topic"] = topic_by_claim[pair["claim_id"]]
    groups = defaultdict(list)
    for group, pair in zip(claim_abstract_groups(linked_pairs), pairs, strict=True):
        groups[group].append(pair)
    # Use the smallest original claim ID as a stable group identifier.
    return sorted(groups.values(), key=lambda group: min(pair["claim_id"] for pair in group))


def assign_groups(counts, rng):
    """Minimize split size error and distribution gaps with seeded group moves."""
    totals = counts.sum(axis=0)
    target = FRACTIONS[:, None] * totals
    group_support = (counts > 0).sum(axis=0)
    # Training gets first priority for sparse strata. With two groups, seek
    # coverage in either evaluation split. With three or more, seek all three.
    desired_coverage = np.minimum(group_support, len(SPLITS))
    weights = 1 / np.maximum(totals, 1)
    weights[0] = 15 / totals[0]

    def loss(split_counts):
        balance = (np.abs(split_counts - target) * weights).sum()
        # A two-percentage-point tolerance keeps the internal splits usable.
        excess = np.maximum(0, np.abs(split_counts[:, 0] - target[:, 0]) - .02 * totals[0])
        present = split_counts > 0
        missing_coverage = np.maximum(0, desired_coverage - present.sum(axis=0))
        missing_train = (group_support > 0) & ~present[0]
        return balance + 2 * excess.sum() + 2 * missing_coverage.sum() + 4 * missing_train.sum()

    best_loss = np.inf
    best_assignment = None
    for _ in range(12):
        assignment = rng.choice(len(SPLITS), len(counts), p=FRACTIONS)
        split_counts = np.zeros_like(target, dtype=int)
        np.add.at(split_counts, assignment, counts)
        current_loss = loss(split_counts)
        for _ in range(12):
            moved = False
            for index in rng.permutation(len(counts)):
                old = assignment[index]
                best_split = old
                group = counts[index]
                split_counts[old] -= group
                for candidate in rng.permutation(len(SPLITS)):
                    if candidate == old:
                        continue
                    split_counts[candidate] += group
                    candidate_loss = loss(split_counts)
                    split_counts[candidate] -= group
                    if candidate_loss < current_loss - 1e-10:
                        current_loss = candidate_loss
                        best_split = candidate
                split_counts[best_split] += group
                assignment[index] = best_split
                moved |= best_split != old
            if not moved:
                break
        if current_loss < best_loss:
            best_loss = current_loss
            best_assignment = assignment.copy()
    return best_assignment


def write_lines(path, lines):
    # Replace each file only after it has been completely written.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.writelines(lines)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "topic_data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    groups = load_groups()
    topics = sorted({pair["topic"] for group in groups for pair in group})
    joint = [(topic, verdict) for topic in topics for verdict in LABELS]
    # Balance sizes, marginal topic and verdict counts, and their joint counts.
    topic_col = {topic: i for i, topic in enumerate(topics, start=1)}
    verdict_col = {verdict: i for i, verdict in enumerate(LABELS, start=1 + len(topics))}
    joint_col = {key: i for i, key in enumerate(joint, start=1 + len(topics) + len(LABELS))}
    counts = np.zeros((len(groups), 1 + len(topics) + len(LABELS) + len(joint)), dtype=int)
    for row, group in zip(counts, groups, strict=True):
        for pair in group:
            topic, verdict = pair["topic"], pair["verdict"]
            row[[0, topic_col[topic], verdict_col[verdict], joint_col[topic, verdict]]] += 1

    assignment = assign_groups(counts, np.random.default_rng(args.seed))
    split_counts = np.zeros((len(SPLITS), counts.shape[1]), dtype=int)
    np.add.at(split_counts, assignment, counts)
    rows = {name: [] for name in SPLITS}
    for split, group in zip(assignment, groups, strict=True):
        group_id = min(pair["claim_id"] for pair in group)
        rows[SPLITS[split]].extend({**pair, "topic_group_id": group_id} for pair in group)

    for key in ("claim_id", "doc_id", "normalized_claim", "topic_group_id"):
        owners = {}
        for name, pairs in rows.items():
            for pair in pairs:
                value = normalized_claim(pair["claim"]) if key == "normalized_claim" else pair[key]
                if owners.setdefault(value, name) != name:
                    raise RuntimeError(f"{key} crosses split boundaries: {value}")
    pair_ids = {(pair["claim_id"], pair["doc_id"]) for pairs in rows.values() for pair in pairs}
    if len(pair_ids) != counts[:, 0].sum() or any(not pairs for pairs in rows.values()):
        raise RuntimeError("The split contains duplicate pairs or an empty partition")

    def coverage(column):
        return {
            "independent_groups": int((counts[:, column] > 0).sum()),
            "pairs": {name: int(n) for name, n in zip(SPLITS, split_counts[:, column], strict=True)},
            "empty_splits": [name for name, n in zip(SPLITS, split_counts[:, column], strict=True) if n == 0],
        }

    audit = {
        "source": "data/claims_train_classified.jsonl",
        "scope": "Internal split of labeled training claims; official SciFact dev/test excluded.",
        "seed": args.seed,
        "target_fractions": dict(zip(SPLITS, FRACTIONS.tolist(), strict=True)),
        "splits": {
            name: {
                "pairs": len(pairs),
                "claims": len({pair["claim_id"] for pair in pairs}),
                "groups": len({pair["topic_group_id"] for pair in pairs}),
            }
            for name, pairs in rows.items()
        },
        "coverage_by_topic": {topic: coverage(column) for topic, column in topic_col.items()},
        "coverage_by_verdict": {label: coverage(column) for label, column in verdict_col.items()},
        "coverage_by_topic_verdict": [
            {"topic": topic, "verdict": verdict, **coverage(column)}
            for (topic, verdict), column in joint_col.items()
        ],
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, pairs in rows.items():
        pairs.sort(key=lambda pair: (pair["claim_id"], pair["doc_id"]))
        write_lines(args.out_dir / f"topic_{name}.jsonl",
                    (json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs))
    write_lines(args.out_dir / "split_audit.json", [json.dumps(audit, indent=2) + "\n"])
    for name, pairs in rows.items():
        print(f"{name}: {len(pairs)} pairs, {audit['splits'][name]['claims']} claims")
    print(f"Outputs and sparsity audit: {args.out_dir}")


if __name__ == "__main__":
    main()
