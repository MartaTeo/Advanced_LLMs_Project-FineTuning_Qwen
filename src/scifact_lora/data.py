"""Load SciFact, build (claim, abstract) pairs and the fixed train / val / test splits.

One example is a claim paired with one abstract it cites.

Splits:
    train / val  pairs from claims_train.jsonl, split by connected groups of
                 claims and abstracts (a claim and its negation often share an
                 abstract, so splitting by claim alone would leak)
    test         every pair from the official claims_dev.jsonl
                 (claims_test.jsonl has no labels). Held out: load it only
                 for the final evaluation.

The split is stored as (claim_id, doc_id) lists in data/splits/ and committed,
so everyone trains and evaluates on exactly the same pairs.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"

LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")
LABEL_MAP = {"SUPPORT": "SUPPORTS", "CONTRADICT": "REFUTES"}
SPLIT_NAMES = ("train", "val", "test")
SPLIT_SEED = 42
N_FOLDS = 5  # validation = one of 5 grouped folds, about 20% of the training claims


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@lru_cache(maxsize=1)
def load_corpus(data_dir: Path = DATA_DIR) -> dict[int, dict]:
    """doc_id -> {"doc_id", "title", "abstract": [sentences], "structured"}."""
    return {doc["doc_id"]: doc for doc in load_jsonl(data_dir / "corpus.jsonl")}


def load_claims(name: str, data_dir: Path = DATA_DIR) -> list[dict]:
    """Raw SciFact claims; name is "train", "dev" or "test"."""
    return load_jsonl(data_dir / f"claims_{name}.jsonl")


def build_pairs(claims: list[dict], corpus: dict[int, dict]) -> list[dict]:
    """One example per (claim, cited abstract), with the verdict and gold evidence sentences."""
    pairs = []
    for item in claims:
        ev_dict = item.get("evidence", {})  # keys are doc_ids as strings
        doc_ids = sorted({int(d) for d in item["cited_doc_ids"]} | {int(d) for d in ev_dict})
        for doc_id in doc_ids:
            doc = corpus[doc_id]
            ev_sets = ev_dict.get(str(doc_id), [])
            if ev_sets:
                assert len({es["label"] for es in ev_sets}) == 1, "one stance per (claim, abstract)"
                verdict = LABEL_MAP[ev_sets[0]["label"]]
            else:
                verdict = "NOT_ENOUGH_INFO"
            pairs.append({
                "claim_id": item["id"],
                "doc_id": doc_id,
                "claim": item["claim"],
                "title": doc["title"],
                "sentences": [s.strip() for s in doc["abstract"]],
                "structured": doc["structured"],
                "evidence": sorted({s for es in ev_sets for s in es["sentences"]}),
                "evidence_sets": [es["sentences"] for es in ev_sets],
                "verdict": verdict,
            })
    return pairs


def claim_abstract_groups(pairs: list[dict]) -> list[str]:
    """Group id per pair: connected components of the claim <-> abstract graph (union-find)."""
    parent: dict[tuple, tuple] = {}

    def find(x: tuple) -> tuple:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        parent[find(("claim", p["claim_id"]))] = find(("doc", p["doc_id"]))
    return [str(find(("claim", p["claim_id"]))) for p in pairs]


def make_grouped_split(pairs: list[dict], seed: int = SPLIT_SEED) -> tuple[list[int], list[int]]:
    """Indices of (train, val). Of the grouped, label-stratified folds, the validation fold
    is the one whose verdict mix is closest to the full set."""
    labels = [p["verdict"] for p in pairs]
    groups = claim_abstract_groups(pairs)
    overall = Counter(labels)

    def gap(idx: np.ndarray) -> float:
        fold = Counter(labels[i] for i in idx)
        return sum(abs(fold[lab] / len(idx) - overall[lab] / len(labels)) for lab in LABELS)

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    train_idx, val_idx = min(sgkf.split(np.zeros(len(pairs)), labels, groups), key=lambda f: gap(f[1]))
    return sorted(train_idx.tolist()), sorted(val_idx.tolist())


def write_split_ids(name: str, pairs: list[dict], splits_dir: Path = SPLITS_DIR) -> Path:
    splits_dir.mkdir(parents=True, exist_ok=True)
    path = splits_dir / f"{name}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["claim_id", "doc_id"])
        writer.writerows((p["claim_id"], p["doc_id"]) for p in pairs)
    return path


def load_split(name: str, data_dir: Path = DATA_DIR) -> list[dict]:
    """The pairs of a fixed split ("train", "val" or "test"), in file order."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {name!r}")
    source = "dev" if name == "test" else "train"
    index = {(p["claim_id"], p["doc_id"]): p for p in build_pairs(load_claims(source, data_dir), load_corpus(data_dir))}
    with open(data_dir / "splits" / f"{name}.csv", newline="") as f:
        keys = [(int(r["claim_id"]), int(r["doc_id"])) for r in csv.DictReader(f)]
    return [index[k] for k in keys]
