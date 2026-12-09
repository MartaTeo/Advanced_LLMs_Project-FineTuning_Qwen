"""Metrics for verdicts and evidence, and bootstrap confidence intervals.

Every prediction record is a dict with:
    claim_id, doc_id
    gold_verdict, gold_evidence (union of rationale sentences), gold_evidence_sets
    pred_verdict (one of LABELS, or None when the output had no valid verdict)
    pred_evidence (list of sentence numbers, or None)
    valid (the output followed the requested format exactly)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from scifact_lora.data import LABELS

INVALID = "INVALID"  # a prediction without a valid verdict: wrong for every gold label
MAX_RATIONALE_SENTENCES = 3  # the paper's limit for the label + rationale criterion


def _pred_labels(records: list[dict]) -> list[str]:
    return [r["pred_verdict"] or INVALID for r in records]


def macro_f1(records: list[dict]) -> float:
    return f1_score([r["gold_verdict"] for r in records], _pred_labels(records),
                    labels=list(LABELS), average="macro", zero_division=0)


def verdict_metrics(records: list[dict]) -> dict:
    gold = [r["gold_verdict"] for r in records]
    pred = _pred_labels(records)
    per_class = f1_score(gold, pred, labels=list(LABELS), average=None, zero_division=0)
    columns = list(LABELS) + [INVALID]
    confusion = {g: {p: 0 for p in columns} for g in LABELS}
    for g, p in zip(gold, pred):
        confusion[g][p] += 1
    counts = Counter(pred)
    return {
        "n": len(records),
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": macro_f1(records),
        "f1_per_class": dict(zip(LABELS, per_class.tolist())),
        "valid_rate": float(np.mean([r["valid"] for r in records])),
        "predicted_share": {lab: counts[lab] / len(records) for lab in columns},
        "confusion": confusion,  # rows = gold, columns = predicted
    }


def _sentence_prf(records: list[dict]) -> tuple[float, float, float]:
    tp = n_pred = n_gold = 0
    for r in records:
        pred = set(r["pred_evidence"] or [])
        gold = set(r["gold_evidence"])
        tp += len(pred & gold)
        n_pred += len(pred)
        n_gold += len(gold)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evidence_metrics(records: list[dict]) -> dict:
    """Sentence-level precision / recall / F1 in two scopes, and the paper's label + rationale
    criterion on the SUPPORTS / REFUTES pairs.

    sentence_*                  all pairs: evidence predicted for a NOT_ENOUGH_INFO pair is a false positive
    evidence_pairs_sentence_*   SUPPORTS / REFUTES pairs only: selection quality alone, the scope of
                                the TF-IDF baseline, which cannot abstain
    """
    evidence_pairs = [r for r in records if r["gold_verdict"] != "NOT_ENOUGH_INFO"]
    precision, recall, f1 = _sentence_prf(records)
    ev_precision, ev_recall, ev_f1 = _sentence_prf(evidence_pairs)
    correct = 0
    for r in evidence_pairs:
        pred = set((r["pred_evidence"] or [])[:MAX_RATIONALE_SENTENCES])
        if r["pred_verdict"] == r["gold_verdict"] and any(set(s) <= pred for s in r["gold_evidence_sets"]):
            correct += 1
    return {
        "sentence_precision": precision,
        "sentence_recall": recall,
        "sentence_f1": f1,
        "evidence_pairs_sentence_precision": ev_precision,
        "evidence_pairs_sentence_recall": ev_recall,
        "evidence_pairs_sentence_f1": ev_f1,
        "label_and_rationale_accuracy": correct / len(evidence_pairs) if evidence_pairs else 0.0,
    }


def _by_claim(records: list[dict]) -> dict[int, list[dict]]:
    groups = defaultdict(list)
    for r in records:
        groups[r["claim_id"]].append(r)
    return groups


def bootstrap_ci(records: list[dict], metric: Callable[[list[dict]], float] = macro_f1,
                 n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Resample claims (with all their pairs) and return the metric's confidence interval."""
    groups = _by_claim(records)
    claim_ids = list(groups)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sample = rng.choice(claim_ids, size=len(claim_ids), replace=True)
        values.append(metric([r for c in sample for r in groups[c]]))
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return {"value": metric(records), "low": float(low), "high": float(high)}


def paired_bootstrap(records_a: list[dict], records_b: list[dict],
                     metric: Callable[[list[dict]], float] = macro_f1,
                     n_boot: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Difference metric(B) - metric(A) on the same pairs, resampling claims for both systems at once.
    p_b_not_better is the share of resamples where B does not beat A."""
    key = lambda r: (r["claim_id"], r["doc_id"])
    if sorted(map(key, records_a)) != sorted(map(key, records_b)):
        raise ValueError("both systems must be scored on the same pairs")
    groups_a, groups_b = _by_claim(records_a), _by_claim(records_b)
    claim_ids = list(groups_a)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        sample = rng.choice(claim_ids, size=len(claim_ids), replace=True)
        diffs.append(metric([r for c in sample for r in groups_b[c]]) - metric([r for c in sample for r in groups_a[c]]))
    low, high = np.quantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return {
        "difference": metric(records_b) - metric(records_a),
        "low": float(low),
        "high": float(high),
        "p_b_not_better": float(np.mean(np.array(diffs) <= 0)),
    }


def make_record(pair: dict, parsed: dict, raw: str, extra: dict | None = None) -> dict:
    """A prediction record from a pair and the parsed model output."""
    return {
        "claim_id": pair["claim_id"],
        "doc_id": pair["doc_id"],
        "gold_verdict": pair["verdict"],
        "gold_evidence": pair["evidence"],
        "gold_evidence_sets": pair["evidence_sets"],
        "pred_verdict": parsed["verdict"],
        "pred_evidence": parsed["evidence"],
        "valid": parsed["valid"],
        "raw_output": raw,
        **(extra or {}),
    }


def summarise(records: list[dict], fmt: str) -> dict:
    metrics = {"verdict": verdict_metrics(records)}
    if fmt == "evidence":
        metrics["evidence"] = evidence_metrics(records)
    return metrics
