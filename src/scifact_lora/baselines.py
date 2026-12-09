"""Reference baselines that need no language model, fitted on the training split only.

majority     always the most common training verdict
claim_only   TF-IDF + logistic regression on the claim text alone (never sees the abstract)
tfidf_top3   evidence only: the 3 abstract sentences most similar to the claim (TF-IDF cosine)

Each returns prediction records in the same format as scifact_lora.predict, so the same
metrics and bootstrap code score them.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from scifact_lora.evaluate import make_record

SEED = 42
TOP_K = 3


def _record(pair: dict, verdict: str | None, evidence: list[int] | None) -> dict:
    return make_record(pair, {"verdict": verdict, "evidence": evidence, "valid": True}, "")


def majority(train: list[dict], pairs: list[dict]) -> list[dict]:
    label = Counter(p["verdict"] for p in train).most_common(1)[0][0]
    return [_record(p, label, None) for p in pairs]


def claim_only(train: list[dict], pairs: list[dict]) -> list[dict]:
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    clf.fit(vec.fit_transform([p["claim"] for p in train]), [p["verdict"] for p in train])
    predicted = clf.predict(vec.transform([p["claim"] for p in pairs]))
    return [_record(p, str(v), None) for p, v in zip(pairs, predicted)]


def tfidf_top_k(corpus: dict[int, dict], pairs: list[dict], k: int = TOP_K) -> list[dict]:
    """No verdict (pred_verdict None): score it with evidence_metrics only. The vectoriser is
    fitted on every abstract sentence in the corpus, without labels."""
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    vec.fit([s for doc in corpus.values() for s in doc["abstract"]])
    records = []
    for p in pairs:
        sims = (vec.transform(p["sentences"]) @ vec.transform([p["claim"]]).T).toarray().ravel()
        records.append(_record(p, None, sorted(np.argsort(-sims)[:k].tolist())))
    return records


def score_all(split: str) -> dict[str, tuple[list[dict], dict]]:
    """Records and metrics of every baseline on a split, keyed by output folder name."""
    from scifact_lora.data import load_corpus, load_split
    from scifact_lora.evaluate import evidence_metrics, summarise

    train, pairs = load_split("train"), load_split(split)
    out = {}
    for name, records in [("baseline_majority", majority(train, pairs)), ("baseline_claim_only", claim_only(train, pairs))]:
        out[name] = (records, summarise(records, "verdict"))
    records = tfidf_top_k(load_corpus(), pairs)
    out["baseline_tfidf_top3"] = (records, {"evidence": evidence_metrics(records)})
    return out
