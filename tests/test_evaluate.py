import pytest

from scifact_lora.evaluate import bootstrap_ci, evidence_metrics, paired_bootstrap, verdict_metrics


def record(claim_id, gold, pred, gold_ev=(), pred_ev=None, sets=None, valid=True):
    return {
        "claim_id": claim_id, "doc_id": claim_id, "gold_verdict": gold, "pred_verdict": pred,
        "gold_evidence": list(gold_ev), "gold_evidence_sets": sets if sets is not None else ([list(gold_ev)] if gold_ev else []),
        "pred_evidence": pred_ev, "valid": valid,
    }


def test_invalid_prediction_counts_as_wrong():
    records = [record(1, "SUPPORTS", "SUPPORTS"), record(2, "REFUTES", None, valid=False)]
    m = verdict_metrics(records)
    assert m["accuracy"] == 0.5
    assert m["valid_rate"] == 0.5
    assert m["confusion"]["REFUTES"]["INVALID"] == 1
    assert m["predicted_share"]["INVALID"] == 0.5


def test_perfect_predictions():
    records = [record(1, "SUPPORTS", "SUPPORTS"), record(2, "REFUTES", "REFUTES"), record(3, "NOT_ENOUGH_INFO", "NOT_ENOUGH_INFO")]
    assert verdict_metrics(records)["macro_f1"] == 1.0


def test_evidence_metrics():
    records = [
        record(1, "SUPPORTS", "SUPPORTS", gold_ev=[2, 3], pred_ev=[3, 5], sets=[[2], [3]]),  # 1 hit, rationale [3] covered
        record(2, "REFUTES", "SUPPORTS", gold_ev=[1], pred_ev=[1], sets=[[1]]),  # right evidence, wrong verdict
        record(3, "NOT_ENOUGH_INFO", "NOT_ENOUGH_INFO", pred_ev=[0]),  # evidence on a NEI pair: false positive
    ]
    m = evidence_metrics(records)
    assert m["sentence_precision"] == pytest.approx(2 / 4)
    assert m["sentence_recall"] == pytest.approx(2 / 3)
    # the NEI pair's false positive drops out of the evidence-pairs scope
    assert m["evidence_pairs_sentence_precision"] == pytest.approx(2 / 3)
    assert m["evidence_pairs_sentence_recall"] == pytest.approx(2 / 3)
    assert m["label_and_rationale_accuracy"] == pytest.approx(1 / 2)


def test_rationale_must_be_complete_and_within_first_three():
    two_sentence = [record(1, "SUPPORTS", "SUPPORTS", gold_ev=[2, 3], pred_ev=[2], sets=[[2, 3]])]
    assert evidence_metrics(two_sentence)["label_and_rationale_accuracy"] == 0.0
    fourth = [record(1, "SUPPORTS", "SUPPORTS", gold_ev=[9], pred_ev=[0, 1, 2, 9], sets=[[9]])]
    assert evidence_metrics(fourth)["label_and_rationale_accuracy"] == 0.0


def test_bootstrap_brackets_the_value():
    records = [record(i, g, g if i % 3 else "SUPPORTS")
               for i, g in enumerate(["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"] * 20)]
    ci = bootstrap_ci(records, n_boot=200)
    assert ci["low"] <= ci["value"] <= ci["high"]


def test_paired_bootstrap_needs_the_same_pairs():
    a = [record(1, "SUPPORTS", "SUPPORTS")]
    b = [record(2, "SUPPORTS", "SUPPORTS")]
    with pytest.raises(ValueError):
        paired_bootstrap(a, b)
