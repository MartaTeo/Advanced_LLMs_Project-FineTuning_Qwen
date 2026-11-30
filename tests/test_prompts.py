import json

import pytest

from scifact_lora.prompts import build_prompt, build_target, parse_output, verdict_candidates

PAIR = {
    "claim_id": 1, "doc_id": 10, "claim": "Drug X lowers blood pressure.", "title": "A trial of drug X",
    "sentences": ["We ran a trial.", "Drug X lowered blood pressure."], "verdict": "SUPPORTS",
    "evidence": [1], "evidence_sets": [[1]],
}


def test_prompts_share_everything_but_the_output_line():
    a, b = build_prompt(PAIR, "verdict"), build_prompt(PAIR, "evidence")
    assert a.endswith("Answer:\n") and b.endswith("Answer:\n")
    assert "[0] We ran a trial.\n[1] Drug X lowered blood pressure." in a
    assert a.split("Reply with JSON only")[0] == b.split("Reply with JSON only")[0]


def test_targets():
    assert json.loads(build_target(PAIR, "verdict")) == {"verdict": "SUPPORTS"}
    assert json.loads(build_target(PAIR, "evidence")) == {"evidence": [1], "verdict": "SUPPORTS"}
    assert set(verdict_candidates()) == {"SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"}


@pytest.mark.parametrize("text, fmt, verdict, evidence, valid", [
    ('{"verdict": "REFUTES"}', "verdict", "REFUTES", None, True),
    ('{"verdict": "REFUTES"} and then more text', "verdict", "REFUTES", None, True),
    ('{"verdict": "MAYBE"}', "verdict", None, None, False),
    ('{"verdict": "REFUTES", "why": "x"}', "verdict", "REFUTES", None, False),
    ("no json here", "verdict", None, None, False),
    ('{"verdict": ', "verdict", None, None, False),
    ('{"evidence": [4, 2, 4], "verdict": "SUPPORTS"}', "evidence", "SUPPORTS", [4, 2], True),
    ('{"evidence": [], "verdict": "NOT_ENOUGH_INFO"}', "evidence", "NOT_ENOUGH_INFO", [], True),
    ('{"evidence": ["2"], "verdict": "SUPPORTS"}', "evidence", "SUPPORTS", None, False),
    ('{"verdict": "SUPPORTS"}', "evidence", "SUPPORTS", None, False),
])
def test_parse_output(text, fmt, verdict, evidence, valid):
    parsed = parse_output(text, fmt)
    assert (parsed["verdict"], parsed["evidence"], parsed["valid"]) == (verdict, evidence, valid)


def test_unknown_format_is_rejected():
    with pytest.raises(ValueError):
        build_prompt(PAIR, "chain_of_thought")
