import json

import pytest

from scifact_lora.modeling import load_tokenizer
from scifact_lora.prompts import TASK, build_messages, build_prompt, build_target, parse_output, verdict_candidates

PAIR = {
    "claim_id": 1, "doc_id": 10, "claim": "Drug X lowers blood pressure.", "title": "A trial of drug X",
    "sentences": ["We ran a trial.", "Drug X lowered blood pressure."], "verdict": "SUPPORTS",
    "evidence": [1], "evidence_sets": [[1]],
}


def test_prompts_share_everything_but_the_output_line():
    (system_a, user_a), (system_b, user_b) = build_messages(PAIR, "verdict"), build_messages(PAIR, "evidence")
    assert system_a == system_b == {"role": "system", "content": TASK}
    assert "[0] We ran a trial.\n[1] Drug X lowered blood pressure." in user_a["content"]
    assert user_a["content"].split("Reply with JSON only")[0] == user_b["content"].split("Reply with JSON only")[0]


def test_prompt_uses_our_system_message_and_ends_at_the_reply():
    prompt = build_prompt(load_tokenizer(), PAIR, "evidence")
    assert prompt.startswith(f"<|im_start|>system\n{TASK}<|im_end|>\n<|im_start|>user\nClaim: ")
    assert prompt.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert "You are Qwen" not in prompt  # the template's default system message is replaced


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
        build_messages(PAIR, "chain_of_thought")
