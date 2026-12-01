"""Prompts, training targets and output parsing for the two output formats.

    "verdict"   approach A: {"verdict": "REFUTES"}
    "evidence"  approach B: {"evidence": [1, 4], "verdict": "REFUTES"}

Both formats share the same prompt; only the line describing the output differs.
The prompt ends with "Answer:\\n" and the target starts right after it, so the
prompt and the target can be tokenised separately and concatenated.
"""

from __future__ import annotations

import json
import re

from scifact_lora.data import LABELS

FORMATS = ("verdict", "evidence")

TASK = (
    "Decide whether the abstract SUPPORTS the claim, REFUTES it, or does not give "
    "enough information to decide (NOT_ENOUGH_INFO). The abstract's sentences are numbered."
)
OUTPUT_LINE = {
    "verdict": 'Reply with JSON only: {"verdict": "SUPPORTS" | "REFUTES" | "NOT_ENOUGH_INFO"}',
    "evidence": (
        "Reply with JSON only. First list the numbers of the sentences that support or refute "
        'the claim ([] if there are none), then give the verdict: {"evidence": [sentence numbers], '
        '"verdict": "SUPPORTS" | "REFUTES" | "NOT_ENOUGH_INFO"}'
    ),
}


def _check_format(fmt: str) -> None:
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}, got {fmt!r}")


def build_prompt(pair: dict, fmt: str) -> str:
    _check_format(fmt)
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(pair["sentences"]))
    return (
        f"{TASK}\n\n"
        f"Claim: {pair['claim']}\n\n"
        f"Title: {pair['title']}\n"
        f"Abstract:\n{numbered}\n\n"
        f"{OUTPUT_LINE[fmt]}\n"
        "Answer:\n"
    )


def build_target(pair: dict, fmt: str) -> str:
    _check_format(fmt)
    if fmt == "verdict":
        return json.dumps({"verdict": pair["verdict"]})
    return json.dumps({"evidence": pair["evidence"], "verdict": pair["verdict"]})


def verdict_candidates() -> dict[str, str]:
    """The three complete approach-A answers, for scoring the verdict by log-probability."""
    return {label: json.dumps({"verdict": label}) for label in LABELS}


_JSON_OBJECT = re.compile(r"\{.*?\}", re.DOTALL)


def parse_output(text: str, fmt: str) -> dict:
    """Read the first JSON object in a model's output.

    Returns {"verdict", "evidence", "valid"}:
        verdict   one of LABELS, or None if no valid verdict was found
        evidence  sentence numbers in the order given, duplicates removed (format "evidence" only), else None
        valid     True if the output follows the requested format exactly
    """
    _check_format(fmt)
    result = {"verdict": None, "evidence": None, "valid": False}
    match = _JSON_OBJECT.search(text)
    if not match:
        return result
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return result
    if not isinstance(obj, dict):
        return result

    verdict = obj.get("verdict")
    if verdict in LABELS:
        result["verdict"] = verdict
    if fmt == "verdict":
        result["valid"] = result["verdict"] is not None and set(obj) == {"verdict"}
        return result

    evidence = obj.get("evidence")
    if isinstance(evidence, list) and all(isinstance(i, int) and not isinstance(i, bool) for i in evidence):
        result["evidence"] = list(dict.fromkeys(evidence))
    result["valid"] = (
        result["verdict"] is not None and result["evidence"] is not None and set(obj) == {"evidence", "verdict"}
    )
    return result
