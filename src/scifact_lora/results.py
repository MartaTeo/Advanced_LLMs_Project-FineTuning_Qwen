"""Load the saved runs in outputs/runs for the analysis notebook."""

from __future__ import annotations

import json

from scifact_lora.data import REPO_ROOT

RUNS_DIR = REPO_ROOT / "outputs/runs"
FIGURES_DIR = REPO_ROOT / "figures"
GOLD_EVIDENCE_DIR = REPO_ROOT / "outputs/gold_evidence"  # scripts/run_gold_evidence.py, validation only
FORMAT = {"A": "verdict", "B": "evidence"}
MODEL_SIZES = ("0.5b", "1.5b")
SIZES = {"0.5b": (250, 500, 735), "1.5b": (735,)}  # training pairs per model size
SEEDS = (42, 43, 44)  # training seeds at 735 pairs; 250 and 500 pairs use seed 42 only
TAG = {"0.5b": "v1", "1.5b": "v1_15b"}
ZERO_SHOT = {
    "Untuned, A's prompt": "zeroshot_verdict_generate",
    "Untuned, A's prompt, scored": "zeroshot_verdict_score",
    "Untuned, B's prompt": "zeroshot_evidence_generate",
}
ZERO_SHOT_15B = {label: name.replace("zeroshot_", "zeroshot_15b_") for label, name in ZERO_SHOT.items()}


def run_name(approach: str, n_train: int, seed: int = 42, model: str = "0.5b") -> str:
    return f"{TAG[model]}_{FORMAT[approach]}_n{n_train}_s{seed}_sample42"


def fine_tuned_runs(model: str = "0.5b") -> list[tuple[str, int, int, str]]:
    """(approach, training pairs, seed, run name): the 10 runs for 0.5B, the 6 for 1.5B."""
    return [(a, n, s, run_name(a, n, s, model)) for a in FORMAT for n in SIZES[model]
            for s in (SEEDS if n == 735 else (42,))]


def load_records(name: str, split: str) -> list[dict]:
    with open(RUNS_DIR / name / f"{split}_predictions.jsonl") as f:
        return [json.loads(line) for line in f]


def load_gold_evidence(name: str, condition: str = "gold") -> list[dict]:
    """B's verdicts on validation with its evidence fixed: "gold" sentences or its "own" predicted ones."""
    with open(GOLD_EVIDENCE_DIR / name / f"val_{condition}_predictions.jsonl") as f:
        return [json.loads(line) for line in f]


def load_run_info(name: str) -> dict:
    return json.loads((RUNS_DIR / name / "run_info.json").read_text())


def available_splits() -> list[str]:
    """Validation always; test once the final evaluation has written test predictions for every run."""
    names = [name for *_, name in fine_tuned_runs()]
    return ["val"] + (["test"] if all((RUNS_DIR / n / "test_predictions.jsonl").exists() for n in names) else [])


def save_figure(fig, name: str) -> None:
    """figures/<name>.pdf for the report (vector) and figures/<name>.png for viewing anywhere."""
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200)
