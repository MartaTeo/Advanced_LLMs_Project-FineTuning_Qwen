"""Load the saved runs in outputs/runs for the analysis notebooks."""

from __future__ import annotations

import json

from scifact_lora.data import REPO_ROOT

RUNS_DIR = REPO_ROOT / "outputs/runs"
FIGURES_DIR = REPO_ROOT / "figures"
FORMAT = {"A": "verdict", "B": "evidence"}
SIZES = (250, 500, 735)
SEEDS = (42, 43, 44)  # training seeds at 735 pairs; 250 and 500 pairs use seed 42 only
ZERO_SHOT = {
    "Untuned, A's prompt": "zeroshot_verdict_generate",
    "Untuned, A's prompt, scored": "zeroshot_verdict_score",
    "Untuned, B's prompt": "zeroshot_evidence_generate",
}


def run_name(approach: str, n_train: int, seed: int = 42) -> str:
    return f"v1_{FORMAT[approach]}_n{n_train}_s{seed}_sample42"


def fine_tuned_runs() -> list[tuple[str, int, int, str]]:
    """(approach, training pairs, seed, run name) for the 10 fine-tuning runs."""
    return [(a, n, s, run_name(a, n, s)) for a in FORMAT for n in SIZES for s in (SEEDS if n == 735 else (42,))]


def load_records(name: str, split: str) -> list[dict]:
    with open(RUNS_DIR / name / f"{split}_predictions.jsonl") as f:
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
