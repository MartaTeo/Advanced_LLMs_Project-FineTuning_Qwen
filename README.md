# Scientific claim verification with LoRA fine-tuning of Qwen2.5-0.5B

Given a scientific claim and an abstract with numbered sentences, the model decides whether the abstract **SUPPORTS** the claim, **REFUTES** it, or gives **NOT_ENOUGH_INFO**. We compare, on the same test pairs:

- **Base**: `Qwen/Qwen2.5-0.5B` before fine-tuning
- **A, verdict only**: LoRA fine-tuned to output `{"verdict": "REFUTES"}`
- **B, evidence then verdict**: LoRA fine-tuned to output `{"evidence": [1, 2, 4], "verdict": "REFUTES"}`

Data: [SciFact](https://github.com/allenai/scifact) (Wadden et al., 2020).

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repo root:

```bash
uv sync
```

This creates `.venv` with Python 3.12 and the exact package versions in `uv.lock`. The same lockfile works on macOS (Apple GPU through MPS) and on Linux with an NVIDIA GPU.

Run everything through `uv run`, which keeps the environment in sync with the lockfile:

```bash
uv run python scripts/make_splits.py
```

For notebooks, use `.venv` as the kernel. VS Code finds it automatically; for Jupyter Lab:

```bash
uv run --with jupyter jupyter lab
```

## Data and splits

- `data/`: the SciFact release (`corpus.jsonl`, `claims_*.jsonl`), from the official download linked in the [SciFact repository](https://github.com/allenai/scifact). `data/cross_validation/` is part of that release but unused, because its folds mix the dev claims into training.
- One example is a (claim, cited abstract) pair. A cited abstract without annotated rationales is NOT_ENOUGH_INFO.
- `data/splits/` fixes the split as `(claim_id, doc_id)` lists. Load it with `scifact_lora.data.load_split("train" | "val" | "test")`.

| Split | Source | Pairs | SUPPORTS | REFUTES | NOT_ENOUGH_INFO |
|---|---|---|---|---|---|
| train | `claims_train.jsonl` | 735 | 296 | 155 | 284 |
| val | `claims_train.jsonl` | 184 | 74 | 39 | 71 |
| test | `claims_dev.jsonl` | 339 | held out | held out | held out |

- **Grouped split:** a claim and its negation often share an abstract, so train and val are split by connected groups of claims and abstracts. No claim or abstract appears in both.
- **Test set:** `claims_test.jsonl` has no public labels, so the official dev claims are our test set. Nothing looks at them (inputs, labels or scores) until the final evaluation, which scores every system once.

## Repository layout

- `src/scifact_lora/`: shared code (`data.py`: loading, pairs, splits)
- `scripts/`: command-line entry points
- `01_data_exploration.ipynb`: the training data, the grouped split and baselines on validation

## Working on the code

- Add packages with `uv add <package>` (or `uv add --dev <package>`), and commit `pyproject.toml` and `uv.lock` together. Don't `pip install` into the project.
- Work on a branch and open a pull request into `main`.

## Credits and licences

- **SciFact**: Wadden et al. (2020), *Fact or Fiction: Verifying Scientific Claims*, EMNLP.
	- Claims and evidence annotations (`claims_*.jsonl`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
	- Abstracts (`corpus.jsonl`): part of [S2ORC](https://github.com/allenai/s2orc), [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
- **Model**: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
