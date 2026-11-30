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

## Running the experiments

Every command picks the device itself: CUDA, then Apple MPS, then CPU.

**Check the pipeline** (any machine, under a minute on an M3 Max):

```bash
uv run pytest
```

```bash
uv run python -m scifact_lora.train --format evidence --smoke
```

**Base model on validation**, in three modes:
- generating approach A's JSON;
- choosing the verdict whose complete answer has the highest log-probability;
- generating approach B's JSON.

```bash
uv run python -m scifact_lora.predict --name base_verdict_generate --format verdict
```

```bash
uv run python -m scifact_lora.predict --name base_verdict_score --format verdict --mode score
```

```bash
uv run python -m scifact_lora.predict --name base_evidence_generate --format evidence
```

**LoRA fine-tuning**: `--format verdict` is approach A and `--format evidence` is approach B. `--n_train` takes the first N pairs of a seeded shuffle, so smaller training sets are contained in larger ones.

```bash
uv run python -m scifact_lora.train --format evidence --n_train 500
```

The defaults are the settings we use:
- LoRA r = 16, alpha = 32, dropout 0.05 on q/k/v/o;
- learning rate 2e-4 with cosine schedule;
- 3 epochs, effective batch 16 (micro-batch 1 × 16 accumulation steps), fp32, seed 42.

The loss is on the answer tokens only. After each epoch the model generates on validation, and the adapter with the best validation macro-F1 is kept. A full run on 735 pairs takes about 13 minutes on an M3 Max.

**Final evaluation on test**, once at the end. The `--final` flag guards against using test by accident:

```bash
uv run python -m scifact_lora.predict --name evidence_nall_s42 --format evidence --adapter outputs/adapters/evidence_nall_s42 --split test --final
```

**Outputs:**
- `outputs/runs/<name>/`: predictions, metrics, `train_log.jsonl` and `run_info.json` (all settings, git commit, device, package versions, time, memory). Committed.
- `outputs/adapters/<name>/`: trained adapters. Not committed; the final ones go on the Hugging Face Hub.

## Repository layout

- `src/scifact_lora/`
	- `data.py`: loading, pairs, splits
	- `prompts.py`: prompts, targets, JSON parsing
	- `modeling.py`: model loading, generation, verdict scoring
	- `train.py`: LoRA fine-tuning
	- `predict.py`: predictions for a split
	- `evaluate.py`: metrics and bootstrap confidence intervals
- `scripts/make_splits.py`: writes `data/splits/`
- `tests/`: unit tests
- `01_data_exploration.ipynb`: the training data, the grouped split and baselines on validation

## Results so far (validation, 184 pairs)

| System | Macro-F1 | Accuracy | Valid JSON | Note |
|---|---|---|---|---|
| Majority class (SUPPORTS) | 0.19 | 0.40 | | |
| Claim only (TF-IDF + logistic regression) | 0.48 | 0.49 | | never sees the abstract |
| Base model, A's prompt, generated | 0.19 | 0.40 | 99% | answers SUPPORTS to 99% of pairs |
| Base model, verdict scored | 0.19 | 0.40 | 100% | SUPPORTS for every pair |
| Base model, B's prompt, generated | 0.18 | 0.32 | 82% | evidence F1 0.23 |
| A, verdict only, 250 pairs | 0.45 | 0.46 | 100% | best epoch 3 |
| B, evidence then verdict, 250 pairs | 0.42 | 0.46 | 100% | best epoch 2; evidence F1 0.29 |

With 184 pairs, the 95% bootstrap interval on macro-F1 is about ±0.07 (base model 0.16–0.22, A 0.37–0.52, B 0.34–0.49).

## Working on the code

- Add packages with `uv add <package>` (or `uv add --dev <package>`), and commit `pyproject.toml` and `uv.lock` together. Don't `pip install` into the project.
- Work on a branch and open a pull request into `main`.

## Credits and licences

- **SciFact**: Wadden et al. (2020), *Fact or Fiction: Verifying Scientific Claims*, EMNLP.
	- Claims and evidence annotations (`claims_*.jsonl`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
	- Abstracts (`corpus.jsonl`): part of [S2ORC](https://github.com/allenai/s2orc), [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
- **Model**: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).
