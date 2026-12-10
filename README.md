# Scientific claim verification with Qwen2.5-Instruct and LoRA

Does training a small model to point at the evidence before giving its verdict help it verify scientific claims?

Given a claim and one abstract with numbered sentences, the model decides whether the abstract **SUPPORTS** the claim, **REFUTES** it, or gives **NOT_ENOUGH_INFO**. We fine-tune `Qwen/Qwen2.5-0.5B-Instruct` with LoRA on [SciFact](https://github.com/allenai/scifact) in two ways, on the same training pairs, and repeat the comparison with `Qwen/Qwen2.5-1.5B-Instruct`:

- **A, verdict only**: the target is `{"verdict": "REFUTES"}`
- **B, evidence then verdict**: the target is `{"evidence": [4, 7], "verdict": "REFUTES"}` (sentence numbers from 0)

## Results (test, 339 pairs)

Macro-F1 is the main metric. A predicts the verdict only; B lists the evidence sentences, then the verdict. Both are fine-tuned on all 735 training pairs, and their rows are the mean ± SD over seeds 42, 43 and 44. The test set was scored once, after every choice was fixed; validation macro-F1 (184 pairs) is shown for comparison.

| Model | System | Macro-F1 | Accuracy | REFUTES F1 | Validation macro-F1 |
|---|---|---|---|---|---|
| Baseline | Majority class | 0.19 | 0.41 | 0.00 | 0.19 |
| Baseline | Claim only (TF-IDF + logistic regression, never sees the abstract) | 0.43 | 0.46 | 0.24 | 0.48 |
| Qwen2.5-0.5B | Untuned | 0.21 | 0.40 | 0.05 | 0.22 |
| Qwen2.5-0.5B | **A, fine-tuned** | **0.52 ± 0.03** | 0.60 ± 0.07 | 0.24 ± 0.12 | 0.60 ± 0.04 |
| Qwen2.5-0.5B | **B, fine-tuned** | **0.51 ± 0.01** | 0.62 ± 0.03 | 0.12 ± 0.04 | 0.56 ± 0.04 |
| Qwen2.5-1.5B | Untuned | 0.25 | 0.42 | 0.18 | 0.24 |
| Qwen2.5-1.5B | **A, fine-tuned** | **0.67 ± 0.03** | 0.72 ± 0.01 | 0.44 ± 0.08 | 0.73 ± 0.04 |
| Qwen2.5-1.5B | **B, fine-tuned** | **0.67 ± 0.01** | 0.71 ± 0.00 | 0.44 ± 0.03 | 0.67 ± 0.01 |

The untuned rows use A's prompt. Smaller training sets (250 and 500 pairs) and the untuned model with B's prompt are in the notebook.

- Fine-tuning lifts the 0.5B model from 0.21 to about 0.52, and every 735-pair run beats the claim-only baseline.
- The 1.5B model scores about 0.15 higher, for both approaches.
- A and B are level at both sizes: A − B is 0.02, 95% interval [−0.02, 0.06], at 0.5B and 0.01 [−0.03, 0.05] at 1.5B. A's 1.5B lead on validation (0.06) did not hold on test.
- REFUTES is the hard class: the models often read it as SUPPORTS, especially B at 0.5B.
- B's evidence F1 on SUPPORTS / REFUTES pairs is 0.50 at 0.5B and 0.61 at 1.5B, against 0.42 for TF-IDF top 3.
- On validation, B given the gold evidence stops missing evidence but is still no better than A on REFUTES: evidence-first doesn't help the model tell which way the evidence points.

Details: [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the repo root:

```bash
uv sync
```

This creates `.venv` with Python 3.12 and the exact versions in `uv.lock`, on macOS (Apple GPU through MPS) or Linux with an NVIDIA GPU. Run everything through `uv run`. For the notebook, use `.venv` as the kernel.

Without uv, `pip install -e . --group dev` (pip 25.1 or later, Python 3.12) also works. It installs compatible versions from `pyproject.toml` rather than the exact locked ones; the `dev` group adds the tests and notebook tools.

## Data and splits

- `data/`: the SciFact release (`corpus.jsonl`, `claims_*.jsonl`), from the official download linked in the [SciFact repository](https://github.com/allenai/scifact).
- One example is a (claim, cited abstract) pair. A cited abstract without annotated rationales is NOT_ENOUGH_INFO.
- `data/splits/` fixes the split as `(claim_id, doc_id)` lists (`scripts/make_splits.py`). Load it with `scifact_lora.data.load_split("train" | "val" | "test")`.

| Split | Source | Pairs | SUPPORTS | REFUTES | NOT_ENOUGH_INFO |
|---|---|---|---|---|---|
| train | `claims_train.jsonl` | 735 | 296 | 155 | 284 |
| val | `claims_train.jsonl` | 184 | 74 | 39 | 71 |
| test | `claims_dev.jsonl` | 339 | held out | held out | held out |

- **Grouped split:** a claim and its negation often share an abstract, so train and val are split by connected groups of claims and abstracts. No claim or abstract appears in both.
- **Test set:** `claims_test.jsonl` has no public labels, so the official dev claims are our test set. Nothing looks at them until the final evaluation, which scores every system once.

## Reproducing the experiments

Every reported run used one Apple M3 Max. Each command picks the device itself: CUDA, then MPS, then CPU.

**Check the pipeline:**

```bash
uv run pytest
```

```bash
uv run python -m scifact_lora.train --format evidence --smoke
```

**Baselines without a language model** (majority, claim only, TF-IDF evidence):

```bash
uv run python scripts/run_baselines.py
```

**Untuned model** in three modes: A's JSON, the verdict with the highest log-probability, and B's JSON:

```bash
uv run python -m scifact_lora.predict --name zeroshot_verdict_generate --format verdict
```

```bash
uv run python -m scifact_lora.predict --name zeroshot_verdict_score --format verdict --mode score
```

```bash
uv run python -m scifact_lora.predict --name zeroshot_evidence_generate --format evidence
```

**The 10 fine-tuning runs:** A and B at 250 and 500 pairs with seed 42, and at all 735 pairs with seeds 42, 43 and 44. Sample seed 42 throughout, so A, B and every seed see the same pairs and smaller samples are prefixes of larger ones. About 1.8 hours on an M3 Max.

```bash
uv run python scripts/prepare_comparison_runs.py --run
```

The settings are the defaults of `scifact_lora.train`, listed under [Training settings](#training-settings).

**A larger model, Qwen2.5-1.5B-Instruct:** does evidence-first help more at a larger size? The untuned 1.5B model in the same three modes (`--model 1.5b --name zeroshot_15b_...`), then A and B at 735 pairs with seeds 42, 43 and 44, with the same settings except gradient checkpointing, which gives the same results with less memory (9–10 GB instead of 24). 42–49 minutes per run on an M3 Max:

```bash
uv run python scripts/prepare_comparison_runs.py --model 1.5b --tag v1_15b --sizes 735 --gradient_checkpointing --run
```

**Gold-evidence check** (validation only): is B held back by its own evidence? For each B adapter at 735 pairs, the evidence part of the answer is fixed and the model only chooses the verdict, once with B's own evidence (which reproduces its verdicts) and once with the gold sentences. About 2.5 minutes per 0.5B adapter and 7 per 1.5B adapter; results in `outputs/gold_evidence/`:

```bash
uv run python scripts/run_gold_evidence.py
```

**Final evaluation on test**, once, for every system: the 3 baselines and, for each model size, the untuned model in its 3 modes and the adapters (10 for 0.5B, 6 for 1.5B). The script checks first that every adapter exists, that nothing has test results yet and that the code is committed, and it never overwrites a test result:

```bash
uv run python scripts/run_test_pass.py --dry_run
```

```bash
uv run python scripts/run_test_pass.py --final
```

Each system's test predictions and metrics go next to its validation files, and `outputs/runs/test_pass.json` records when and from which commit the pass ran. Rerun `notebooks/analysis.ipynb` afterwards to add the test columns and figures, with `SPLIT = "test"` in its error analysis. The pass ran on 9 December 2026 from commit `07e3517`.

**Outputs:**
- `outputs/runs/<name>/`: predictions, metrics, `train_log.jsonl` and `run_info.json` (settings, git commit, device, package versions, time, memory). Committed.
- `outputs/gold_evidence/<name>/`: B's verdicts with its evidence fixed, from the gold-evidence check. Committed.
- `outputs/adapters/<name>/`: trained adapters. Not committed; the final ones go on the Hugging Face Hub.
- `figures/`: the figures used in the report, written by the notebook: PDF for the paper, PNG for viewing.

## Model and prompt

- `Qwen/Qwen2.5-0.5B-Instruct` for the main experiment and `Qwen/Qwen2.5-1.5B-Instruct` for the size comparison, each at a pinned revision (`scifact_lora.modeling.MODELS`).
- **Prompt**: a chat conversation rendered with the model's chat template. The system message states the task; the user message gives the claim, the numbered abstract and the output format. A and B differ only in the last line of the user message.
- **Targets** end with `<|im_end|>`, where generation stops.
- **Decoding** is plain greedy. The checkpoint's `generation_config.json` sets sampling and a repetition penalty of 1.1, so `generate()` sets every option itself.

## Training settings

The same for every run, A and B, 0.5B and 1.5B, unless the table says otherwise. Each run records its settings in `outputs/runs/<name>/run_info.json`.

| Setting | Value |
|---|---|
| Checkpoint | `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae5576`; `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa79` |
| Fine-tuning | LoRA (`peft`), base weights frozen |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` (attention only) |
| Trainable parameters | 2.16M of 494M (0.44%) at 0.5B; 4.36M of 1.54B (0.28%) at 1.5B |
| Optimiser | AdamW, weight decay 0 |
| Learning rate | 2e-4 |
| Schedule | linear warm-up over 6% of the steps (8 of 138 at 735 pairs), then cosine decay to 0 |
| Batch | micro-batch 1 × 16 gradient-accumulation steps = 16 pairs per step |
| Epochs | 3 (46 steps per epoch at 735 pairs) |
| Epoch kept | the one with the best validation macro-F1, checked after each epoch |
| Loss | mean cross-entropy over the answer tokens only (prompt tokens masked) |
| Maximum length | 2,048 tokens (no training example is longer) |
| Precision | fp32 |
| Gradient checkpointing | 1.5B only (same results, less memory) |
| Training seeds | 42, 43, 44 at 735 pairs; 42 at 250 and 500 pairs |
| Training-sample seed | 42 for every run, so A, B and every seed see the same pairs |
| Decoding | greedy, at most 24 new tokens (A) or 128 (B) |
| Hardware | one Apple M3 Max, PyTorch MPS backend |

## Repository layout

- `src/scifact_lora/`
	- `data.py`: loading, pairs, splits
	- `prompts.py`: prompts, targets, JSON parsing
	- `modeling.py`: model loading, generation, verdict scoring
	- `train.py`: LoRA fine-tuning
	- `predict.py`: predictions for a split
	- `evaluate.py`: metrics and bootstrap confidence intervals
	- `baselines.py`: majority, claim only, TF-IDF evidence
	- `results.py`: loading saved runs for the notebook
- `scripts/`: `make_splits.py`, `prepare_comparison_runs.py`, `run_baselines.py`, `run_gold_evidence.py`, `run_test_pass.py`
- `notebooks/analysis.ipynb`, in three parts:
	- data: example lengths and the grouped split
	- results: main table, training size, A vs B with confidence intervals, per-class F1, evidence, training settings and curves, compute, the 1.5B model
	- error analysis: REFUTES errors, persistent errors, claim / negation couples, evidence vs verdict, B with gold evidence
- `tests/`: unit tests

## Working on the code

- Add packages with `uv add <package>` (or `uv add --dev <package>`), and commit `pyproject.toml` and `uv.lock` together.
- Work on a branch and open a pull request into `main`.

## Credits and licences

- **SciFact**: Wadden et al. (2020), *Fact or Fiction: Verifying Scientific Claims*, EMNLP.
	- Claims and evidence annotations (`claims_*.jsonl`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
	- Abstracts (`corpus.jsonl`): part of [S2ORC](https://github.com/allenai/s2orc), [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
- **Model**: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0).
