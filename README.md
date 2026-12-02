# Scientific Claim Verification with Qwen

**Project 7 — Advanced Large Language Models**

We want to answer one question:

> Does asking a model to identify evidence sentences before giving its verdict help it verify scientific claims?

The model receives a scientific claim and one abstract with numbered sentences. It must decide whether that abstract **SUPPORTS** the claim, **REFUTES** it, or provides **NOT_ENOUGH_INFO**.

For example, an abstract reporting that an intervention reduced a risk might support a claim about a reduction and refute a claim about an increase. An abstract discussing the topic without answering the claim would provide insufficient information. We assess what the supplied abstract establishes, rather than whether the claim is true everywhere in the scientific literature.

## The complete workflow

The arrows show what each step needs from the previous one. The three model branches all meet at the same validation comparison.

```mermaid
flowchart TD
    A["1. Define the question<br/>Does selecting evidence first improve the verdict?"]
    B["2. Prepare SciFact<br/>Create claim + abstract examples"]
    C["3. Explore the data<br/>Labels, lengths and evidence"]
    D["4. Fix the data splits<br/>Training · Validation · Final test"]
    E["5. Check the pipeline<br/>Prompts, labels, JSON and scoring"]

    F["6A. Original Qwen<br/>No fine-tuning"]
    G["6B. Fine-tune Qwen<br/>Verdict only"]
    H["6C. Fine-tune Qwen<br/>Evidence first, then verdict"]

    I["7. Compare on validation<br/>Same examples for every model"]
    J["8. Review mistakes and repeat runs<br/>Check whether differences are consistent"]
    K["9. Freeze our choices<br/>Models, prompts and evaluation rules"]
    L["10. Run final evaluation<br/>Use the reserved test set"]
    M["11. Interpret the results<br/>Scores, evidence quality and failure cases"]
    N["12. Complete the submission<br/>ACL report · Code · Presentation"]

    A --> B --> C --> D --> E
    E --> F
    E --> G
    E --> H
    F --> I
    G --> I
    H --> I
    I --> J
    J -->|"Improve using validation only"| E
    J -->|"Ready"| K
    K --> L --> M --> N

    classDef prepared fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef initial fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef remaining fill:#f3f4f6,stroke:#6b7280,color:#111827

    class A,B,C,D prepared
    class E,F,G,H,I initial
    class J,K,L,M,N remaining
```

**Status key:** blue = prepared on main; yellow = implemented or initially run, with checks and confirmation still needed; grey = remaining work or completion not yet established. These colours are a progress snapshot, not a claim that the experiment has been independently reproduced.

## Where the project stands

The implementation includes grouped splits, training and prediction scripts, evaluation code, and saved 250-pair pilot results. These are validation results; larger runs and final evaluation remain to be completed.

The training implementation and the three notebooks are now on `main`. The notebooks use the shared project folders rather than copies of the training code or result files.

- [Notebook 03: model results analysis](notebooks/03_model_results_analysis.ipynb) checks the saved pilot scores and reviews 16 illustrative mistakes.
- [Pilot findings](docs/analysis/pilot_findings.md) explains the class trade-off and evidence errors.
- [Next experiment commands](docs/experiments/README.md) prepares matching corrected 250/500/735-pair runs. The larger runs have not been started.

## Understanding each block

### 1. Define the question

We will compare the original model with two adapted models: one trained to give a verdict, and one trained to select evidence before giving its verdict. We will not assume that evidence-first training will win.

**What this produces:** a clear research question and an agreed comparison. This tells us which data and measurements we need next.

### 2. Prepare SciFact

SciFact stores claims and abstracts separately. We connect a claim to its candidate abstract and attach the annotated verdict and evidence sentence numbers. One claim can produce several examples if it is paired with several abstracts.

We check missing documents, duplicate examples, label consistency, and whether every evidence number points to a real sentence. Original text and sentence boundaries are preserved. In the reviewed code, candidates include cited abstracts and any additional documents explicitly listed in the evidence annotations. Cited abstracts without annotated evidence provide insufficient-information examples under the dataset convention.

**What this produces:** a consistent list of claim–abstract examples. The next step checks what that list actually contains.

### 3. Explore the data

We inspect how many examples belong to each verdict, how long the inputs are, how many sentences supply evidence, and where that evidence appears. This helps us anticipate class imbalance, memory needs and evidence lost through truncation.

The diagram places exploration before splitting for readability. In practice, exploration and split checks inform each other. Only the official training pool and its internal validation partition guide decisions; final-test labels remain reserved.

**What this produces:** useful statistics and figures, together with decisions about input length and data handling. These decisions inform the split and pipeline checks.

### 4. Fix the data splits

| Partition | Purpose | Source |
| --- | --- | --- |
| Training | Teach the model | Part of SciFact's official training claims |
| Validation | Compare settings and select checkpoints | The remaining official training claims |
| Final test | Measure the final chosen systems | SciFact's public development claims |

Related claims can share an abstract. The reviewed implementation keeps connected groups of claims and abstracts together when dividing training from validation. This prevents a close relative of a validation example from appearing in training through the same abstract.

The recorded internal split contains 735 training pairs and 184 validation pairs. The completed pilot uses 250 training pairs. The planned training sizes are 250, 500 and all 735 pairs. The final-test manifest contains 339 pairs. Pair counts differ from unique-claim counts; both should be reported.

**What this produces:** saved, shared example IDs. Every model uses the same validation and final-test examples.

### 5. Check the pipeline

Before trusting a score, we verify the full path from an example to a prediction and its evaluation. Prompts must number sentences consistently; targets must match the right example; complete inputs and responses must fit the selected length limit.

We also test the output checker: does it reject surrounding prose when JSON-only is required? Does it reject evidence numbers outside the abstract? Are insufficient-information outputs consistent with an empty evidence list? We agree on how to score multiple valid evidence sets.

**What this produces:** trustworthy prompts, targets and scoring rules. All three model conditions depend on these shared checks.

### 6A. Run original Qwen

We evaluate `Qwen/Qwen2.5-0.5B-Instruct` without changing its weights. This establishes what the starting model can already do. The development branch also includes an evidence-first prompt for the original model, helping distinguish a prompting effect from a training effect.

**What this produces:** baseline predictions to compare with the adapted models.

### 6B. Fine-tune for verdicts only

We use LoRA to adapt the same starting model to generate a verdict:

```json
{"verdict": "REFUTES"}
```

**What this produces:** approach A, which tests the benefit of task-specific verdict training.

### 6C. Fine-tune for evidence before the verdict

We adapt the same starting model using the same training examples, but train it to generate evidence sentence numbers first:

```json
{"evidence": [1, 4], "verdict": "REFUTES"}
```

The reviewed code uses sentence numbering starting at **0**. Numbers in this example are illustrative. Evidence is predicted by the model during evaluation; the correct evidence is not supplied to it. Insufficient-information targets have an empty evidence list.

Approaches A and B should share their training sample and comparable training settings. B generates longer answers, so we also record the extra cost.

**What this produces:** approach B, allowing us to test whether evidence supervision improves verdict prediction.

### 7. Compare on validation

We score all model conditions on the same validation examples. Our main measure is **macro-F1**, which averages performance across the three verdict categories. We also inspect accuracy, results for each verdict, output-format reliability and evidence quality.

The 250-pair pilot, run with the base model `Qwen2.5-0.5B` before the switch to the Instruct model, gave a validation macro-F1 of about 0.19 for original Qwen, 0.45 for verdict-only adaptation and 0.42 for evidence-first adaptation. These runs are being repeated with the Instruct model.

**What this produces:** a first comparison and candidate checkpoints. These results tell us which mistakes to investigate next.

### 8. Review mistakes and repeat runs

We examine examples where both models fail and where one succeeds while the other fails. We look for problems with negation, numerical values, populations, insufficient evidence, sentence selection and output formatting.

We repeat training with different random seeds where resources permit. A seed controls random choices such as training order; repeated runs help distinguish a consistent difference from a lucky run. Paired comparisons use the same evaluation examples.

**Why the arrow loops back to step 5:** validation findings may reveal a prompt, training or scoring problem. We can correct it and repeat the comparison using validation only. We document changes and avoid endlessly searching for a preferred result.

**What this produces:** a checked comparison and a reasoned decision that we are ready for final testing.

### 9. Freeze our choices

We save the selected checkpoints, prompts, split files, decoding settings, parser and evaluation rules. This prevents final-test results from quietly influencing those choices.

**What this produces:** a fixed experiment configuration. The next stage evaluates that configuration without further tuning on the test set.

### 10. Run final evaluation

We evaluate all selected systems on the reserved public-development examples used as our final test. We retain raw predictions, scores and uncertainty estimates. We do not change the model because its final-test score is disappointing.

**What this produces:** the final performance comparison for the report. Any later changes would need to be disclosed as post-test development.

### 11. Interpret the results

We ask what the numbers support: did adaptation help? Did evidence-first training improve verdicts consistently? Were the selected sentences useful? What additional time or output length did it require?

We support explanations with actual successes and failures. A correct verdict does not guarantee correct evidence, and generating evidence does not prove that the model reasoned faithfully. A negative result remains a valid finding.

**What this produces:** the argument of the report: findings, error analysis, limitations and possible next steps.

### 12. Complete the submission

We turn the verified work into the required deliverables:

- One ACL-style report with at most four main pages, excluding references and appendices.
- Experiment code, exact settings, seeds, checkpoint identifiers and reproduction instructions.
- At least one quantitative measure and one table or figure.
- A discussion of failure cases, limitations and possible ethical considerations.
- Group responsibilities and disclosure of AI assistance.
- A ten-minute presentation with all three group members participating.

Writing can begin before experiments finish, but findings must come from completed analyses. We check that every reported number matches saved outputs and rehearse the presentation together.

## Before final testing

- [ ] Check data construction and saved split membership.
- [ ] Confirm consistent sentence numbering and complete input lengths.
- [ ] Check JSON/schema validation and evidence-scoring rules.
- [ ] Compare both approaches on identical training samples and validation examples.
- [ ] Review mistakes and repeat runs where feasible.
- [ ] Record model settings, resource use and changes made during development.
- [ ] Freeze all choices before evaluating the reserved final test.

## Main references

- [SciFact dataset and original implementation](https://github.com/allenai/scifact)
- [SciFact data documentation](https://github.com/allenai/scifact/blob/master/doc/data.md)
- [SciFact evaluation documentation](https://github.com/allenai/scifact/blob/master/doc/evaluation.md)
- [MultiVerS: related work and implementation](https://github.com/dwadden/multivers)
- [Qwen2.5-0.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Official ACL style files](https://github.com/acl-org/acl-style-files)

This workflow documentation was drafted with AI assistance and should be reviewed and updated by the group as the project progresses.

---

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

**Untuned model on validation** (zero-shot), in three modes:
- generating approach A's JSON;
- choosing the verdict whose complete answer has the highest log-probability;
- generating approach B's JSON.

```bash
uv run python -m scifact_lora.predict --name zeroshot_verdict_generate --format verdict
```

```bash
uv run python -m scifact_lora.predict --name zeroshot_verdict_score --format verdict --mode score
```

```bash
uv run python -m scifact_lora.predict --name zeroshot_evidence_generate --format evidence
```

**LoRA fine-tuning**: `--format verdict` is approach A and `--format evidence` is approach B. `--n_train` takes the first N pairs of a seeded shuffle, so smaller training sets are contained in larger ones. Set `--sample_seed 42` to hold sample membership fixed while varying `--seed` for training; omitting it preserves the original behaviour. New runs save the sampled IDs and checksum in `train_sample.json`. Set `--device cpu` when CPU execution is needed; the default is automatic device selection.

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
- `01_data_exploration.ipynb`: Serge's exploration and validation baselines
- `notebooks/01_data_preparation.ipynb`: step-by-step preparation and checks
- `notebooks/02_data_exploration.ipynb`: data exploration with Altair charts
- `notebooks/03_model_results_analysis.ipynb`: comparison of saved pilot results, errors and evidence selection

## Training correction after the pilot

The review corrected gradient accumulation for a final partial window: its loss is now divided by the actual number of micro-batches in that update. Previously it was always divided by 16, reducing the last update when a training size was not divisible by 16. The saved 250-pair pilot predictions and their scores are unchanged and come from the earlier implementation. New runs must record the corrected code commit; rerun the 250-pair comparison alongside larger training sizes before drawing conclusions about training-size effects.

## Model: Qwen2.5-0.5B-Instruct

The project brief first named the base model `Qwen/Qwen2.5-0.5B`. The lecturer corrected it to the Instruct version, because the base model isn't tuned to follow instructions. Since that correction, every run uses `Qwen/Qwen2.5-0.5B-Instruct` at a pinned revision.

- **Prompt**: a chat conversation, rendered with the model's chat template. The system message states the task; the user message gives the claim, the numbered abstract and the output format. A and B differ only in the last line of the user message.
- **Targets** end with `<|im_end|>`, the end of an assistant turn, where generation stops.
- **Decoding** is plain greedy. The checkpoint's `generation_config.json` sets sampling and a repetition penalty of 1.1, and that penalty would apply even to greedy decoding, so `generate()` sets every option itself.

The base-model runs (`outputs/runs/base_*`, `verdict_n250_s42`, `evidence_n250_s42`), Notebook 03 and the pilot findings come from before the switch. They stay as a record of why we switched.

## Results so far (validation, 184 pairs)

**Untuned Instruct model** (zero-shot):

| System | Macro-F1 | Accuracy | Parser-valid output | Note |
|---|---|---|---|---|
| Majority class (SUPPORTS) | 0.19 | 0.40 | | |
| Claim only (TF-IDF + logistic regression) | 0.48 | 0.49 | | never sees the abstract |
| Instruct, A's prompt, generated | 0.22 | 0.40 | 100% | answers SUPPORTS to 97% of pairs, never NOT_ENOUGH_INFO |
| Instruct, verdict scored | 0.22 | 0.40 | N/A | same predictions as generation |
| Instruct, B's prompt, generated | 0.12 | 0.21 | 100% | answers REFUTES to 98% of pairs; lists 8.9 sentences on average; evidence F1 0.23 |

The Instruct model follows the JSON format, but it does not yet do the task, and its single answer changes with the output format. The fine-tuned A and B runs with the Instruct model are next.

**Base model `Qwen2.5-0.5B`, before the switch:**

| System | Macro-F1 | Accuracy | Parser-valid output | Note |
|---|---|---|---|---|
| Base model, A's prompt, generated | 0.19 | 0.40 | 99% | answers SUPPORTS to 99% of pairs |
| Base model, verdict scored | 0.19 | 0.40 | N/A | ranks candidate answers; does not generate JSON |
| Base model, B's prompt, generated | 0.18 | 0.32 | 82% | evidence F1 0.23 |
| A, verdict only, 250 pairs | 0.45 | 0.46 | 100% | best epoch 3 |
| B, evidence then verdict, 250 pairs | 0.42 | 0.46 | 100% | best epoch 2; evidence F1 0.29 |

The pilot uses one training seed. The paired claim-bootstrap comparison calculated in Notebook 03 gives B minus A macro-F1 = -0.028, with a 95% interval of [-0.106, 0.054]. This interval crosses zero and does not establish a clear winner or equivalence. It measures uncertainty from validation examples, not variation across training seeds. Checkpoints were selected on this same validation set.

The original parser accepts some outputs that a strict JSON/schema check would reject. Parser-valid output is therefore reported separately from the stricter checks in Notebook 03. Evidence F1 above uses the implementation's sentence-union scoring; its label-plus-rationale metric is described separately in the analysis.

## Working on the code

- Add packages with `uv add <package>` (or `uv add --dev <package>`), and commit `pyproject.toml` and `uv.lock` together. Don't `pip install` into the project.
- Work on a branch and open a pull request into `main`.

## Credits and licences

- **SciFact**: Wadden et al. (2020), *Fact or Fiction: Verifying Scientific Claims*, EMNLP.
	- Claims and evidence annotations (`claims_*.jsonl`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
	- Abstracts (`corpus.jsonl`): part of [S2ORC](https://github.com/allenai/s2orc), [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).
- **Model**: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0).
