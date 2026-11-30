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

**Status key:** blue = prepared in the reviewed development branch; yellow = implemented or initially run, with checks and confirmation still needed; grey = remaining work or completion not yet established. These colours are a progress snapshot, not a claim that the experiment has been independently reproduced.

## Where the project stands

As of **30 November 2026**, the reviewed [`setup/uv-environment` branch](https://github.com/MartaTeo/Advanced_LLMs_Project-FineTuning_Qwen/tree/setup/uv-environment) contains data preparation, grouped splits, exploration, model training, prediction and evaluation code, and preliminary validation results from 250-example fine-tuning runs.

**This README describes the whole project. Publishing it on `main` does not merge the implementation from the development branch.** Use that branch's setup instructions to run its code until it is merged. A recorded result or existing script is not by itself proof that every methodological check is complete.

Our next milestone is to check the evaluation, examine model mistakes, and repeat the comparison before final testing.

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

The recorded internal split contains 735 training pairs and 184 validation pairs. Training runs initially use 200–500 examples from the training partition, rather than necessarily using all 735. The final-test manifest contains 339 pairs. Pair counts differ from unique-claim counts; both should be reported.

**What this produces:** saved, shared example IDs. Every model uses the same validation and final-test examples.

### 5. Check the pipeline

Before trusting a score, we verify the full path from an example to a prediction and its evaluation. Prompts must number sentences consistently; targets must match the right example; complete inputs and responses must fit the selected length limit.

We also test the output checker: does it reject surrounding prose when JSON-only is required? Does it reject evidence numbers outside the abstract? Are insufficient-information outputs consistent with an empty evidence list? We agree on how to score multiple valid evidence sets.

**What this produces:** trustworthy prompts, targets and scoring rules. All three model conditions depend on these shared checks.

### 6A. Run original Qwen

We evaluate `Qwen/Qwen2.5-0.5B` without changing its weights. This establishes what the starting model can already do. The development branch also includes an evidence-first prompt for the original model, helping distinguish a prompting effect from a training effect.

**What this produces:** baseline predictions to compare with the adapted models.

### 6B. Fine-tune for verdicts only

We use LoRA or QLoRA to adapt the same starting model to generate a verdict:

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

The development branch reports an initial verdict macro-F1 of approximately 0.19 for original Qwen, 0.45 for verdict-only adaptation and 0.42 for evidence-first adaptation on validation. These are preliminary branch-reported results, not final-test findings or independently reproduced measurements.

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
- [Required Qwen2.5-0.5B base checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B)
- [Official ACL style files](https://github.com/acl-org/acl-style-files)

This workflow documentation was drafted with AI assistance and should be reviewed and updated by the group as the project progresses.
