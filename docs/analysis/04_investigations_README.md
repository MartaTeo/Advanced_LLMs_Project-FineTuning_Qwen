# Notebook 04: investigations

Open `notebooks/04_investigations.ipynb`. It builds a diagnostic decision table from the saved Instruct runs. It distinguishes confirmed observations, hypotheses needing review, and candidate changes needing controlled training. It does not claim that a graph alone identifies the cause of an error.

## What the notebook found

- All 1,840 generated answers from the ten fine-tuning runs pass the strict output schema checked here. Formatting is not an observed explanation for their scientific-verdict errors.
- Training and validation have no claim, abstract or connected-group overlap. Saved training IDs match across A/B and training seeds; the training subsets are nested.
- No recreated training example exceeds the 2,048-token cap. The maximum prompt-plus-target lengths are 1,629 tokens for A and 1,673 for B, including the assistant end token. This does not describe uninspected final-test inputs or future prompts.
- There are 22 validation pairs wrong for both approaches in all three training seeds. These receive priority for manual review.
- A text-similarity heuristic finds 13 same-abstract claim pairs with opposite gold verdicts. B seed 42 gives the same answer to both members in all 13 pairs. The notebook exposes the texts so that reviewers can distinguish polarity changes from other wording/population/numerical differences. These pairs can overlap; they are not independent statistical observations.
- B's verdict label overlaps a smaller fraction of its target tokens: mean 0.182 versus 0.308 for A. This is token allocation, not measured component loss or proof of gradient neglect.
- B can select a complete annotated evidence set and still give the wrong verdict. Conversely, a correct verdict can come with incomplete evidence. The two failure types are counted separately.
- The retained checkpoint matches the best logged validation macro-F1 in every run. The existing rule already avoids some final-epoch declines.
- The mean A-minus-B macro-F1 is about 0.038 across the three fixed seed pairs. Claim-bootstrap and connected-group-bootstrap intervals both cross zero. The second keeps related claims sharing an abstract together. These intervals do not capture all possible training-seed variation and do not establish equivalence.

## What stays fixed for now

Keep the verified split and sample IDs, pinned Instruct checkpoint, sentence numbering, output checks, observed-input cap and best-checkpoint retention. Keep unvaried LoRA and hardware settings stable while testing one candidate change. This means there is no evidence here requiring their alteration, not that they are proven optimal.

## What needs investigation or a controlled test

Review persistent Refutes-to-Supports mistakes, the similar/opposite-gold claim pairs, and examples where evidence coverage and verdict correctness disagree. A short list of negation words and a digit marker provide descriptive slices; they do not detect reasoning mechanisms, and small slices are marked.

The notebook prepares six lower-learning-rate commands at `1e-4`, compared with the recorded `2e-4`: A/B × seeds 42/43/44, with all 735 training pairs and sample seed 42. The candidate rate is proposed, not selected as better. **These commands have not been executed.** Run them only in the full project checkout, on a chosen machine, after confirming a comparable control and new output names. Do not treat this analysis-only package as a training-code distribution.

Class-weighted sampling and component-weighted loss are explicitly unimplemented proposals. They require new code and additional logging before making a fair comparison. In particular, save component losses and per-class/per-pair epoch predictions before attributing a decline to a particular part of the task. Limit repeated adaptive searching on validation and retain the final test until choices are fixed.

## Contents

The executed notebook contains eight Altair figures, detailed diagnostic tables, a per-setting justification/status table, and a final issue/decision/action table. Outputs are saved in `outputs/investigations04/`.

Useful exports include:

- `decision_table.csv`: observations, decisions and next actions.
- `settings_decisions.csv`: recorded constants and the limits of their justification.
- `manual_review_all_pairs.csv` and `manual_review_priority.csv`: predictions, claims and blank human-review fields.
- `similar_opposite_claims.csv`: all pairs selected by the review heuristic.
- `measurement_gaps.csv`: what the existing logs cannot establish.
- `proposed_runs.csv` and `proposed_lr_commands.txt`: six unstarted candidate training runs.

Human review fields in an existing `manual_review_all_pairs.csv` are preserved when rerunning the notebook. Preserve your own copies of review work too. Do not interpret the selected priority list as a random estimate of semantic error frequencies.

## Reproduce the analysis

Use Python 3.12 and keep the package folders together. Open the notebook from the root or its `notebooks` folder. This package includes the required training-pool data, saved validation runs, source helpers and local tokenizer files; it excludes model weights and final-test claims.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r notebooks/requirements.txt
python -m pip install jupyterlab
python -m jupyter lab notebooks/04_investigations.ipynb
```

In the complete project checkout:

```bash
uv run --with-requirements notebooks/requirements.txt --with jupyterlab jupyter lab notebooks/04_investigations.ipynb
```

No network access or model weights are needed for notebook execution. Its candidate training commands are saved as text only.

## Provenance and upload

The prediction/code snapshot is from `switch/qwen-instruct`, commit `b2955878b8d26130935f9607a68e462f9c185740`. Tokenizer files come from `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae557604adf67be50417f59c2c2f167def9a775`. Their hashes are verified using `docs/analysis/investigation_snapshot.json`.

Nothing is pushed automatically. Run `bash upload_notebook04.sh` from the package folder when ready. It checks the source snapshot, then adds only Notebook 04, its outputs, its documentation/manifest and the small tokenizer-only folder to `switch/qwen-instruct`. It does not overwrite training code, raw data, Notebook 03b or original experiment results, and it does not merge a pull request.

SciFact and Qwen retain their upstream licences and attribution. Tokenizer files are from the Apache-2.0 Qwen checkpoint. The notebook and explanations were prepared with AI assistance for group review.
