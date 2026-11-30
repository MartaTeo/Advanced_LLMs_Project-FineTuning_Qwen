# SciFact: prepare the data, then explore it

Start with **01_data_preparation.ipynb**, then open **02_data_exploration.ipynb**.
Both notebooks use short steps, explanations before code, and explicit intermediate variables. The second code cell in each notebook contains the settings.

## 01 — Data preparation

Loads the official corpus and training claims; checks IDs, text, document references, labels and evidence indices; builds claim–abstract pairs; reuses and checks the existing train/validation lists; checks repeated claim text; saves matching 250/500-example training samples and source hashes.

The full training pool is 735 pairs, but the initial training sample is 250. Both fine-tuning approaches must load the same sample IDs. The notebooks do not start model training.

If `data/splits/train.csv` and `val.csv` are both available, 01 reuses them. If neither exists, it makes a grouped split with the documented seed. If only one exists, it stops. It never replaces those original split files. Generated outputs go to `data/prepared_readable`.

## 02 — Data exploration

Reads the prepared data and shows label proportions, repeated abstracts, similar claim wording across splits, abstract lengths, evidence-set and union sizes, evidence positions, and full Qwen training-example lengths. It saves five figures and the tables behind them.

The tokenizer revision is pinned. The supplied `tokenizer` folder contains only tokenizer/configuration files, not model weights. PyTorch is not required for these two notebooks; a Transformers advisory about missing PyTorch is harmless here.

## Data and scope

- Raw data: official [SciFact release](https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz). Only `corpus.jsonl` and `claims_train.jsonl` are included/used here. Original text remains unchanged.
- Split IDs: downloaded from the reviewed [project development branch](https://github.com/MartaTeo/Advanced_LLMs_Project-FineTuning_Qwen/tree/setup/uv-environment). The preparation record stores checksums.
- Labels and evidence conventions: [SciFact documentation](https://github.com/allenai/scifact/blob/master/doc/data.md).
- Tokenizer: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Sentence IDs start at zero. Evidence targets use the union of annotated evidence sentences, matching the reviewed implementation; all alternative evidence sets are also kept.
- Final-evaluation claims are not opened or included. There is no model training, no change to the original project implementation, and no GitHub upload.

Retain source attribution and applicable licenses: see [SciFact license information](https://github.com/allenai/scifact/blob/master/LICENSE.md) and the [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B). Corpus abstracts retain their source rights; do not assume one model license covers the data.

## Verified outputs

Both notebooks were executed top-to-bottom on the supplied data. Preparation produced 919 pairs from 809 claims, preserving the existing 735/184 train/validation split. The saved ID/text/evidence checks passed. The wording-similarity check is a heuristic review aid, not a proof that every near-duplicate has been found.

Complete training examples range up to 1,666 tokens for the current prompts, targets and pinned tokenizer. No working train/validation example exceeds the selected 2,048-token limit. This says nothing about uninspected final-test inputs or future prompt changes. A length that fits the limit does not by itself establish the hardware's memory requirements.
