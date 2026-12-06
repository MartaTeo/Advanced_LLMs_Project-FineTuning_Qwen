# Notebook 03b: Instruct results

Open `notebooks/03b_instruct_results_analysis.ipynb`. It is an executed results notebook: all charts and tables are saved inside it, so it can be read without rerunning anything.

## What it covers

- Contextual claim-only and TF-IDF evidence references from Serge's saved exploration outputs, with their different evaluation scope made explicit.
- Three untuned Instruct baselines: verdict generation, fixed-verdict scoring, and evidence-first generation.
- Ten LoRA runs: A and B at 250 / 500 pairs with seed 42, then at 735 pairs with seeds 42 / 43 / 44.
- The experiment coverage, identical validation pairs, saved training-sample hashes and nested training subsets.
- Recorded model and training settings. The reasons for those choices belong in the next notebook.
- Recalculated scores, the seed-42 training-size curves and the full-training mean / sample standard deviation.
- Paired claim-bootstrap intervals for each available A/B comparison, with the direction A minus B.
- Per-class precision/recall/F1, confusion matrices and label preferences.
- Whole-response JSON and evidence/schema checks, separately from the producer's parser-valid flag.
- Evidence precision/recall/F1, NEI false evidence, and full-list versus legacy first-three joint coverage.
- All logged training epochs and selected checkpoints, mean logged step losses, paired mistakes and three inspectable example cases.
- Recorded training/validation time and memory measurements.

There are 13 Altair figures. Each has a vector SVG, a 4× PNG and a self-contained HTML export in `outputs/instruct_results_analysis/figures`. Exact-value tables are saved alongside the figures.

## Source and scope

The input snapshot is from `switch/qwen-instruct`, commit `b2955878b8d26130935f9607a68e462f9c185740`. The notebook verifies the files listed in `docs/analysis/instruct_snapshot.json`. The model revision is pinned in the run metadata.

This is an analysis of Serge's saved predictions. It does not regenerate predictions, train a model, download model weights or open the reserved final-test claims. It does not mix in the earlier base-model pilot.

At 735 training pairs, A has mean macro-F1 0.598 (sample SD 0.044), while B has 0.560 (sample SD 0.039). A is ahead in each saved seed, but only one of the three within-seed claim-bootstrap intervals excludes zero. These intervals describe validation-example sampling for fixed fitted models; they do not capture training-seed variation. Checkpoints were selected on this same validation set. The smaller training sizes have only one seed each.

## Run locally

Keep the package's folders together. Open the notebook from the package root or its `notebooks` folder. This package includes the required training-pool data, validation manifests, evaluation helpers and saved validation run files; it excludes model weights and final-test claims. Python 3.12 was used for execution.

For an independent analysis environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r notebooks/requirements.txt
python -m pip install jupyterlab
python -m jupyter lab notebooks/03b_instruct_results_analysis.ipynb
```

In the full project checkout, use its existing environment plus the analysis libraries, for example:

```bash
uv run --with-requirements notebooks/requirements.txt --with jupyterlab jupyter lab notebooks/03b_instruct_results_analysis.ipynb
```

The notebook writes only into `outputs/instruct_results_analysis`. Source prediction files are unchanged. Extra source files in this analysis package are for provenance; it is not a replacement training-code distribution.

## Upload when ready

Nothing has been pushed automatically. Run `bash upload_notebook03b.sh` from the package folder, or use its absolute path. The script clones `switch/qwen-instruct`, checks that the analysed source files still match, then adds only Notebook 03b, its derived analysis files and its two documentation/provenance files. It does not copy training code, raw data or model weights into the repository.

The default target is the Instruct branch because that branch contains these experiments. This adds the notebook to the same branch as pull request #2. It does not merge that pull request or overwrite the old Notebook 03. If the branch has changed since this snapshot, the input check stops the upload so we can review the new inputs first.

## The next notebook

We will examine validation and justify the choices: split construction, metric, training sizes, training and sample seeds, learning rate, epochs, batch size, accumulation, LoRA settings, input length, precision, checkpoint selection and output/evidence scoring. For each one, distinguish an actual validation comparison from a default, a course requirement or a hardware choice. Do not invent a tuning history for values that were never compared.

Source attribution: SciFact data and the Qwen model retain their original licences. See the upstream repository's credits. The notebook and explanations were prepared with AI assistance for group review.
