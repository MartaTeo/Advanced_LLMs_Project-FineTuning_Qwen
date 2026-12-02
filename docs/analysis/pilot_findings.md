# What the 250-pair pilot tells us

> **Base model.** These runs used `Qwen/Qwen2.5-0.5B`, before the project switched to `Qwen/Qwen2.5-0.5B-Instruct`. The findings describe the base model and are kept as a record; the Instruct runs replace them.

These findings come from the five saved validation runs, checked by Notebook 03. They describe the original pilot, before the partial-accumulation correction. No new full training run or final test has been performed for this analysis.

## A and B make different mistakes

| Measure | A: verdict only | B: evidence first |
| --- | ---: | ---: |
| Correct pairs / 184 | 84 | 85 |
| Verdict macro-F1 | 0.448 | 0.420 |
| Correct SUPPORTS / 74 | 24 | 10 |
| Correct REFUTES / 39 | 19 | 20 |
| Correct NEI / 71 | 41 | 55 |

B gains 14 correct NEI decisions and loses 14 correct support decisions relative to A; it gains one correct refutation. That explains why accuracy slightly favours B while macro-F1 favours A. The paired claim-bootstrap interval for B minus A macro-F1 is [-0.106, 0.054]. It crosses zero and establishes neither a clear winner nor equivalence. There is only one training seed, and checkpoints were selected on the same validation examples used here.

## Evidence selection and verdict correctness must be assessed separately

- Claim 123 / abstract 4883040: B selects sentence 10, which says tuberculosis incidence decreases, but supports the claim that it increases.
- Claim 98 / abstract 6540064: B selects the numerical sentence describing increased apo(a) clearance, but supports the claim of a decrease.
- Claim 292 / abstract 15048300: B gives the correct verdict but selects a cost sentence rather than the annotated external-validity conclusion.
- Claim 548 / abstract 18199839: B gives the correct verdict but selects a different sentence from the annotated causal-association interpretation.

These are examples, not estimates of how frequently each semantic failure occurs. The notebook reviews a fixed set of 16 pairs: at most two per true label and disagreement category, ordered by claim/document ID. The review notes are inspectable in `pilot_review_notes.csv`.

B's sentence-union evidence F1 is 0.288, versus 0.230 for the original evidence-first model. B predicts fewer irrelevant evidence sentences, but its recall also falls. This does not establish that its selected evidence causes its verdicts.

## What to do next

1. Keep the original pilot files intact. Repeat 250 pairs with the corrected training loop when running 500 and 735 pairs.
2. Use the same ordered training sample for A and B. Hold the sample seed at 42 while varying training seeds 42, 43 and 44, so changes in seed do not also change sample membership.
3. Keep the main training settings and evaluation examples fixed. Save the actual sampled IDs and their hash with each run.
4. Compare verdict macro-F1, each verdict class, strict output checks and evidence quality. Report the individual seeds, their mean and spread; do not treat three seeds as a large sample.
5. Agree on sentence-union versus complete-evidence-set scoring before final testing. A correct verdict is not automatically a correct explanation.
6. Freeze choices only after validation analysis. The official development claims remain reserved for the final test.

Run preparation instructions are in `../experiments/README.md`. Preparing a plan does not train a model.
