# Post-Deadline Follow-Up (For Presentation Use)

> **Important Note:** **We understand that this post-deadline work may not count toward the written report grade. We completed these runs after the report deadline because we did not have enough time to finish them before submitting the report, and we want to use these complete results transparently for our presentation.**

Nothing outside this `after_the_deadline/` folder was modified in the repository.

---

## What We Completed After the Report Deadline

Before the report deadline, our exploratory 4-bit QLoRA campaign (`notebooks/04_SciFact_QLoRA_Colab.ipynb`) had completed **30 of 36** planned runs (the 6-run `1.5B` `LR + warmup` block was interrupted) and had only evaluated the **top-10 validation-ranked adapters** on the held-out test set.

After the deadline, we finished the campaign and ran a full, unbiased test evaluation across all 36 models:

1. **Completed the remaining 6 QLoRA runs (`04_SciFact_QLoRA_Colab.ipynb`):**
   - Finished the interrupted `1.5B` schedule ablation (`lr = 1e-4`, `warmup_ratio = 0.15`, Approaches A and B across seeds `42, 43, 44`), bringing the campaign from **30/36** to **36/36 completed runs** on the exact same `735` train / `184` validation split and pinned source commit (`ed1e82f`).
2. **Evaluated all 36 saved best adapters on the test set (`05_SciFact_QLoRA_All36_Test_Analysis.ipynb`):**
   - Instead of evaluating only the top-10 validation-ranked checkpoints, we evaluated **every single one of the 36 saved adapters** on SciFact's **339 public development pairs** (`36 × 339 = 12,204` claim–abstract evaluations) using identical greedy decoding and JSON parsing rules.
   - Checkpoints were **not** re-selected on test: each adapter is the exact best-validation epoch saved during training.
3. **Expanded statistical & error analysis across all 36 runs:**
   - **Connected-component paired bootstrap:** Resampled **247 independent claim–abstract clusters** (`2,000` bootstrap draws, keeping shared-abstract examples together) across **13 matched contrasts** (`+MLP`, `Verdict weight`, `LR + warmup`, and `B − A`).
   - **Per-class F1 & per-run confusion matrices:** Full breakdown across `SUPPORTS`, `REFUTES`, and `NOT_ENOUGH_INFO` for all 12 conditions (36 runs).
   - **Evidence–verdict disagreement & persistent errors:** Quantified how often Approach B still predicts the wrong verdict even when its generated evidence contains a complete gold rationale, and identified universally missed pairs across all 36 runs.
   - **Opposing-claim consistency (`0.5B` and `1.5B`):** Evaluated all 36 runs on the 23 `SUPPORTS`/`REFUTES` couples sharing the same abstract.

---

## Files in This Folder

- `04_SciFact_QLoRA_Colab.ipynb` — Final executed QLoRA training notebook with all **36/36** runs completed (4-bit NF4 double quantization, FP32 compute, Colab T4/L4).
- `05_SciFact_QLoRA_All36_Test_Analysis.ipynb` — Standalone test evaluation and full statistical/error analysis across all **36** saved adapters on the 339 test pairs.

---

## Summary of All-36 Test Results (339 Pairs, Mean ± SD Over 3 Seeds)

| Model | Approach | Experiment | Test Macro-F1 | Val Macro-F1 | `REFUTES` F1 | Evidence F1 (S/R) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `0.5B` | A (Verdict) | Baseline QLoRA | `0.491 ± 0.050` | `0.545` | `0.179` | — |
| `0.5B` | A (Verdict) | `+ MLP` | `0.531 ± 0.061` | `0.587` | `0.264` | — |
| `0.5B` | B (Evidence) | Baseline QLoRA | `0.426 ± 0.019` | `0.472` | `0.144` | `0.411` |
| `0.5B` | B (Evidence) | `+ MLP` | **`0.540 ± 0.015`** | `0.572` | `0.200` | `0.532` |
| `0.5B` | B (Evidence) | Verdict weight (`3×`) | `0.379 ± 0.055` | `0.455` | `0.160` | `0.388` |
| `1.5B` | A (Verdict) | Baseline QLoRA | `0.653 ± 0.024` | `0.713` | `0.429` | — |
| `1.5B` | A (Verdict) | `+ MLP` | **`0.728 ± 0.015`** | `0.730` | **`0.564`** | — |
| `1.5B` | A (Verdict) | `LR + warmup` (`1e-4`, 15%) | `0.598 ± 0.004` | `0.685` | `0.335` | — |
| `1.5B` | B (Evidence) | Baseline QLoRA | `0.655 ± 0.031` | `0.658` | `0.420` | `0.618` |
| `1.5B` | B (Evidence) | `+ MLP` | **`0.709 ± 0.006`** | **`0.732`** | `0.541` | **`0.690`** |
| `1.5B` | B (Evidence) | Verdict weight (`3×`) | `0.689 ± 0.015` | `0.722` | `0.504` | `0.635` |
| `1.5B` | B (Evidence) | `LR + warmup` (`1e-4`, 15%) | `0.634 ± 0.002` | `0.643` | `0.384` | `0.601` |

### Key Takeaways from the Completed 36-Run Campaign
- **`+ MLP` adapters (`gate_proj`, `up_proj`, `down_proj`)** improved test Macro-F1 in **12/12 matched seed pairs** (all four 95% connected-group bootstrap intervals strictly above zero: `+0.040` to `+0.114`), lifting `1.5B A` to **`0.728 ± 0.015`** at ~4.3 GB peak VRAM.
- **`Verdict weight (3×)`** was scale-dependent: it helped `1.5B B` (`+0.034 [+0.004, +0.067]`) but hurt `0.5B B` (`-0.047 [-0.073, -0.022]`).
- **`LR + warmup` (`1e-4`, 15% warmup)** substantially lowered seed variance (`SD = 0.002–0.004`), but under-fit within 3 epochs / 138 steps (`-0.055 [-0.089, -0.026]` on `1.5B A`, `0/3` seeds positive).
- **Evidence-first (B) vs. verdict-only (A)** remained statistically level once MLP adapters were included (`1.5B + MLP: B − A = -0.019 [-0.052, +0.014]`).
- **`REFUTES` remains the core bottleneck:** `67.4%` mean error rate across all 36 runs (`31/71` persistently wrong), and even when B retrieves a complete gold rationale, it still outputs the wrong verdict on `24.3%–29.0%` of covered pairs at `1.5B`.
