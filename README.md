# Module 4: Predictive Model Development & Validation Pack

Predicting whether a Netflix catalogue title carries a mature rating (TV-MA / R / NC-17)
from metadata available at ingestion, to triage the manual age-rating review queue.

## Overview

This project builds and validates a binary classifier on the cleaned Netflix catalogue
extract prepared in the earlier data-exploration module. It compares three algorithms,
tunes them with cross-validation, selects an operating threshold against a business
recall constraint, and evaluates on a held-out test set.

- **Target:** `is_mature` — 1 if rating is TV-MA, R or NC-17; 0 otherwise
- **Rows modelled:** 5,999 titles (42.3% mature)
- **Champion model:** Random Forest, hold-out ROC-AUC 0.849
- **Operating point:** threshold 0.385 → recall 0.864, precision 0.628

## Files

| File | Description |
|---|---|
| `Module4_Report.docx` | **The submission document** — 2,057 words, figures and tables embedded |
| `script.py` | Full modelling pipeline — data prep, training, tuning, evaluation, figures |
| `REPORT.md` | Markdown source of the report, for editing |
| `make_docx.py` | Rebuilds the .docx from `REPORT.md` after any edit |
| `AI_Disclosure_Form.md` | AI usage disclosure — **must be reviewed and completed before submission** |
| `netflix_shows_movies.csv` | Input dataset (6,234 titles) from the earlier module |
| `results.json` | All metrics emitted by the run, for verification |
| `figures/` | Five figures referenced by the report |

To edit the report, change `REPORT.md` and re-run `python make_docx.py` — do not edit
the .docx directly, or the next rebuild will overwrite the changes.

## Prerequisites

Python 3.8+ and the following libraries:

```sh
pip install pandas numpy scikit-learn matplotlib python-docx
```

Versions used for the reported results: scikit-learn 1.6.1, pandas 2.3.3,
numpy 2.0.2, python-docx 1.2.0.

## Usage

```sh
python script.py      # run the model, write figures and results.json
python make_docx.py   # rebuild Module4_Report.docx from REPORT.md
```

The script prints a full metrics report to the console, writes five figures to
`figures/`, and saves every reported number to `results.json`.

Runtime is roughly 3 minutes — the grid searches fit 160 model configurations
across 5 cross-validation folds. All randomness is seeded (`RANDOM_STATE = 42`),
so the run is reproducible.

## Method summary

1. **Label cleaning** — 235 rows dropped (10 missing rating, 225 "NR"/"UR").
   Unrated titles are an absence of evidence, not a family-safe class, so they are
   excluded rather than imputed.
2. **Features** — 11 numeric features plus binary genre indicators, binary country
   indicators, and 300 TF-IDF features from the synopsis text.
3. **Split** — stratified 80/20 hold-out (4,799 train / 1,200 test); 5-fold
   stratified cross-validation on the training set for all tuning.
4. **Baseline** — majority-class classifier: 57.8% accuracy, 0.000 recall, 0.500 ROC-AUC.
5. **Models** — Logistic Regression, Random Forest, and Gradient Boosting, each
   grid-searched on ROC-AUC.
6. **Threshold** — selected on cross-validated training predictions to meet a
   recall ≥ 0.85 constraint, then applied unchanged to the hold-out set.

## Leakage prevention

Two safeguards, described in full in Section 2 of the report:

- Transforms applied before the split are row-wise and deterministic — they fit no
  statistic across rows and so cannot transfer information between train and test.
- Every transform that *learns* from data (imputer medians, scaler, all three
  vectoriser vocabularies) sits inside a scikit-learn `Pipeline` and is refitted
  within each CV fold.
- No feature encodes post-ingestion information; viewing figures, reviews and
  takedown history are deliberately excluded.

The operating threshold is also chosen on training-set cross-validation rather than
on the test set, so the reported recall is not inflated.

## Known limitation

The model uses country of production as a predictor, and it is directional: titles
from Pakistan, India, Taiwan and Malaysia are pushed away from a mature
classification. This is a fairness risk documented in Section 6 of the report, and
the per-market error audit is listed there as a **blocking** acceptance criterion.
