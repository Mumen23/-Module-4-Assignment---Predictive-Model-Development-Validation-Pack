# Predicting Mature Content Ratings for Catalogue Triage

**Module 4 Assignment: Predictive Model Development & Validation Pack**

---

## 1. Business Need & Target Definition

A streaming platform must assign an age-suitability rating to every title before it becomes visible to subscribers. That rating drives parental controls, regional compliance gating, and where a title may be promoted. In practice, ratings arrive inconsistently: licensed catalogue titles come with a distributor rating, but back-catalogue and international acquisitions frequently arrive with the field blank or unverified, and each one must go into a manual review queue staffed by content-policy analysts.

The predictive task is to **triage that queue**. Using only metadata available at the moment a title is ingested, the model estimates the probability that the title warrants a mature rating, so that high-probability titles are escalated for priority human review and low-probability titles pass through a lighter check.

- **Target variable:** `is_mature`, a binary label derived from the catalogue rating field. Positive (1) where the rating is TV-MA, R, or NC-17; negative (0) for all other certified ratings.
- **Unit of analysis:** one catalogue title (a single film or a single TV series).
- **Prediction horizon:** point-of-ingestion. The model scores a title once, when it enters the catalogue, using only fields populated at that moment.
- **Success criteria:** the model must materially beat a majority-class baseline on ROC-AUC, and must achieve **recall ≥ 0.85 on the mature class** on unseen data. Recall is the binding constraint because the two errors are not symmetric: a mature title wrongly passed as family-safe is a child-safety and regulatory failure, whereas a family-safe title wrongly escalated costs only a few minutes of analyst time. The model is a triage aid, not an autonomous labeller — a human still confirms every rating.

## 2. Data Readiness & Feature Set

The modelling dataset is the cleaned Netflix catalogue extract prepared during the earlier data-exploration module (`netflix_shows_movies.csv`; 6,234 titles, 12 fields). Key fields are content type, release year, country of production, date added to the catalogue, duration, genre list, director, cast, a short synopsis, and the certification rating that supplies the label.

**Label cleaning.** 235 rows were removed: 10 with a missing rating, and 225 carrying "NR" (Not Rated) or "UR" (Unrated). These are not a third class but an *absence of evidence* — a title is unrated because nobody rated it, not because it is family-safe. Imputing them would manufacture the very quantity being predicted. The final modelling dataset is **5,999 titles, of which 42.3% are mature** (Figure 1).

![Figure 1](figures/fig1_target_distribution.png)

***Figure 1.** Target construction. (a) The binary target is moderately imbalanced at 42.3% positive. (b) The source ratings that were collapsed into it; red bars are treated as mature.*

**Feature preparation.** Eleven numeric and three text-derived feature blocks were built:

| Block | Features | Notes |
|---|---|---|
| Structural | `is_movie`, `release_year` | |
| Duration | `runtime_min`, `n_seasons` | Split into two columns — "90 min" and "1 Season" are different units and must not share a scale |
| Catalogue timing | `year_added`, `month_added`, `catalogue_lag_years` | Derived: lag = year added − release year |
| Credits | `has_director`, `cast_size` | Missingness itself is informative for smaller acquisitions |
| Synopsis shape | `desc_char_len`, `desc_word_count` | |
| Genre | binary indicators, min. 5 occurrences | Multi-label; a title can carry several genres |
| Country | binary indicators, min. 10 occurrences | Multi-label, capturing co-productions |
| Synopsis text | TF-IDF, 300 features, uni- and bi-grams | Sub-linear term frequency |

**Leakage prevention.** Two distinct safeguards apply. First, every transform performed before the train/test split is *row-wise and deterministic* — it reads only the fields of the row it transforms and fits no statistic across rows, so it cannot transfer information between the two sets. Second, every transform that *learns* from data — imputation medians, the standard scaler, and all three vectoriser vocabularies — is enclosed in a scikit-learn `Pipeline` and is therefore refitted from scratch inside each cross-validation fold, never on the full dataset (Kaufman et al., 2012). Separately, no feature encodes post-ingestion information: viewing figures, user reviews, and takedown history were all deliberately excluded, since none would exist at the moment the model is asked to score a title.

## 3. Train/Test Protocol & Baseline

The 5,999 titles were divided by **stratified hold-out**: 4,799 for training (42.3% mature) and 1,200 held out for testing (42.2% mature). Stratification keeps the class ratio stable across both sides. A time-aware split was considered and rejected: the model scores each title once, independently, at ingestion, so there is no forecasting horizon and no temporal ordering between training and prediction to preserve. Catalogue-era effects are instead captured explicitly through `year_added` and `catalogue_lag_years`.

All hyperparameter tuning used **5-fold stratified cross-validation on the training set only**. The 1,200-title hold-out set was untouched until the final evaluation, and was used exactly once per model.

**Baseline.** A majority-class classifier that labels every title "not mature" achieves 57.8% accuracy on the hold-out set — but recall of 0.000 and ROC-AUC of 0.500. This baseline is the reason accuracy alone is unusable here: a model can look 58% "correct" while catching no mature content whatsoever, which is precisely the failure the business cares about.

## 4. Model Development

Three algorithms were trained, spanning a linear model, a bagged ensemble, and a boosted ensemble:

| Model | Grid searched | Candidates | Best configuration |
|---|---|---|---|
| Logistic Regression | `C`, `class_weight` | 8 | C = 0.5, balanced |
| Random Forest | `max_depth`, `min_samples_leaf`, `max_features`, `class_weight` | 16 | 400 trees, unlimited depth, `sqrt` features, min leaf 3 |
| Gradient Boosting | `learning_rate`, `max_leaf_nodes`, `min_samples_leaf` | 8 | lr = 0.05, 31 leaves, min leaf 40, 300 iterations |

Every candidate was scored by **ROC-AUC** rather than by recall directly. Tuning on recall alone is degenerate — a classifier that predicts "mature" for everything scores a perfect 1.0 — so the search optimised threshold-free ranking quality, and the operating threshold was then set separately against the business constraint (Section 5). This two-stage approach is what allows a recall target to be imposed without corrupting model selection.

![Figure 2](figures/fig2_model_comparison.png)

***Figure 2.** Cross-validated ROC-AUC on the training set, with standard deviation across the five folds. All three models clear the 0.500 baseline by a wide margin; Random Forest leads.*

Random Forest achieved the best cross-validated ROC-AUC at **0.8365 (± 0.0103)**, ahead of Logistic Regression at 0.8274 (± 0.0105) and Gradient Boosting at 0.8188 (± 0.0090). The margin between the top two is 0.0091, comparable to the fold-to-fold standard deviation — so Random Forest is the champion, but its lead over the linear model is slim rather than decisive, and Logistic Regression remains a credible fallback with materially better interpretability.

## 5. Performance Evaluation & Validation

Hold-out performance at the default 0.5 threshold:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Majority baseline | 0.578 | 0.000 | 0.000 | 0.000 | 0.500 | — |
| Logistic Regression | 0.758 | 0.688 | 0.783 | 0.733 | 0.839 | 0.783 |
| **Random Forest** | **0.763** | **0.748** | 0.663 | 0.703 | **0.849** | **0.793** |
| Gradient Boosting | 0.746 | 0.694 | 0.714 | 0.704 | 0.829 | 0.740 |

Cross-validated and hold-out ROC-AUC agree closely for every model (Random Forest: 0.8365 vs 0.8490), which indicates the tuning procedure did not overfit the validation folds. PR-AUC is reported alongside ROC-AUC because it is the more informative summary when the positive class is the minority and the one of interest (Saito & Rehmsmeier, 2015).

![Figure 3](figures/fig3_roc_curves.png)

***Figure 3.** ROC curves on the 1,200-title hold-out set. All three models separate the classes well above chance; the curves are close, consistent with the narrow cross-validation margins.*

**Setting the operating threshold.** At the default 0.5 cut-off, Random Forest recalls only 66.3% of mature titles — well short of the 0.85 success criterion. The threshold was therefore lowered to meet the business constraint. Critically, the threshold was selected on **cross-validated predictions over the training set**, not on the test set: choosing it on the hold-out would leak the evaluation data into a modelling decision and inflate the reported recall. The procedure selects the highest-precision threshold that still achieves ≥ 0.85 recall in training cross-validation, yielding **0.3851**.

Applied unchanged to the hold-out set, this threshold delivers:

| Threshold | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| 0.500 (default) | 0.763 | 0.748 | 0.663 | 0.703 |
| **0.385 (business)** | 0.726 | 0.628 | **0.864** | 0.727 |

Recall on the mature class rises from 0.663 to **0.864**, clearing the 0.85 target on data the threshold was never fitted to. The cost is precision, which falls from 0.748 to 0.628, and headline accuracy, which drops 3.7 points. That trade is deliberate and favourable: accuracy is not the objective, and a lower-precision, higher-recall triage filter is exactly what a human-in-the-loop review queue requires.

![Figure 4](figures/fig4_confusion_matrix.png)

***Figure 4.** Confusion matrix for the champion model at the business threshold. False negatives — mature titles passed as family-safe — fall to 69 of 507, versus 171 at the default threshold.*

In business terms, lowering the threshold converts **102 dangerous false negatives into 147 additional false positives**. The 102 recovered titles are mature content that would otherwise have reached subscribers under a family-safe rating; the 147 extra false positives are family-safe titles sent for an unnecessary review. Given the asymmetry described in Section 1, absorbing roughly 1.4 extra analyst reviews to prevent one child-safety exposure is a straightforwardly good exchange.

**Class imbalance.** At 42.3% positive, the imbalance is moderate and did not require resampling. `class_weight="balanced"` was included in the search space for both Logistic Regression and Random Forest; the linear model selected it, the forest did not. Stratification and threshold tuning proved sufficient, and SMOTE or similar synthetic oversampling was not warranted at this ratio.

## 6. Interpretation, Risks & Monitoring Hooks

![Figure 5](figures/fig5_feature_importance.png)

***Figure 5.** What the model learned. (a) Permutation importance over feature blocks. (b) Logistic Regression coefficients, naming the individual terms inside those blocks.*

**What the model learned.** Permutation importance shows genre dominates decisively (0.172 mean ROC-AUC drop when shuffled), an order of magnitude above country (0.033) and synopsis text (0.019). Panel (b) names the drivers. Strongly mature: the synopsis words *drug* (+1.78) and *sex* (+1.28), and the genres stand-up comedy (+1.42), independent movies (+0.96), and horror (+0.84). Strongly non-mature: children & family movies (−3.78), kids' TV (−3.19), and faith & spirituality (−2.28). These are sensible and reassuring — the model has recovered the same signals a human policy analyst would use, rather than latching onto an artefact.

**Fairness risk — the significant finding.** Country of production carries substantial weight, and it is directional in a way that should concern anyone deploying this model. Titles from Pakistan (−1.72), India (−1.63), Taiwan (−1.07), and Malaysia (−1.07) are pushed *away* from a mature classification, while Spain (+0.80) is pushed towards one. The model has partly learned regional certification conventions rather than intrinsic content maturity. The practical consequence is that mature titles from those production markets are disproportionately likely to be false negatives — the exact error the system exists to prevent, concentrated on a specific group of countries. Before deployment, error rates must be audited per production market, and the country block should be treated as a candidate for removal if the accuracy it contributes cannot justify the disparity it introduces.

**Other limitations and assumptions.** The label itself is a proxy: certification bodies differ across jurisdictions, so identical content can carry different ratings, placing an irreducible ceiling on achievable accuracy. The training data is a single-platform snapshot, so the model reflects one catalogue's composition and one era's certification norms. The synopsis field is marketing copy, not a content description, and may systematically understate mature themes. Finally, at 62.8% precision the model is unfit for autonomous labelling; it is defensible only as a triage layer with a human decision-maker downstream.

**Acceptance criteria for deployment.** (1) Recall on the mature class ≥ 0.85 on a held-out sample, met at 0.864. (2) Precision ≥ 0.60, met at 0.628. (3) ROC-AUC ≥ 0.80, met at 0.849. (4) No production market showing a false-negative rate more than 1.5× the overall rate — **not yet assessed, and blocking**.

**Monitoring signals post-deployment.** Four hooks, in priority order: *(i)* **Input drift** — population stability index on genre and country distributions, monthly, alerting above 0.2, since acquisition mix shifts as the platform enters new markets (Gama et al., 2014). *(ii)* **Prediction drift** — the share of titles scored above threshold, tracked weekly; a sustained move away from the ~58% observed at the business threshold signals either genuine catalogue change or model decay. *(iii)* **Realised recall** — recomputed monthly against confirmed human ratings, with automatic rollback if it falls below 0.80 over a rolling quarter. *(iv)* **Subgroup recall** — the same recall calculation split by production market, reported monthly against the 1.5× disparity criterion above.

---

## References

Bansal, S. (2019). *Netflix movies and TV shows* [Data set]. Kaggle. https://www.kaggle.com/datasets/shivamb/netflix-shows

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys, 46*(4), 1–37. https://doi.org/10.1145/2523813

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 1–21. https://doi.org/10.1145/2382577.2382579

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
