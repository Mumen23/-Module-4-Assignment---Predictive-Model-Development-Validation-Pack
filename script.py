"""
Module 4 Assignment: Predictive Model Development & Validation Pack
Predicting mature content ratings for Netflix catalogue titles.

Business task: at ingestion time, flag whether an incoming title is likely to be
mature-rated (TV-MA / R / NC-17) so the manual age-rating review queue can be
triaged. False negatives (mature content released as family-safe) carry the
higher business cost, so the mature class is the positive class and recall is
the primary metric.

Dataset: netflix_shows_movies.csv - the cleaned Netflix catalogue extract
prepared in the earlier data exploration module.

Run:
    python script.py

Outputs: console metrics report + five figures written to figures/
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET_RECALL = 0.85  # business acceptance floor for the mature class

MATURE_RATINGS = {"TV-MA", "R", "NC-17"}
UNRELIABLE_RATINGS = {"NR", "UR"}  # label not trustworthy - excluded, not imputed

plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})


# ---------------------------------------------------------------------------
# 1. Load and define the target
# ---------------------------------------------------------------------------

def load_and_label(path="netflix_shows_movies.csv"):
    df = pd.read_csv(path)
    n_raw = len(df)

    # Drop rows whose label is missing or genuinely unknown. Imputing a
    # maturity rating would manufacture the very thing we are predicting.
    df = df[df["rating"].notna()]
    df = df[~df["rating"].isin(UNRELIABLE_RATINGS)]

    df["is_mature"] = df["rating"].isin(MATURE_RATINGS).astype(int)

    print(f"Raw rows                     : {n_raw}")
    print(f"Rows after label cleaning    : {len(df)}  "
          f"(dropped {n_raw - len(df)}: missing/NR/UR)")
    print(f"Mature (positive) prevalence : {df['is_mature'].mean():.3f}")
    return df


# ---------------------------------------------------------------------------
# 2. Feature preparation
#
# Every transform below is ROW-WISE and deterministic: it reads only the fields
# of the row it is transforming and fits no statistic across rows. Applying it
# before the split therefore cannot leak. Every transform that DOES learn from
# data (imputation medians, scaler means, vectoriser vocabularies) lives inside
# the sklearn Pipeline and is fitted on training folds only.
# ---------------------------------------------------------------------------

def _tokenise(value):
    """'Children & Family Movies, Comedies' -> 'children_family_movies comedies'"""
    if pd.isna(value):
        return "unknown"
    parts = []
    for item in str(value).split(","):
        token = "".join(ch if ch.isalnum() else "_" for ch in item.strip().lower())
        token = "_".join(t for t in token.split("_") if t)
        if token:
            parts.append(token)
    return " ".join(parts) if parts else "unknown"


def _parse_duration(row):
    """Movies are stored as '90 min', TV shows as '1 Season'. These are
    different units and must not share a column."""
    text = str(row["duration"]).lower()
    number = "".join(ch for ch in text if ch.isdigit())
    value = int(number) if number else np.nan
    if "season" in text:
        return pd.Series({"runtime_min": np.nan, "n_seasons": value})
    return pd.Series({"runtime_min": value, "n_seasons": np.nan})


def build_features(df):
    X = pd.DataFrame(index=df.index)

    # --- structural
    X["is_movie"] = (df["type"] == "Movie").astype(int)
    X["release_year"] = df["release_year"]

    # --- duration, split by unit
    X[["runtime_min", "n_seasons"]] = df.apply(_parse_duration, axis=1)

    # --- catalogue timing (derived features)
    added = pd.to_datetime(df["date_added"], format="mixed", errors="coerce")
    X["year_added"] = added.dt.year
    X["month_added"] = added.dt.month
    X["catalogue_lag_years"] = X["year_added"] - df["release_year"]

    # --- credits completeness
    X["has_director"] = df["director"].notna().astype(int)
    X["cast_size"] = df["cast"].fillna("").apply(
        lambda s: len([c for c in s.split(",") if c.strip()]))

    # --- description shape
    desc = df["description"].fillna("")
    X["desc_char_len"] = desc.str.len()
    X["desc_word_count"] = desc.str.split().apply(len)

    # --- text-ish columns for fitted vectorisers downstream
    X["genres"] = df["listed_in"].apply(_tokenise)
    X["countries"] = df["country"].apply(_tokenise)
    X["description"] = desc

    return X


NUMERIC = ["is_movie", "release_year", "runtime_min", "n_seasons", "year_added",
           "month_added", "catalogue_lag_years", "has_director", "cast_size",
           "desc_char_len", "desc_word_count"]


def make_preprocessor():
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("genre", CountVectorizer(token_pattern=r"\S+", binary=True, min_df=5), "genres"),
        ("country", CountVectorizer(token_pattern=r"\S+", binary=True, min_df=10), "countries"),
        ("desc", TfidfVectorizer(max_features=300, stop_words="english",
                                 ngram_range=(1, 2), min_df=5, sublinear_tf=True),
         "description"),
    ], remainder="drop", sparse_threshold=0.3)


# ---------------------------------------------------------------------------
# 3. Candidate models
# ---------------------------------------------------------------------------

def densify():
    return FunctionTransformer(
        lambda x: x.toarray() if hasattr(x, "toarray") else x, accept_sparse=True)


def candidate_models():
    return {
        "Logistic Regression": (
            Pipeline([("prep", make_preprocessor()),
                      ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
            {"clf__C": [0.1, 0.5, 1.0, 3.0],
             "clf__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            Pipeline([("prep", make_preprocessor()),
                      ("clf", RandomForestClassifier(n_estimators=400, n_jobs=-1,
                                                     random_state=RANDOM_STATE))]),
            {"clf__max_depth": [None, 20],
             "clf__min_samples_leaf": [1, 3],
             "clf__max_features": ["sqrt", 0.1],
             "clf__class_weight": [None, "balanced"]},
        ),
        "Gradient Boosting": (
            Pipeline([("prep", make_preprocessor()),
                      ("dense", densify()),
                      ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE))]),
            {"clf__learning_rate": [0.05, 0.1],
             "clf__max_leaf_nodes": [31, 63],
             "clf__min_samples_leaf": [20, 40],
             "clf__max_iter": [300]},
        ),
    }


# ---------------------------------------------------------------------------
# 4. Metrics helpers
# ---------------------------------------------------------------------------

def top_coefficients(lr_pipeline, n=12):
    """Term-level view of what the model learned. Permutation importance scores
    whole column blocks ('genres'); the linear model's coefficients name the
    individual genre/country/description tokens inside them."""
    prep = lr_pipeline.named_steps["prep"]
    names = []
    for block, trans, cols in prep.transformers_:
        if block == "num":
            base = list(NUMERIC)
            indicator = trans.named_steps["impute"].indicator_
            if indicator is not None:
                base += [f"{NUMERIC[i]}_was_missing" for i in indicator.features_]
            names += base
        else:
            names += [f"{block}:{f}" for f in trans.get_feature_names_out()]
    coefs = lr_pipeline.named_steps["clf"].coef_[0]
    s = pd.Series(coefs, index=names).sort_values()
    return pd.concat([s.tail(n).iloc[::-1], s.head(n)])


def score_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
    }


def threshold_for_recall(y_true, proba, target):
    """Lowest-cost threshold that still meets the recall floor: among all
    thresholds achieving >= target recall, take the one with best precision."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    prec, rec = prec[:-1], rec[:-1]
    ok = rec >= target
    if not ok.any():
        return 0.5
    return float(thr[ok][np.argmax(prec[ok])])


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 72)
    print("MODULE 4 - PREDICTIVE MODEL DEVELOPMENT & VALIDATION")
    print("=" * 72)

    print("\n[1] DATA & TARGET\n" + "-" * 72)
    df = load_and_label()
    X = build_features(df)
    y = df["is_mature"].values
    print(f"Feature frame                : {X.shape[0]} rows x {X.shape[1]} raw columns")

    # ---- split -----------------------------------------------------------
    print("\n[2] TRAIN/TEST PROTOCOL\n" + "-" * 72)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    print(f"Train : {len(X_train)} rows  (mature {y_train.mean():.3f})")
    print(f"Test  : {len(X_test)} rows  (mature {y_test.mean():.3f})")
    print(f"Tuning: {CV_FOLDS}-fold stratified CV on the training set only")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # ---- baseline --------------------------------------------------------
    print("\n[3] BASELINE\n" + "-" * 72)
    baseline = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    baseline.fit(X_train, y_train)
    base_proba = baseline.predict_proba(X_test)[:, 1]
    base_pred = baseline.predict(X_test)
    baseline_scores = {
        "accuracy": round(accuracy_score(y_test, base_pred), 4),
        "precision": round(precision_score(y_test, base_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, base_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, base_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, base_proba), 4),
    }
    print(f"Majority-class baseline      : {baseline_scores}")

    # ---- model development ----------------------------------------------
    print("\n[4] MODEL DEVELOPMENT (grid search, scoring = ROC-AUC)\n" + "-" * 72)
    fitted, cv_table = {}, []
    for name, (pipe, grid) in candidate_models().items():
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv,
                              n_jobs=-1, refit=True)
        search.fit(X_train, y_train)
        fitted[name] = search
        best_idx = search.best_index_
        cv_table.append({
            "model": name,
            "cv_roc_auc": round(search.best_score_, 4),
            "cv_std": round(search.cv_results_["std_test_score"][best_idx], 4),
            "n_candidates": len(search.cv_results_["params"]),
            "best_params": {k.replace("clf__", ""): v
                            for k, v in search.best_params_.items()},
        })
        print(f"{name:<20} CV ROC-AUC = {search.best_score_:.4f} "
              f"(+/- {search.cv_results_['std_test_score'][best_idx]:.4f})  "
              f"best = {cv_table[-1]['best_params']}")

    champion = max(cv_table, key=lambda r: r["cv_roc_auc"])["model"]
    print(f"\nChampion by CV ROC-AUC       : {champion}")

    # ---- hold-out evaluation --------------------------------------------
    print("\n[5] HOLD-OUT EVALUATION\n" + "-" * 72)
    holdout, probas = {}, {}
    for name, search in fitted.items():
        proba = search.best_estimator_.predict_proba(X_test)[:, 1]
        probas[name] = proba
        holdout[name] = score_at(y_test, proba, 0.5)
        print(f"{name:<20} {holdout[name]}")

    champ_proba = probas[champion]

    # business threshold chosen on TRAIN via cross-validated predictions,
    # never on the test set
    from sklearn.model_selection import cross_val_predict
    train_proba = cross_val_predict(fitted[champion].best_estimator_, X_train,
                                    y_train, cv=cv, method="predict_proba",
                                    n_jobs=-1)[:, 1]
    business_threshold = threshold_for_recall(y_train, train_proba, TARGET_RECALL)
    business_scores = score_at(y_test, champ_proba, business_threshold)
    print(f"\nBusiness threshold (recall >= {TARGET_RECALL}, chosen on train CV): "
          f"{business_threshold:.4f}")
    print(f"{champion} @ business threshold: {business_scores}")

    cm_default = confusion_matrix(y_test, (champ_proba >= 0.5).astype(int))
    cm_business = confusion_matrix(y_test, (champ_proba >= business_threshold).astype(int))
    print(f"\nConfusion matrix @0.50      : TN={cm_default[0,0]} FP={cm_default[0,1]} "
          f"FN={cm_default[1,0]} TP={cm_default[1,1]}")
    print(f"Confusion matrix @business  : TN={cm_business[0,0]} FP={cm_business[0,1]} "
          f"FN={cm_business[1,0]} TP={cm_business[1,1]}")

    # ---- interpretation --------------------------------------------------
    print("\n[6] INTERPRETATION - permutation importance (top 15)\n" + "-" * 72)
    perm = permutation_importance(fitted[champion].best_estimator_, X_test, y_test,
                                  n_repeats=10, random_state=RANDOM_STATE,
                                  scoring="roc_auc", n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_test.columns,
                         "importance": perm.importances_mean,
                         "std": perm.importances_std})
           .sort_values("importance", ascending=False))
    print(imp.head(15).to_string(index=False))

    coefs = top_coefficients(fitted["Logistic Regression"].best_estimator_)
    print("\nTerm-level drivers (Logistic Regression coefficients, log-odds):")
    print(coefs.to_string())

    # ---- figures ---------------------------------------------------------
    print("\n[7] FIGURES\n" + "-" * 72)
    make_figures(df, y_test, probas, champion, champ_proba, cm_business,
                 cv_table, baseline_scores, imp, business_threshold, coefs)

    # ---- persist results -------------------------------------------------
    results = {
        "n_rows_modelled": int(len(df)),
        "positive_prevalence": round(float(df["is_mature"].mean()), 4),
        "split": {"train": int(len(X_train)), "test": int(len(X_test)),
                  "cv_folds": CV_FOLDS},
        "baseline": baseline_scores,
        "cv_results": cv_table,
        "holdout_at_0.5": holdout,
        "champion": champion,
        "business_threshold": round(business_threshold, 4),
        "champion_at_business_threshold": business_scores,
        "confusion_matrix_default": cm_default.tolist(),
        "confusion_matrix_business": cm_business.tolist(),
        "top_features": imp.head(15).to_dict(orient="records"),
    }
    with open("results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    print("Saved results.json")
    print("\nDone.")


def make_figures(df, y_test, probas, champion, champ_proba, cm, cv_table,
                 baseline_scores, imp, business_threshold, coefs):
    # Figure 1 - target distribution
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    counts = df["is_mature"].value_counts().sort_index()
    axes[0].bar(["Not mature", "Mature"], counts.values,
                color=["#7a9cc6", "#c65f5f"])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 40, f"{v}\n({v/len(df):.1%})", ha="center", fontsize=8)
    axes[0].set_ylabel("Titles")
    axes[0].set_title("(a) Target class balance")
    axes[0].set_ylim(0, counts.max() * 1.22)

    order = df["rating"].value_counts().index
    colors = ["#c65f5f" if r in MATURE_RATINGS else "#7a9cc6" for r in order]
    axes[1].barh(range(len(order)), df["rating"].value_counts().values, color=colors)
    axes[1].set_yticks(range(len(order)))
    axes[1].set_yticklabels(order, fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Titles")
    axes[1].set_title("(b) Source ratings (red = mature)")
    fig.tight_layout()
    fig.savefig("figures/fig1_target_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2 - model comparison vs baseline
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    names = [r["model"] for r in cv_table]
    scores = [r["cv_roc_auc"] for r in cv_table]
    errs = [r["cv_std"] for r in cv_table]
    bars = ax.bar(names, scores, yerr=errs, capsize=4,
                  color=["#c65f5f" if n == champion else "#7a9cc6" for n in names])
    ax.axhline(0.5, ls="--", c="grey", lw=1)
    ax.text(len(names) - 0.4, 0.512, "majority-class baseline (0.500)",
            fontsize=7, color="grey", ha="right")
    for b, s in zip(bars, scores):
        ax.text(b.get_x() + b.get_width() / 2, s + 0.012, f"{s:.4f}",
                ha="center", fontsize=8)
    ax.set_ylabel("Cross-validated ROC-AUC")
    ax.set_ylim(0.45, max(scores) + 0.06)
    ax.set_title(f"5-fold CV ROC-AUC on training set (champion: {champion})")
    fig.tight_layout()
    fig.savefig("figures/fig2_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3 - ROC curves
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, lw=2 if name == champion else 1.2,
                label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
    ax.plot([0, 1], [0, 1], "--", c="grey", lw=1, label="Baseline (AUC=0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves on hold-out test set")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig("figures/fig3_roc_curves.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4 - confusion matrix at business threshold
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center",
                    fontsize=9, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Predicted\nnot mature", "Predicted\nmature"])
    ax.set_yticks([0, 1], ["Actually\nnot mature", "Actually\nmature"])
    ax.set_title(f"{champion} @ threshold {business_threshold:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/fig4_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5 - importance: block level (a) and term level (b)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    top = imp.head(12).iloc[::-1]
    axes[0].barh(top["feature"], top["importance"], xerr=top["std"],
                 color="#7a9cc6", capsize=2)
    axes[0].set_xlabel("Mean drop in ROC-AUC when shuffled")
    axes[0].set_title(f"(a) Permutation importance - {champion}", fontsize=9)

    c = coefs.iloc[::-1]
    axes[1].barh(range(len(c)), c.values,
                 color=["#c65f5f" if v > 0 else "#7a9cc6" for v in c.values])
    axes[1].set_yticks(range(len(c)))
    axes[1].set_yticklabels([n.replace("genre:", "genre: ").replace("desc:", "word: ")
                             .replace("country:", "country: ") for n in c.index],
                            fontsize=7)
    axes[1].axvline(0, c="black", lw=0.8)
    axes[1].set_xlabel("Coefficient (log-odds of mature)")
    axes[1].set_title("(b) Term-level drivers - Logistic Regression\n"
                      "red = pushes towards mature, blue = away", fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/fig5_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    print("Wrote figures/fig1..fig5")


if __name__ == "__main__":
    main()
