"""Leakage-safe diabetes classification experiments for member8."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import make_scorer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, fbeta_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIG_DIR = ROOT / "figures"
SEED = 88
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"]
FEATURE_LABELS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                  "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
FLAG_NAMES = ["Insulin_zero_flag", "SkinThickness_zero_flag"]
ALL_FEATURE_NAMES = FEATURE_LABELS + FLAG_NAMES
MASK_ZERO = ["glucose", "blood_pressure", "bmi"]
TARGETS = {"0": 0, "negative": 0, "neg": 0, "no": 0, "false": 0,
           "1": 1, "positive": 1, "pos": 1, "yes": 1, "true": 1}
MISSING = {"", "?", "n/a", "na", "missing", "null", "none", "-999"}
PALETTE = sns.color_palette("rocket", 10)
CLASS_COLORS = {0: PALETTE[2], 1: PALETTE[7]}
ROCKET_MAP = LinearSegmentedColormap.from_list(
    "rocket_clean_diverging", [PALETTE[0], "#f5f3f2", PALETTE[-1]])


class Member8FeatureTransformer(BaseEstimator, TransformerMixin):
    """Add zero flags, mask selected zeros, and replace extreme ages."""

    def fit(self, x, y=None):
        frame = self._frame(x)
        valid_age = frame.loc[frame.age.between(18, 100), "age"].dropna()
        if valid_age.empty:
            raise ValueError("No valid training-fold ages are available.")
        self.train_age_median_ = float(valid_age.median())
        self.n_features_in_ = len(FEATURES)
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        return self

    @staticmethod
    def _frame(x):
        if isinstance(x, pd.DataFrame):
            return x.loc[:, FEATURES].copy()
        return pd.DataFrame(np.asarray(x), columns=FEATURES)

    def transform(self, x):
        check_is_fitted(self, "train_age_median_")
        frame = self._frame(x)
        frame["insulin_zero_flag"] = frame.insulin.eq(0).astype(float)
        frame["skin_thickness_zero_flag"] = (
            frame.skin_thickness.eq(0).astype(float))
        for column in MASK_ZERO:
            frame.loc[frame[column].eq(0), column] = np.nan
        invalid_age = ~frame.age.between(18, 100)
        frame.loc[invalid_age, "age"] = self.train_age_median_
        return frame[FEATURES + ["insulin_zero_flag",
                                 "skin_thickness_zero_flag"]]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ALL_FEATURE_NAMES, dtype=object)


def parse_cell(value, column):
    """Normalize numeric, target, unit, quote, and missing tokens."""
    if pd.isna(value):
        return np.nan
    if column == "outcome":
        token = str(value).strip().lower().strip('"').strip("'")
        if token in TARGETS:
            return TARGETS[token]
        try:
            return int(float(token))
        except ValueError as exc:
            raise ValueError(f"Unrecognized outcome token: {value!r}") from exc
    if not isinstance(value, str):
        try:
            number = float(value)
            return np.nan if number == -999 else number
        except (TypeError, ValueError):
            return np.nan
    token = value.strip().lower()
    if token in MISSING:
        return np.nan
    if token == "zero":
        return 0.0
    for unit in (" mg/dl", " mmhg", " kg/m2", " kg/m^2", " mu u/ml"):
        token = token.removesuffix(unit)
    token = token.strip().strip('"').strip("'").replace(",", ".")
    try:
        return float(token)
    except ValueError as exc:
        raise ValueError(f"Unrecognized numeric token {value!r} in {column}") from exc


def load_data():
    """Load and audit the source workbook, then remove exact duplicates."""
    raw = pd.read_excel(DATA_FILE, sheet_name="Data", header=1,
                        keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    raw.columns = FEATURES + ["outcome"]
    parsed = pd.DataFrame(index=raw.index)
    audit = {}
    for column in raw.columns:
        source = raw[column]
        values = source.map(lambda value: parse_cell(value, column))
        is_text = source.map(lambda value: isinstance(value, str))
        audit[column] = {
            "recovered_string_cells": int((is_text & values.notna()).sum()),
            "missing_tokens": int(values.isna().sum()),
        }
        parsed[column] = values
    duplicates = int(parsed.duplicated().sum())
    deduped = parsed.drop_duplicates().reset_index(drop=True)
    audit_summary = {
        "source_rows": int(len(parsed)),
        "exact_duplicates_removed": duplicates,
        "rows_after_deduplication": int(len(deduped)),
        "remaining_duplicates": int(deduped.duplicated().sum()),
        "recovered_string_total": int(sum(
            item["recovered_string_cells"] for item in audit.values())),
        "missing_token_total": int(sum(
            item["missing_tokens"] for item in audit.values())),
        "per_column": audit,
        "class_counts": {str(k): int(v) for k, v in
                          deduped.outcome.value_counts().sort_index().items()},
    }
    assert audit_summary["source_rows"] == 776
    assert duplicates == 8 and len(deduped) == 768
    assert audit_summary["remaining_duplicates"] == 0
    assert audit_summary["recovered_string_total"] == 722
    assert audit_summary["missing_token_total"] == 157
    assert audit_summary["class_counts"] == {"0": 500, "1": 268}
    return deduped, audit_summary


def descriptive_copy(x):
    """Mask only EDA copy: BP, glucose, BMI zeros and invalid ages."""
    data = x.copy()
    for column in MASK_ZERO:
        data[column] = data[column].replace(0, np.nan)
    data["age"] = data.age.where(data.age.between(18, 100))
    return data


def make_pipeline(model):
    """Create the train-fold-only feature and KNN imputation pipeline."""
    return Pipeline([
        ("features", Member8FeatureTransformer()),
        ("imputer", KNNImputer(n_neighbors=3, weights="uniform")),
        ("model", model),
    ])


def save_figure(fig, name):
    """Save a 300-DPI figure and close it cleanly."""
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def metric_suite(y_true, prediction, probability):
    """Calculate all required classification metrics."""
    return {
        "f2": float(fbeta_score(y_true, prediction, beta=2,
                                zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "precision": float(precision_score(y_true, prediction,
                                           zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true,
                                                             prediction)),
        "mcc": float(matthews_corrcoef(y_true, prediction)),
        "accuracy": float(accuracy_score(y_true, prediction)),
    }


def confusion_counts(y_true, prediction):
    """Return confusion counts with stable names."""
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def evaluate(model, x_train, y_train, x_test, y_test):
    """Fit a model and return train/test metrics and predictions."""
    model.fit(x_train, y_train)
    train_pred = model.predict(x_train)
    train_prob = model.predict_proba(x_train)[:, 1]
    test_pred = model.predict(x_test)
    test_prob = model.predict_proba(x_test)[:, 1]
    return {
        "train_metrics": metric_suite(y_train, train_pred, train_prob),
        "test_metrics": metric_suite(y_test, test_pred, test_prob),
        "confusion": confusion_counts(y_test, test_pred),
        "prediction": test_pred,
        "probability": test_prob,
        "fitted_model": model,
    }


def masked_error_profiles(x_test, y_test, prediction):
    """Summarize observed masked feature means by TN, FP, FN, and TP."""
    frame = x_test.copy()
    for column in MASK_ZERO:
        frame[column] = frame[column].replace(0, np.nan)
    frame["age"] = frame.age.where(frame.age.between(18, 100))
    prediction = pd.Series(np.asarray(prediction), index=y_test.index)
    definitions = {
        "tn": y_test.eq(0) & prediction.eq(0),
        "fp": y_test.eq(0) & prediction.eq(1),
        "fn": y_test.eq(1) & prediction.eq(0),
        "tp": y_test.eq(1) & prediction.eq(1),
    }
    output = {}
    for label, selector in definitions.items():
        section = frame.loc[selector, FEATURES]
        output[label] = {
            FEATURE_LABELS[index]: {
                "mean": (None if section[column].count() == 0 else
                         float(section[column].mean())),
                "observed_n": int(section[column].count()),
            }
            for index, column in enumerate(FEATURES)
        }
    return output


def split_partitions(data):
    """Create deterministic stratified 75/25 and 70/30 partitions."""
    x, y = data[FEATURES], data.outcome.astype(int)
    result = {}
    for name, test_size in (("75_25", .25), ("70_30", .30)):
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_size, random_state=SEED, stratify=y)
        result[name] = (x_train, x_test, y_train, y_test)
    return result


def plot_eda(data, partitions):
    """Save class balance, boxplots, correlation, and clinical scatter plots."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = data[FEATURES]
    y = data.outcome.astype(int)
    desc = descriptive_copy(x)
    cohorts = [("Overall", y)]
    for name, parts in partitions.items():
        x_train, x_test, y_train, y_test = parts
        pretty = name.replace("_", "/")
        cohorts.extend([(f"{pretty} train", y_train),
                        (f"{pretty} test", y_test)])
    labels = [f"{name} (n={len(target)})" for name, target in cohorts]
    negative = np.array([(target == 0).sum() for _, target in cohorts])
    positive = np.array([(target == 1).sum() for _, target in cohorts])
    fig, ax = plt.subplots(figsize=(12, 6.5))
    pos = np.arange(len(labels))
    bars0 = ax.barh(pos, negative, color=PALETTE[2], label="Non-diabetic")
    bars1 = ax.barh(pos, positive, left=negative, color=PALETTE[7],
                    label="Diabetic")
    for i, (n0, n1) in enumerate(zip(negative, positive)):
        total = n0 + n1
        ax.text(n0 / 2, i, f"{n0} ({n0 / total:.1%})", ha="center",
                va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(n0 + n1 / 2, i, f"{n1} ({n1 / total:.1%})", ha="center",
                va="center", color="white", fontsize=9, fontweight="bold")
    ax.set_yticks(pos, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Number of observations")
    ax.set_title("Class counts and percentages by cohort")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2,
              frameon=False)
    ax.set_xlim(0, max(negative + positive) * 1.08)
    fig.tight_layout(rect=(0, 0, 1, .93))
    save_figure(fig, "eda_class_balance")

    long = desc.assign(outcome=y).melt(
        id_vars="outcome", var_name="feature", value_name="value")
    long["outcome_label"] = long.outcome.map({0: "Non-diabetic",
                                               1: "Diabetic"})
    fig, axes = plt.subplots(2, 4, figsize=(17, 10))
    for ax, feature, label in zip(axes.flat, FEATURES, FEATURE_LABELS):
        sns.boxplot(data=long[long.feature.eq(feature)], x="outcome_label",
                    y="value", hue="outcome_label",
                    order=["Non-diabetic", "Diabetic"],
                    hue_order=["Non-diabetic", "Diabetic"],
                    palette={"Non-diabetic": PALETTE[2],
                             "Diabetic": PALETTE[7]}, width=.58,
                    showfliers=False, dodge=False, legend=False, ax=ax)
        ax.set_title(label)
        ax.set_xlabel("")
        ax.set_ylabel(label)
        ax.tick_params(axis="x", labelrotation=12)
    fig.tight_layout()
    save_figure(fig, "eda_feature_boxplots")

    corr = desc.assign(outcome=y).corr(method="pearson")
    display = {column: label for column, label in
               zip(FEATURES, FEATURE_LABELS)}
    display["outcome"] = "Outcome"
    corr = corr.rename(index=display, columns=display)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", center=0, vmin=-1, vmax=1,
                cmap=ROCKET_MAP, square=True, linewidths=.4, ax=ax)
    ax.set_title("Pearson correlation on masked descriptive copy")
    fig.tight_layout()
    save_figure(fig, "eda_pearson_heatmap")

    fig, ax = plt.subplots(figsize=(9, 7))
    for outcome, label in ((0, "Non-diabetic"), (1, "Diabetic")):
        subset = desc.loc[y.eq(outcome)]
        ax.scatter(subset.diabetes_pedigree, subset.age,
                   color=CLASS_COLORS[outcome], alpha=.62, s=26,
                   edgecolor="white", linewidth=.25, label=label)
    ax.set(xlabel="DiabetesPedigreeFunction", ylabel="Age",
           title="Diabetes pedigree function vs age")
    ax.legend(title="Outcome", frameon=True)
    fig.tight_layout()
    save_figure(fig, "eda_pedigree_age_scatter")


def rf_grid():
    """Return compact randomized-search distributions for RF."""
    return {
        "model__n_estimators": [100, 160, 220],
        "model__max_depth": [None, 6, 10, 14],
        "model__min_samples_split": [2, 5, 8],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", .8],
        "model__class_weight": [None, "balanced"],
    }


def xgb_grid():
    """Return compact randomized-search distributions for XGBoost."""
    return {
        "model__n_estimators": [100, 160, 220],
        "model__max_depth": [2, 3, 4],
        "model__learning_rate": [.03, .07, .12],
        "model__subsample": [.75, .9, 1.0],
        "model__colsample_bytree": [.75, .9, 1.0],
        "model__min_child_weight": [1, 3, 5],
        "model__reg_lambda": [1, 3, 7],
    }


def model_specs():
    """Create estimator baselines and candidate search spaces."""
    rf = RandomForestClassifier(random_state=SEED, n_jobs=1)
    xgb = XGBClassifier(
        random_state=SEED, n_jobs=1, eval_metric="logloss",
        objective="binary:logistic", tree_method="hist",
        verbosity=0, use_label_encoder=False)
    return {
        "rf": (rf, rf_grid()),
        "xgb": (xgb, xgb_grid()),
    }


def winning_cv(search):
    """Extract CV statistics only for the selected search candidate."""
    idx = int(search.best_index_)
    scores = [float(search.cv_results_[f"split{i}_test_score"][idx])
              for i in range(5)]
    return {
        "best_index": idx,
        "fold_scores": scores,
        "mean": float(search.cv_results_["mean_test_score"][idx]),
        "std": float(search.cv_results_["std_test_score"][idx]),
    }


def plot_confusion(y_true, prediction, name, model_key, split_name):
    """Draw and save a tuned model confusion matrix."""
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="rocket", cbar=False,
                square=True, xticklabels=["Non-diabetic", "Diabetic"],
                yticklabels=["Non-diabetic", "Diabetic"], ax=ax)
    ax.set(xlabel="Predicted outcome", ylabel="True outcome",
           title=f"{model_key.upper()} tuned confusion matrix ({split_name})")
    fig.tight_layout()
    save_figure(fig, f"confusion_{model_key}_{split_name}")


def feature_importances(model, model_key, split_name):
    """Export named importances and create its horizontal bar chart."""
    classifier = model.named_steps["model"]
    values = np.asarray(classifier.feature_importances_, dtype=float)
    ordered = sorted(zip(ALL_FEATURE_NAMES, values), key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(9, 6))
    names, importance = zip(*ordered)
    ax.barh(names, importance, color=PALETTE[6])
    ax.set(xlabel="Impurity-based importance",
           title=f"{model_key.upper()} feature importance ({split_name})")
    fig.tight_layout()
    save_figure(fig, f"importance_{model_key}_{split_name}")
    return {name: float(value) for name, value in
            sorted(zip(ALL_FEATURE_NAMES, values),
                   key=lambda item: item[1], reverse=True)}


def diagnostic_convergence(model_key, tuned_model, x_train, y_train,
                           split_name):
    """Plot train/validation convergence from an inner training holdout."""
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=.20, random_state=SEED,
        stratify=y_train)
    prep = Member8FeatureTransformer().fit(x_fit)
    # Fit the diagnostic imputer on the inner fitting partition only.
    imputer = KNNImputer(n_neighbors=3).fit(prep.transform(x_fit))
    fit_arr = imputer.transform(prep.transform(x_fit))
    val_arr = imputer.transform(prep.transform(x_val))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    if model_key == "rf":
        params = tuned_model.named_steps["model"].get_params()
        params["n_jobs"] = 1
        params["random_state"] = SEED
        model = RandomForestClassifier(**params).fit(fit_arr, y_fit)
        train_scores, val_scores, rounds = [], [], []
        trees = model.estimators_
        steps = sorted(set([min(20, len(trees)), min(50, len(trees)),
                            min(100, len(trees)), len(trees)]))
        for count in steps:
            train_probability = np.mean(
                [tree.predict_proba(fit_arr)[:, 1] for tree in trees[:count]],
                axis=0)
            val_probability = np.mean(
                [tree.predict_proba(val_arr)[:, 1] for tree in trees[:count]],
                axis=0)
            train_pred = (train_probability >= .5).astype(int)
            val_pred = (val_probability >= .5).astype(int)
            train_scores.append(fbeta_score(y_fit, train_pred, beta=2,
                                            zero_division=0))
            val_scores.append(fbeta_score(y_val, val_pred, beta=2,
                                          zero_division=0))
            rounds.append(count)
        ax.plot(rounds, train_scores, marker="o", label="Training F2")
        ax.plot(rounds, val_scores, marker="o", label="Inner validation F2")
        ax.set(xlabel="Number of trees", ylabel="F2 score",
               title=f"RF convergence ({split_name})")
    else:
        params = tuned_model.named_steps["model"].get_params()
        params["n_jobs"] = 1
        params["random_state"] = SEED
        model = XGBClassifier(**params)
        model.fit(fit_arr, y_fit, eval_set=[(fit_arr, y_fit),
                                           (val_arr, y_val)],
                  verbose=False)
        history = model.evals_result()
        train_loss = history["validation_0"]["logloss"]
        val_loss = history["validation_1"]["logloss"]
        rounds = np.arange(1, len(train_loss) + 1)
        ax.plot(rounds, train_loss, label="Training log-loss")
        ax.plot(rounds, val_loss, label="Inner validation log-loss")
        ax.set(xlabel="Boosting round", ylabel="Log-loss",
               title=f"XGBoost convergence ({split_name})")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    save_figure(fig, f"convergence_{model_key}_{split_name}")


def run_experiments(data, audit):
    """Fit baseline and tuned RF/XGB models on both split designs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = {"data_audit": audit, "splits": {}}
    split_data = split_partitions(data)
    plot_eda(data, split_data)
    specs = model_specs()
    for split_name, (x_train, x_test, y_train, y_test) in split_data.items():
        split_result = {
            "train_shape": list(x_train.shape), "test_shape": list(x_test.shape),
            "train_class_counts": {str(k): int(v) for k, v in
                                    y_train.value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in
                                   y_test.value_counts().sort_index().items()},
            "models": {},
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for model_key, (estimator, grid) in specs.items():
            baseline = make_pipeline(clone(estimator))
            base_eval = evaluate(baseline, x_train, y_train, x_test, y_test)
            baseline_cv_scores = cross_val_score(
                make_pipeline(clone(estimator)), x_train, y_train,
                scoring=make_scorer(fbeta_score, beta=2,
                                    zero_division=0), cv=cv, n_jobs=1)
            baseline_entry = {
                "hyperparameters": baseline.named_steps["model"].get_params(),
                "train_metrics": base_eval["train_metrics"],
                "test_metrics": base_eval["test_metrics"],
                "cv": {
                    "fold_scores": baseline_cv_scores.tolist(),
                    "mean_f2": float(baseline_cv_scores.mean()),
                    "std_f2": float(baseline_cv_scores.std()),
                },
                "confusion": base_eval["confusion"],
                "error_profiles": masked_error_profiles(
                    x_test, y_test, base_eval["prediction"]),
            }
            search = RandomizedSearchCV(
                estimator=make_pipeline(clone(estimator)), param_distributions=grid,
                n_iter=25,
                scoring=make_scorer(fbeta_score, beta=2, zero_division=0),
                cv=cv, random_state=SEED, n_jobs=1, refit=True,
                return_train_score=True, verbose=0)
            search.fit(x_train, y_train)
            tuned = search.best_estimator_
            tuned_pred = tuned.predict(x_test)
            tuned_prob = tuned.predict_proba(x_test)[:, 1]
            test_metrics = metric_suite(y_test, tuned_pred, tuned_prob)
            train_pred = tuned.predict(x_train)
            train_prob = tuned.predict_proba(x_train)[:, 1]
            train_metrics = metric_suite(y_train, train_pred, train_prob)
            cv_stats = winning_cv(search)
            cv_stats["cv_to_test_f2_gap"] = (
                cv_stats["mean"] - test_metrics["f2"])
            tuned_entry = {
                "best_hyperparameters": search.best_params_,
                "cv": cv_stats,
                "refit_train_metrics": train_metrics,
                "test_metrics": test_metrics,
                "confusion": confusion_counts(y_test, tuned_pred),
                "error_profiles": masked_error_profiles(
                    x_test, y_test, tuned_pred),
                "feature_importances": feature_importances(
                    tuned, model_key, split_name),
            }
            split_result["models"][model_key] = {
                "baseline": baseline_entry,
                "tuned": tuned_entry,
            }
            if model_key == "xgb":
                plot_confusion(y_test, tuned_pred, "", model_key, split_name)
            else:
                plot_confusion(y_test, tuned_pred, "", model_key, split_name)
            diagnostic_convergence(model_key, tuned, x_train, y_train,
                                  split_name)
            print(split_name, model_key, "tuned", test_metrics)
            del base_eval
        output["splits"][split_name] = split_result
    return output


def serializable(obj):
    """Convert numpy scalars and estimator parameters to JSON values."""
    if isinstance(obj, dict):
        return {str(key): serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serializable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    return str(obj)


def main():
    """Run the full analysis and save its JSON report."""
    warnings.filterwarnings("ignore", category=UserWarning,
                            module="xgboost")
    warnings.filterwarnings(
        "ignore", message=".*encountered in matmul",
        category=RuntimeWarning, module="sklearn.utils.extmath")
    data, audit = load_data()
    summary = run_experiments(data, audit)
    (ROOT / "results_summary.json").write_text(
        json.dumps(serializable(summary), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
