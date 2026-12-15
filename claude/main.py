"""F2-focused diabetes screening: Random Forest vs XGBoost with KNN(k=3).

Workflow
--------
* ``Workbook``: parse the ``Data`` sheet, rescue 722 text cells (396
  feature + 326 outcome in 10 spellings), convert 157 missing markers
  to NaN, then drop the 8 exact duplicates (776 -> 768).
* ``Charts``: four ``rocket`` EDA figures from a separate descriptive
  copy that is never modelled.
* ``Experiment``: stratified 75/25 and 70/30 splits (seed 88). Inside a
  ``Pipeline`` fitted on training rows or CV training folds only:
  ``ZeroFlagAgeFixer -> KNNImputer(3) -> classifier``. Insulin and
  SkinThickness zeros stay as values and gain 0/1 flags; Glucose,
  BloodPressure and BMI zeros become NaN; impossible ages take the
  training median of valid ages.
* ``RandomizedSearchCV`` (25 draws, 5-fold stratified) maximises F2.

Run ``python3 main.py``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

SEED = 88
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIGURES = ROOT / "figures"
SUMMARY = ROOT / "results_summary.json"
SPLITS = {"75/25": 0.25, "70/30": 0.30}
N_FOLDS = 5
N_ITER = 25
K_NEIGHBOURS = 3
INNER_SHARE = 0.20
DPI = 300

COLUMNS = {
    "Pregnancies": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "BloodPressure",
    "SKIN_THICKNESS": "SkinThickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
    "Age": "Age",
    "Outcome / Target": "Outcome",
}
TARGET = "Outcome"
FEATURES = [c for c in COLUMNS.values() if c != TARGET]
NAN_ZERO = ["Glucose", "BloodPressure", "BMI"]
FLAG_ZERO = ["Insulin", "SkinThickness"]
VALID_AGE = (18.0, 100.0)
NA_TOKENS = {"?", "n/a", "na", "null", "none", "missing", "-999", ""}
LABEL_WORDS = {
    "1": 1,
    "yes": 1,
    "pos": 1,
    "positive": 1,
    "true": 1,
    "0": 0,
    "no": 0,
    "neg": 0,
    "negative": 0,
    "false": 0,
}
ROCKET = sns.color_palette("rocket", 8)
C0, C1 = ROCKET[5], ROCKET[1]  # salmon for 0, deep plum for 1

F2 = make_scorer(fbeta_score, beta=2)
CV_SCORES = {
    "f2": F2,
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "f1": "f1",
}
METRIC_ORDER = (
    "f2",
    "pr_auc",
    "roc_auc",
    "recall",
    "precision",
    "f1",
    "balanced_accuracy",
    "mcc",
    "accuracy",
)
SPACES: dict[str, dict[str, Any]] = {
    "RandomForest": {
        "clf__n_estimators": randint(200, 601),
        "clf__max_depth": [3, 5, 7, 9, None],
        "clf__min_samples_split": randint(2, 13),
        "clf__min_samples_leaf": randint(1, 9),
        "clf__max_features": ["sqrt", "log2", 0.6],
        "clf__class_weight": [None, "balanced", "balanced_subsample"],
    },
    "XGBoost": {
        "clf__n_estimators": randint(150, 501),
        "clf__max_depth": randint(2, 7),
        "clf__learning_rate": loguniform(0.01, 0.3),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__min_child_weight": randint(1, 8),
        "clf__reg_lambda": loguniform(0.5, 10),
        "clf__scale_pos_weight": uniform(1.0, 2.0),
    },
}

BLAS_NOTE = (
    "On macOS Accelerate BLAS, KNNImputer's matmul-based NaN-Euclidean "
    "distances can raise spurious divide/overflow/invalid RuntimeWarnings "
    "from sklearn.utils.extmath even though every result is finite. "
    "check_knn_distances() compares those distances with a brute-force "
    "loop on the first training set before the narrow filter is applied."
)


def r4(x: float) -> float:
    return round(float(x), 4)


def plain(v: Any) -> Any:
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return r4(v)
    return v


def counts(y: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in y.value_counts().sort_index().items()}


# ---------------------------------------------------------------------------
# Workbook
# ---------------------------------------------------------------------------
class Workbook:
    """Recovers the sheet into a numeric, deduplicated frame."""

    def __init__(self, path: Path = DATA_FILE):
        self.path = path
        self.log: dict[str, Any] = {}

    @staticmethod
    def _is_num(cell: object) -> bool:
        return isinstance(cell, (int, float)) and not isinstance(cell, bool)

    def _feature(self, col: pd.Series) -> pd.Series:
        num = col.map(self._is_num)
        text = col[~num].astype(str).str.strip()
        token = text.str.lower().isin(NA_TOKENS)
        fixed = pd.to_numeric(
            text[~token]
            .str.strip("\"'")
            .str.replace(r"\s*(mg/dl|mmhg|kg/m2)$", "", case=False, regex=True)
            .str.replace(",", ".", regex=False)
            .str.replace(r"^zero$", "0", case=False, regex=True),
            errors="raise",
        )
        out = pd.Series(np.nan, index=col.index, name=col.name)
        out[num] = col[num].astype(float)
        out[fixed.index] = fixed
        sentinel = out.eq(-999)
        out[sentinel] = np.nan
        self.log[col.name] = {
            "recovered_text_cells": len(fixed),
            "missing_markers": int(token.sum() + sentinel.sum()),
        }
        return out

    def _label(self, col: pd.Series) -> pd.Series:
        num = col.map(self._is_num)
        words = col[~num].astype(str).str.strip().str.lower()
        bad = sorted(set(words) - set(LABEL_WORDS))
        if bad:
            raise ValueError(f"unmapped outcome text: {bad}")
        out = pd.Series(0, index=col.index, dtype=int, name=col.name)
        out[num] = col[num].astype(int)
        out[words.index] = words.map(LABEL_WORDS).astype(int)
        spell = col[~num].map(repr).value_counts()
        self.log[col.name] = {
            "recovered_text_cells": len(words),
            "missing_markers": 0,
            "spellings": {k: int(v) for k, v in sorted(spell.items())},
        }
        return out

    def load(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        raw = pd.read_excel(
            self.path,
            sheet_name="Data",
            header=1,
            dtype=object,
            keep_default_na=False,
        )
        raw.columns = [str(c).strip() for c in raw.columns]
        lost = set(COLUMNS) - set(raw.columns)
        if lost:
            raise KeyError(f"headers not found: {sorted(lost)}")
        raw = raw.rename(columns=COLUMNS)[list(COLUMNS.values())]
        parsed = pd.DataFrame(
            {c: self._feature(raw[c]) for c in FEATURES}
            | {TARGET: self._label(raw[TARGET])}
        )
        data = parsed.drop_duplicates().reset_index(drop=True)
        left = int(data.duplicated().sum())
        assert left == 0, "duplicates remain after drop"
        feat = sum(self.log[c]["recovered_text_cells"] for c in FEATURES)
        tgt = self.log[TARGET]["recovered_text_cells"]
        ages = data["Age"].dropna()
        report = {
            "per_column": self.log,
            "recovered_feature_cells": feat,
            "recovered_target_cells": tgt,
            "recovered_total_cells": feat + tgt,
            "missing_markers_total": sum(
                v["missing_markers"] for v in self.log.values()
            ),
            "target_spellings": len(self.log[TARGET]["spellings"]),
            "deduplication": {
                "rows_before": len(parsed),
                "rows_after": len(data),
                "removed": len(parsed) - len(data),
                "remaining": left,
            },
            "class_counts": counts(data[TARGET]),
            "positive_rate": r4(data[TARGET].mean()),
            "zeros_768": {
                c: int(data[c].eq(0).sum()) for c in NAN_ZERO + FLAG_ZERO
            },
            "missing_after_parse_768": {
                c: int(data[c].isna().sum()) for c in FEATURES
            },
            "impossible_ages": sorted(
                float(a) for a in ages[~ages.between(*VALID_AGE)]
            ),
        }
        return data, report


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
class ZeroFlagAgeFixer(TransformerMixin, BaseEstimator):
    """Zero flags for Insulin/Skin, NaN for other zeros, age repair.

    ``fit`` learns ``train_age_median_`` from valid (18-100) training
    ages only. ``transform`` adds ``Insulin_zero_flag`` and
    ``SkinThickness_zero_flag`` while keeping the raw zeros, sets
    Glucose/BloodPressure/BMI zeros to NaN, and replaces ages outside
    18-100 with the learnt median.
    """

    def __init__(
        self,
        nan_zero=tuple(NAN_ZERO),
        flag_zero=tuple(FLAG_ZERO),
        valid_age=VALID_AGE,
    ):
        self.nan_zero = nan_zero
        self.flag_zero = flag_zero
        self.valid_age = valid_age

    def fit(self, X: pd.DataFrame, y=None) -> ZeroFlagAgeFixer:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        age = X["Age"]
        self.train_age_median_ = float(
            age[age.between(*self.valid_age)].median()
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        for c in self.flag_zero:
            out[f"{c}_zero_flag"] = out[c].eq(0).astype(float)
        cols = list(self.nan_zero)
        out[cols] = out[cols].mask(out[cols].eq(0))
        bad_age = out["Age"].notna() & ~out["Age"].between(*self.valid_age)
        out.loc[bad_age, "Age"] = self.train_age_median_
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        flags = [f"{c}_zero_flag" for c in self.flag_zero]
        return np.asarray(list(self.feature_names_in_) + flags, dtype=object)


def pipeline(estimator: BaseEstimator) -> Pipeline:
    return Pipeline(
        [
            ("fix", ZeroFlagAgeFixer()),
            ("knn", KNNImputer(n_neighbors=K_NEIGHBOURS)),
            ("clf", estimator),
        ]
    ).set_output(transform="pandas")


def check_knn_distances(X: pd.DataFrame) -> dict[str, Any]:
    """Brute-force NaN-Euclidean distances vs sklearn's matmul version.

    Runs with all warnings recorded so the BLAS messages can be counted
    and shown to be spurious before the filter is installed.
    """
    from sklearn.metrics.pairwise import nan_euclidean_distances

    A = ZeroFlagAgeFixer().fit(X).transform(X).to_numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fast = nan_euclidean_distances(A, A)
    n = A.shape[1]
    brute = np.empty_like(fast)
    for i in range(len(A)):
        diff = A - A[i]
        both = ~np.isnan(diff)
        present = both.sum(axis=1)
        sq = np.where(both, diff, 0.0) ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            brute[i] = np.sqrt(sq.sum(axis=1) * n / present)
    finite = np.isfinite(brute)
    diff = np.abs(fast[finite] - brute[finite])
    matmul = [w for w in caught if "matmul" in str(w.message)]
    return {
        "rows_checked": len(A),
        "matmul_warnings_seen": len(matmul),
        "all_fast_finite_where_brute_finite": bool(
            np.isfinite(fast[finite]).all()
        ),
        "max_abs_difference": float(f"{diff.max():.3e}"),
        "note": BLAS_NOTE,
    }


def quiet_blas() -> None:
    warnings.filterwarnings(
        "ignore",
        message=r".*encountered in matmul",
        category=RuntimeWarning,
        module=r"sklearn\.utils\.extmath",
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def scores(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    pred = pipe.predict(X)
    prob = pipe.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    vals = {
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "pr_auc": average_precision_score(y, prob),
        "roc_auc": roc_auc_score(y, prob),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "accuracy": accuracy_score(y, pred),
    }
    out: dict[str, Any] = {k: r4(vals[k]) for k in METRIC_ORDER}
    out["confusion"] = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return out


def cv_gap(cv: dict[str, float], test: dict[str, Any]) -> dict[str, float]:
    return {k: r4(cv[k] - test[k]) for k in CV_SCORES}


def describe(space: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in space.items():
        name = k.removeprefix("clf__")
        if isinstance(v, list):
            out[name] = v
        else:
            args = ", ".join(f"{a:g}" for a in v.args)
            out[name] = f"{v.dist.name}({args})"
    return out


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
class Experiment:
    """One outer split: default and tuned RF/XGBoost."""

    def __init__(self, data: pd.DataFrame, label: str, share: float):
        self.label = label
        X, y = data[FEATURES], data[TARGET]
        (self.X_train, self.X_test, self.y_train, self.y_test) = (
            train_test_split(
                X, y, test_size=share, stratify=y, random_state=SEED
            )
        )
        self.cv = StratifiedKFold(
            n_splits=N_FOLDS, shuffle=True, random_state=SEED
        )
        self.tuned: dict[str, Pipeline] = {}
        self.models: dict[str, Any] = {}

    def overlap(self) -> int:
        seen = set(map(tuple, self.X_train.fillna(-1).to_numpy()))
        return sum(tuple(r) in seen for r in self.X_test.fillna(-1).to_numpy())

    @staticmethod
    def estimators() -> dict[str, BaseEstimator]:
        return {
            "RandomForest": RandomForestClassifier(
                random_state=SEED, n_jobs=1
            ),
            "XGBoost": XGBClassifier(
                random_state=SEED, n_jobs=1, eval_metric="logloss"
            ),
        }

    def run(self) -> dict[str, Any]:
        Xtr, ytr, Xte, yte = (
            self.X_train,
            self.y_train,
            self.X_test,
            self.y_test,
        )
        for name, est in self.estimators().items():
            print(f"  [{self.label}] {name}: default CV, randomized search")
            base = pipeline(est)
            cvb = cross_validate(
                base, Xtr, ytr, cv=self.cv, scoring=CV_SCORES, n_jobs=1
            )
            base.fit(Xtr, ytr)
            cv_base = {k: r4(np.mean(cvb[f"test_{k}"])) for k in CV_SCORES}
            test_base = scores(base, Xte, yte)

            search = RandomizedSearchCV(
                pipeline(clone(est)),
                SPACES[name],
                n_iter=N_ITER,
                scoring=CV_SCORES,
                refit="f2",
                cv=self.cv,
                n_jobs=1,
                random_state=SEED,
            )
            search.fit(Xtr, ytr)
            best = search.best_estimator_
            self.tuned[name] = best
            i = int(search.best_index_)
            res = search.cv_results_
            cv_best = {k: r4(res[f"mean_test_{k}"][i]) for k in CV_SCORES}
            test_best = scores(best, Xte, yte)
            self.models[name] = {
                "default": {
                    "cv_mean": cv_base,
                    "train_refit": scores(base, Xtr, ytr),
                    "test": test_base,
                    "cv_minus_test": cv_gap(cv_base, test_base),
                },
                "tuned": {
                    "best_index": i,
                    "best_params": {
                        k.removeprefix("clf__"): plain(v)
                        for k, v in sorted(search.best_params_.items())
                    },
                    "train_age_median": r4(
                        best.named_steps["fix"].train_age_median_
                    ),
                    "cv_mean": cv_best,
                    "cv_std": {
                        k: r4(res[f"std_test_{k}"][i]) for k in CV_SCORES
                    },
                    "cv_per_fold": {
                        k: [
                            r4(res[f"split{f}_test_{k}"][i])
                            for f in range(N_FOLDS)
                        ]
                        for k in ("f2", "pr_auc")
                    },
                    "train_refit": scores(best, Xtr, ytr),
                    "test": test_best,
                    "cv_minus_test": cv_gap(cv_best, test_best),
                },
            }
        return {
            "n_train": len(ytr),
            "n_test": len(yte),
            "train_classes": counts(ytr),
            "test_classes": counts(yte),
            "test_rows_identical_to_a_train_row": self.overlap(),
            "models": self.models,
        }


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
class Charts:
    def __init__(self) -> None:
        self.saved: list[str] = []
        FIGURES.mkdir(parents=True, exist_ok=True)

    def save(self, fig: plt.Figure, name: str) -> None:
        fig.savefig(
            FIGURES / name,
            dpi=DPI,
            bbox_inches="tight",
            metadata={"Software": None},
        )
        plt.close(fig)
        self.saved.append(f"figures/{name}")

    @staticmethod
    def descriptive(data: pd.DataFrame) -> pd.DataFrame:
        """All five biological zeros and invalid ages hidden (display)."""
        view = data.copy()
        zc = NAN_ZERO + FLAG_ZERO
        view[zc] = view[zc].mask(view[zc].eq(0))
        view["Age"] = view["Age"].where(view["Age"].between(*VALID_AGE))
        return view

    def class_bar(self, data, exps: list[Experiment]) -> None:
        groups = [("All 768", data[TARGET])]
        for e in exps:
            groups += [
                (f"{e.label}\ntrain", e.y_train),
                (f"{e.label}\ntest", e.y_test),
            ]
        x = np.arange(len(groups))
        fig, ax = plt.subplots(figsize=(13, 5.8))
        top = 0
        for off, cls, col in ((-0.2, 0, C0), (0.2, 1, C1)):
            n = np.array([int((g == cls).sum()) for _, g in groups])
            pct = [n[i] / len(groups[i][1]) for i in range(len(groups))]
            bars = ax.bar(x + off, n, 0.4, color=col, label=f"Outcome {cls}")
            ax.bar_label(
                bars,
                labels=[f"{v}\n{p:.1%}" for v, p in zip(n, pct)],
                padding=2,
                fontsize=9,
            )
            top = max(top, n.max())
        ax.set_xticks(x, [g for g, _ in groups])
        ax.set_ylim(0, top * 1.2)
        ax.set_ylabel("Patients")
        ax.set_title(
            "Class counts and shares: deduplicated data and the 75/25 and "
            "70/30 stratified splits"
        )
        ax.legend(frameon=False, loc="upper right")
        sns.despine(ax=ax)
        self.save(fig, "eda_1_class_count_percentage.png")

    def boxplots(self, view) -> None:
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for ax, col in zip(axes.ravel(), FEATURES):
            values = [
                view.loc[view[TARGET] == k, col].dropna() for k in (0, 1)
            ]
            box = ax.boxplot(
                values,
                widths=0.55,
                patch_artist=True,
                medianprops={"color": "black"},
                flierprops={"markersize": 2.5, "alpha": 0.6},
            )
            for patch, colour in zip(box["boxes"], (C0, C1)):
                patch.set_facecolor(colour)
            ax.set_xticks([1, 2], ["0", "1"])
            ax.set_xlabel("Outcome")
            ax.set_ylabel(col)
            ax.set_title(f"{col} (observed n={int(view[col].notna().sum())})")
        fig.suptitle(
            "Feature distributions by outcome (biological zeros and "
            "impossible ages hidden)",
            y=1.0,
        )
        fig.tight_layout()
        self.save(fig, "eda_2_boxplot_grid.png")

    def pearson(self, view) -> None:
        corr = view[FEATURES + [TARGET]].corr(method="pearson")
        rocket = sns.color_palette("rocket", as_cmap=True)
        cmap = sns.blend_palette(
            [rocket(0.25), "white", rocket(0.8)], as_cmap=True
        )
        fig, ax = plt.subplots(figsize=(9, 7.5))
        sns.heatmap(
            corr,
            cmap=cmap,
            vmin=-1,
            vmax=1,
            annot=True,
            fmt=".2f",
            square=True,
            linewidths=0.5,
            cbar_kws={"label": "Pearson r", "shrink": 0.8},
            ax=ax,
        )
        ax.set_title("Pearson correlation (pairwise observed values)")
        self.save(fig, "eda_3_pearson_heatmap.png")

    def pedigree_age(self, view) -> None:
        sub = view[["Age", "DiabetesPedigreeFunction", TARGET]].dropna()
        fig, ax = plt.subplots(figsize=(10, 6.5))
        for cls, col, mk in ((0, C0, "o"), (1, C1, "^")):
            part = sub[sub[TARGET] == cls]
            ax.scatter(
                part["Age"],
                part["DiabetesPedigreeFunction"],
                s=22,
                alpha=0.6,
                color=col,
                marker=mk,
                edgecolor="none",
                label=f"Outcome {cls} (n={len(part)})",
            )
        ax.set_xlabel("Age (years, valid 18-100 only)")
        ax.set_ylabel("Diabetes Pedigree Function")
        ax.set_title(
            f"Diabetes Pedigree Function vs Age by outcome (n={len(sub)})"
        )
        ax.legend(frameon=False, loc="upper right")
        sns.despine(ax=ax)
        self.save(fig, "eda_4_pedigree_vs_age.png")

    def confusions(self, exps: list[Experiment]) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(10, 9))
        cmap = sns.color_palette("rocket_r", as_cmap=True)
        for r, e in enumerate(exps):
            for c, name in enumerate(("RandomForest", "XGBoost")):
                cm = confusion_matrix(
                    e.y_test, e.tuned[name].predict(e.X_test), labels=[0, 1]
                )
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap=cmap,
                    cbar=False,
                    square=True,
                    annot_kws={"size": 14},
                    xticklabels=["Pred 0", "Pred 1"],
                    yticklabels=["True 0", "True 1"],
                    ax=axes[r, c],
                )
                t = e.models[name]["tuned"]["test"]
                axes[r, c].set_title(
                    f"{e.label} tuned {name}\n"
                    f"F2 {t['f2']:.3f} | PR-AUC {t['pr_auc']:.3f}"
                )
        fig.tight_layout()
        self.save(fig, "confusion_tuned_paired.png")

    def convergence(self, exps: list[Experiment]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        fig, axes = plt.subplots(2, len(exps), figsize=(14, 9.5))
        for col, e in enumerate(exps):
            X_fit, X_val, y_fit, y_val = train_test_split(
                e.X_train,
                e.y_train,
                test_size=INNER_SHARE,
                stratify=e.y_train,
                random_state=SEED,
            )
            xgb = e.tuned["XGBoost"]
            prep = clone(xgb[:-1]).fit(X_fit, y_fit)
            A, B = prep.transform(X_fit), prep.transform(X_val)
            prm = {**xgb.named_steps["clf"].get_params(), "n_estimators": 600}
            booster = XGBClassifier(**prm).fit(
                A, y_fit, eval_set=[(A, y_fit), (B, y_val)], verbose=False
            )
            h = booster.evals_result()
            tr, va = h["validation_0"]["logloss"], h["validation_1"]["logloss"]
            low = int(np.argmin(va)) + 1
            tuned_n = int(xgb.named_steps["clf"].n_estimators)
            ax = axes[0, col]
            rounds = np.arange(1, len(tr) + 1)
            ax.plot(rounds, tr, color=C1, lw=2, label="Train")
            ax.plot(rounds, va, color=C0, lw=2, label="Inner validation")
            ax.axvline(
                low,
                color=ROCKET[3],
                ls="--",
                lw=1.2,
                label=f"Lowest validation ({low})",
            )
            ax.axvline(
                tuned_n,
                color="grey",
                ls=":",
                lw=1.5,
                label=f"Tuned rounds ({tuned_n})",
            )
            ax.set_title(f"{e.label}: XGBoost log-loss by round")
            ax.set_xlabel("Boosting round")
            ax.set_ylabel("Log-loss")
            ax.legend(
                frameon=False,
                ncol=2,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.16),
                fontsize=9,
            )

            rf = e.tuned["RandomForest"]
            prep = clone(rf[:-1]).fit(X_fit, y_fit)
            A, B = prep.transform(X_fit), prep.transform(X_val)
            rfp = rf.named_steps["clf"].get_params()
            trees, tr_f2, va_f2, va_ap, oob_ap = [], [], [], [], []
            for n in range(25, 601, 25):
                forest = RandomForestClassifier(
                    **{**rfp, "n_estimators": n, "oob_score": True}
                ).fit(A, y_fit)
                trees.append(n)
                tr_f2.append(r4(fbeta_score(y_fit, forest.predict(A), beta=2)))
                va_f2.append(r4(fbeta_score(y_val, forest.predict(B), beta=2)))
                va_ap.append(
                    r4(
                        average_precision_score(
                            y_val, forest.predict_proba(B)[:, 1]
                        )
                    )
                )
                oob_ap.append(
                    r4(
                        average_precision_score(
                            y_fit, forest.oob_decision_function_[:, 1]
                        )
                    )
                )
            ax = axes[1, col]
            ax.plot(trees, tr_f2, "o-", ms=3, color=C1, label="Train F2")
            ax.plot(trees, va_f2, "s-", ms=3, color=C0, label="Validation F2")
            ax.plot(
                trees,
                va_ap,
                "d:",
                ms=3,
                color=ROCKET[3],
                label="Validation PR-AUC",
            )
            ax.plot(
                trees, oob_ap, "^--", ms=3, color=ROCKET[6], label="OOB PR-AUC"
            )
            n_rf = int(rfp["n_estimators"])
            ax.axvline(
                n_rf,
                color="grey",
                ls=":",
                lw=1.5,
                label=f"Tuned trees ({n_rf})",
            )
            ax.set_title(f"{e.label}: Random Forest vs number of trees")
            ax.set_xlabel("Number of trees")
            ax.set_ylabel("Score")
            ax.legend(
                frameon=False,
                ncol=3,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.16),
                fontsize=9,
            )
            out[e.label] = {
                "inner_holdout_rows": {
                    "fit": len(y_fit),
                    "validation": len(y_val),
                },
                "xgboost": {
                    "lowest_validation_round": low,
                    "lowest_validation_logloss": r4(min(va)),
                    "tuned_rounds": tuned_n,
                    "train_logloss_at_tuned": r4(tr[tuned_n - 1]),
                    "validation_logloss_at_tuned": r4(va[tuned_n - 1]),
                    "validation_logloss_check": r4(
                        log_loss(
                            y_val,
                            booster.predict_proba(
                                B, iteration_range=(0, tuned_n)
                            )[:, 1],
                        )
                    ),
                },
                "random_forest": {
                    "trees": trees,
                    "train_f2": tr_f2,
                    "validation_f2": va_f2,
                    "validation_pr_auc": va_ap,
                    "oob_pr_auc": oob_ap,
                    "tuned_trees": n_rf,
                },
            }
        fig.tight_layout(h_pad=3.0)
        self.save(fig, "convergence_train_validation.png")
        return out

    def importance(self, e: Experiment) -> dict[str, Any]:
        out: dict[str, Any] = {}
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
        for r, name in enumerate(("RandomForest", "XGBoost")):
            pipe = e.tuned[name]
            clf = pipe.named_steps["clf"]
            builtin = pd.Series(
                clf.feature_importances_, index=clf.feature_names_in_
            )
            perm = permutation_importance(
                pipe,
                e.X_test,
                e.y_test,
                scoring="average_precision",
                n_repeats=10,
                random_state=SEED,
                n_jobs=1,
            )
            pm = pd.Series(perm.importances_mean, index=FEATURES)
            ps = pd.Series(perm.importances_std, index=FEATURES)
            b = builtin.sort_values()
            order = pm.sort_values().index
            axes[r, 0].barh(b.index, b.values, color=ROCKET[2])
            axes[r, 0].set_title(f"{name}: built-in importance (10 inputs)")
            axes[r, 1].barh(
                order, pm[order], xerr=ps[order], color=C0, ecolor="grey"
            )
            axes[r, 1].axvline(0, color="black", lw=0.8)
            axes[r, 1].set_title(f"{name}: test permutation (PR-AUC drop)")
            out[name] = {
                "builtin": {k: r4(v) for k, v in builtin.items()},
                "permutation_pr_auc_mean": {k: r4(v) for k, v in pm.items()},
                "permutation_pr_auc_std": {k: r4(v) for k, v in ps.items()},
            }
        fig.suptitle(f"Feature importance, tuned models, {e.label}", y=1.0)
        fig.tight_layout()
        self.save(fig, f"feature_importance_{e.label.replace('/', '_')}.png")
        return out


def error_profile(e: Experiment, name: str) -> dict[str, Any]:
    """Observed test values per confusion cell, before any imputation.

    Every biological zero (all five columns) and every impossible age is
    treated as unobserved here, so each mean uses real measurements
    only. Insulin/SkinThickness zero shares are reported separately.
    """
    view = Charts.descriptive(e.X_test.assign(**{TARGET: 0}))[FEATURES]
    pred = e.tuned[name].predict(e.X_test)
    truth = e.y_test.to_numpy()
    cells = {
        "TN": (truth == 0) & (pred == 0),
        "FP": (truth == 0) & (pred == 1),
        "FN": (truth == 1) & (pred == 0),
        "TP": (truth == 1) & (pred == 1),
    }
    out = {}
    for cell, sel in cells.items():
        part = view[sel]
        raw = e.X_test[sel]
        out[cell] = {
            "patients": int(sel.sum()),
            "zero_share": {
                c: (r4(raw[c].eq(0).mean()) if sel.any() else None)
                for c in FLAG_ZERO
            },
            "features": {
                f: {
                    "observed_n": int(part[f].notna().sum()),
                    "mean": (
                        round(float(part[f].mean()), 3)
                        if part[f].notna().any()
                        else None
                    ),
                }
                for f in FEATURES
            },
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    sns.set_theme(style="whitegrid", palette="rocket")
    data, report = Workbook().load()
    for col, log in report["per_column"].items():
        print(
            f"{col:<26} recovered={log['recovered_text_cells']:>4} "
            f"missing_markers={log['missing_markers']:>3}"
        )
    dd = report["deduplication"]
    print(
        f"Recovered {report['recovered_total_cells']} cells "
        f"({report['recovered_feature_cells']} + "
        f"{report['recovered_target_cells']}, "
        f"{report['target_spellings']} spellings); "
        f"{report['missing_markers_total']} missing markers; "
        f"rows {dd['rows_before']} -> {dd['rows_after']}"
    )
    assert report["recovered_total_cells"] == 722
    assert report["missing_markers_total"] == 157
    assert dd["rows_after"] == 768 and dd["remaining"] == 0

    exps = [Experiment(data, label, share) for label, share in SPLITS.items()]
    knn_check = check_knn_distances(exps[0].X_train)
    print(
        f"KNN distance check: {knn_check['matmul_warnings_seen']} matmul "
        f"warnings, max |fast - brute| = {knn_check['max_abs_difference']}"
    )
    assert knn_check["all_fast_finite_where_brute_finite"]
    assert knn_check["max_abs_difference"] < 1e-8
    quiet_blas()

    split_results = {}
    for e in exps:
        print(
            f"\nSplit {e.label}: {len(e.y_train)} train / {len(e.y_test)} test"
        )
        split_results[e.label] = e.run()

    ch = Charts()
    view = Charts.descriptive(data)
    ch.class_bar(data, exps)
    ch.boxplots(view)
    ch.pearson(view)
    ch.pedigree_age(view)
    ch.confusions(exps)
    curves = ch.convergence(exps)
    diagnostics = {
        e.label: {
            "feature_importance": ch.importance(e),
            "error_profile": {n: error_profile(e, n) for n in e.tuned},
            "convergence": curves[e.label],
        }
        for e in exps
    }

    lead = METRIC_ORDER[:6]
    print(
        f"\n{'split':<6} {'model':<13} {'stage':<8}"
        + "".join(f"{c:>10}" for c in lead)
    )
    for label, res in split_results.items():
        for name, st in res["models"].items():
            for stage in ("default", "tuned"):
                t = st[stage]["test"]
                print(
                    f"{label:<6} {name:<13} {stage:<8}"
                    + "".join(f"{t[c]:>10.3f}" for c in lead)
                )

    summary = {
        "settings": {
            "seed": SEED,
            "splits": SPLITS,
            "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=88)",
            "search": (
                "RandomizedSearchCV(n_iter=25, scoring=make_scorer("
                "fbeta_score, beta=2), n_jobs=1, random_state=88)"
            ),
            "pipeline": [
                (
                    "ZeroFlagAgeFixer: Insulin_zero_flag and "
                    "SkinThickness_zero_flag added (raw zeros kept); "
                    "Glucose/BloodPressure/BMI zeros -> NaN; Age outside "
                    "18-100 -> training median of valid ages"
                ),
                "KNNImputer(n_neighbors=3)",
                "RandomForestClassifier | XGBClassifier",
            ],
            "imputation_note": (
                "Insulin had 47 missing markers in the sheet (NaN after "
                "parsing). KNNImputer fills those NaNs from neighbours, "
                "while recorded Insulin and SkinThickness zeros stay as "
                "zeros and are marked by the two flags. Features are not "
                "scaled before KNN, so large-range columns such as "
                "Insulin dominate the neighbour distance."
            ),
            "knn_distance_check": knn_check,
            "search_space": {m: describe(s) for m, s in SPACES.items()},
            "palette": "rocket",
            "dpi": DPI,
        },
        "data": {"source": DATA_FILE.name, **report},
        "splits": split_results,
        "diagnostics": diagnostics,
        "figures": ch.saved,
    }
    SUMMARY.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {len(ch.saved)} figures and {SUMMARY.name}")


if __name__ == "__main__":
    main()
