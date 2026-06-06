"""
train.py
========
Fall-risk classifier comparing 4 models using Leave-One-Subject-Out (LOSO)
cross-validation:
    1. SVM_Linear      (original model)
    2. Random_Forest
    3. XGBoost
    4. Logistic_Regression

Outputs (models/):
    model_comparison_summary.csv
    roc_curve_all_models.png
    confusion_matrix_<model>.png
    feature_importance_<model>.png
    wilcoxon_test_results.csv
    loso_results.csv
    threshold.npy
    scaler_params.npy
    model_results.pkl

Run:
    python feature_extractor.py    (first)
    python train.py
"""

import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV, GroupKFold
from sklearn.metrics import (
    confusion_matrix, f1_score, roc_auc_score,
    roc_curve, ConfusionMatrixDisplay,
    matthews_corrcoef, cohen_kappa_score
)
import sklearn.base

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("WARNING: XGBoost not installed. Run: pip install xgboost")

from scipy.stats import wilcoxon
from feature_extractor import feature_names

# Ensemble weights — how much to trust each model
ENSEMBLE_WEIGHTS = {
    "SVM_Linear":          0.35,
    "Logistic_Regression": 0.25,
    "Random_Forest":       0.25,
    "XGBoost":             0.15,
}

warnings.filterwarnings("ignore")


# ─────────────────────────── CONFIG ─────────────────────────────────────────

DATA_DIR    = Path("data")
OUTPUT_DIR  = Path("models")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_SEED  = 42
INNER_CV     = 3
K_FEATURES   = [3, 5, 7, 10]
C_VALUES     = [0.01, 0.1, 1.0, 10.0]
N_BOOTSTRAP  = 2000
CI_ALPHA     = 0.05


# ─────────────────────── MODEL DEFINITIONS ───────────────────────────────────

def get_models():
    models = {}

    # 1. SVM Linear
    models["SVM_Linear"] = (
        Pipeline([
            ("select", SelectKBest(score_func=f_classif)),
            ("clf", SVC(kernel="linear", class_weight="balanced",
                        probability=True, random_state=RANDOM_SEED)),
        ]),
        {"select__k": K_FEATURES, "clf__C": C_VALUES}
    )

    # 2. Random Forest
    models["Random_Forest"] = (
        Pipeline([
            ("select", SelectKBest(score_func=f_classif)),
            ("clf", RandomForestClassifier(class_weight="balanced",
                                           random_state=RANDOM_SEED, n_jobs=-1)),
        ]),
        {"select__k": K_FEATURES,
         "clf__n_estimators": [100, 200],
         "clf__max_depth": [None, 5, 10]}
    )

    # 3. Logistic Regression
    models["Logistic_Regression"] = (
        Pipeline([
            ("select", SelectKBest(score_func=f_classif)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000,
                                       random_state=RANDOM_SEED, solver="lbfgs")),
        ]),
        {"select__k": K_FEATURES, "clf__C": C_VALUES}
    )

    # 4. XGBoost
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = (
            Pipeline([
                ("select", SelectKBest(score_func=f_classif)),
                ("clf", XGBClassifier(eval_metric="logloss",
                                      random_state=RANDOM_SEED,
                                      verbosity=0, n_jobs=-1)),
            ]),
            {"select__k": K_FEATURES,
             "clf__n_estimators": [100, 200],
             "clf__max_depth": [3, 5],
             "clf__learning_rate": [0.05, 0.1]}
        )

    return models


# ─────────────────────── INNER TUNING ────────────────────────────────────────

def tune_pipeline(pipe, param_grid, X_train, y_train, groups_train):
    n_splits = min(INNER_CV, len(np.unique(groups_train)))
    if n_splits < 2:
        pipe.fit(X_train, y_train)
        return pipe, {}, 0.0

    grid = GridSearchCV(
        estimator=pipe, param_grid=param_grid,
        scoring="roc_auc", cv=GroupKFold(n_splits=n_splits),
        n_jobs=-1, refit=True,
    )
    grid.fit(X_train, y_train, groups=groups_train)
    return grid.best_estimator_, grid.best_params_, grid.best_score_


# ─────────────────────────── LOSO CV ─────────────────────────────────────────

def run_loso_all_models(X, y, groups):
    all_results = {}
    models      = get_models()
    logo        = LeaveOneGroupOut()
    n_folds     = logo.get_n_splits(X, y, groups)
    names       = feature_names()

    for model_name, (pipe_template, param_grid) in models.items():
        print(f"\n{'=' * 65}")
        print(f"  MODEL: {model_name}")
        print(f"{'=' * 65}")

        results = {
            "y_true": [], "y_prob": [], "pid": [],
            "best_params": [], "inner_auc": [],
            "selected_features": [],
        }

        for fold, (train_idx, test_idx) in enumerate(
                logo.split(X, y, groups)):

            X_train, X_test = X[train_idx], X[test_idx]
            y_train         = y[train_idx]
            groups_train    = groups[train_idx]

            scaler    = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s  = scaler.transform(X_test)

            pipe = sklearn.base.clone(pipe_template)
            pipe, params, inner_auc = tune_pipeline(
                pipe, param_grid, X_train_s, y_train, groups_train)

            window_probs = pipe.predict_proba(X_test_s)[:, 1]
            mean_prob    = float(window_probs.mean())
            true_label   = int(y[test_idx][0])

            try:
                sel_idx   = pipe.named_steps["select"].get_support(indices=True)
                sel_names = [names[i] for i in sel_idx]
            except Exception:
                sel_names = []

            results["y_true"].append(true_label)
            results["y_prob"].append(mean_prob)
            results["pid"].append(int(groups[test_idx[0]]))
            results["best_params"].append(params)
            results["inner_auc"].append(float(inner_auc))
            results["selected_features"].append(sel_names)

            tag = "Risk    " if true_label == 1 else "Non-Risk"
            print(f"  Fold {fold+1:2d}/{n_folds}  {tag}  "
                  f"P(Risk)={mean_prob:.3f}  params={params}")

        all_results[model_name] = results

    return all_results


# ─────────────────────── ENSEMBLE ────────────────────────────────────────────

def compute_ensemble(all_results):
    """
    Weighted average ensemble across all 4 models.
    Each participant gets a final P(Risk) = weighted average of
    individual model probabilities.
    Returns a results dict in the same format as individual models.
    """
    model_names = list(all_results.keys())
    n_folds     = len(all_results[model_names[0]]["y_true"])

    y_true      = all_results[model_names[0]]["y_true"]
    ensemble_probs = []

    for i in range(n_folds):
        weighted_prob = 0.0
        total_weight  = 0.0
        for model_name in model_names:
            w    = ENSEMBLE_WEIGHTS.get(model_name, 1.0 / len(model_names))
            prob = all_results[model_name]["y_prob"][i]
            weighted_prob += w * prob
            total_weight  += w
        ensemble_probs.append(weighted_prob / total_weight)

    return {
        "y_true":            y_true,
        "y_prob":            ensemble_probs,
        "pid":               all_results[model_names[0]]["pid"],
        "best_params":       [{}] * n_folds,
        "inner_auc":         [0.0] * n_folds,
        "selected_features": [[] for _ in range(n_folds)],
    }


# ─────────────────────── STACKING ────────────────────────────────────────────

def compute_stacking(X, y, groups, all_results):
    """
    Stacking meta-learner using LOSO cross-validation.

    How it works:
    - Layer 1: SVM, RF, XGBoost, LR — each already trained via LOSO
    - Their per-fold probability predictions become the INPUT features
      for Layer 2
    - Layer 2: Logistic Regression meta-learner trained on those
      predictions to learn the optimal combination

    This is genuinely more sophisticated than plain SVM because the
    meta-learner LEARNS how to combine models rather than using
    fixed weights.
    """
    print(f"\n{'=' * 65}")
    print(f"  MODEL: Stacking (Meta-Learner)")
    print(f"  Layer 1: SVM + RF + XGBoost + LR")
    print(f"  Layer 2: Logistic Regression meta-learner")
    print(f"{'=' * 65}")

    base_models  = ["SVM_Linear", "Random_Forest",
                    "Logistic_Regression", "XGBoost"]
    base_models  = [m for m in base_models if m in all_results]

    logo    = LeaveOneGroupOut()
    n_folds = logo.get_n_splits(X, y, groups)

    # Build meta-feature matrix: shape (n_participants, n_base_models)
    # Each row = one participant's probabilities from each base model
    meta_X = np.column_stack([
        np.array(all_results[m]["y_prob"]) for m in base_models
    ])
    meta_y = np.array(all_results[base_models[0]]["y_true"])

    stacking_probs = []
    stacking_true  = []

    # LOSO on the meta-features
    # Leave one participant out, train meta-learner on remaining,
    # predict on the left-out participant
    for fold_idx in range(n_folds):
        test_mask  = np.array([False] * n_folds)
        test_mask[fold_idx] = True
        train_mask = ~test_mask

        X_meta_train = meta_X[train_mask]
        y_meta_train = meta_y[train_mask]
        X_meta_test  = meta_X[test_mask]
        true_label   = int(meta_y[fold_idx])

        # Train meta-learner
        meta_clf = LogisticRegression(
            class_weight="balanced", max_iter=1000,
            random_state=RANDOM_SEED, solver="lbfgs", C=1.0
        )
        meta_clf.fit(X_meta_train, y_meta_train)

        prob = float(meta_clf.predict_proba(X_meta_test)[0, 1])
        stacking_probs.append(prob)
        stacking_true.append(true_label)

        tag = "Risk    " if true_label == 1 else "Non-Risk"
        print(f"  Fold {fold_idx+1:2d}/{n_folds}  {tag}  P(Risk)={prob:.3f}")

    return {
        "y_true":            stacking_true,
        "y_prob":            stacking_probs,
        "pid":               all_results[base_models[0]]["pid"],
        "best_params":       [{}] * n_folds,
        "inner_auc":         [0.0] * n_folds,
        "selected_features": [[] for _ in range(n_folds)],
    }


# ─────────────────────── THRESHOLD + METRICS ─────────────────────────────────

def optimise_threshold(y_true, y_prob):
    curve = []
    for t in np.arange(0.20, 0.71, 0.01):
        yp = (y_prob >= t).astype(int)
        if len(set(yp)) < 2:
            continue
        tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        acc  = (tp + tn) / (tp + tn + fp + fn)
        f1   = f1_score(y_true, yp, zero_division=0)
        curve.append({
            "threshold": float(t), "sensitivity": sens,
            "specificity": spec, "accuracy": acc,
            "f1": f1, "youden_j": sens + spec - 1,
        })
    best = sorted(curve, key=lambda x: x["youden_j"], reverse=True)
    best = best[0] if best else {"threshold": 0.50}
    return best, sorted(curve, key=lambda x: x["threshold"])


def bootstrap_ci(y_true, y_prob, threshold,
                 n_boot=N_BOOTSTRAP, alpha=CI_ALPHA):
    rng   = np.random.RandomState(RANDOM_SEED)
    n     = len(y_true)
    stats = {"auc": [], "accuracy": [], "sensitivity": [], "specificity": []}

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt, yp = y_true[idx], y_prob[idx]
        if len(set(yt)) < 2:
            continue
        ypred = (yp >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, ypred, labels=[0, 1]).ravel()
        stats["auc"].append(roc_auc_score(yt, yp))
        stats["accuracy"].append((tp + tn) / (tp + tn + fp + fn))
        stats["sensitivity"].append(tp / max(tp + fn, 1))
        stats["specificity"].append(tn / max(tn + fp, 1))

    ci = {}
    lo, hi = alpha / 2 * 100, (1 - alpha / 2) * 100
    for key, vals in stats.items():
        v = np.array(vals)
        ci[key] = {"mean": float(v.mean()),
                   "lo":   float(np.percentile(v, lo)),
                   "hi":   float(np.percentile(v, hi))}
    return ci


def evaluate_model(results):
    yt  = np.array(results["y_true"])
    yp  = np.array(results["y_prob"])
    auc = roc_auc_score(yt, yp)
    best_thresh, curve = optimise_threshold(yt, yp)
    threshold = best_thresh["threshold"]
    ci        = bootstrap_ci(yt, yp, threshold)
    return {
        "auc": auc, "threshold": threshold,
        "best_thresh": best_thresh, "curve": curve,
        "bootstrap_ci": ci, "y_true": yt, "y_prob": yp,
    }


# ─────────────────────── PLOTS ───────────────────────────────────────────────

def plot_roc_all_models(all_metrics, output_dir):
    colours = {
        "SVM_Linear":          "#E74C3C",
        "Random_Forest":       "#2ECC71",
        "Logistic_Regression": "#3498DB",
        "XGBoost":             "#F39C12",
    }
    fig, ax = plt.subplots(figsize=(8, 7))
    for model_name, metrics in all_metrics.items():
        fpr, tpr, _ = roc_curve(metrics["y_true"], metrics["y_prob"])
        auc = metrics["auc"]
        ax.plot(fpr, tpr,
                label=f"{model_name}  (AUC = {auc:.3f})",
                color=colours.get(model_name, "#555555"), linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5,
            label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate  (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate  (Sensitivity)", fontsize=12)
    ax.set_title("ROC Curves — All Models (LOSO CV)", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = output_dir / "roc_curve_all_models.png"
    plt.savefig(path, dpi=150); plt.close()
    print(f"  ROC curve        -> {path}")


def plot_confusion_matrix(model_name, y_true, y_prob, threshold, output_dir):
    y_pred = (y_prob >= threshold).astype(int)
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Non-Risk", "Risk"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}\n"
                 f"(threshold = {threshold:.2f})", fontsize=11)
    plt.tight_layout()
    path = output_dir / f"confusion_matrix_{model_name}.png"
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Confusion matrix -> {path}")


def plot_feature_importance(model_name, results, output_dir):
    counts  = Counter()
    n_folds = len(results["selected_features"])
    for sel in results["selected_features"]:
        counts.update(sel)
    if not counts:
        return
    top   = counts.most_common(15)
    feats = [f for f, _ in top]
    pcts  = [c / n_folds * 100 for _, c in top]
    colour_map = {
        "SVM_Linear":          "#E74C3C",
        "Random_Forest":       "#2ECC71",
        "Logistic_Regression": "#3498DB",
        "XGBoost":             "#F39C12",
    }
    colour = colour_map.get(model_name, "#888888")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(feats)), pcts[::-1], color=colour, alpha=0.85)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(feats[::-1], fontsize=9)
    ax.set_xlabel("Selection frequency across LOSO folds (%)", fontsize=11)
    ax.set_title(f"Top Features — {model_name}", fontsize=12)
    ax.axvline(x=50, color="red", linestyle="--", alpha=0.4, label="50%")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = output_dir / f"feature_importance_{model_name}.png"
    plt.savefig(path, dpi=150); plt.close()
    print(f"  Feature importance -> {path}")


# ─────────────────────── WILCOXON TEST ───────────────────────────────────────

def run_wilcoxon_tests(all_results, reference_model="SVM_Linear"):
    if reference_model not in all_results:
        return pd.DataFrame()

    ref_probs = np.array(all_results[reference_model]["y_prob"])
    ref_yt    = np.array(all_results[reference_model]["y_true"])
    rows      = []

    print(f"\n{'─' * 65}")
    print(f"WILCOXON SIGNED-RANK TEST (vs {reference_model})")
    print(f"p < 0.05 = statistically significant difference")
    print(f"{'─' * 65}")

    for model_name, results in all_results.items():
        if model_name == reference_model:
            continue
        model_probs = np.array(results["y_prob"])
        y_true      = np.array(results["y_true"])
        diff = model_probs - ref_probs
        if np.all(diff == 0):
            stat, p_val = 0.0, 1.0
        else:
            try:
                stat, p_val = wilcoxon(model_probs, ref_probs)
            except Exception:
                stat, p_val = 0.0, 1.0

        sig = "***" if p_val < 0.001 else \
              "**"  if p_val < 0.01  else \
              "*"   if p_val < 0.05  else "ns"

        ref_auc   = roc_auc_score(ref_yt, ref_probs)
        model_auc = roc_auc_score(y_true, model_probs)

        print(f"  {model_name:<22} vs {reference_model:<14}  "
              f"p={p_val:.4f}  {sig}")

        rows.append({
            "comparison":              f"{model_name} vs {reference_model}",
            f"{reference_model}_AUC":  round(ref_auc, 3),
            f"{model_name}_AUC":       round(model_auc, 3),
            "wilcoxon_stat":           round(float(stat), 4),
            "p_value":                 round(float(p_val), 4),
            "significance":            sig,
        })

    return pd.DataFrame(rows)


# ─────────────────────── SUMMARY TABLE ───────────────────────────────────────

def build_summary_table(all_metrics):
    rows = []
    for model_name, metrics in all_metrics.items():
        bt = metrics["best_thresh"]
        ci = metrics["bootstrap_ci"]
        rows.append({
            "Model":       model_name,
            "AUC":         round(metrics["auc"], 3),
            "AUC_CI_lo":   round(ci["auc"]["lo"], 3),
            "AUC_CI_hi":   round(ci["auc"]["hi"], 3),
            "Sensitivity": round(bt["sensitivity"], 3),
            "Specificity": round(bt["specificity"], 3),
            "Accuracy":    round(bt["accuracy"], 3),
            "F1":          round(bt["f1"], 3),
            "MCC":         round(float(matthews_corrcoef(
                               metrics["y_true"],
                               (np.array(metrics["y_prob"]) >= metrics["threshold"]).astype(int)
                           )), 3),
            "Kappa":       round(float(cohen_kappa_score(
                               metrics["y_true"],
                               (np.array(metrics["y_prob"]) >= metrics["threshold"]).astype(int)
                           )), 3),
            "Threshold":   round(metrics["threshold"], 2),
        })
    return pd.DataFrame(rows).sort_values("AUC", ascending=False)


def print_summary_table(df):
    print(f"\n{'━' * 85}")
    print(f"  MODEL COMPARISON SUMMARY")
    print(f"{'━' * 85}")
    print(f"  {'Model':<22} {'AUC':<8} {'Sens':<8} {'Spec':<8} "
          f"{'Acc':<8} {'F1':<8} {'MCC':<8} {'Kappa'}")
    print(f"  {'─'*22} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*8} {'─'*6}")
    for _, row in df.iterrows():
        print(f"  {row['Model']:<22} {row['AUC']:<8.3f} "
              f"{row['Sensitivity']:<8.3f} {row['Specificity']:<8.3f} "
              f"{row['Accuracy']:<8.3f} {row['F1']:<8.3f} "
              f"{row['MCC']:<8.3f} {row['Kappa']:.3f}")
    print(f"{'━' * 85}")


# ──────────────────── FINAL MODEL (SVM) ──────────────────────────────────────

def train_final_model(X, y, best_params, output_dir):
    print(f"\nTraining final SVM on full dataset...")
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pipe = Pipeline([
        ("select", SelectKBest(score_func=f_classif)),
        ("clf", SVC(kernel="linear", class_weight="balanced",
                    probability=True, random_state=RANDOM_SEED)),
    ])
    pipe.set_params(**best_params)
    pipe.fit(X_scaled, y)

    names     = feature_names()
    sel_idx   = pipe.named_steps["select"].get_support(indices=True)
    sel_names = [names[i] for i in sel_idx]

    print(f"  Parameters : {best_params}")
    print(f"  Features   : {sel_names}")

    clf  = pipe.named_steps["clf"]
    coef = clf.coef_[0]
    print(f"\n  SVM coefficients (top features):")
    for fn, c in sorted(zip(sel_names, coef), key=lambda x: -abs(x[1])):
        d = "Risk↑" if c > 0 else "Non-Risk↑"
        print(f"    {fn:<35s} {c:+.4f}  ({d})")

    np.save(output_dir / "scaler_params.npy", {
        "mean":  scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
    })
    print(f"\n  Scaler params -> {output_dir / 'scaler_params.npy'}")
    return pipe, scaler


# ─────────────────────────── ENTRY POINT ─────────────────────────────────────

if __name__ == "__main__":

    print("Loading features...")
    X      = np.load(DATA_DIR / "X_features.npy")
    y      = np.load(DATA_DIR / "y_labels.npy")
    groups = np.load(DATA_DIR / "groups.npy")
    X      = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    n_risk   = int(y.sum())
    n_norisk = int((y == 0).sum())
    n_part   = len(np.unique(groups))
    print(f"  X={X.shape}  Risk={n_risk}  Non-Risk={n_norisk}  "
          f"Participants={n_part}")

    ratio = n_risk / max(n_norisk, 1)
    if ratio < 0.4 or ratio > 2.5:
        print(f"\n  WARNING: Class imbalance detected "
              f"(Risk/Non-Risk ratio = {ratio:.2f})\n")

    # Run LOSO for all models
    all_results = run_loso_all_models(X, y, groups)

    # Evaluate all models
    all_metrics = {}
    for model_name, results in all_results.items():
        all_metrics[model_name] = evaluate_model(results)

    # Add Ensemble
    print(f"\n{'=' * 65}")
    print(f"  MODEL: Ensemble (Weighted Average)")
    print(f"  Weights: SVM=0.35  LR=0.25  RF=0.25  XGB=0.15")
    print(f"{'=' * 65}")
    ensemble_results = compute_ensemble(all_results)
    all_results["Ensemble"] = ensemble_results
    all_metrics["Ensemble"] = evaluate_model(ensemble_results)
    yt = ensemble_results["y_true"]
    yp = ensemble_results["y_prob"]
    threshold = all_metrics["Ensemble"]["threshold"]
    for i in range(len(yt)):
        tag = "Risk    " if yt[i] == 1 else "Non-Risk"
        print(f"  Fold {i+1:2d}/34  {tag}  P(Risk)={yp[i]:.3f}")

    # Add Stacking
    stacking_results = compute_stacking(X, y, groups, all_results)
    all_results["Stacking"] = stacking_results
    all_metrics["Stacking"] = evaluate_model(stacking_results)

    # Summary table
    summary_df = build_summary_table(all_metrics)
    print_summary_table(summary_df)
    summary_df.to_csv(OUTPUT_DIR / "model_comparison_summary.csv", index=False)
    print(f"\n  Summary CSV -> {OUTPUT_DIR / 'model_comparison_summary.csv'}")

    # Plots
    print(f"\n{'─' * 65}")
    print("GENERATING PLOTS")
    print(f"{'─' * 65}")
    plot_roc_all_models(all_metrics, OUTPUT_DIR)
    for model_name, metrics in all_metrics.items():
        plot_confusion_matrix(model_name, metrics["y_true"],
                              metrics["y_prob"], metrics["threshold"],
                              OUTPUT_DIR)
        plot_feature_importance(model_name, all_results[model_name],
                                OUTPUT_DIR)

    # Wilcoxon tests
    wilcoxon_df = run_wilcoxon_tests(all_results)
    if not wilcoxon_df.empty:
        wilcoxon_df.to_csv(
            OUTPUT_DIR / "wilcoxon_test_results.csv", index=False)
        print(f"  Wilcoxon CSV -> {OUTPUT_DIR / 'wilcoxon_test_results.csv'}")

    # Save LOSO results CSV
    fold_rows = []
    for model_name, results in all_results.items():
        threshold = all_metrics[model_name]["threshold"]
        for i in range(len(results["y_true"])):
            true_l = results["y_true"][i]
            prob   = results["y_prob"][i]
            pred   = int(prob >= threshold)
            fold_rows.append({
                "model": model_name, "fold": i + 1,
                "true_label": true_l, "pred_label": pred,
                "mean_prob": round(prob, 4),
                "correct": int(pred == true_l),
            })
    pd.DataFrame(fold_rows).to_csv(
        OUTPUT_DIR / "loso_results.csv", index=False)
    print(f"  LOSO results  -> {OUTPUT_DIR / 'loso_results.csv'}")

    # Train and save final SVM
    svm_results = all_results.get("SVM_Linear", {})
    svm_metrics = all_metrics.get("SVM_Linear", {})
    if svm_results:
        param_counts = Counter(
            json.dumps(p, sort_keys=True, default=str)
            for p in svm_results["best_params"]
        )
        best_params = json.loads(param_counts.most_common(1)[0][0])
        for k, v in best_params.items():
            if v == "None":
                best_params[k] = None

        final_pipe, final_scaler = train_final_model(
            X, y, best_params, OUTPUT_DIR)

        threshold = svm_metrics.get("threshold", 0.5)
        np.save(OUTPUT_DIR / "threshold.npy",
                np.array([threshold], dtype=np.float32))
        print(f"  Threshold     -> {OUTPUT_DIR / 'threshold.npy'}  "
              f"(t={threshold:.2f})")

        with open(OUTPUT_DIR / "model_results.pkl", "wb") as f:
            pickle.dump({
                "all_metrics": all_metrics,
                "all_results": all_results,
                "best_params": best_params,
                "threshold":   threshold,
            }, f)
        print(f"  Full results  -> {OUTPUT_DIR / 'model_results.pkl'}")

    # Final summary
    best_model = summary_df.iloc[0]
    print(f"\n{'━' * 65}")
    print(f"  BEST MODEL: {best_model['Model']}  "
          f"(AUC = {best_model['AUC']:.3f}  "
          f"[{best_model['AUC_CI_lo']} – {best_model['AUC_CI_hi']}])")
    print(f"  Sensitivity : {best_model['Sensitivity']:.3f}")
    print(f"  Specificity : {best_model['Specificity']:.3f}")
    print(f"  Accuracy    : {best_model['Accuracy']:.3f}")
    print(f"{'━' * 65}")
    print(f"\nDone. All outputs in {OUTPUT_DIR}/:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {f.name}")