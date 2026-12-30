"""Step 4: score the chosen model on the held-out test set."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, average_precision_score,
    precision_score, recall_score, roc_auc_score,
)

from config import (
    CLEAN_FILE, CONTACT_SHARES, FIGURES_DIR, MODEL_FILE, REPORTS_DIR, SEED,
)
from train import split_data


def contact_results(y_true, scores, share):
    """What happens if we contact the riskiest share of customers?"""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    contacted = max(1, round(len(scores) * share))
    top = np.argsort(-scores, kind="stable")[:contacted]
    reached = int(y_true[top].sum())
    return {
        "share_contacted": share,
        "customers_contacted": contacted,
        "churners_reached": reached,
        "churners_reached_pct": round(100 * reached / y_true.sum(), 1),
        "hit_rate_pct": round(100 * reached / contacted, 1),
        "best_possible_pct": round(100 * min(contacted, y_true.sum()) / y_true.sum(), 1),
    }


def bootstrap_interval(metric, y_true, scores, rounds=1000):
    """95% interval for a metric, found by resampling the test customers."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    rng = np.random.default_rng(SEED)
    results = []
    for _ in range(rounds):
        rows = rng.integers(0, len(y_true), len(y_true))
        results.append(metric(y_true[rows], scores[rows]))
    return [round(float(v), 3) for v in np.percentile(results, [2.5, 97.5])]


def main():
    saved = joblib.load(MODEL_FILE)
    _, X_test, _, y_test = split_data(pd.read_csv(CLEAN_FILE))
    scores = saved["pipeline"].predict_proba(X_test)[:, 1]
    predicted = (scores >= saved["threshold"]).astype(int)

    metrics = {
        "model": saved["name"],
        "test_customers": len(y_test),
        "test_churners": int(y_test.sum()),
        "threshold": round(saved["threshold"], 3),
        "pr_auc": round(average_precision_score(y_test, scores), 3),
        "roc_auc": round(roc_auc_score(y_test, scores), 3),
        "precision": round(precision_score(y_test, predicted), 3),
        "recall": round(recall_score(y_test, predicted), 3),
        "pr_auc_95_interval": bootstrap_interval(
            average_precision_score, y_test, scores),
        "top_10pct_reach_95_interval": bootstrap_interval(
            lambda y, s: contact_results(y, s, 0.10)["churners_reached_pct"],
            y_test, scores),
    }
    print(json.dumps(metrics, indent=2))
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    contact = pd.DataFrame([contact_results(y_test, scores, s) for s in CONTACT_SHARES])
    print(contact.to_string(index=False))
    contact.to_csv(REPORTS_DIR / "contact_plan.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predicted, display_labels=["Stayed", "Left"], cmap="Blues",
        colorbar=False, ax=axes[0])
    axes[0].set_title("Confusion matrix (test set)")
    PrecisionRecallDisplay.from_predictions(
        y_test, scores, name=saved["name"], plot_chance_level=True, ax=axes[1])
    axes[1].set_title("Precision-recall curve (test set)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "test_results.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
