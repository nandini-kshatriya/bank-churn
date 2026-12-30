"""Step 5: check whether a 70% risk score really means about 70% leave.

This matters because the profit analysis uses the scores as probabilities.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import CLEAN_FILE, FIGURES_DIR, MODEL_FILE, REPORTS_DIR, SEED
from train import split_data


def calibration_table(y_true, scores, bins=10):
    """Group customers by score and compare predicted with actual churn."""
    data = pd.DataFrame({"actual": np.asarray(y_true), "predicted": np.asarray(scores)})
    data["group"] = pd.qcut(data["predicted"], bins, labels=False, duplicates="drop")
    return data.groupby("group").agg(
        customers=("actual", "size"), predicted=("predicted", "mean"),
        actual=("actual", "mean"))


def calibration_error(table):
    """Average gap between predicted and actual churn, weighted by group size."""
    gap = (table["predicted"] - table["actual"]).abs()
    return float((gap * table["customers"]).sum() / table["customers"].sum())


def main():
    saved = joblib.load(MODEL_FILE)
    X_train, X_test, y_train, y_test = split_data(pd.read_csv(CLEAN_FILE))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Would a correction step help? Decide on training data only.
    options = {
        "No correction (used)": saved["pipeline"],
        "Sigmoid": CalibratedClassifierCV(saved["pipeline"], method="sigmoid", cv=5),
        "Isotonic": CalibratedClassifierCV(saved["pipeline"], method="isotonic", cv=5),
    }
    rows = []
    for name, model in options.items():
        scores = cross_val_predict(model, X_train, y_train, cv=cv,
                                   method="predict_proba")[:, 1]
        rows.append({"method": name, "brier_score": brier_score_loss(y_train, scores),
                     "calibration_error": calibration_error(
                         calibration_table(y_train, scores))})
    comparison = pd.DataFrame(rows).round(4)
    print(comparison.to_string(index=False))
    comparison.to_csv(REPORTS_DIR / "calibration_methods.csv", index=False)

    scores = saved["pipeline"].predict_proba(X_test)[:, 1]
    table = calibration_table(y_test, scores)
    print(table.round(3).to_string())
    print(f"Test calibration error: {calibration_error(table):.3f}")
    table.round(4).to_csv(REPORTS_DIR / "calibration_test.csv")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
    ax.plot(table["predicted"], table["actual"], "o-", color="#2563a8", label="Model")
    ax.set(title="Do the risk scores match reality? (test set)",
           xlabel="Average predicted risk", ylabel="Share who actually left",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
