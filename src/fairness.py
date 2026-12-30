"""Step 6: compare the model's errors across gender and age groups."""
import joblib
import pandas as pd
from fairlearn.metrics import (
    MetricFrame, count, false_positive_rate, selection_rate, true_positive_rate,
)

from config import CLEAN_FILE, MODEL_FILE, REPORTS_DIR
from train import split_data


def age_band(age):
    return pd.cut(age, bins=[0, 29, 44, 59, 200],
                  labels=["18-29", "30-44", "45-59", "60+"]).astype(str)


def group_metrics(y_true, predicted, groups):
    """Recall is the share of real churners the model finds in each group."""
    table = MetricFrame(
        metrics={"customers": count, "recall": true_positive_rate,
                 "false_positive_rate": false_positive_rate,
                 "flagged_rate": selection_rate},
        y_true=y_true, y_pred=predicted, sensitive_features=groups,
    ).by_group
    table["churners"] = pd.Series(y_true).groupby(groups).sum()
    return table


def main():
    saved = joblib.load(MODEL_FILE)
    _, X_test, _, y_test = split_data(pd.read_csv(CLEAN_FILE))
    scores = saved["pipeline"].predict_proba(X_test)[:, 1]
    predicted = (scores >= saved["threshold"]).astype(int)

    tables = {
        "Gender": group_metrics(y_test, predicted, X_test["Gender"]),
        "Age band": group_metrics(y_test, predicted, age_band(X_test["Age"])),
    }
    report = pd.concat(tables, names=["attribute", "group"]).round(3)
    print(report.to_string())
    report.to_csv(REPORTS_DIR / "fairness.csv")


if __name__ == "__main__":
    main()
