"""Step 7: use SHAP to show what drives the model's predictions."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from config import CLEAN_FILE, FIGURES_DIR, MODEL_FILE, REPORTS_DIR
from train import split_data


def explain(pipeline, background, X):
    """Return SHAP values for X. They describe the model, not real-world causes."""
    preprocess, model = pipeline["preprocess"], pipeline["model"]
    names = preprocess.get_feature_names_out()
    X_ready = pd.DataFrame(preprocess.transform(X), columns=names, index=X.index)
    if hasattr(model, "get_booster"):
        values = shap.TreeExplainer(model)(X_ready)
    else:
        ready = pd.DataFrame(preprocess.transform(background), columns=names)
        values = shap.LinearExplainer(model, ready)(X_ready)
    # Show readable values such as Age = 42 rather than scaled ones.
    readable = X_ready.copy()
    for column in readable.columns.intersection(X.columns):
        if pd.api.types.is_numeric_dtype(X[column]):
            readable[column] = X[column]
    values.data = readable.to_numpy()
    return values


def main():
    saved = joblib.load(MODEL_FILE)
    X_train, X_test, _, _ = split_data(pd.read_csv(CLEAN_FILE))
    values = explain(saved["pipeline"], X_train, X_test)

    importance = pd.Series(abs(values.values).mean(axis=0), index=values.feature_names)
    importance = importance.sort_values(ascending=False)
    print(importance.round(3).to_string())
    importance.round(4).to_csv(REPORTS_DIR / "shap_importance.csv",
                               index_label="feature", header=["mean_abs_shap"])

    shap.plots.beeswarm(values, max_display=12, show=False)
    plt.title("What drives the churn predictions")
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # One example: the test customer with the highest predicted risk.
    scores = saved["pipeline"].predict_proba(X_test)[:, 1]
    row = scores.argmax()
    print(f"\nHighest-risk test customer, score {scores[row]:.3f}")
    print(X_test.iloc[row].to_string())
    shap.plots.waterfall(values[row], show=False)
    plt.title("Why this customer has the highest score")
    plt.savefig(FIGURES_DIR / "shap_one_customer.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
