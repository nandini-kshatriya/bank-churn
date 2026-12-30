"""Step 3: compare and tune models with cross-validation, then save the best one."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from config import (
    CATEGORICAL, CLEAN_FILE, FEATURES, MIN_TUNING_GAIN, MODEL_FEATURES, MODEL_FILE,
    NUMERIC, REPORTS_DIR, SEED, TARGET, TEST_SIZE,
)


def split_data(df):
    """Make the same stratified train/test split every time."""
    return train_test_split(
        df[FEATURES], df[TARGET], test_size=TEST_SIZE,
        stratify=df[TARGET], random_state=SEED,
    )


def build_pipeline(model, features=MODEL_FEATURES):
    """Keep preprocessing with the model so each fold only learns from its own
    training data."""
    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                              sparse_output=False),
         [c for c in CATEGORICAL if c in features]),
        ("num", StandardScaler(), [c for c in NUMERIC if c in features]),
    ], verbose_feature_names_out=False)
    return Pipeline([("preprocess", preprocess), ("model", model)])


def candidate_models():
    return {
        "Baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED,
        ),
    }


def cross_validated_scores(pipeline, X, y, cv):
    scores = cross_validate(pipeline, X, y, cv=cv,
                            scoring=["average_precision", "roc_auc"])
    return {
        "pr_auc": scores["test_average_precision"].mean(),
        "pr_auc_std": scores["test_average_precision"].std(),
        "roc_auc": scores["test_roc_auc"].mean(),
    }


def tune_xgboost(X, y, cv, n_iter=40):
    """Try random XGBoost settings, using the training data only."""
    search = RandomizedSearchCV(
        build_pipeline(XGBClassifier(random_state=SEED)),
        param_distributions={
            "model__n_estimators": [150, 250, 400, 600],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
            "model__max_depth": [2, 3, 4, 5],
            "model__min_child_weight": [1, 3, 5, 10],
            "model__subsample": [0.6, 0.8, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__reg_lambda": [1, 3, 10],
        },
        n_iter=n_iter, scoring="average_precision", cv=cv,
        random_state=SEED, refit=False,
    )
    search.fit(X, y)
    params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    return XGBClassifier(**params, random_state=SEED), params


def choose_model(pr_auc, tuned="XGBoost (tuned)"):
    """Pick the best model, keeping the simpler one unless tuning clearly helps."""
    best = pr_auc.drop(tuned).idxmax()
    return tuned if pr_auc[tuned] >= pr_auc[best] + MIN_TUNING_GAIN else best


def best_f1_threshold(y_true, scores):
    """Return the score cut-off with the best balance of precision and recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def main():
    X_train, _, y_train, _ = split_data(pd.read_csv(CLEAN_FILE))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models = candidate_models()
    models["XGBoost (tuned)"], params = tune_xgboost(X_train, y_train, cv)
    (REPORTS_DIR / "best_params.json").write_text(json.dumps(params, indent=2) + "\n")
    print("Tuned settings:", params)
    results = pd.DataFrame({
        name: cross_validated_scores(build_pipeline(model), X_train, y_train, cv)
        for name, model in models.items()
    }).T
    print(results.round(3).to_string())
    results.round(4).to_csv(REPORTS_DIR / "model_comparison.csv", index_label="model")

    best_name = choose_model(results["pr_auc"])
    print(f"Selected on cross-validated PR-AUC: {best_name}")

    # What would it cost to leave out sensitive attributes?
    without = {
        "With gender": [],
        "Without gender (used)": ["Gender"],
        "Without gender and age": ["Gender", "Age"],
    }
    sensitive = {}
    for label, dropped in without.items():
        kept = [f for f in FEATURES if f not in dropped]
        sensitive[label] = cross_validated_scores(
            build_pipeline(models[best_name], kept), X_train[kept], y_train, cv)
    sensitive = pd.DataFrame(sensitive).T
    print(sensitive.round(3).to_string())
    sensitive.round(4).to_csv(REPORTS_DIR / "sensitive_features.csv",
                              index_label="features")

    # Choose the threshold on training data only, never on the test set.
    pipeline = build_pipeline(models[best_name])
    out_of_fold = cross_val_predict(pipeline, X_train, y_train, cv=cv,
                                    method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, out_of_fold)
    pipeline.fit(X_train, y_train)

    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump({"name": best_name, "pipeline": pipeline, "threshold": threshold},
                MODEL_FILE)
    print(f"Saved {MODEL_FILE.name} with threshold {threshold:.3f}")


if __name__ == "__main__":
    main()
