import numpy as np
import pandas as pd
import pytest

from config import SQL_DIR
from evaluate import contact_results
from explain import explain
from explore import run_query
from fairness import age_band, group_metrics
from train import best_f1_threshold, build_pipeline, candidate_models, split_data


@pytest.mark.parametrize("path", sorted(SQL_DIR.glob("*.sql")), ids=lambda p: p.stem)
def test_sql_queries_run(path, customers):
    assert "churn_rate_pct" in run_query(customers, path.read_text(encoding="utf-8"))


def test_split_is_repeatable_and_stratified(customers):
    X_train, X_test, y_train, y_test = split_data(customers)
    assert X_test.index.equals(split_data(customers)[1].index)
    assert X_train.index.intersection(X_test.index).empty
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)


@pytest.mark.parametrize("name", ["Logistic regression", "XGBoost"])
def test_model_ignores_gender_and_can_be_explained(name, customers):
    X_train, X_test, y_train, _ = split_data(customers)
    pipeline = build_pipeline(candidate_models()[name]).fit(X_train, y_train)
    scores = pipeline.predict_proba(X_test)[:, 1]
    swapped = X_test.assign(Gender=X_test["Gender"].map({"Male": "Female", "Female": "Male"}))
    np.testing.assert_allclose(scores, pipeline.predict_proba(swapped)[:, 1])
    values = explain(pipeline, X_train, X_test)
    log_odds = np.log(scores / (1 - scores))
    np.testing.assert_allclose(values.values.sum(axis=1) + values.base_values,
                               log_odds, atol=0.01)


def test_contact_results():
    result = contact_results([1, 0, 1, 0], [0.9, 0.8, 0.3, 0.1], share=0.5)
    assert result["churners_reached"] == 1
    assert result["churners_reached_pct"] == 50.0
    assert result["hit_rate_pct"] == 50.0


def test_threshold_separates_perfect_scores():
    assert best_f1_threshold([0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9]) == pytest.approx(0.7)


def test_fairness_groups():
    assert list(age_band(pd.Series([29, 30, 45, 60]))) == ["18-29", "30-44", "45-59", "60+"]
    table = group_metrics(pd.Series([1, 1, 1, 0]), np.array([1, 0, 1, 0]),
                          pd.Series(["A", "A", "B", "B"]))
    assert table.loc["A", "recall"] == 0.5
    assert table.loc["B", "recall"] == 1.0
