import pandas as pd

from data_checks import check_quality, clean


def sample():
    return pd.DataFrame({
        "RowNumber": [1, 2], "CustomerId": [10, 10], "Surname": ["A", "B"],
        "Age": [30, 150], "Balance": [0.0, 500.0], "Exited": [1, 0],
    })


def test_clean_drops_identifiers_and_keeps_target():
    assert list(clean(sample()).columns) == ["Age", "Balance", "Exited"]


def test_quality_check_finds_problems():
    report = check_quality(sample())
    assert report["duplicate customers"] == 1
    assert report["ages outside 18-100"] == 1
    assert report["churn rate (%)"] == 50.0
