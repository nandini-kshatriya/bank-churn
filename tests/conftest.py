import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


@pytest.fixture
def customers():
    """Made-up customers, so the tests do not need the real dataset."""
    rng = np.random.default_rng(0)
    n = 300
    age = rng.integers(18, 80, n)
    return pd.DataFrame({
        "CreditScore": rng.integers(350, 850, n),
        "Geography": rng.choice(["France", "Germany", "Spain"], n),
        "Gender": rng.choice(["Female", "Male"], n),
        "Age": age,
        "Tenure": rng.integers(0, 11, n),
        "Balance": rng.uniform(0, 200000, n),
        "NumOfProducts": rng.integers(1, 5, n),
        "HasCrCard": rng.integers(0, 2, n),
        "IsActiveMember": rng.integers(0, 2, n),
        "EstimatedSalary": rng.uniform(100, 200000, n),
        "Exited": (age + rng.normal(0, 10, n) > 60).astype(int),
    })
