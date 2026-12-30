"""Step 6: find how many customers are worth contacting.

Contacting a customer pays off when
    risk x save rate x customer value > contact cost
so the break-even risk is contact cost / (save rate x customer value).
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    CLEAN_FILE, CONTACT_COST, CUSTOMER_VALUE, FIGURES_DIR, MODEL_FILE, REPORTS_DIR,
    SAVE_RATE,
)
from evaluate import bootstrap_interval
from train import split_data


def break_even_risk(cost=CONTACT_COST, save_rate=SAVE_RATE, value=CUSTOMER_VALUE):
    return cost / (save_rate * value)


def campaign_profit(y_true, contacted, cost=CONTACT_COST, save_rate=SAVE_RATE,
                    value=CUSTOMER_VALUE):
    """Expected profit from contacting the chosen customers."""
    y_true, contacted = np.asarray(y_true), np.asarray(contacted, dtype=bool)
    return float(y_true[contacted].sum() * save_rate * value - contacted.sum() * cost)


def main():
    saved = joblib.load(MODEL_FILE)
    _, X_test, _, y_test = split_data(pd.read_csv(CLEAN_FILE))
    y = y_test.to_numpy()
    scores = saved["pipeline"].predict_proba(X_test)[:, 1]
    cutoff = break_even_risk()

    result = {
        "contact_cost": CONTACT_COST, "save_rate": SAVE_RATE,
        "customer_value": CUSTOMER_VALUE, "break_even_risk": round(cutoff, 3),
        "customers_contacted": int((scores >= cutoff).sum()),
        "churners_contacted": int(y[scores >= cutoff].sum()),
        "model_profit": round(campaign_profit(y, scores >= cutoff)),
        "model_profit_95_interval": [round(v) for v in bootstrap_interval(
            lambda a, s: campaign_profit(a, s >= cutoff), y, scores)],
        "contact_everyone_profit": round(campaign_profit(y, np.ones(len(y)))),
    }
    print(json.dumps(result, indent=2))
    (REPORTS_DIR / "profit.json").write_text(json.dumps(result, indent=2) + "\n")

    # The assumptions are uncertain, so check how much the answer depends on them.
    rows = []
    for save_rate in [0.05, 0.10, 0.20, 0.30]:
        for cost in [10, 20, 40]:
            limit = break_even_risk(cost, save_rate)
            chosen = scores >= limit
            rows.append({
                "save_rate": save_rate, "contact_cost": cost,
                "break_even_risk": round(limit, 3),
                "customers_contacted": int(chosen.sum()),
                "model_profit": round(campaign_profit(y, chosen, cost, save_rate)),
                "contact_everyone_profit": round(
                    campaign_profit(y, np.ones(len(y)), cost, save_rate)),
            })
    sensitivity = pd.DataFrame(rows)
    print(sensitivity.to_string(index=False))
    sensitivity.to_csv(REPORTS_DIR / "profit_sensitivity.csv", index=False)

    ranked = y[np.argsort(-scores, kind="stable")]
    contacted = np.arange(1, len(y) + 1)
    profit = ranked.cumsum() * SAVE_RATE * CUSTOMER_VALUE - contacted * CONTACT_COST
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(contacted, profit, color="#2563a8", label="Riskiest customers first")
    ax.plot([0, len(y)], [0, profit[-1]], "--", color="grey", label="Random order")
    ax.axvline(result["customers_contacted"], color="#c2410c", linewidth=1,
               label=f"Break-even rule: {result['customers_contacted']} customers")
    ax.set(title="Expected campaign profit (test set, example costs)",
           xlabel="Customers contacted", ylabel="Expected profit (euros)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3,
              fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "profit_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
