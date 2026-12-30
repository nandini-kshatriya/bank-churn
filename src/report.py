"""Step 9: write the results of this run into the README and summary."""
import json

import pandas as pd

from config import MIN_TUNING_GAIN, REPORTS_DIR, ROOT

START, END = "<!-- results:start -->", "<!-- results:end -->"


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def load():
    r = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in REPORTS_DIR.glob("*.json")}
    r |= {p.stem: pd.read_csv(p) for p in REPORTS_DIR.glob("*.csv")}
    return r


def readme_results(r):
    m, p = r["test_metrics"], r["profit"]
    top = r["contact_plan"].set_index("share_contacted").loc[0.10]
    low, high = m["top_10pct_reach_95_interval"]
    s = r["sensitive_features"].set_index("features")["pr_auc"]
    models = table(["Model", "PR-AUC", "ROC-AUC"], [
        [f"**{x.model} (selected)**" if x.model == m["model"] else x.model,
         f"{x.pr_auc:.3f}", f"{x.roc_auc:.3f}"]
        for x in r["model_comparison"].itertuples()])
    contact = table(["Customers contacted", "Churners reached", "Contacts who were churners"], [
        [f"Riskiest {x.share_contacted:.0%}", f"{x.churners_reached_pct:.1f}%",
         f"{x.hit_rate_pct:.1f}%"] for x in r["contact_plan"].itertuples()])
    fairness = table(["Group", "Customers", "Churners", "Recall", "False positive rate"], [
        [x.group, f"{x.customers:,.0f}", x.churners, f"{x.recall:.3f}",
         f"{x.false_positive_rate:.3f}"] for x in r["fairness"].itertuples()])
    cal = r["calibration_test"]
    gap = ((cal.predicted - cal.actual).abs() * cal.customers).sum() / cal.customers.sum()
    p_low, p_high = p["model_profit_95_interval"]
    return f"""**Main result:** on {m['test_customers']:,} unseen customers, contacting the riskiest 10%
would reach **{top.churners_reached_pct:.0f}% of churners** (95% interval {low:.0f}-{high:.0f}%).
Contacting 10% at random would reach about 10%.

### Model comparison

Average scores from 5-fold cross-validation on the training data. PR-AUC was the
deciding metric because only 1 in 5 customers left, so accuracy would look good
even for a model that finds no churners.

{models}

The tuned model came from a random search of 40 settings. It is only used if it
beats the simpler model by at least {MIN_TUNING_GAIN} PR-AUC.

### Held-out test set

PR-AUC {m['pr_auc']:.3f} (95% interval {m['pr_auc_95_interval'][0]:.2f}-{m['pr_auc_95_interval'][1]:.2f}), ROC-AUC {m['roc_auc']:.3f}, precision {m['precision']:.3f}
and recall {m['recall']:.3f} at a threshold of {m['threshold']:.3f}, chosen on training data.

{contact}

### Can the risk scores be trusted as probabilities?

On average, predicted and actual churn differ by {gap * 100:.1f} percentage points across ten
risk groups. This matters because the profit analysis uses the scores as
probabilities.

![Calibration](reports/figures/calibration.png)

### How many customers are worth contacting?

The dataset has no cost data, so this uses **example assumptions**: €{p['contact_cost']} per
contact, {p['save_rate']:.0%} of contacted churners stay, and each is worth €{p['customer_value']}. Contact then
pays off when churn risk is above {p['break_even_risk']:.0%}.

| Plan | Customers contacted | Expected profit |
|---|---|---|
| Contact everyone | {m['test_customers']:,} | €{p['contact_everyone_profit']:,} |
| **Use the break-even rule** | {p['customers_contacted']:,} | **€{p['model_profit']:,}** (95% interval €{p_low:,}-€{p_high:,}) |

The interval covers sampling error only, not wrong assumptions. Results for other
costs and save rates are in `reports/profit_sensitivity.csv`.

![Profit curve](reports/figures/profit_curve.png)

### Fairness

Gender is not a model input. In cross-validation, PR-AUC was {s['With gender']:.3f} with it and
{s['Without gender (used)']:.3f} without. Errors were still compared by gender and age:

{fairness}

Errors vary far more by age than by gender. Removing age as well would cut PR-AUC to
{s['Without gender and age']:.3f}. A real bank would need legal and compliance review before using age
this way."""


def summary(r):
    m, p = r["test_metrics"], r["profit"]
    top = r["contact_plan"].set_index("share_contacted").loc[0.10]
    young = r["fairness"].set_index("group").loc["18-29"]
    n = int(top.customers_contacted)
    return f"""# Which customers are likely to leave, and who should we contact first?

About 1 in 5 of the 10,000 customers studied left the bank. We built a model that
ranks customers by how likely they are to leave, so a retention team can start
with those most at risk.

## What we found

1. **A short contact list can go a long way.** In a test on {m['test_customers']:,} customers,
   the riskiest {n} included {top.churners_reached:.0f} who left. That is {top.churners_reached_pct:.0f}% of everyone who left.
   Picking {n} at random would find about {n * m['test_churners'] / m['test_customers']:.0f} people.
2. **Middle-aged and inactive customers left most often.** Almost half of
   customers aged 45-59 left. Inactive customers also left more often than
   active ones.
3. **Contacting everyone wastes money.** With example costs, a targeted campaign
   would earn about €{p['model_profit']:,}, against €{p['contact_everyone_profit']:,} for contacting all {m['test_customers']:,} customers.
   These costs are assumptions, not real bank figures.

## What we recommend

**Run a trial with the riskiest 10% of customers.** Contact half of them, chosen
at random, and compare how many leave in each half. This would show whether
contact really keeps customers, and replace our assumed save rate with a real one.

## What to keep in mind

- These are patterns, not proven causes.
- The model works less well for younger customers. It found only {young.recall * young.churners:.0f} of the {young.churners:.0f}
  customers under 30 who left in the test.
- The model uses age, so legal and compliance teams should review it before any
  real use.
- The data is public and its origin is not documented. The results should be
  checked on the bank's own data.
"""


def main():
    r = load()
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    before, after = text.split(START)[0], text.split(END)[1]
    path.write_text(f"{before}{START}\n{readme_results(r)}\n{END}{after}", encoding="utf-8")
    (REPORTS_DIR / "summary.md").write_text(summary(r), encoding="utf-8")
    print("Updated README.md and reports/summary.md with the results of this run")


if __name__ == "__main__":
    main()
