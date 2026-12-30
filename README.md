# Bank Customer Churn Prediction and Retention

Which bank customers are likely to leave, and who should the bank contact
first with a limited retention budget?

**Result:** on 2,000 customers the model had not seen, contacting the riskiest
10% would reach **41% of all churners**. Contacting 10% at random would reach
about 10%.

![Dashboard](reports/figures/dashboard.png)

A one-page version for non-technical readers is in
[reports/summary.md](reports/summary.md).

## Who is leaving

The overall churn rate is 20.4%. These findings come from the queries in `sql/`.

- **Age:** 49.4% of customers aged 45-59 left, against 7.6% of those under 30.
- **Products:** customers with two products left least (7.6%). Of the 326
  customers with three or four products, most left, but this is a small group.
- **Country:** churn in Germany was 32.4%, about double France and Spain.
- **Activity:** inactive customers left more often than active ones, for both
  men and women.
- **Zero balances:** 36% of customers have a zero balance, but none of them are
  in Germany. That suggests balances were recorded differently by country.

![Churn by age](reports/figures/churn_by_age.png)

## Model

Scores are averages from 5-fold cross-validation on the training data. PR-AUC
was the deciding metric because only 1 in 5 customers left, so accuracy would
look good even for a model that finds no churners.

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Baseline (no skill) | 0.204 | 0.500 |
| Logistic regression | 0.460 | 0.755 |
| **XGBoost (selected)** | **0.700** | **0.863** |

**Held-out test set:** PR-AUC 0.709, ROC-AUC 0.862, precision 0.638 and recall
0.624 at a threshold of 0.336. The threshold was chosen on training data.

### Who to contact

| Customers contacted | Churners reached | Contacts who were churners |
|---|---|---|
| Riskiest 5% | 23.1% | 94.0% |
| Riskiest 10% | 41.0% | 83.5% |
| Riskiest 20% | 62.4% | 63.5% |
| Riskiest 30% | 74.9% | 50.8% |

### What drives the predictions

SHAP shows that age, number of products and activity matter most to the model.
This describes how the model scores customers. It does not show what causes them
to leave.

![SHAP summary](reports/figures/shap_summary.png)

## Fairness

Gender is not used as an input because adding it made almost no
difference to the cross-validated results (PR-AUC 0.701 with it, 0.700 without). The model's errors were still compared by gender and age:

| Group | Test customers | Churners | Recall | False positive rate |
|---|---|---|---|---|
| Female | 930 | 233 | 0.631 | 0.085 |
| Male | 1,070 | 174 | 0.615 | 0.095 |
| 18-29 | 331 | 20 | 0.150 | 0.006 |
| 30-44 | 1,189 | 174 | 0.408 | 0.057 |
| 45-59 | 380 | 187 | 0.872 | 0.389 |
| 60+ | 100 | 26 | 0.654 | 0.122 |

Results are similar for men and women but very uneven by age. The model misses
most younger churners and wrongly flags many customers aged 45-59 who stayed.
Removing age as well would cut PR-AUC from 0.700 to 0.570. A real bank would need
legal and compliance review before using age this way.

## Limitations

- Kaggle does not document where the data came from, so it may not represent
  real bank customers.
- The data has no dates, so the model cannot say when a customer will leave.
- It cannot show whether contacting a customer would change their decision. That
  needs a controlled trial.
- Some groups are small, such as the 20 churners aged 18-29.
- An earlier version that included gender was also scored on this test set.
  Gender was removed because of the cross-validation results.

## Run it

Needs Python 3.11 or newer.

1. Create and activate a virtual environment:
   `python -m venv .venv`, then `.venv\Scripts\activate` on Windows or
   `source .venv/bin/activate` on Mac and Linux.
2. Install the libraries: `pip install -r requirements.txt`
3. Download [the dataset](https://www.kaggle.com/datasets/adammaus/predicting-churn-for-bank-customers)
   and put `Churn_Modelling.csv` in `data/`. It is not included here because
   Kaggle lists its licence as unknown.
4. Run the full analysis: `python run_all.py`
5. Open the dashboard: `streamlit run app.py`
6. Run the tests: `python -m pytest`

Results may differ slightly with other library versions.

## Project structure

```
sql/                 Six analysis queries, run with DuckDB
src/data_checks.py   Data quality checks and cleaning
src/explore.py       Runs the queries and draws charts
src/train.py         Compares models and saves the best one
src/evaluate.py      Test results and contact planning
src/explain.py       SHAP explanations
src/fairness.py      Error rates by gender and age
app.py               Streamlit dashboard
run_all.py           Runs every step in order
reports/             Results, charts and summary
tests/               Tests that use made-up data
```
