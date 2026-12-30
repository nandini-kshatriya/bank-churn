# Bank Customer Churn Prediction and Retention

Which bank customers are likely to leave, who should the bank contact first, and
when is contacting them worth the cost?

Built with Python, SQL (DuckDB), scikit-learn, XGBoost, SHAP, Fairlearn, FastAPI,
Streamlit and Docker.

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

## Results

`run_all.py` rewrites this section, so it always matches the latest run.

<!-- results:start -->
**Main result:** on 2,000 unseen customers, contacting the riskiest 10%
would reach **41% of churners** (95% interval 38-44%).
Contacting 10% at random would reach about 10%.

### Model comparison

Average scores from 5-fold cross-validation on the training data. PR-AUC was the
deciding metric because only 1 in 5 customers left, so accuracy would look good
even for a model that finds no churners.

| Model | PR-AUC | ROC-AUC |
| --- | --- | --- |
| Baseline | 0.204 | 0.500 |
| Logistic regression | 0.460 | 0.754 |
| **XGBoost (selected)** | 0.700 | 0.863 |
| XGBoost (tuned) | 0.701 | 0.863 |

The tuned model came from a random search of 40 settings. It is only used if it
beats the simpler model by at least 0.005 PR-AUC.

### Held-out test set

PR-AUC 0.709 (95% interval 0.67-0.75), ROC-AUC 0.862, precision 0.638
and recall 0.624 at a threshold of 0.336, chosen on training data.

| Customers contacted | Churners reached | Contacts who were churners |
| --- | --- | --- |
| Riskiest 5% | 23.1% | 94.0% |
| Riskiest 10% | 41.0% | 83.5% |
| Riskiest 20% | 62.4% | 63.5% |
| Riskiest 30% | 74.9% | 50.8% |

### Can the risk scores be trusted as probabilities?

On average, predicted and actual churn differ by 1.6 percentage points across ten
risk groups. This matters because the profit analysis uses the scores as
probabilities.

![Calibration](reports/figures/calibration.png)

### How many customers are worth contacting?

The dataset has no cost data, so this uses **example assumptions**: €20 per
contact, 20% of contacted churners stay, and each is worth €500. Contact then
pays off when churn risk is above 20%.

| Plan | Customers contacted | Expected profit |
|---|---|---|
| Contact everyone | 2,000 | €700 |
| **Use the break-even rule** | 640 | **€18,200** (95% interval €15,600-€21,061) |

The interval covers sampling error only, not wrong assumptions. Results for other
costs and save rates are in `reports/profit_sensitivity.csv`.

![Profit curve](reports/figures/profit_curve.png)

### Fairness

Gender is not a model input. In cross-validation, PR-AUC was 0.701 with it and
0.700 without. Errors were still compared by gender and age:

| Group | Customers | Churners | Recall | False positive rate |
| --- | --- | --- | --- | --- |
| Female | 930 | 233 | 0.631 | 0.085 |
| Male | 1,070 | 174 | 0.615 | 0.095 |
| 18-29 | 331 | 20 | 0.150 | 0.006 |
| 30-44 | 1,189 | 174 | 0.408 | 0.057 |
| 45-59 | 380 | 187 | 0.872 | 0.389 |
| 60+ | 100 | 26 | 0.654 | 0.122 |

Errors vary far more by age than by gender. Removing age as well would cut PR-AUC to
0.570. A real bank would need legal and compliance review before using age
this way.
<!-- results:end -->

### What drives the predictions

SHAP shows that age, number of products and activity matter most to the model.
This describes how the model scores customers. It does not show what causes them
to leave.

![SHAP summary](reports/figures/shap_summary.png)

## Limitations

- Kaggle does not document where the data came from, so it may not represent
  real bank customers.
- The campaign costs, save rate and customer value are assumptions.
- The data has no dates, so the model cannot say when a customer will leave.
- It cannot show whether contacting a customer would change their decision. That
  needs a controlled trial.
- Some groups are small, such as the 20 churners aged 18-29.
- Earlier versions of the model were scored on this same test set. Model choices
  were made on cross-validation results, but new data would be a fairer test.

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
6. Start the API: `uvicorn api:app`, then open http://localhost:8000/docs
7. Run the tests: `python -m pytest`

To run the API in Docker after step 4:

```
docker build -t bank-churn .
docker run -p 8000:8000 bank-churn
```

## Project structure

```
sql/                 Six analysis queries, run with DuckDB
src/data_checks.py   Data quality checks and cleaning
src/explore.py       Runs the queries and draws charts
src/train.py         Compares and tunes models, saves the best one
src/evaluate.py      Test results with 95% intervals, contact planning
src/calibration.py   Checks whether risk scores match reality
src/profit.py        Break-even rule and campaign profit
src/explain.py       SHAP explanations
src/fairness.py      Error rates by gender and age
src/report.py        Writes results into the README and summary
api.py               FastAPI prediction service
app.py               Streamlit dashboard
run_all.py           Runs every step in order
reports/             Results, charts and summary
tests/               Tests that use made-up data
```
