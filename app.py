"""Streamlit dashboard for the churn model. Run with: streamlit run app.py"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import (
    CLEAN_FILE, CONTACT_COST, CUSTOMER_VALUE, MODEL_FILE, SAVE_RATE, TARGET,
)
from evaluate import contact_results
from explain import explain
from fairness import age_band
from profit import break_even_risk, campaign_profit
from train import split_data

LABELS = {
    "Age": "Age", "NumOfProducts": "Products held", "IsActiveMember": "Active member",
    "Balance": "Balance", "CreditScore": "Credit score", "Tenure": "Tenure (years)",
    "EstimatedSalary": "Estimated salary", "HasCrCard": "Has credit card",
    "Geography_Germany": "Country: Germany", "Geography_France": "Country: France",
    "Geography_Spain": "Country: Spain",
}

st.set_page_config(page_title="Customer churn", layout="wide")
st.title("Bank customer churn")

if not (CLEAN_FILE.exists() and MODEL_FILE.exists()):
    st.warning("Add the dataset to the data folder, then run: python run_all.py")
    st.stop()


@st.cache_resource
def load_model(modified):
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_customers(modified):
    df = pd.read_csv(CLEAN_FILE)
    X_train, X_test, _, y_test = split_data(df)
    return df, X_train, X_test, y_test


modified = MODEL_FILE.stat().st_mtime
saved = load_model(modified)
df, X_train, X_test, y_test = load_customers(modified)
scores = pd.Series(saved["pipeline"].predict_proba(X_test)[:, 1], index=X_test.index)

overview, customer, planner = st.tabs(["Overview", "Customer risk", "Contact planner"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Customers", f"{len(df):,}")
    b.metric("Customers who left", f"{df[TARGET].sum():,}")
    c.metric("Churn rate", f"{df[TARGET].mean():.1%}")
    options = {"Age band": age_band(df["Age"]), "Country": df["Geography"],
               "Products held": df["NumOfProducts"].astype(str),
               "Activity": df["IsActiveMember"].map({1: "Active", 0: "Inactive"})}
    choice = st.selectbox("Compare churn by", list(options))
    rates = (df[TARGET].groupby(options[choice].rename(choice)).mean() * 100).round(1)
    st.bar_chart(rates.rename("Churn rate (%)"), y_label="Churn rate (%)")

with customer:
    st.caption("Customers from the test set, which the model did not see in training. "
               "Highest risk first.")
    picked = st.selectbox("Customer row", scores.sort_values(ascending=False).index,
                          format_func=lambda i: f"{i} (score {scores[i]:.2f})")
    level = "Flagged as at risk" if scores[picked] >= saved["threshold"] else "Not flagged"
    st.metric("Risk score", f"{scores[picked]:.2f}", level, delta_color="off",
              delta_arrow="off")
    left, right = st.columns(2)
    left.subheader("Details")
    left.dataframe(X_test.loc[picked].astype(str).rename(index=LABELS).rename("Value"))
    values = explain(saved["pipeline"], X_train, X_test.loc[[picked]])[0]
    reasons = pd.DataFrame({
        "Factor": [LABELS.get(n, n) for n in values.feature_names],
        "Effect": values.values,
    }).sort_values("Effect", key=abs, ascending=False).head(6)
    reasons["Effect"] = reasons["Effect"].map(
        lambda v: f"{'Raises' if v > 0 else 'Lowers'} score ({v:+.2f})")
    right.subheader("Main reasons")
    right.dataframe(reasons, hide_index=True)
    right.caption("These explain the model's score. They do not prove why a customer leaves.")

with planner:
    st.write(f"The test set has {len(y_test):,} customers, of whom {y_test.sum()} left.")
    number = st.slider("How many customers can we contact?", 20, len(y_test) // 2, 200, 10)
    result = contact_results(y_test, scores, number / len(y_test))
    a, b, c = st.columns(3)
    a.metric("Churners reached", result["churners_reached"])
    b.metric("Share of all churners", f"{result['churners_reached_pct']}%")
    c.metric("Contacts who were churners", f"{result['hit_rate_pct']}%")
    st.subheader("Is it worth it?")
    st.caption("These are example figures. Replace them with real costs.")
    a, b, c = st.columns(3)
    cost = a.number_input("Cost per contact (€)", 1, 500, CONTACT_COST)
    save_rate = b.slider("Contacted churners who stay (%)", 1, 100,
                         round(SAVE_RATE * 100)) / 100
    value = c.number_input("Value of keeping a customer (€)", 10, 10000,
                           CUSTOMER_VALUE, 10)
    chosen = scores.rank(ascending=False, method="first") <= number
    limit = break_even_risk(cost, save_rate, value)
    a, b, c = st.columns(3)
    a.metric("Expected profit", f"€{campaign_profit(y_test, chosen, cost, save_rate, value):,.0f}")
    b.metric("Suggested number to contact", f"{(scores >= limit).sum():,}")
    c.metric("Break-even risk", f"{limit:.0%}")
    st.subheader("Contact list")
    at_random = number * y_test.mean()
    st.write(f"Choosing {number} customers at random would reach about {at_random:.0f}.")
    ranked = X_test.assign(Score=scores.round(3)).sort_values("Score", ascending=False)
    contact_list = ranked.head(number).rename_axis("Customer row").reset_index()
    st.dataframe(contact_list, hide_index=True)
    st.download_button("Download contact list",
                       contact_list.to_csv(index=False), "contact_list.csv", "text/csv")
