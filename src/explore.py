"""Step 2: run the SQL queries and draw charts of who is leaving."""
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import CLEAN_FILE, FIGURES_DIR, SQL_DIR, TARGET

BLUE = "#2563a8"


def run_query(df, sql):
    """Run one SQL query against the customer table, named churn."""
    with duckdb.connect() as con:
        con.register("churn", df)
        return con.execute(sql).df()


def bar_chart(result, x, title, xlabel, filename, average):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=result[x].astype(str), y=result["churn_rate_pct"], color=BLUE, ax=ax)
    ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=3)
    ax.axhline(average, color="grey", linestyle="--", linewidth=1,
               label=f"Average {average:.1f}%")
    ax.set(title=title, xlabel=xlabel, ylabel="Churn rate (%)",
           ylim=(0, result["churn_rate_pct"].max() * 1.18))
    ax.legend(frameon=False)
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_FILE)
    average = df[TARGET].mean() * 100

    results = {}
    for path in sorted(SQL_DIR.glob("*.sql")):
        results[path.stem[:2]] = run_query(df, path.read_text(encoding="utf-8"))
        print(f"\n{path.stem}\n{results[path.stem[:2]].to_string(index=False)}")

    bar_chart(results["01"], "age_band", "Churn by age", "Age band",
              "churn_by_age.png", average)
    bar_chart(results["02"], "country", "Churn by country", "Country",
              "churn_by_country.png", average)
    bar_chart(results["03"], "products", "Churn by number of products",
              "Products held", "churn_by_products.png", average)
    activity = results["04"].copy()
    activity["group"] = activity["activity"] + ", " + activity["gender"].str.lower()
    bar_chart(activity, "group", "Churn by activity and gender", "Customer group",
              "churn_by_activity_gender.png", average)


if __name__ == "__main__":
    main()
