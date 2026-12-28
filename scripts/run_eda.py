"""Phase 1 EDA: imbalance, temporal fraud concentration, category risk, card profiles.

Run from the project root (after prepare_data.py):
    python scripts/run_eda.py

Writes reports/eda_report.md and PNG figures under reports/figures/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from fraudshield.config import FIGURES_DIR, PROCESSED_TX, REPORTS_DIR  # noqa: E402

FIG_WIDTH = 9


def _save(fig, name: str) -> str:
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def fraud_rate_by(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    grouped = frame.groupby(key)["is_fraud"].agg(["sum", "count"])
    grouped["rate"] = grouped["sum"] / grouped["count"].clip(lower=1)
    return grouped.sort_values("rate", ascending=False)


def main() -> None:
    df = pd.read_parquet(PROCESSED_TX)
    total = len(df)
    fraud = int(df["is_fraud"].sum())
    legit = total - fraud

    lines = [
        "# FraudShield Phase 1 - EDA Report",
        "",
        f"Rows analyzed: {total:,} (fraud: {fraud:,}, legitimate: {legit:,}, "
        f"fraud rate: {fraud / total:.4%}).",
        "",
        "## Class imbalance",
        "",
        f"- Fraud-to-legitimate ratio: 1 : {legit / max(fraud, 1):,.0f}",
        f"- Accuracy of a trivial all-legitimate model: {legit / total:.4%} "
        "(why accuracy is excluded as a target metric).",
        "",
        "## Cardholder profiles & cold start",
        "",
        f"- Unique cards: {df['card_token'].nunique():,}",
        f"- Transactions per card: median {df.groupby('card_token').size().median():.0f}, "
        f"max {df.groupby('card_token').size().max():,}",
        f"- Cold-start rows (first transaction of a card, is_first_tx=1): "
        f"{int(df['is_first_tx'].sum()):,} ({df['is_first_tx'].mean():.3%} of rows).",
        "",
        "## Fraud concentration",
        "",
    ]

    by_hour = df.groupby("hour_of_day")["is_fraud"].agg(["sum", "count"])
    by_hour["rate"] = by_hour["sum"] / by_hour["count"]
    peak_hour = int(by_hour["rate"].idxmax())
    lines.append(
        f"- Peak fraud-rate hour of day: {peak_hour:02d}:00 UTC "
        f"({by_hour.loc[peak_hour, 'rate']:.2%} of that hour's transactions)."
    )

    by_dow = df.groupby("day_of_week")["is_fraud"].agg(["sum", "count"])
    by_dow["rate"] = by_dow["sum"] / by_dow["count"]
    worst_dow = int(by_dow["rate"].idxmax())
    lines.append(
        f"- Highest-risk weekday (0=Mon): {worst_dow} "
        f"({by_dow.loc[worst_dow, 'rate']:.2%})."
    )

    by_cat = fraud_rate_by(df, "category")
    top_cats = by_cat.head(8)
    lines += [
        "",
        "Top categories by fraud rate:",
        "",
        "| Category | Fraud rows | Rows | Fraud rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, row in top_cats.iterrows():
        lines.append(
            f"| {cat} | {int(row['sum']):,} | {int(row['count']):,} | {row['rate']:.2%} |"
        )

    amt_stats = df.groupby("is_fraud")["amount"].describe().round(2)
    lines += [
        "",
        "## Amount distribution by class",
        "",
        "```",
        amt_stats.to_string(),
        "```",
        "",
        f"- Median fraudulent amount: {df.loc[df['is_fraud'] == 1, 'amount'].median():.2f}; "
        f"median legitimate: {df.loc[df['is_fraud'] == 0, 'amount'].median():.2f}.",
        f"- Rows with amount_to_card_avg >= 5: "
        f"{int((df['amount_to_card_avg'] >= 5).sum()):,} "
        f"(fraud share within them: "
        f"{df.loc[df['amount_to_card_avg'] >= 5, 'is_fraud'].mean():.2%}).",
        f"- Rows with tx_count_1h >= 3: {int((df['tx_count_1h'] >= 3).sum()):,}.",
        f"- Median card-to-merchant distance (fraud vs legit): "
        f"{df.loc[df['is_fraud'] == 1, 'dist_card_merchant_km'].median():.1f} km vs "
        f"{df.loc[df['is_fraud'] == 0, 'dist_card_merchant_km'].median():.1f} km.",
        "",
        "## Figures",
        "",
    ]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4))
    ax.bar(by_hour.index, by_hour["rate"] * 100)
    ax.set_xlabel("Hour of day (UTC)")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Fraud rate by hour of day")
    _save(fig, "fraud_rate_by_hour.png")

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4))
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    ax.bar(range(len(by_dow)), by_dow["rate"] * 100)
    ax.set_xticks(range(len(by_dow)))
    ax.set_xticklabels([dow_labels[i] for i in by_dow.index])
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Fraud rate by day of week")
    _save(fig, "fraud_rate_by_dow.png")

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 6))
    top_lot = by_cat.head(12).iloc[::-1]
    ax.barh(top_lot.index, top_lot["rate"] * 100)
    ax.set_xlabel("Fraud rate (%)")
    ax.set_title("Fraud rate by merchant category")
    _save(fig, "fraud_rate_by_category.png")

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 4))
    bins = [0, 10, 25, 50, 100, 200, 500, 1000, 2500]
    labels = [f"{bins[i]}-{bins[i + 1]}" for i in range(len(bins) - 1)]
    for label, series in (
        (0, df.loc[df["is_fraud"] == 0, "amount"]),
        (1, df.loc[df["is_fraud"] == 1, "amount"]),
    ):
        counts = pd.cut(series, bins=bins).value_counts(sort=False).reindex(labels, fill_value=0)
        share = counts / counts.sum()
        ax.plot(range(len(share)), share.values, marker="o", label=f"class={label}")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30)
    ax.set_ylabel("Share of class (%)")
    ax.set_title("Amount distribution by class")
    ax.legend()
    _save(fig, "amount_dist_by_class.png")

    for name in (
        "fraud_rate_by_hour.png",
        "fraud_rate_by_dow.png",
        "fraud_rate_by_category.png",
        "amount_dist_by_class.png",
    ):
        lines.append(f"- figures/{name}")

    (REPORTS_DIR / "eda_report.md").write_text("\n".join(lines) + "\n")
    print(f"eda report -> {REPORTS_DIR / 'eda_report.md'}")


if __name__ == "__main__":
    main()
