"""Reproduce the EDA summary tables (dataset overview, numeric stats, categorical stats)
used in the LaTeX report from the raw UCI Adult files.

Usage:
    python -m experiments.data.eda_tables
"""
from pathlib import Path

import pandas as pd

from src.common.artifacts import ROOT
from src.data.loader import TARGET, describe, load_raw


def build_overview_table(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Summarize row counts, class balance, duplicates, and missing values."""
    rows = []
    for name, df in [("Train", train), ("Test", test)]:
        info = describe(df)
        n = info["n_rows"]
        n_pos = info["label_counts"].get(">50K", 0)
        n_neg = info["label_counts"].get("<=50K", 0)
        missing_str = ", ".join(f"{col} ({cnt:,})" for col, cnt in info["missing_per_column"].items())
        rows.append({
            "split": name,
            "n_rows": n,
            "<=50K": n_neg,
            ">50K": n_pos,
            "pos_pct": round(100.0 * n_pos / n, 2),
            "n_duplicates": info["n_duplicates"],
            "rows_with_any_missing": int(df.isna().any(axis=1).sum()),
            "missing_per_column": missing_str,
        })
    return pd.DataFrame(rows)


def build_numeric_table(train: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics (mean, std, min, median, Q3, max) for numeric columns."""
    desc = train.select_dtypes(include="number").describe().T
    return desc[["mean", "std", "min", "50%", "75%", "max"]].rename(
        columns={"50%": "median", "75%": "q3"}
    )


def build_categorical_table(train: pd.DataFrame) -> pd.DataFrame:
    """Summarize valid counts, cardinality, and top category for categorical columns."""
    n = len(train)
    rows = []
    for col in train.select_dtypes(exclude="number").columns:
        if col == TARGET:
            continue
        s = train[col].dropna()
        vc = s.value_counts()
        top_val = vc.index[0]
        top_cnt = int(vc.iloc[0])
        rows.append({
            "feature": col,
            "valid_count": int(len(s)),
            "n_unique": int(s.nunique()),
            "top_category": top_val,
            "top_freq": top_cnt,
            "top_pct": round(100.0 * top_cnt / n, 2),
        })
    return pd.DataFrame(rows)


def build_extra_eda_stats(train: pd.DataFrame) -> dict:
    """Compute zero-inflation rates and Pearson correlations with binary target."""
    y = (train[TARGET] == ">50K").astype(int)
    num_df = train.select_dtypes(include="number")
    return {
        "capital_gain_zero_pct": round(100.0 * float((train["capital-gain"] == 0).mean()), 2),
        "capital_loss_zero_pct": round(100.0 * float((train["capital-loss"] == 0).mean()), 2),
        "pearson_corr_with_income": num_df.corrwith(y).round(4).to_dict(),
    }


def main(out_dir: Path = ROOT / "results" / "eda_tables") -> None:
    train, test = load_raw()

    overview = build_overview_table(train, test)
    numeric = build_numeric_table(train)
    categorical = build_categorical_table(train)
    extras = build_extra_eda_stats(train)

    out_dir.mkdir(parents=True, exist_ok=True)
    overview.to_csv(out_dir / "eda_overview.csv", index=False)
    numeric.to_csv(out_dir / "eda_numeric.csv")
    categorical.to_csv(out_dir / "eda_categorical.csv", index=False)

    print("=== Table 1: Dataset Overview ===")
    print(overview.to_string(index=False))
    print("\n=== Table 2: Numeric Features (Train) ===")
    print(numeric.round(2).to_string())
    print("\n=== Table 3: Categorical Features (Train) ===")
    print(categorical.to_string(index=False))
    print("\n=== Extra EDA Stats (Train) ===")
    print(f"capital-gain == 0: {extras['capital_gain_zero_pct']}%")
    print(f"capital-loss == 0: {extras['capital_loss_zero_pct']}%")
    print("Pearson r with (>50K):", extras["pearson_corr_with_income"])
    print(f"\nSaved CSV tables to: {out_dir}")


if __name__ == "__main__":
    main()
