"""Reproduce the EDA summary tables (dataset overview, numeric stats, categorical stats)
used in the LaTeX report from the raw UCI Adult files.

Usage:
    python -m experiments.data.eda_tables
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def _style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save_fig(fig, out_path: Path) -> None:
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_eda_figures(train: pd.DataFrame, out_dir: Path) -> list:
    """Generate separate EDA figures for each key metric/perspective."""
    y = (train[TARGET] == ">50K").astype(int)
    df = train.assign(y=y)
    plt.rcParams.update({"font.size": 10})
    saved = []

    # 1. Positive rate (>50K) by sex & race
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    groups = [("All Train", y.mean() * 100, len(df))]
    for g in ["Male", "Female"]:
        sub = df.loc[df["sex"] == g, "y"]
        groups.append((f"sex: {g}", sub.mean() * 100, len(sub)))
    for g in ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"]:
        sub = df.loc[df["race"] == g, "y"]
        groups.append((f"race: {g}", sub.mean() * 100, len(sub)))
    labels, vals, counts = zip(*groups)
    colors = ["#4C566A", "#2E6F9E", "#5B9BD5", "#3B7A57", "#6B8E23", "#8FBC8F", "#A3BE8C", "#B48EAD"]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], height=0.62)
    for bar, n_grp in zip(bars, counts[::-1]):
        w = bar.get_width()
        ax.text(w + 0.8, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% (n={n_grp:,})", va="center", fontsize=8.5)
    ax.set_xlim(0, 48)
    ax.set_xlabel("Tỷ lệ thu nhập >50K (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    _style_ax(ax)
    p1 = out_dir / "eda_group_rates.png"
    _save_fig(fig, p1)
    saved.append(p1)

    # 2. Age distribution by income class
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=180)
    bins = range(15, 95, 4)
    ax.hist(df.loc[df["y"] == 0, "age"], bins=bins, density=True, alpha=0.55, color="#5B7C99", label="<=50K (75.9%)")
    ax.hist(df.loc[df["y"] == 1, "age"], bins=bins, density=True, alpha=0.65, color="#D95F02", label=">50K (24.1%)")
    ax.set_xlabel("Tuổi (age)")
    ax.set_ylabel("Mật độ")
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    _style_ax(ax)
    p2 = out_dir / "eda_age_distribution.png"
    _save_fig(fig, p2)
    saved.append(p2)

    # 3. >50K rate by education-num
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=180)
    edu_rate = df.groupby("education-num")["y"].agg(["mean", "count"])
    ax.plot(edu_rate.index, edu_rate["mean"] * 100, marker="o", color="#1B4F72", linewidth=2, markersize=5.5)
    ax.fill_between(edu_rate.index, 0, edu_rate["mean"] * 100, color="#1B4F72", alpha=0.12)
    ax.set_xlabel("Số năm học (education-num)")
    ax.set_ylabel("Tỷ lệ >50K (%)")
    ax.set_ylim(0, 82)
    ax.grid(True, linestyle="--", alpha=0.35)
    _style_ax(ax)
    p3 = out_dir / "eda_education_rate.png"
    _save_fig(fig, p3)
    saved.append(p3)

    # 4. Missing values & zero-inflation summary
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=180)
    dq_labels = [
        "capital-loss == 0",
        "capital-gain == 0",
        "Thiếu occupation (?)",
        "Thiếu workclass (?)",
        "Thiếu native-country (?)",
    ]
    dq_vals = [
        float((train["capital-loss"] == 0).mean() * 100),
        float((train["capital-gain"] == 0).mean() * 100),
        float(train["occupation"].isna().mean() * 100),
        float(train["workclass"].isna().mean() * 100),
        float(train["native-country"].isna().mean() * 100),
    ]
    dq_colors = ["#B03A2E", "#CB4335", "#D4AC0D", "#D4AC0D", "#E59866"]
    bars = ax.barh(dq_labels[::-1], dq_vals[::-1], color=dq_colors[::-1], height=0.58)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=9)
    ax.set_xlim(0, 114)
    ax.set_xlabel("Tỷ lệ trên tập Train (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    _style_ax(ax)
    p4 = out_dir / "eda_missing_zeros.png"
    _save_fig(fig, p4)
    saved.append(p4)

    return saved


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
    plot_eda_figures(train, out_dir)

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
    print(f"\nSaved CSV tables and figure to: {out_dir}")


if __name__ == "__main__":
    main()
