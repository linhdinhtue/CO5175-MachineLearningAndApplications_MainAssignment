"""GBDT ablation study and mean |SHAP| analysis on data/raw/realestate.data.

Predicts log10(listPrice) in VND using GradientBoostingRegressor across an
ablation grid of (n_estimators, max_depth), then computes exact TreeSHAP
feature attributions (via `shap.TreeExplainer` if available, or an exact
pure-NumPy TreeSHAP fallback) and groups one-hot columns by original property.

Usage:
    python -m experiments.modeling.realestate_gbdt
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "realestate.data"
OUT_DIR = ROOT / "results" / "realestate_gbdt"
LATEX_IMG_DIR = ROOT / "reports" / "latex" / "images"


def _coalesce(df: pd.DataFrame, cols: list) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype="object")
    for c in cols:
        if c in df.columns:
            out = out.where(out.notna(), df[c])
    return out


def load_realestate(path: Path = DATA_PATH) -> tuple:
    """Parse NDJSON listings and extract clean property features + log10(price)."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line).get("_source", {}))
    raw = pd.json_normalize(rows)

    price = pd.to_numeric(_coalesce(raw, ["listPrice", "listingPrice"]), errors="coerce")
    df = pd.DataFrame({
        "lotSizeArea": pd.to_numeric(raw.get("lotSizeArea"), errors="coerce"),
        "buildingArea": pd.to_numeric(
            _coalesce(raw, ["buildingAreaTotal", "buildingArea", "livingArea"]), errors="coerce"
        ),
        "bedrooms": pd.to_numeric(
            _coalesce(raw, ["bedroomsTotal", "bedsTotal", "bedrooms"]), errors="coerce"
        ),
        "bathrooms": pd.to_numeric(
            _coalesce(raw, ["bathroomsTotalDecimal", "bathroomsTotal", "bathroomsFull", "bathsTotal", "bathrooms"]),
            errors="coerce",
        ),
        "stories": pd.to_numeric(
            _coalesce(raw, ["storiesTotal", "storiesCount", "stories", "numberOfStories", "architecturalFloorCount"]),
            errors="coerce",
        ),
        "latitude": pd.to_numeric(raw.get("latitude"), errors="coerce"),
        "longitude": pd.to_numeric(raw.get("longitude"), errors="coerce"),
        "propertySubType": raw.get("propertySubType").fillna("Missing").astype(str),
        "city": _coalesce(raw, ["geocoder.city", "city"]).fillna("Missing").astype(str),
        "district": _coalesce(raw, ["geocoder.city_district", "geocoder.borough"]).fillna("Missing").astype(str),
        "price": price,
    })

    # Keep valid VND sale prices (100M to 1,000B VND) and plausible Vietnam coordinates
    mask = (
        df["price"].between(1e8, 1e12)
        & df["latitude"].between(8.0, 24.0)
        & df["longitude"].between(102.0, 110.0)
    )
    df = df.loc[mask].reset_index(drop=True)

    # Collapse rare categories to top-10 to keep one-hot encoding compact
    for col in ["propertySubType", "city", "district"]:
        top = df[col].value_counts().nlargest(10).index
        df[col] = df[col].where(df[col].isin(top), "Other")

    y = np.log10(df["price"].to_numpy(dtype=float))
    X = df.drop(columns=["price"])
    return X, y


def build_gbdt_pipeline(X: pd.DataFrame, n_estimators: int, max_depth: int, learning_rate: float, seed: int) -> Pipeline:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False)),
        ]), cat_cols),
    ])
    clf = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=seed,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def _tree_shap_batch(tree, X_enc: np.ndarray, lr: float, sv_out: np.ndarray) -> None:
    """Exact path-dependent TreeSHAP (Lundberg et al., 2018 Algorithm 2) for one tree over X_enc."""
    children_left = tree.children_left
    children_right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    values = tree.value.reshape(-1)
    node_samples = tree.n_node_samples.astype(float)

    def extend(path, p_z, p_o, p_i):
        m = len(path)
        new_path = [item[:] for item in path]
        new_path.append([p_i, p_z, p_o, 1.0 if m == 0 else 0.0])
        for i in range(m - 1, -1, -1):
            new_path[i + 1][3] += p_o * new_path[i][3] * (i + 1) / (m + 1)
            new_path[i][3] = p_z * new_path[i][3] * (m - i) / (m + 1)
        return new_path

    def unwind(path, i):
        m = len(path) - 1
        p_z, p_o, n_val = path[i][1], path[i][2], path[m][3]
        out = [item[:] for item in path[:i] + path[i + 1:]]
        if p_o != 0:
            for j in range(m - 1, -1, -1):
                d = path[j][3]
                out[j][3] = n_val * (m + 1) / ((j + 1) * p_o)
                n_val = d - out[j][3] * p_z * (m - j) / (m + 1)
        else:
            for j in range(m - 1, -1, -1):
                out[j][3] = (path[j][3] * (m + 1)) / (p_z * (m - j))
        return out

    def unwound_sum(path, i):
        return sum(item[3] for item in unwind(path, i))

    for row_idx in range(X_enc.shape[0]):
        x = X_enc[row_idx]
        phi = sv_out[row_idx]

        def recurse(node, path, p_z, p_o, p_i):
            cur_path = extend(path, p_z, p_o, p_i)
            if children_left[node] == -1:
                v_lr = lr * values[node]
                for i in range(1, len(cur_path)):
                    w = unwound_sum(cur_path, i)
                    f_idx, pz_i, po_i = cur_path[i][0], cur_path[i][1], cur_path[i][2]
                    phi[f_idx] += w * (po_i - pz_i) * v_lr
                return

            f_idx = feature[node]
            hot = children_left[node] if x[f_idx] <= threshold[node] else children_right[node]
            cold = children_right[node] if hot == children_left[node] else children_left[node]

            in_z, in_o = 1.0, 1.0
            k_idx = next((idx for idx, item in enumerate(cur_path) if item[0] == f_idx), None)
            if k_idx is not None:
                in_z, in_o = cur_path[k_idx][1], cur_path[k_idx][2]
                cur_path = unwind(cur_path, k_idx)

            n_node = node_samples[node]
            recurse(hot, cur_path, in_z * node_samples[hot] / n_node, in_o, f_idx)
            recurse(cold, cur_path, in_z * node_samples[cold] / n_node, 0.0, f_idx)

        recurse(0, [], 1.0, 1.0, -1)


def compute_gbdt_shap(pipe: Pipeline, X_explain: pd.DataFrame) -> tuple:
    """Return (shap_matrix, base_value, max_additivity_error) over encoded columns."""
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]
    X_enc = pre.transform(X_explain)

    try:
        import shap
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_enc)
        base = float(np.asarray(explainer.expected_value).ravel()[0])
    except ImportError:
        base = float(clf.init_.constant_.ravel()[0]) + clf.learning_rate * sum(
            float(est.tree_.value[0, 0, 0]) for est in clf.estimators_.ravel()
        )
        sv = np.zeros_like(X_enc, dtype=float)
        lr = clf.learning_rate
        for est in clf.estimators_.ravel():
            _tree_shap_batch(est.tree_, X_enc, lr, sv)

    preds = clf.predict(X_enc)
    max_err = float(np.max(np.abs((base + sv.sum(axis=1)) - preds)))
    return sv, base, max_err


def group_encoded_shap(sv: np.ndarray, pre: ColumnTransformer, X: pd.DataFrame) -> pd.DataFrame:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    ohe = pre.named_transformers_["cat"].named_steps["ohe"]
    groups = list(num_cols)
    for col, cats in zip(cat_cols, ohe.categories_):
        groups.extend([col] * len(cats))
    df_sv = pd.DataFrame(sv, columns=groups)
    return df_sv.T.groupby(level=0, sort=False).sum().T


def plot_mean_shap(mean_shap: pd.Series, out_path: Path) -> None:
    s = mean_shap.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    bars = ax.barh(s.index, s.values, color="#1B4F72", height=0.62)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.5)
    ax.set_xlim(0, s.max() * 1.18)
    ax.set_xlabel("Mean |SHAP| (log10 VND)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    seed = 42
    X, y = load_realestate()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)

    ablation_configs = [
        {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1},
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
        {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.1},
        {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.1},
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1},
        {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1},
    ]

    ablation_rows = []
    best_pipe, best_r2 = None, -np.inf
    for cfg in ablation_configs:
        pipe = build_gbdt_pipeline(X_train, seed=seed, **cfg)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        preds = pipe.predict(X_test)
        r2 = float(r2_score(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        trees = pipe.named_steps["clf"].estimators_.ravel()
        ablation_rows.append({
            **cfg,
            "test_r2": r2,
            "test_rmse_log10": rmse,
            "test_mae_log10": mae,
            "fit_seconds": fit_s,
            "n_nodes": int(sum(t.tree_.node_count for t in trees)),
            "n_leaves": int(sum(t.tree_.n_leaves for t in trees)),
        })
        if r2 > best_r2:
            best_r2 = r2
            best_pipe = pipe

    ablation_df = pd.DataFrame(ablation_rows)

    n_explain = min(200, len(X_test))
    X_ex = X_test.sample(n=n_explain, random_state=seed)
    sv, base, max_err = compute_gbdt_shap(best_pipe, X_ex)
    grouped_sv = group_encoded_shap(sv, best_pipe.named_steps["pre"], X_train)
    mean_shap = grouped_sv.abs().mean().sort_values(ascending=False)
    shap_df = pd.DataFrame({
        "property": mean_shap.index,
        "mean_abs_shap": mean_shap.values,
        "rank": range(1, len(mean_shap) + 1),
    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation_df.to_csv(OUT_DIR / "ablation_results.csv", index=False)
    shap_df.to_csv(OUT_DIR / "mean_shap.csv", index=False)
    plot_mean_shap(mean_shap, OUT_DIR / "mean_shap_realestate.png")
    plot_mean_shap(mean_shap, LATEX_IMG_DIR / "mean_shap_realestate.png")

    summary = {
        "n_total_clean": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_explain": int(n_explain),
        "best_r2": best_r2,
        "shap_base_value": base,
        "shap_max_additivity_error": max_err,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== RealEstate GBDT Ablation ===")
    print(ablation_df.round(4).to_string(index=False))
    print("\n=== Mean |SHAP| of Properties (n_explain =", n_explain, ") ===")
    print(shap_df.round(4).to_string(index=False))
    print("\nSummary:", summary)


if __name__ == "__main__":
    main()
