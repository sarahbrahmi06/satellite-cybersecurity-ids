"""SHAP explainability for the Random Forest (Day 4).

Run:  python -m src.explain [--split temporal|stratified]
Produces global bar/beeswarm plots per attack class, and a table of top
features per class (also computed on the noised set to compare rankings).
SHAP importance is not causal evidence.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import preprocessing as pp
from src.train import prepare

RESULTS = Path("results")
FIG = RESULTS / "figures"


def shap_array(model, sample: pd.DataFrame) -> np.ndarray:
    """Return SHAP values shaped (n_samples, n_features, n_classes)."""
    explainer = shap.TreeExplainer(model)
    vals = explainer.shap_values(sample)
    if isinstance(vals, list):  # older SHAP: list of (n, f) per class
        vals = np.stack(vals, axis=-1)
    return np.asarray(vals)


def top_features(vals: np.ndarray, cols, classes, k: int = 10) -> pd.DataFrame:
    rows = []
    for ci, cname in enumerate(classes):
        imp = np.abs(vals[:, :, ci]).mean(axis=0)
        for rank, fi in enumerate(np.argsort(imp)[::-1][:k], 1):
            rows.append({"class": cname, "rank": rank, "feature": cols[fi], "mean_abs_shap": imp[fi]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["temporal", "blocked", "stratified"], default="temporal")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te, le = prepare(args.split)
    model = joblib.load(RESULTS / f"Random_Forest_{args.split}.joblib")
    sample = X_te.sample(min(args.n, len(X_te)), random_state=42)

    vals = shap_array(model, sample)
    cols = list(X_te.columns)

    # Global importance across all classes
    global_imp = np.abs(vals).mean(axis=(0, 2))
    order = np.argsort(global_imp)[::-1][:15][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([cols[i] for i in order], global_imp[order])
    ax.set_xlabel("Mean |SHAP| (all classes)")
    ax.set_title("Random Forest: global feature importance")
    fig.tight_layout()
    fig.savefig(FIG / "shap_importance.png", dpi=200)
    plt.close(fig)

    # Per-class beeswarm
    for ci, cname in enumerate(le.classes_):
        plt.figure()
        shap.summary_plot(vals[:, :, ci], sample, max_display=15, show=False)
        plt.title(f"SHAP summary: {cname}")
        plt.savefig(FIG / f"shap_summary_{str(cname).replace(' ', '_')}.png",
                    dpi=200, bbox_inches="tight")
        plt.close()

    top = top_features(vals, cols, le.classes_)
    top.to_csv(RESULTS / "metrics" / f"shap_top_features_{args.split}.csv", index=False)
    print(top.groupby("class").head(5).to_string(index=False))

    # Does noise change the features the model relies on?
    if pp.NOISED_PATH.exists():
        dn = pp.load_csv(pp.NOISED_PATH)
        Xn, _ = pp.build_features(dn, feature_cols=cols)
        Xn = Xn.fillna(X_tr.median())
        sn = Xn.sample(min(args.n, len(Xn)), random_state=42)
        vn = shap_array(model, sn)
        topn = top_features(vn, cols, le.classes_)
        topn.to_csv(RESULTS / "metrics" / f"shap_top_features_noised_{args.split}.csv", index=False)
        for cname in le.classes_:
            a = set(top[top["class"] == cname].feature)
            b = set(topn[topn["class"] == cname].feature)
            print(f"{cname}: top-10 overlap clean vs noised = {len(a & b)}/10")


if __name__ == "__main__":
    main()
