"""Day 5 evaluation: confusion matrices, latency, model size, noise robustness.

Run after train.py:  python -m src.evaluate [--split temporal|stratified]
"""
from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

from src import preprocessing as pp
from src.train import prepare

RESULTS = Path("results")
FIG = RESULTS / "figures"
NAMES = ["Random Forest", "XGBoost", "Logistic Regression"]


def model_size_kb(model) -> float:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes / 1024


def latency_per_record_ms(model, X, repeats: int = 5, batch: int = 1) -> float:
    """Mean latency per record. batch=1 approximates streaming telemetry."""
    n = min(len(X), 200)
    Xs = X.iloc[:n]
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        for i in range(0, n, batch):
            model.predict(Xs.iloc[i : i + batch])
        best = min(best, (time.perf_counter() - t0) / n)
    return best * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["temporal", "blocked", "stratified"], default="blocked")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te, le = prepare(args.split)

    # Noised data: same feature columns, same label encoding. It is derived
    # from the raw set -> robustness stress test, NOT independent validation.
    noised_ok = pp.NOISED_PATH.exists()
    if noised_ok:
        dn = pp.load_csv(pp.NOISED_PATH)
        missing = [c for c in X_tr.columns if c not in dn.columns]
        if missing:
            print(f"Shifted file lacks {len(missing)} training features; missing values use clean-training medians.")
        Xn, yn = pp.build_features(dn, feature_cols=list(X_tr.columns))
        Xn = Xn.fillna(X_tr.median())
        known = yn.isin(le.classes_)
        Xn, yn = Xn[known], le.transform(yn[known])
    else:
        print("data/noised_dataset.csv not found; skipping robustness.")

    rows = []
    for name in NAMES:
        path = RESULTS / f"{name.replace(' ', '_')}_{args.split}.joblib"
        if not path.exists():
            print(f"missing {path}; run src.train first")
            continue
        model = joblib.load(path)
        pred = model.predict(X_te)
        row = {
            "model": name,
            "macro_f1_clean": f1_score(y_te, pred, average="macro"),
            "latency_ms_per_record": latency_per_record_ms(model, X_te),
            "model_size_kb": model_size_kb(model),
        }
        if noised_ok:
            row["macro_f1_noised"] = f1_score(yn, model.predict(Xn), average="macro")
            row["f1_drop"] = row["macro_f1_clean"] - row["macro_f1_noised"]
        rows.append(row)

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(
            y_te, pred, display_labels=le.classes_, ax=ax, xticks_rotation=45, colorbar=False
        )
        ax.set_title(f"{name} ({args.split} split)")
        fig.tight_layout()
        fig.savefig(FIG / f"confusion_{name.replace(' ', '_')}.png", dpi=200)
        plt.close(fig)

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "metrics" / f"efficiency_robustness_{args.split}.csv", index=False)
    print(res.round(4).to_string(index=False))

    # F1 vs latency trade-off plot
    if res.empty:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in res.iterrows():
        ax.scatter(r["latency_ms_per_record"], r["macro_f1_clean"], s=80)
        ax.annotate(r["model"], (r["latency_ms_per_record"], r["macro_f1_clean"]),
                    textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("Latency per record (ms, batch=1)")
    ax.set_ylabel("Macro F1")
    ax.set_title("Detection performance vs computational cost")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "f1_vs_latency.png", dpi=200)


if __name__ == "__main__":
    main()
