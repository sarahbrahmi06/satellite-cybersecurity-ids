"""Train RF, XGBoost (fallback HistGradientBoosting) and Logistic Regression.

Run from the project root:  python -m src.train [--split temporal|stratified]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import preprocessing as pp

RESULTS = Path("results")
SEED = 42


def make_models(n_classes: int) -> dict:
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=15, class_weight="balanced",
            random_state=SEED, n_jobs=-1,
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=SEED, n_jobs=-1, eval_metric="mlogloss",
        )
    except Exception as exc:  # install problems -> documented fallback
        print(f"XGBoost unavailable ({exc}); using HistGradientBoostingClassifier")
        models["XGBoost"] = HistGradientBoostingClassifier(random_state=SEED)
    return models


def prepare(split: str):
    df = pp.load_csv()
    X, y = pp.build_features(df)
    y_enc, le = pp.encode_labels(y)
    if split == "temporal":
        X_tr, X_te, y_tr, y_te = pp.temporal_split(X, y_enc)
        missing = set(np.unique(y_enc)) - (set(np.unique(y_tr)) & set(np.unique(y_te)))
        if missing:
            names = [le.classes_[i] for i in sorted(missing)]
            raise SystemExit(
                f"Temporal split leaves classes {names} missing from train or test. "
                "The CSV is probably ordered by scenario. Inspect the label runs in "
                "notebook 01; use a blocked split per scenario (see pp.blocked_split) "
                "or --split stratified, and state the choice in the paper."
            )
    elif split == "blocked":
        X_tr, X_te, y_tr, y_te = pp.blocked_split(X, y_enc)
    else:
        X_tr, X_te, y_tr, y_te = pp.stratified_split(X, y_enc)
    return X_tr, X_te, y_tr, y_te, le


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["temporal", "blocked", "stratified"], default="temporal")
    args = ap.parse_args()

    (RESULTS / "metrics").mkdir(parents=True, exist_ok=True)
    X_tr, X_te, y_tr, y_te, le = prepare(args.split)
    print(f"split={args.split} train={len(X_tr)} test={len(X_te)} features={X_tr.shape[1]}")
    print("train classes:", dict(zip(*np.unique(y_tr, return_counts=True))))
    print("test classes:", dict(zip(*np.unique(y_te, return_counts=True))))

    rows = []
    for name, model in make_models(len(le.classes_)).items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0

        pred = model.predict(X_te)
        print(f"\n=== {name} ===")
        labels = list(range(len(le.classes_)))
        print(classification_report(y_te, pred, labels=labels,
                                    target_names=[str(c) for c in le.classes_], zero_division=0))
        rows.append(
            {
                "model": name,
                "split": args.split,
                "macro_f1": f1_score(y_te, pred, average="macro"),
                "macro_precision": precision_score(y_te, pred, average="macro", zero_division=0),
                "macro_recall": recall_score(y_te, pred, average="macro", zero_division=0),
                "train_time_s": train_time,
            }
        )
        joblib.dump(model, RESULTS / f"{name.replace(' ', '_')}_{args.split}.joblib")

    pd.DataFrame(rows).to_csv(RESULTS / "metrics" / f"detection_{args.split}.csv", index=False)
    (RESULTS / "metrics" / "config.json").write_text(
        json.dumps({"seed": SEED, "split": args.split, "classes": [str(c) for c in le.classes_],
                    "features": list(X_tr.columns)}, indent=2)
    )
    print("\nSaved metrics and models to results/")


if __name__ == "__main__":
    main()
