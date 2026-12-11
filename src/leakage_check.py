"""Which single columns almost solve the task on their own?

Run:  python -m src.leakage_check
Fits a shallow decision tree on ONE column at a time (blocked split) and
prints macro F1. A column scoring near 1.0 alone is an identifier or
scenario fingerprint, not attack behaviour: consider adding it to DROP_COLUMNS.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from src import preprocessing as pp


def main() -> None:
    df = pp.load_csv()
    X, y = pp.build_features(df, drop=[])  # nothing dropped: audit everything
    y_enc, _ = pp.encode_labels(y)
    X_tr, X_te, y_tr, y_te = pp.blocked_split(X, y_enc)
    X_tr, X_te = pp.impute_from_training_medians(X_tr, X_te)

    rows = []
    for col in X.columns:
        tree = DecisionTreeClassifier(max_depth=4, random_state=42)
        tree.fit(X_tr[[col]], y_tr)
        f1 = f1_score(y_te, tree.predict(X_te[[col]]), average="macro")
        rows.append((col, f1, X[col].nunique()))
    out = pd.DataFrame(rows, columns=["column", "single_col_macro_f1", "nunique"])
    out = out.sort_values("single_col_macro_f1", ascending=False)
    pd.set_option("display.width", 120)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
