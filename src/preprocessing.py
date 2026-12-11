"""Loading, auditing and splitting the CuCD-ID dataset.

Column names in CuCD-ID are not hard-coded here beyond the label. Run
`audit_columns` on Day 2 and put any identifier / label-derived / metadata
columns into DROP_COLUMNS below before trusting any score.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

RAW_PATH = Path("data/raw_dataset.csv")
NOISED_PATH = Path("data/noised_dataset.csv")
LABEL_COL = "Label"

# Fill in after the Day 2 leakage audit (IDs, timestamps, scenario names,
# any column derived from the label).
DROP_COLUMNS: list[str] = ["MsgId", "ApId", "CmdCode", "TimeRadians", "SequenceCount"]

def load_csv(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.dropna(subset=[LABEL_COL]).reset_index(drop=True)


def audit_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column summary to spot leakage: dtype, missing, uniqueness, and
    how strongly a column alone separates the classes."""
    rows = []
    y = df[LABEL_COL]
    for col in df.columns:
        if col == LABEL_COL:
            continue
        s = df[col]
        nunique = s.nunique(dropna=True)
        # fraction of values that appear in exactly one class -> leakage hint
        purity = np.nan
        if nunique <= 50:
            g = pd.crosstab(s, y)
            purity = (g.max(axis=1).sum()) / g.values.sum()
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "missing": int(s.isna().sum()),
                "nunique": int(nunique),
                "single_class_purity": purity,
            }
        )
    return pd.DataFrame(rows).sort_values("nunique")


def build_features(
    df: pd.DataFrame, drop: list[str] | None = None, feature_cols: list[str] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """Numeric features only; constant columns removed; inf/NaN -> median.

    Pass `feature_cols` to force the same columns (e.g. for the noised set).
    """
    drop = list(DROP_COLUMNS if drop is None else drop)
    y = df[LABEL_COL]
    if pd.api.types.is_numeric_dtype(y):
        y = y.astype(int)  # 4.0 and 4 must both become "4"
    y = y.astype(str)  # strings for reports
    X = df.drop(columns=[LABEL_COL] + [c for c in drop if c in df.columns])
    X = X.select_dtypes(include=np.number)
    if feature_cols is None:
        X = X.loc[:, X.nunique() > 1]
    else:
        X = X.reindex(columns=feature_cols)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    return X, y


def encode_labels(y: pd.Series) -> tuple[np.ndarray, LabelEncoder]:
    le = LabelEncoder()
    return le.fit_transform(y), le


def temporal_split(
    X: pd.DataFrame, y, test_size: float = 0.2, gap: int = 50
) -> tuple:
    """Order-preserving split: first (1-test_size) train, last test_size test,
    with a `gap` of rows dropped between them so sliding-window rows do not
    straddle the boundary. Requires the CSV to be in original record order."""
    n = len(X)
    cut = int(n * (1 - test_size))
    train_idx = np.arange(0, cut)
    test_idx = np.arange(min(cut + gap, n), n)
    y = np.asarray(y)
    return X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]


def blocked_split(X: pd.DataFrame, y, test_size: float = 0.2, gap: int = 50):
    """Per-class temporal split: within each contiguous run of one label, the
    first (1-test_size) goes to train and the last test_size to test, with a
    `gap` of rows dropped in between. Use when the file is ordered by scenario,
    so every class appears in both sets without mixing adjacent windows."""
    y = np.asarray(y)
    runs = np.concatenate([[0], np.flatnonzero(y[1:] != y[:-1]) + 1, [len(y)]])
    tr, te = [], []
    for a, b in zip(runs[:-1], runs[1:]):
        cut = a + int((b - a) * (1 - test_size))
        tr.extend(range(a, cut))
        te.extend(range(min(cut + gap, b), b))
    tr, te = np.array(tr), np.array(te)
    return X.iloc[tr], X.iloc[te], y[tr], y[te]


def stratified_split(X: pd.DataFrame, y, test_size: float = 0.2, seed: int = 42):
    from sklearn.model_selection import train_test_split

    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)
