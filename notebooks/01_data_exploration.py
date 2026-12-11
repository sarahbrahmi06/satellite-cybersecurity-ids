# %% [markdown]
# # 01 - CuCD-ID data exploration (Day 2)
# Open in VS Code and use "Run Cell" / "Run All" (Jupyter extension).
# Right-click -> "Export as Jupyter Notebook" if you want an .ipynb.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import preprocessing as pp

# %%
df = pp.load_csv()
print(df.shape)
df.head()

# %%
df.dtypes.value_counts(), df.isna().sum().sort_values(ascending=False).head(15)

# %% Class distribution
ax = df[pp.LABEL_COL].value_counts().plot.bar(figsize=(7, 4))
ax.set_title("Class distribution")
plt.tight_layout()
plt.savefig("results/figures/class_distribution.png", dpi=200)

# %% Duplicates
print("duplicate rows:", df.duplicated().sum())

# %% Leakage audit: look for ID/timestamp/scenario columns and columns that
# almost perfectly separate classes by themselves.
audit = pp.audit_columns(df)
audit.to_csv("results/metrics/column_audit.csv", index=False)
audit.sort_values("single_class_purity", ascending=False).head(20)

# %% Correlations among numeric features
num = df.select_dtypes("number")
num = num.loc[:, num.nunique() > 1]
plt.figure(figsize=(10, 8))
sns.heatmap(num.corr(), cmap="coolwarm", center=0, xticklabels=False, yticklabels=False)
plt.title("Feature correlation")
plt.tight_layout()
plt.savefig("results/figures/correlation.png", dpi=200)

# %% Is the file in temporal order? Check class run lengths.
runs = (df[pp.LABEL_COL] != df[pp.LABEL_COL].shift()).cumsum()
print("number of contiguous label runs:", runs.nunique())
# Few long runs => ordered by scenario/time; a random split would leak
# neighbouring windows between train and test. Use the temporal split.
