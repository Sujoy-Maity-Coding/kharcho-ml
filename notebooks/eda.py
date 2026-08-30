"""
eda.py
------
Lightweight EDA for data/trip_costs.csv. Written as a plain script (not
a .ipynb) so it has zero Jupyter dependency and can be run anywhere with
`python notebooks/eda.py`. If you prefer a notebook, paste these cells
into Jupyter directly — each `# %%` marks a cell boundary for VS Code /
Spyder's interactive mode too.

Outputs a handful of PNG charts into notebooks/eda_outputs/.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "trip_costs.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "eda_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# %%
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.dtypes)
print(df.isna().sum())

# %%
print("\n--- Numeric summary ---")
print(df.describe())

# %%
print("\n--- Total cost by destination tier ---")
print(df.groupby("destination_tier")["total_cost"].describe()[["mean", "std", "min", "max"]])

# %%
fig, ax = plt.subplots(figsize=(8, 5))
df["total_cost"].hist(bins=60, ax=ax)
ax.set_title("Distribution of total_cost")
ax.set_xlabel("INR")
fig.savefig(os.path.join(OUT_DIR, "total_cost_hist.png"), dpi=120)
plt.close(fig)

# %%
fig, ax = plt.subplots(figsize=(8, 5))
df.boxplot(column="total_cost", by="destination_tier", ax=ax)
ax.set_title("Total cost by destination tier")
plt.suptitle("")
fig.savefig(os.path.join(OUT_DIR, "total_cost_by_tier.png"), dpi=120)
plt.close(fig)

# %%
fig, ax = plt.subplots(figsize=(8, 5))
df.boxplot(column="total_cost", by="transport_mode", ax=ax)
ax.set_title("Total cost by transport mode")
plt.suptitle("")
fig.savefig(os.path.join(OUT_DIR, "total_cost_by_transport.png"), dpi=120)
plt.close(fig)

# %%
category_cols = ["transport_cost", "accommodation_cost", "food_cost", "activities_cost"]
corr = df[category_cols + ["total_cost", "duration_days", "group_size"]].corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr.columns)))
ax.set_yticklabels(corr.columns)
fig.colorbar(im)
ax.set_title("Correlation matrix")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "correlation_matrix.png"), dpi=120)
plt.close(fig)

print(f"\nSaved charts to {OUT_DIR}")
