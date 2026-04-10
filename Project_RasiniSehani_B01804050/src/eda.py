import os
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RAW_PATH = "data/raw/2025-11-11-table1-hsmr.xlsx"
RESULTS_DIR = "results/eda"

os.makedirs(RESULTS_DIR, exist_ok=True)

xls = pd.ExcelFile(RAW_PATH)

best_sheet = None
best_score = -1
best_df = None

for sh in xls.sheet_names:
    temp = pd.read_excel(RAW_PATH, sheet_name=sh)
    temp = temp.dropna(how="all").dropna(axis=1, how="all")

    temp_num = temp.apply(lambda c: pd.to_numeric(c, errors="coerce"))
    numeric_cells = int(temp_num.notna().sum().sum())

    score = numeric_cells + temp.shape[0]

    if score > best_score:
        best_score = score
        best_sheet = sh
        best_df = temp

df = best_df.copy()
print("Selected sheet:", best_sheet)

df = df.dropna(how="all")
df = df.dropna(axis=1, how="all")

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

keep_cols = ["deaths", "pred", "pats", "smr", "crd_rate"]
df = df[[c for c in keep_cols if c in df.columns]]

print("Using columns:", df.columns.tolist())

df = df.dropna(subset=["smr"])

plt.figure(figsize=(8,6))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.savefig(f"{RESULTS_DIR}/01_missing_heatmap.png")
plt.close()

missing_percent = df.isnull().mean()*100
missing_percent.plot(kind="bar")
plt.title("Missing Percentage by Column")
plt.ylabel("Missing %")
plt.savefig(f"{RESULTS_DIR}/02_missing_percentage.png")
plt.close()

target = "smr"

# SMR Distribution
plt.figure()
sns.histplot(df[target], kde=True)
plt.title("Distribution of SMR")
plt.savefig(f"{RESULTS_DIR}/03_smr_distribution.png")
plt.close()

# SMR Boxplot
plt.figure()
sns.boxplot(x=df[target])
plt.title("Boxplot of SMR")
plt.savefig(f"{RESULTS_DIR}/04_smr_boxplot.png")
plt.close()

# SMR KDE Density
plt.figure()
sns.kdeplot(df[target], fill=True)
plt.title("SMR Density Plot")
plt.savefig(f"{RESULTS_DIR}/05_smr_density.png")
plt.close()

# FEATURE DISTRIBUTIONS
features = ["deaths", "pred", "pats", "crd_rate"]

for i, feature in enumerate(features, start=6):
    if feature in df.columns:
        plt.figure()
        sns.histplot(df[feature], kde=True)
        plt.title(f"Distribution of {feature}")
        plt.savefig(f"{RESULTS_DIR}/{i:02d}_{feature}_distribution.png")
        plt.close()

# SCATTER PLOTS vs SMR
start_index = 10
for i, feature in enumerate(features):
    if feature in df.columns:
        plt.figure()
        sns.scatterplot(x=df[feature], y=df[target])
        plt.title(f"SMR vs {feature}")
        plt.savefig(f"{RESULTS_DIR}/{start_index+i:02d}_smr_vs_{feature}.png")
        plt.close()

# CORRELATION HEATMAP
corr = df.corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix (Key Variables)")
plt.savefig(f"{RESULTS_DIR}/14_correlation_matrix.png")
plt.close()

# PAIRPLOT
sns.pairplot(df)
plt.savefig(f"{RESULTS_DIR}/15_pairplot.png")
plt.close()

print("\n15 meaningful EDA images generated successfully.")