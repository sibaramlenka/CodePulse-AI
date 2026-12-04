
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Locate project and dataset
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "commits.parquet"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# 2. Load dataset
df = pd.read_parquet(DATA_PATH)

print("=" * 55)
print("CODEPULSE AI - EXPLORATORY DATA ANALYSIS")
print("=" * 55)

# 3. Basic information
print("\nDataset shape:", df.shape)
print("\nNumber of repositories:", df["repo"].nunique())
print("\nNumber of unique authors:", df["author"].nunique())

# 4. Target distribution
print("\nTarget distribution:")
print(df["y"].value_counts())

print("\nTarget percentages:")
print((df["y"].value_counts(normalize=True) * 100).round(2))

# 5. Class distribution chart
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="y")
plt.title("Bug-inducing vs Non-bug-inducing Commits")
plt.xlabel("Target (0 = Clean, 1 = Bug-inducing)")
plt.ylabel("Number of commits")
plt.tight_layout()
plt.savefig(REPORT_DIR / "target_distribution.png")
plt.show()

# 6. Numerical feature summary
numeric_cols = df.select_dtypes(include="number").columns.tolist()
print("\nNumerical feature summary:")
print(df[numeric_cols].describe().round(2))

# 7. Bug rate by repository
repo_stats = (
    df.groupby("repo")
    .agg(
        total_commits=("y", "size"),
        bug_commits=("y", "sum"),
        bug_rate=("y", "mean")
    )
    .sort_values("bug_rate", ascending=False)
)

repo_stats.to_csv(REPORT_DIR / "repository_statistics.csv")

print("\nTop 10 repositories by bug rate:")
print(repo_stats.head(10).round(3))

# 8. Feature distributions
features = [
    "nfiles", "la", "ld", "hunks",
    "ndirs", "nexts", "test_ratio",
    "a_prior_n", "a_prior_rate", "a_days",
    "msg_len", "msg_ref"
]

for feature in features:
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x=feature, hue="y",
                 bins=40, element="step", stat="density",
                 common_norm=False)
    plt.title(f"Distribution of {feature} by target")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"{feature}_distribution.png")
    plt.close()

# 9. Correlation analysis
plt.figure(figsize=(12, 9))
sns.heatmap(
    df[numeric_cols].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORT_DIR / "correlation_heatmap.png")
plt.close()

print("\nEDA completed successfully!")
print("Charts and reports saved inside:", REPORT_DIR)
