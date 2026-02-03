import os
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------
# 1. Read CSV
# ---------------------------------
datapath = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code", "csv",
    "age_distribution.csv"
)

df = pd.read_csv(datapath, encoding="latin1")

print("\n--- First rows of input data (raw) ---")
print(df.head())

# ---------------------------------
# 2. Convert age to numeric
# ---------------------------------
df["age_num"] = df["age"].str.extract(r"(\d+)").astype(int)

print("\n--- After converting age to numeric ---")
print(df[["age", "age_num"]].head())

# ---------------------------------
# 3. Define age groups
# ---------------------------------
age_bins = [18, 30, 45, 66]   # 66 = exclusive upper bound
age_labels = ["18–29", "30–44", "45–65"]

df["age_group"] = pd.cut(
    df["age_num"],
    bins=age_bins,
    labels=age_labels,
    right=False
)

# ---------------------------------
# 4. Aggregate population by age group
# ---------------------------------
grouped = (
    df.groupby("age_group", observed=True)["population"]
    .sum()
    .reset_index()
)

# ---------------------------------
# 5. Compute proportions / percentages
# ---------------------------------
total_population = grouped["population"].sum()

grouped["proportion"] = grouped["population"] / total_population
grouped["percentage"] = grouped["proportion"] * 100

print("\n--- Age group distribution with proportions ---")
print(grouped)

# ---------------------------------
# 6. Print metrics (terminal)
# ---------------------------------
print("\n===================================")
print(" AGE GROUP DISTRIBUTION (WITH SHARE)")
print("===================================")
print(f"Total Population : {total_population:,}\n")

for _, row in grouped.iterrows():
    print(
        f"{row['age_group']:<8} : "
        f"{row['population']:,} "
        f"({row['percentage']:.2f}%)"
    )

print("===================================\n")

# ---------------------------------
# 7. Visualization
# ---------------------------------
plot_dir = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code", "plots"
)
os.makedirs(plot_dir, exist_ok=True)

plot_path = os.path.join(plot_dir, "age_group_distribution.png")

plt.figure(figsize=(8, 5))

plt.bar(
    grouped["age_group"],
    grouped["population"],
    edgecolor="black"
)

plt.xlabel("Age Group")
plt.ylabel("Population")
plt.title("Age Group Distribution (Germany, 2024)")

plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig(plot_path, dpi=300)
plt.show()

print("Plot saved at:")
print(plot_path)
