import os
import pandas as pd
import matplotlib.pyplot as plt

datapath = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code","csv","age_distribution.csv"
)

df = pd.read_csv(datapath, encoding="latin1")

print("\n--- First rows of input data (raw) ---")
print(df.head())


df["age_num"] = df["age"].str.extract(r"(\d+)").astype(int)

print("\n--- After converting age to numeric ---")
print(df[["age", "age_num"]].head())


total_population = df["population"].sum()

mean_age = (df["age_num"] * df["population"]).sum() / total_population

df_sorted = df.sort_values("age_num").reset_index(drop=True)
df_sorted["cumulative_population"] = df_sorted["population"].cumsum()

median_age = df_sorted[
    df_sorted["cumulative_population"] >= total_population / 2
]["age_num"].iloc[0]

q25 = df_sorted[
    df_sorted["cumulative_population"] >= total_population * 0.25
]["age_num"].iloc[0]

q75 = df_sorted[
    df_sorted["cumulative_population"] >= total_population * 0.75
]["age_num"].iloc[0]

iqr = q75 - q25

# ---------------------------------
# 4. PRINT METRICS (TERMINAL)
# ---------------------------------
print("\n===================================")
print(" AGE DISTRIBUTION – EVALUATION METRICS")
print("===================================")
print(f"Total Population        : {total_population:,}")
print(f"Mean Age (descriptive)  : {mean_age:.2f}")
print(f"Median Age              : {median_age}")
print(f"25th Percentile (Q1)    : {q25}")
print(f"75th Percentile (Q3)    : {q75}")
print(f"Interquartile Range     : {iqr}")
print("===================================\n")

# ---------------------------------
# 5. Visualization
# ---------------------------------

plot_dir = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code", "plots"
)

plot_path = os.path.join(plot_dir, "age_distribution_evaluated.png")

plt.figure(figsize=(10, 6))

plt.bar(df["age_num"], df["population"], edgecolor="black")

plt.axvline(median_age, linestyle="--", linewidth=2, label=f"Median = {median_age}")
plt.axvline(q25, linestyle=":", linewidth=2, label=f"Q1 = {q25}")
plt.axvline(q75, linestyle=":", linewidth=2, label=f"Q3 = {q75}")

plt.xlabel("Age")
plt.ylabel("Population")
plt.title("Age Distribution with Evaluation Metrics")

plt.xticks(rotation=45)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.legend()

plt.tight_layout()
plt.savefig(plot_path, dpi=300)
plt.show()
