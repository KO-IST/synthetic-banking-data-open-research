import os
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------
# Input / output paths
# -------------------------------------------------
input_path = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code", "csv",
    "marital_status_distribution.csv"
)

output_dir = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code", "plots"
)
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(
    output_dir, "marital_status_distribution_percentage.png"
)

# -------------------------------------------------
# Load CSV
# -------------------------------------------------
df = pd.read_csv(input_path)

print("Data loaded:")
print(df.head())

# -------------------------------------------------
# Clean age (handles '18 years' too)
# -------------------------------------------------
df["age"] = df["age"].astype(str).str.extract(r"(\d+)").astype(int)

# Ensure numeric
for col in ["single", "married", "divorced"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Sort by age
df = df.sort_values("age")

# -------------------------------------------------
# 1️⃣ Calculate percentage share per age
# -------------------------------------------------
df["total"] = df["single"] + df["married"] + df["divorced"]

df["single_pct"] = (df["single"] / df["total"]) * 100
df["married_pct"] = (df["married"] / df["total"]) * 100
df["divorced_pct"] = (df["divorced"] / df["total"]) * 100

# -------------------------------------------------
# Optional: print sample percentages
# -------------------------------------------------
print("\n--- Percentage share per age (sample) ---")
print(
    df[["age", "single_pct", "married_pct", "divorced_pct"]].head()
)

# -------------------------------------------------
# 2️⃣ Plot (100% stacked bar chart)
# -------------------------------------------------
plt.figure(figsize=(14, 6))

plt.bar(
    df["age"],
    df["single_pct"],
    label="Single"
)

plt.bar(
    df["age"],
    df["married_pct"],
    bottom=df["single_pct"],
    label="Married"
)

plt.bar(
    df["age"],
    df["divorced_pct"],
    bottom=df["single_pct"] + df["married_pct"],
    label="Divorced"
)

plt.xlabel("Age")
plt.ylabel("Percentage Share (%)")
plt.title("Marital Status Percentage Distribution by Age (Germany, 2024)")

plt.ylim(0, 100)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()

# -------------------------------------------------
# Save plot
# -------------------------------------------------
plt.savefig(output_path, dpi=300)
plt.show()

print("\n✅ Percentage distribution plot saved at:")
print(output_path)

# -------------------------------------------------
# 1️⃣ Overall totals across all ages (population-weighted)
# -------------------------------------------------
total_single = df["single"].sum()
total_married = df["married"].sum()
total_divorced = df["divorced"].sum()

grand_total = total_single + total_married + total_divorced

single_total_pct = (total_single / grand_total) * 100
married_total_pct = (total_married / grand_total) * 100
divorced_total_pct = (total_divorced / grand_total) * 100

# -------------------------------------------------
# 2️⃣ Print totals (terminal)
# -------------------------------------------------
print("\n===================================")
print(" OVERALL MARITAL STATUS DISTRIBUTION")
print(" (Population-weighted, all ages)")
print("===================================")
print(f"Single   : {single_total_pct:.2f}%")
print(f"Married  : {married_total_pct:.2f}%")
print(f"Divorced : {divorced_total_pct:.2f}%")
print("===================================\n")

# -------------------------------------------------
# 3️⃣ Marital status by AGE GROUP (population-weighted)
#     P(status | age_group)
# -------------------------------------------------

# Define age groups (non-overlapping)
bins = [18, 30, 45, 66]          # 66 is exclusive so includes 65
labels = ["18-29", "30-44", "45-65"]

df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels, right=False)

# Sum counts inside each age group
group_counts = df.groupby("age_group")[["single", "married", "divorced"]].sum()

# Convert to probabilities within each age group
group_probs = group_counts.div(group_counts.sum(axis=1), axis=0)

print("\n===================================")
print(" MARITAL STATUS BY AGE GROUP (PROBABILITIES)")
print(" P(status | age_group)  (each group sums to 1.0)")
print("===================================")

for g in labels:
    s = group_probs.loc[g, "single"]
    m = group_probs.loc[g, "married"]
    d = group_probs.loc[g, "divorced"]
    print(f"{g}: single={s:.4f}, married={m:.4f}, divorced={d:.4f}")

# JSON-ready dict (rounded)
marital_status_by_age = {
    "distribution_type": "categorical_by_age",
    "age_groups": {
        g: {
            "single": round(float(group_probs.loc[g, "single"]), 4),
            "married": round(float(group_probs.loc[g, "married"]), 4),
            "divorced": round(float(group_probs.loc[g, "divorced"]), 4),
        }
        for g in labels
    }
}

print("\nJSON-ready marital_status_by_age:")
print(marital_status_by_age)
