import pandas as pd
import os
import matplotlib.pyplot as plt

# -------------------------------------------------
# Paths
# -------------------------------------------------
input_path = os.path.join(
    "C:\\","Users","reena","Downloads",
    "privacyAI","code","statistics_code","csv",
    "citizenship_distribution.csv"
)

output_dir = os.path.join(
    "C:\\","Users","reena","Downloads",
    "privacyAI","code","statistics_code","plots"
)
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "citizenship_distribution.png")

# -------------------------------------------------
# Load CSV (German encoding)
# -------------------------------------------------
df = pd.read_csv(input_path, encoding="latin1")
df.columns = df.columns.str.strip()

print("Columns:", df.columns.tolist())
print(df.head())

# -------------------------------------------------
# Identify key columns
# -------------------------------------------------
label_col = df.columns[0]      # Citizenship label
total_col = df.columns[-1]     # Total population column

df[total_col] = pd.to_numeric(df[total_col], errors="coerce")

# -------------------------------------------------
# Deutschland population
# -------------------------------------------------
de_pop = df.loc[
    df[label_col].astype(str).str.strip() == "Deutschland",
    total_col
].sum()

# -------------------------------------------------
# Foreign population
# -------------------------------------------------
foreign_pop = df.loc[
    df[label_col].astype(str).str.strip() != "Deutschland",
    total_col
].sum()

# -------------------------------------------------
# Normalize (Binary categorical distribution)
# -------------------------------------------------
total_pop = de_pop + foreign_pop

de_share = de_pop / total_pop
foreign_share = foreign_pop / total_pop

# -------------------------------------------------
# Print results
# -------------------------------------------------
print("\n===================================")
print(" CITIZENSHIP DISTRIBUTION (18–65)")
print(" Distribution type: Binary categorical")
print("===================================")
print(f"Deutschland : {de_share:.4f}")
print(f"foreign     : {foreign_share:.4f}")
print("===================================\n")

# -------------------------------------------------
# JSON-ready output (for synthetic config)
# -------------------------------------------------
citizenship_distribution = {
    "distribution_type": "binary_categorical",
    "categories": {
        "Deutschland": round(de_share, 4),
        "foreign": round(foreign_share, 4)
    }
}

print("JSON-ready output:")
print(citizenship_distribution)

# -------------------------------------------------
# Bar plot
# -------------------------------------------------
plot_df = pd.DataFrame({
    "citizenship": ["Deutschland", "foreign"],
    "share": [de_share, foreign_share]
})

plt.figure(figsize=(6, 5))
plt.bar(plot_df["citizenship"], plot_df["share"], edgecolor="black")
plt.ylim(0, 1)
plt.ylabel("Proportion")
plt.title("Citizenship Distribution (Germany, 18–65)")
plt.suptitle("Binary categorical distribution", fontsize=10, y=0.93)
plt.grid(axis="y", linestyle="--", alpha=0.6)

for i, v in enumerate(plot_df["share"]):
    plt.text(i, v + 0.01, f"{v:.3f}", ha="center")

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()

print("✅ Plot saved at:", output_path)
