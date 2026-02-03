import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# -------------------------------------------------
# 1️⃣ Load cleaned CSV
# -------------------------------------------------
csv_path = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code", "csv",
    "age_gender.csv"
)

df = pd.read_csv(csv_path)

print("Data loaded:")
print(df.head())

# -------------------------------------------------
# 2️⃣ Ensure correct data types
# -------------------------------------------------
df["age"] = df["age"].astype(int)
df["population"] = pd.to_numeric(df["population"], errors="coerce")

# -------------------------------------------------
# 3️⃣ Split by sex
# -------------------------------------------------
df_male = df[df["sex"] == "Male"].sort_values("age")
df_female = df[df["sex"] == "Female"].sort_values("age")

# -------------------------------------------------
# 4️⃣ Population-weighted statistics function
# -------------------------------------------------
def weighted_stats(df_sex):
    total_pop = df_sex["population"].sum()

    # Mean
    mean_age = (df_sex["age"] * df_sex["population"]).sum() / total_pop

    # Median
    df_sorted = df_sex.sort_values("age").copy()
    df_sorted["cum_pop"] = df_sorted["population"].cumsum()
    median_age = df_sorted[df_sorted["cum_pop"] >= total_pop / 2]["age"].iloc[0]

    # Standard deviation
    variance = (
        ((df_sex["age"] - mean_age) ** 2 * df_sex["population"]).sum()
        / total_pop
    )
    std_age = np.sqrt(variance)

    return {
        "min": df_sex["age"].min(),
        "max": df_sex["age"].max(),
        "mean": mean_age,
        "median": median_age,
        "std": std_age,
    }

# -------------------------------------------------
# 5️⃣ Calculate stats
# -------------------------------------------------
male_stats = weighted_stats(df_male)
female_stats = weighted_stats(df_female)

print("\n================= STATISTICS =================")
print("MALE")
for k, v in male_stats.items():
    print(f"{k.capitalize():<8}: {v:.2f}" if isinstance(v, float) else f"{k.capitalize():<8}: {v}")

print("\nFEMALE")
for k, v in female_stats.items():
    print(f"{k.capitalize():<8}: {v:.2f}" if isinstance(v, float) else f"{k.capitalize():<8}: {v}")
print("============================================\n")

# -------------------------------------------------
# 6️⃣ Prepare bar plot
# -------------------------------------------------
ages = sorted(df["age"].unique())
bar_width = 0.4
x = np.arange(len(ages))

male_pop = df_male.set_index("age").loc[ages]["population"]
female_pop = df_female.set_index("age").loc[ages]["population"]

# -------------------------------------------------
# 7️⃣ Plot
# -------------------------------------------------
plt.figure(figsize=(12, 6))

plt.bar(x - bar_width / 2, male_pop, width=bar_width, label="Male")
plt.bar(x + bar_width / 2, female_pop, width=bar_width, label="Female")

plt.xticks(x, ages, rotation=45)
plt.xlabel("Age")
plt.ylabel("Population")
plt.title("Age Distribution by Sex (Germany, 2024)")

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()

# -------------------------------------------------
# 8️⃣ Save plot
# -------------------------------------------------
plot_dir = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code", "plots"
)

os.makedirs(plot_dir, exist_ok=True)

plot_path = os.path.join(plot_dir, "age_gender.png")
plt.savefig(plot_path, dpi=300)

plt.show()

print("Plot saved at:")
print(plot_path)


# -------------------------------------------------
# 5️⃣ Gender distribution (population-weighted)
# -------------------------------------------------
total_male = df_male["population"].sum()
total_female = df_female["population"].sum()

total_population = total_male + total_female

male_prob = total_male / total_population
female_prob = total_female / total_population
other_prob = 0.0   # no data for "other" in this dataset

print("\n===================================")
print(" GENDER DISTRIBUTION (PROBABILITY)")
print("===================================")
print(f"Male   : {male_prob:.4f}")
print(f"Female : {female_prob:.4f}")
print(f"Other  : {other_prob:.4f}")
print("===================================\n")

# JSON-ready dict
gender_distribution = {
    "distribution_type": "categorical",
    "categories": {
        "male": round(male_prob, 4),
        "female": round(female_prob, 4),
        "other": round(other_prob, 4),
    }
}

print("JSON-ready gender_distribution:")
print(gender_distribution)
