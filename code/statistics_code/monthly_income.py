import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# =================================================
# PATHS
# =================================================
csv_path = r"C:\Users\reena\Downloads\privacyAI\code\statistics_code\csv\monthly_income.csv"
plot_dir = r"C:\Users\reena\Downloads\privacyAI\code\statistics_code\plots"
os.makedirs(plot_dir, exist_ok=True)

# =================================================
# LOAD DATA
# =================================================
df = pd.read_csv(csv_path)

# Expected columns:
# age | income(EUR/year) | population(1000)

df = df.rename(columns={
    "income(EUR/year)": "yearly_income",
    "population(1000)": "population_thousands"
})

# =================================================
# COMPUTE MONTHLY INCOME + POPULATION
# =================================================
df["monthly_income"] = df["yearly_income"] / 12.0
df["population"] = df["population_thousands"] * 1000

# =================================================
# POPULATION-WEIGHTED STATISTICS
# =================================================
weights = df["population"]
values = df["monthly_income"]

# Weighted mean
weighted_mean = np.average(values, weights=weights)

# Weighted variance and std (grouped approximation)
weighted_var = np.average((values - weighted_mean) ** 2, weights=weights)
weighted_std = np.sqrt(weighted_var)

# =================================================
# LOGNORMAL-IMPLIED MEDIAN
# =================================================
sigma2 = np.log(1 + (weighted_std ** 2) / (weighted_mean ** 2))
sigma = np.sqrt(sigma2)
mu = np.log(weighted_mean) - sigma2 / 2
median = np.exp(mu)

mean_median_ratio = weighted_mean / median

# =================================================
# MIN / MAX (grouped bounds)
# =================================================
min_income = values.min()
max_income = values.max()

# =================================================
# BAR PLOT (NON-STACKED)
# =================================================
plt.figure(figsize=(9, 5))
bars = plt.bar(df["age"], df["monthly_income"])

plt.ylabel("Average monthly income (EUR)")
plt.xlabel("Age group")
plt.title("Average monthly income by age group (Germany)")
plt.xticks(rotation=25, ha="right")

# Annotate population on bars
for bar, pop in zip(bars, df["population"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{int(pop):,}",
        ha="center",
        va="bottom",
        fontsize=9
    )

plt.tight_layout()

# =================================================
# SAVE PLOT
# =================================================
plot_path = os.path.join(plot_dir, "monthly_income_by_age_with_population.png")
plt.savefig(plot_path)
plt.close()

# =================================================
# OUTPUT RESULTS
# =================================================
print("Bar plot saved to:", plot_path)
print("\nComputed age-group values:")
print(df[["age", "monthly_income", "population"]])

print("\n=== Overall monthly income statistics (18–65) ===")
print(f"Mean   : {weighted_mean:.2f} EUR")
print(f"Median : {median:.2f} EUR (lognormal-implied)")
print(f"Std    : {weighted_std:.2f} EUR")
print(f"Min    : {min_income:.2f} EUR (grouped lower bound)")
print(f"Max    : {max_income:.2f} EUR (grouped upper bound)")
print(f"Mean / Median ratio            : {mean_median_ratio:.4f}")


