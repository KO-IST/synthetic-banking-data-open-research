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

df = df.rename(columns={
    "income(EUR/year)": "yearly_income",
    "population(1000)": "population_thousands"
})

df["yearly_income"] = pd.to_numeric(df["yearly_income"], errors="coerce")
df["population_thousands"] = pd.to_numeric(df["population_thousands"], errors="coerce")
df = df.dropna(subset=["yearly_income", "population_thousands", "age"]).copy()

df["population"] = df["population_thousands"] * 1000

# =================================================
# POPULATION-WEIGHTED STATISTICS (YEARLY)
# =================================================
weights = df["population"].to_numpy()
values = df["yearly_income"].to_numpy()

weighted_mean = np.average(values, weights=weights)
weighted_var = np.average((values - weighted_mean) ** 2, weights=weights)
weighted_std = np.sqrt(weighted_var)

min_income = float(np.min(values))
max_income = float(np.max(values))

# =================================================
# LOGNORMAL-IMPLIED MEDIAN (YEARLY)
# =================================================
sigma2 = np.log(1 + (weighted_std ** 2) / (weighted_mean ** 2))
sigma = np.sqrt(sigma2)
mu = np.log(weighted_mean) - sigma2 / 2
median = float(np.exp(mu))

# =================================================
# ADDITIONAL VALIDATION METRICS
# =================================================

# Mean / Median ratio
mean_median_ratio = weighted_mean / median


# =================================================
# BAR PLOT (NON-STACKED)
# =================================================
plt.figure(figsize=(9, 5))
bars = plt.bar(df["age"], df["yearly_income"])

plt.ylabel("Average yearly income (EUR/year)")
plt.xlabel("Age group")
plt.title("Average yearly personal income by age group (Germany)")
plt.xticks(rotation=25, ha="right")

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
plot_path = os.path.join(plot_dir, "yearly_income_by_age_with_population.png")
plt.savefig(plot_path)
plt.close()

# =================================================
# OUTPUT
# =================================================
print("Bar plot saved to:", plot_path)
print("\nAge-group values:")
print(df[["age", "yearly_income", "population"]])

print("\n=== Overall yearly income statistics (18–65) ===")
print(f"Mean   : {weighted_mean:.2f} EUR/year")
print(f"Median : {median:.2f} EUR/year (lognormal-implied)")
print(f"Std    : {weighted_std:.2f} EUR/year")
print(f"Min    : {min_income:.2f} EUR/year")
print(f"Max    : {max_income:.2f} EUR/year")

print("\n=== Validation metrics ===")
print(f"Mean / Median ratio            : {mean_median_ratio:.4f}")

