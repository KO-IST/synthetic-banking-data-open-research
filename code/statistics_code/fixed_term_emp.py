import pandas as pd
import matplotlib.pyplot as plt
import os

csv_path = r"C:\Users\reena\Downloads\privacyAI\code\statistics_code\csv\fixed_term_emp.csv"
plot_dir = r"C:\Users\reena\Downloads\privacyAI\code\statistics_code\plots"
os.makedirs(plot_dir, exist_ok=True)
plot_path = os.path.join(plot_dir, "fixed_term_employment_rate_approx_18_65.png")

df = pd.read_csv(csv_path, encoding="latin1")

contract_col = "2_variable_attribute_label"
age_col = "4_variable_attribute_label"
value_col = "value"

df[value_col] = pd.to_numeric(df[value_col], errors="coerce").fillna(0)

# Keep working-age bins (approx 18–65)
age_keep = {
    "25 to under 35 years",
    "35 to under 45 years",
    "45 to under 55 years",
    "55 to under 65 years"
}
df = df[df[age_col].isin(age_keep)]

# --- CORRECT aggregation ---
fixed_term = df[df[contract_col] == "Fixed-term employment contract"][value_col].sum()
total_employed = df[df[contract_col] == "Total"][value_col].sum()

fixed_term_rate = fixed_term / total_employed

print("Fixed-term employed (approx 18–65):", fixed_term)
print("Total employed (approx 18–65):", total_employed)
print("Fixed-term employment rate (approx 18–65):", round(fixed_term_rate, 4))

# --- Bar plot ---
labels = ["Fixed-term contracts", "Other contracts"]
values = [fixed_term_rate, 1 - fixed_term_rate]

plt.figure(figsize=(6, 4))
plt.bar(labels, values)
plt.ylim(0, 1)
plt.ylabel("Share among employed persons")
plt.title("Share of fixed-term employment (approx. ages 18–65)")
plt.tight_layout()
plt.savefig(plot_path, dpi=300)
plt.close()

print("Bar plot saved to:", plot_path)
