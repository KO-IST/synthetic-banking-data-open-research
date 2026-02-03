import os
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------
# Paths
# -------------------------------------------------
input_path = os.path.join(
    "C:\\","Users","reena","Downloads",
    "privacyAI","code","statistics_code","csv",
    "employment_status.csv"
)

output_dir = os.path.join(
    "C:\\","Users","reena","Downloads",
    "privacyAI","code","statistics_code","plots"
)
os.makedirs(output_dir, exist_ok=True)

output_path = os.path.join(output_dir, "employment_status_distribution.png")

# -------------------------------------------------
# Load CSV
# -------------------------------------------------
# Try utf-8-sig first, fallback to latin1 (common for Destatis exports)
try:
    df = pd.read_csv(input_path, encoding="utf-8-sig")
except UnicodeDecodeError:
    df = pd.read_csv(input_path, encoding="latin1")

df.columns = df.columns.str.strip()

# Expect columns: status, insurance, value
required = {"status", "insurance", "value"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}. Found: {df.columns.tolist()}")

# -------------------------------------------------
# Clean values
# -------------------------------------------------
df["status"] = df["status"].astype(str).str.strip()
df["insurance"] = df["insurance"].astype(str).str.strip()

# Convert value to numeric, "/" -> NaN
df["value"] = pd.to_numeric(df["value"], errors="coerce")

# Drop rows without numeric value
df_num = df.dropna(subset=["value"]).copy()

# -------------------------------------------------
# Helper to sum by status (+ optional insurance contains)
# -------------------------------------------------
def sum_status(status_name: str, insurance_contains: str | None = None) -> float:
    sub = df_num[df_num["status"].str.strip().eq(status_name)]
    if insurance_contains is not None:
        sub = sub[sub["insurance"].str.contains(insurance_contains, case=False, na=False)]
    return float(sub["value"].sum())

# -------------------------------------------------
# Denominator: TOTAL population (sum of "Total" rows across insurance types)
# -------------------------------------------------
total_pop = sum_status("Total")
if total_pop == 0:
    raise ValueError("Total population computed as 0. Check the CSV content for 'Total' rows.")

# -------------------------------------------------
# Core blocks: employed / unemployed / inactive
# -------------------------------------------------
employed_pop = sum_status("Persons in employment")
unemployed_pop = sum_status("Unemployed persons")
inactive_pop = sum_status("Economically inactive population")

# If inactive missing (0), we still proceed, but warn via print
print(f"Total_pop={total_pop:.0f}, employed={employed_pop:.0f}, unemployed={unemployed_pop:.0f}, inactive={inactive_pop:.0f}")

# -------------------------------------------------
# Proxies for the categories you want
# -------------------------------------------------

# (A) self_employed proxy:
# Use "Economically active population" + insurance contains "Self-insured in the statutory health insurance"
self_employed_proxy_pop = sum_status(
    "Economically active population",
    insurance_contains="Self-insured in the statutory health insurance"
)

# (B) employed not insured proxy:
employee_not_insured_pop = sum_status(
    "Persons in employment",
    insurance_contains="Not health insured with entitlement to health care"
)

# (C) employed total share (from Persons in employment)
# employee_subject_to_social_insurance is the remainder of employed after subtracting
# self_employed proxy and employed-not-insured proxy.
employee_subject_proxy_pop = employed_pop - self_employed_proxy_pop - employee_not_insured_pop

# Guardrails: prevent negative due to proxy mismatch
if employee_subject_proxy_pop < 0:
    print("⚠️ Proxy mismatch caused negative employee_subject_to_social_insurance. Clipping to 0.")
    employee_subject_proxy_pop = 0.0

# (D) not_employed = unemployed + inactive
not_employed_pop = unemployed_pop + inactive_pop

# -------------------------------------------------
# Convert to shares (proportions)
# -------------------------------------------------
employee_subject_share = employee_subject_proxy_pop / total_pop
employee_not_subject_share = employee_not_insured_pop / total_pop
self_employed_share = self_employed_proxy_pop / total_pop
not_employed_share = not_employed_pop / total_pop

# Normalize to sum to 1 (optional, but helpful if proxies don't perfectly align)
sum_shares = employee_subject_share + employee_not_subject_share + self_employed_share + not_employed_share
if sum_shares > 0:
    employee_subject_share /= sum_shares
    employee_not_subject_share /= sum_shares
    self_employed_share /= sum_shares
    not_employed_share /= sum_shares

# -------------------------------------------------
# Print JSON-ready output
# -------------------------------------------------
json_out = {
    "distribution_type": "categorical",
    "categories": {
        "employee_subject_to_social_insurance": round(employee_subject_share, 6),
        "employee_not_subject_to_social_insurance": round(employee_not_subject_share, 6),
        "self_employed": round(self_employed_share, 6),
        "not_employed": round(not_employed_share, 6),
    }
}

print("\n===================================")
print("EMPLOYMENT STATUS (proxy from insurance table)")
print("===================================")
for k, v in json_out["categories"].items():
    print(f"{k:<40}: {v:.6f} ({v*100:.2f}%)")
print("===================================\n")

print("JSON-ready:")
print(json_out)

# -------------------------------------------------
# Bar plot
# -------------------------------------------------
labels = list(json_out["categories"].keys())
values = list(json_out["categories"].values())

plt.figure(figsize=(10, 5))
bars = plt.bar(labels, values, edgecolor="black")
plt.ylim(0, 1)
plt.ylabel("Proportion")
plt.title("Employment Status Distribution (Germany, 18–65) — Proxy from Insurance Table")
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.6)

# Annotate values
for b, v in zip(bars, values):
    plt.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center")

plt.tight_layout()
plt.savefig(output_path, dpi=300)
plt.show()

print("✅ Plot saved at:", output_path)
