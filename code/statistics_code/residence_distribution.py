import pandas as pd
import os

csv_path = os.path.join(
    "C:\\", "Users", "reena", "Downloads",
    "privacyAI", "code", "statistics_code", "csv",
    "residence_distribution.csv"
)

# ✅ Your file is comma-separated
df = pd.read_csv(csv_path, sep=",", encoding="utf-8-sig")
df.columns = df.columns.str.strip()

print("Columns:")
print(df.columns.tolist())
print(df.head())

# -------------------------------------------------
# 1️⃣ Extract numeric age and filter 18–65
# -------------------------------------------------
df["age"] = (
    df["2_variable_attribute_label"]
    .astype(str)
    .str.extract(r"(\d+)")
    .astype(int)
)
df = df[df["age"].between(18, 65)]

# -------------------------------------------------
# 2️⃣ Population
# -------------------------------------------------
df["population"] = pd.to_numeric(df["value"], errors="coerce")

# -------------------------------------------------
# 3️⃣ Define groups
# -------------------------------------------------
former_states = {
    "Baden-Württemberg", "Bayern", "Bremen", "Hamburg",
    "Hessen", "Niedersachsen", "Nordrhein-Westfalen",
    "Rheinland-Pfalz", "Saarland", "Schleswig-Holstein",
    "Berlin"
}

new_states = {
    "Brandenburg", "Mecklenburg-Vorpommern",
    "Sachsen", "Sachsen-Anhalt", "Thüringen"
}

def map_region(state):
    state = str(state).strip()
    if state in former_states:
        return "Former federal territory"
    if state in new_states:
        return "New federal states"
    return None

df["region"] = df["1_variable_attribute_label"].apply(map_region)
df = df[df["region"].notna()]

# -------------------------------------------------
# 4️⃣ Aggregate + normalize
# -------------------------------------------------
region_pop = df.groupby("region")["population"].sum()
total_pop = region_pop.sum()
region_prob = region_pop / total_pop

print("\n===================================")
print(" RESIDENCE DISTRIBUTION (18–65)")
print("===================================")
for region, val in region_prob.items():
    print(f"{region:<25}: {val:.4f}")
print("===================================\n")

# JSON-ready
residence_distribution = {
    "distribution_type": "categorical",
    "categories": {
        region: round(float(val), 4)
        for region, val in region_prob.items()
    }
}

print("JSON-ready output:")
print(residence_distribution)
