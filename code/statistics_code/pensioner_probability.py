import matplotlib.pyplot as plt
import json

# -------------------------------------------------
# 1) INPUT: EU-level reference probability
# -------------------------------------------------
p_eu_50_74 = 0.046  # Eurostat EU-LFS (ages 50–74)

# -------------------------------------------------
# 2) AGE RANGES
# -------------------------------------------------
age_min_full = 50
age_max_full = 74

age_min_target = 50
age_max_target = 65

# Lengths of age intervals
len_full = age_max_full - age_min_full + 1     # 25 years
len_target = age_max_target - age_min_target + 1  # 16 years

# -------------------------------------------------
# 3) DOWNSCALING LOGIC
# -------------------------------------------------
# Basic proportional scaling
proportional_factor = len_target / len_full

# Curvature correction:
# disability probability rises steeply after ~60,
# so younger subset gets slightly less than proportional share
curvature_adjustment = 0.90  # conservative

scaling_factor = proportional_factor * curvature_adjustment

# Final modelled probability
p_50_65 = p_eu_50_74 * scaling_factor

# -------------------------------------------------
# 4) JSON-style result
# -------------------------------------------------
result = {
    "distribution_type": "probability",
    "min": age_min_target,
    "max": age_max_target,
    "probability": round(p_50_65, 4)
}

print("Computed pensioner_probability (modelled):")
print(json.dumps(result, indent=2))

# -------------------------------------------------
# 5) BAR CHART
# -------------------------------------------------
labels = ["Disability pensioners", "Others (50–65)"]
values = [p_50_65, 1.0 - p_50_65]

plt.figure()
plt.bar(labels, values)
plt.ylim(0, 1)
plt.ylabel("Probability")
plt.title("Modelled disability pension probability (ages 50–65)")
plt.tight_layout()
plt.show()
