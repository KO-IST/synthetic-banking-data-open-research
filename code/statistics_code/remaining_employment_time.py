import numpy as np
import matplotlib.pyplot as plt
import os
import json

# ============================================================
# INPUT: tenure distribution (elapsed duration with employer)
# (your 2024 values; percentages)
# ============================================================
shares_pct = {
    "less than 1 year": 12.0,
    "1 to under 3 years": 14.4,
    "3 to under 5 years": 11.7,
    "5 to under 10 years": 20.2,
    "10 years or longer": 41.7
}

# ============================================================
# BIN DEFINITION (years)
# The last bin is open-ended; we cap it for modelling moments.
# ============================================================
tenure_cap_years = 15.0  # cap for "10 years or longer"
bins = [
    ("less than 1 year", 0.0, 1.0),
    ("1 to under 3 years", 1.0, 3.0),
    ("3 to under 5 years", 3.0, 5.0),
    ("5 to under 10 years", 5.0, 10.0),
    ("10 years or longer", 10.0, tenure_cap_years),
]

labels = [b[0] for b in bins]
lo = np.array([b[1] for b in bins], dtype=float)
hi = np.array([b[2] for b in bins], dtype=float)
mid = (lo + hi) / 2.0

# ============================================================
# 1) Convert percentages -> probabilities (renormalize for rounding)
# ============================================================
p = np.array([shares_pct[l] for l in labels], dtype=float) / 100.0
p = p / p.sum()

# ============================================================
# 2) Compute moments of TOTAL tenure T (approximated by midpoints)
# E[T], E[T^2], E[T^3]
# ============================================================
E1 = float(np.sum(p * mid))
E2 = float(np.sum(p * (mid ** 2)))
E3 = float(np.sum(p * (mid ** 3)))

# ============================================================
# 3) Residual-life approximation for remaining time R
# For a stationary renewal process:
#   E[R]  = E[T^2] / (2 E[T])
#   E[R^2]= E[T^3] / (3 E[T])
#   Var(R)= E[R^2] - (E[R])^2
# ============================================================
mean_R = E2 / (2.0 * E1)
E_R2 = E3 / (3.0 * E1)
var_R = max(0.0, E_R2 - mean_R**2)
std_R = float(np.sqrt(var_R))

print("=== Tenure moments (approx) ===")
print("E[T]   =", round(E1, 4))
print("E[T^2] =", round(E2, 4))
print("E[T^3] =", round(E3, 4))

print("\n=== Remaining employment time (residual life) ===")
print("E[R]   =", round(mean_R, 4))
print("Std[R] =", round(std_R, 4))

# ============================================================
# 4) Optional adjustment for working-age focus (18–65)
# If you want a conservative downscale (e.g., younger workers switch more),
# set factor < 1.0. If you want the pure mathematical result, set 1.0.
# ============================================================
adjust_factor = 1.0  # e.g., 0.95 if you want slightly more mobility
mean_R_adj = float(mean_R * adjust_factor)
std_R_adj = float(std_R * adjust_factor)

# ============================================================
# 5) Choose min/max bounds for modelling and plots
# ============================================================
min_R = 0.5
max_R = 10.0

# ============================================================
# 6) Create a truncated-normal-like discrete distribution for plotting
# We'll approximate truncation by sampling and re-normalizing histogram bins.
# ============================================================
rng = np.random.default_rng(42)
n = 250000

samples = rng.normal(loc=mean_R_adj, scale=max(std_R_adj, 1e-9), size=n)
samples = samples[(samples >= min_R) & (samples <= max_R)]
if len(samples) == 0:
    raise ValueError("No samples after truncation. Check mean/std/min/max settings.")

# Histogram bins (0.5-year steps)
bin_edges = np.arange(min_R, max_R + 0.5, 0.5)
hist, edges = np.histogram(samples, bins=bin_edges, density=True)
centers = (edges[:-1] + edges[1:]) / 2.0

# Convert density to probability mass per bin
bin_width = edges[1] - edges[0]
prob_mass = hist * bin_width
prob_mass = prob_mass / prob_mass.sum()

# ============================================================
# 7) Save non-stacked bar plot
# ============================================================
plot_dir = r"C:\Users\reena\Downloads\privacyAI\code\statistics_code\plots"
os.makedirs(plot_dir, exist_ok=True)
plot_path = os.path.join(plot_dir, "remaining_employment_time_18_65.png")

plt.figure(figsize=(9, 4))
plt.bar(centers, prob_mass, width=0.45)  # non-stacked bars
plt.xlabel("Remaining employment time until job change (years)")
plt.ylabel("Probability")
plt.title("Modelled remaining employment time (truncated normal)")
plt.tight_layout()
plt.savefig(plot_path, dpi=300)
plt.close()

print("\nSaved plot to:", plot_path)

# ============================================================
# 8) JSON-ready output block
# ============================================================
result = {
    "distribution_type": "normal",
    "mean": round(mean_R_adj, 4),
    "std": round(std_R_adj, 4),
    "min": min_R,
    "max": max_R,
    "description": "Expected remaining duration (in years) until job change for employed persons aged 18–65",
    "comment": (
        "Derived from the elapsed tenure distribution using a residual-life (renewal theory) approximation. "
        f"E[R]=E[T^2]/(2E[T]) and Var(R)=E[T^3]/(3E[T])-(E[R])^2, with tenure moments approximated by bin midpoints "
        f"and the open-ended tenure bin capped at {tenure_cap_years} years. "
        "Then modelled as a truncated normal on [min,max] for generation."
    )
}

print("\nJSON-ready remaining_employment_time:")
print(json.dumps(result, indent=2))
median_R = float(np.median(samples))
print("Median remaining time:", round(median_R, 2))
