import numpy as np
import matplotlib.pyplot as plt
import os
import json

# =================================================
# INPUT (your 2024 grouped shares)
# =================================================
shares_pct = {
    "less than 1 year": 12.0,
    "1 to under 3 years": 14.4,
    "3 to under 5 years": 11.7,
    "5 to under 10 years": 20.2,
    "10 years or longer": 41.7
}

# =================================================
# BIN DEFINITIONS (years)
# Open-ended bin is capped at max_years for modelling mean/std
# =================================================
min_years = 0.0
max_years = 15.0  # modelling cap for "10+"

bins = [
    ("less than 1 year", 0.0, 1.0),
    ("1 to under 3 years", 1.0, 3.0),
    ("3 to under 5 years", 3.0, 5.0),
    ("5 to under 10 years", 5.0, 10.0),
    ("10 years or longer", 10.0, max_years),
]

labels = [b[0] for b in bins]
lo = np.array([b[1] for b in bins], dtype=float)
hi = np.array([b[2] for b in bins], dtype=float)
width = hi - lo

# =================================================
# 1) Convert % to probabilities (renormalize for rounding)
# =================================================
p = np.array([shares_pct[l] for l in labels], dtype=float) / 100.0
p = p / p.sum()

# =================================================
# 2) Mean & Std (midpoint approximation)
# =================================================
mid = (lo + hi) / 2.0
mean_years = float(np.sum(p * mid))
var_years = float(np.sum(p * (mid - mean_years) ** 2))
std_years = float(np.sqrt(var_years))

# =================================================
# 3) Median (grouped-data interpolation)
#    Find bin where cumulative crosses 0.5, then interpolate within that bin
# =================================================
cdf = np.cumsum(p)
k = int(np.searchsorted(cdf, 0.5))  # median bin index

cdf_prev = float(cdf[k - 1]) if k > 0 else 0.0
p_bin = float(p[k])

# fraction into the bin needed to reach 0.5
frac = (0.5 - cdf_prev) / p_bin
median_years = float(lo[k] + frac * width[k])

# =================================================
# 4) Optional: lognormal mu/sigma matching mean/std
# =================================================
mu = sigma = None
if mean_years > 0 and std_years > 0:
    sigma2 = np.log(1.0 + (std_years**2) / (mean_years**2))
    sigma = float(np.sqrt(sigma2))
    mu = float(np.log(mean_years) - 0.5 * sigma2)

# =================================================
# 5) JSON-ready block
# =================================================
result = {
    "distribution_type": "lognormal",
    "mean": round(mean_years, 4),
    "std": round(std_years, 4),
    "median": round(median_years, 4),
    "min": min_years,
    "max": max_years,
    "lognormal_params": {"mu": (round(mu, 4) if mu is not None else None),
                         "sigma": (round(sigma, 4) if sigma is not None else None)},
    "bins_used": {labels[i]: round(float(p[i]), 6) for i in range(len(labels))},
    "comment": (
        "Mean/std approximated from grouped shares using bin midpoints. "
        f"The open-ended '10 years or longer' bin was capped at {max_years} years. "
        "Median computed via grouped-data interpolation using cumulative probabilities."
    )
}

print(json.dumps(result, indent=2))

# =================================================
# 6) Non-stacked bar plot (save)
# =================================================
plot_dir = r"C:\Users\reena\Downloads\privacyAI\code\statistics_code\plots"
os.makedirs(plot_dir, exist_ok=True)
plot_path = os.path.join(plot_dir, "employment_duration_distribution_2024.png")

plt.figure(figsize=(9, 4))
plt.bar(labels, p)
plt.ylim(0, max(p) * 1.15)
plt.ylabel("Probability")
plt.title(f"Employment duration distribution (2024) — capped at {max_years} years")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(plot_path, dpi=300)
plt.close()

print("Saved plot to:", plot_path)
