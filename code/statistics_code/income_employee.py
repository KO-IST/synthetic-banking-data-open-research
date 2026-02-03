import numpy as np
import pandas as pd

# Data from Destatis chart
data = {
    "group": ["Total", "Men", "Women"],
    "monthly_income": [4701, 4909, 4256]
}

df = pd.DataFrame(data)

values = df["monthly_income"].to_numpy()

mean_val = values.mean()
median_val = np.median(values)
std_val = values.std(ddof=0)   # population SD of group means
min_val = values.min()
max_val = values.max()

print("=== Statistics computed from group-level averages ===")
print(f"Mean   : {mean_val:.2f} EUR")
print(f"Median : {median_val:.2f} EUR")
print(f"Std    : {std_val:.2f} EUR  (between-group variation)")
print(f"Min    : {min_val:.2f} EUR")
print(f"Max    : {max_val:.2f} EUR")
