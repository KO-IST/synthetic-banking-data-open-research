import matplotlib.pyplot as plt
import os
import numpy as np


self_employed_expenditure = 4065.0   # EUR / month (Destatis EVS)
household_saving_rate = 0.11         # OECD Germany (~11%)

# =================================================
# COMPUTE IMPLIED INCOME (MEAN)
# =================================================
income_self_employed = self_employed_expenditure / (1.0 - household_saving_rate)


# =================================================
# BAR PLOT (NON-STACKED)
# =================================================
plot_dir = r"C:\Users\reena\Downloads\privacyAI\code\statistics_code\plots"
os.makedirs(plot_dir, exist_ok=True)

labels = ["EVS expenditure", "Implied income"]
values = [self_employed_expenditure, income_self_employed]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, values)
plt.ylabel("EUR / month")
plt.title("Self-employed: expenditure vs implied income (Germany)")

for b in bars:
    plt.text(
        b.get_x() + b.get_width() / 2,
        b.get_height(),
        f"{b.get_height():,.0f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

plt.tight_layout()
plot_path = os.path.join(plot_dir, "income_self_employed_implied.png")
plt.savefig(plot_path)
plt.close()

print("\nSaved plot to:", plot_path)

# =================================================
# JSON-READY OUTPUT (TRANSPARENT)
