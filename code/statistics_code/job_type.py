import json
import matplotlib.pyplot as plt

employment_status = {
    "employee_subject_to_social_insurance": 0.410695,
    "employee_not_subject_to_social_insurance": 0.000465,
    "self_employed": 0.123995,
    "not_employed": 0.464845,
}

job_type = {
    "employee": employment_status["employee_subject_to_social_insurance"]
                + employment_status["employee_not_subject_to_social_insurance"],
    "self_employed": employment_status["self_employed"],
    "other": employment_status["not_employed"],
}

# (optional) normalize for safety
s = sum(job_type.values())
job_type = {k: v / s for k, v in job_type.items()}

result = {
    "distribution_type": "categorical",
    "categories": {k: round(v, 6) for k, v in job_type.items()}
}

print(json.dumps(result, indent=2))

# ---- bar plot (non-stacked) ----
labels = list(job_type.keys())
values = [job_type[k] for k in labels]

plt.figure()
plt.bar(labels, values)
plt.ylim(0, 1)
plt.xlabel("Job type")
plt.ylabel("Probability")
plt.title("Job type distribution (derived from employment_status)")
plt.tight_layout()
plt.show()
