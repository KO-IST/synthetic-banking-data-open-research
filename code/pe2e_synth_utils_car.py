import csv
import json
import os
import random
import time
from datetime import date

import json
from pathlib import Path

def _load_stats(stats_file: str = 'german_banking_statistics.json'):
    try:
        return json.loads(Path(stats_file).read_text(encoding='utf-8'))
    except Exception:
        return {}

_STATS = _load_stats()
VEHICLE_STATS = _STATS.get('vehicle_data', {})
def _sample_cont(cfg: dict, fallback_min=None, fallback_max=None):
    import random
    if not isinstance(cfg, dict):
        if fallback_min is None or fallback_max is None:
            return None
        return random.uniform(fallback_min, fallback_max)
    dist = cfg.get('distribution_type','')
    mn = cfg.get('min', fallback_min)
    mx = cfg.get('max', fallback_max)
    mean = cfg.get('mean', None)
    std = cfg.get('std', None)
    if dist in ('normal','lognormal') and mean is not None:
        val = random.gauss(float(mean), float(std or 1.0))
    else:
        val = random.uniform(float(mn or 0), float(mx or 1))
    if mn is not None: val = max(val, float(mn))
    if mx is not None: val = min(val, float(mx))
    return val


today = date.today()
current_year = today.year


def _load_car_json():
    json_path = os.environ.get("CAR_DATA_JSON", "car_data_de.json")
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def gen_car_data():
    data = _load_car_json()
    brands_data = data["car_brands_and_models"]

    car_types = ["car", "motorcycle", "truck"]
    car_types_weights = [0.85, 0.10, 0.05]
    car_type = random.choices(car_types, weights=car_types_weights, k=1)[0]

    eligible_models = []
    for brand in brands_data:
        for model in brand["models"]:
            if model["type"] == car_type:
                eligible_models.append(
                    {"brand": brand["brand"], "model": model["model"], "msrp": model["msrp"], "weight": model["weight"]}
                )

    model_weights = [item["weight"] for item in eligible_models]
    selected_model = random.choices(eligible_models, weights=model_weights, k=1)[0]

    car_make = selected_model["brand"]
    car_model = selected_model["model"]
    base_msrp = selected_model["msrp"]

    car_states = ["new", "used"]
    car_state_weights = [0.15, 0.85]
    car_state = random.choices(car_states, weights=car_state_weights, k=1)[0]

    if car_state == "new":
        car_year_built = current_year
        car_mileage = random.randint(10, 500)
    else:
        car_year_built = random.randint(current_year - 15, current_year - 1)
        avg_yearly_mileage = 15000 if car_type == "car" else 5000 if car_type == "motorcycle" else 80000
        base_mileage = (current_year - car_year_built) * avg_yearly_mileage
        car_mileage = int(base_mileage + random.gauss(0, base_mileage * 0.1))
        if car_mileage <= 0:
            car_mileage = random.randint(1000, 5000)

    age_depreciation_rate = 0.06
    condition_factor = {"new": 1.0, "used": 0.85}
    sales_price_factor = (1 - (current_year - car_year_built) * age_depreciation_rate) * condition_factor.get(car_state, 0.7)
    price_variance = random.uniform(0.95, 1.05)
    car_sales_price = int(base_msrp * sales_price_factor * price_variance)

    if car_sales_price < 1500:
        car_sales_price = random.randint(1500, 4000)

    car_loan_value = int(car_sales_price * random.uniform(0.6, 0.95))

    if car_loan_value < 10000:
        car_loan_term = random.choice([12, 24, 36, 48])
    elif car_loan_value < 30000:
        car_loan_term = random.choice([48, 60, 72])
    else:
        car_loan_term = random.choice([72, 84, 96, 120])

    if car_type in ["car", "truck"]:
        retailer = random.choice(data["car_retailers"])
    else:
        retailer = random.choice(data["motorbike_retailers"])

    return {
        "car_type": car_type,
        "car_make": car_make,
        "car_model": car_model,
        "car_year_built": car_year_built,
        "car_mileage": car_mileage,
        "car_state": car_state,
        "car_msrp": int(base_msrp),
        "car_retailer": retailer["name"],
        "car_sales_price": car_sales_price,
        "car_loan_value": car_loan_value,
        "car_loan_term": car_loan_term,
    }


def compute_risk_score(car_data):
    ltv_ratio = car_data["car_loan_value"] / car_data["car_sales_price"] if car_data["car_sales_price"] > 0 else 5
    age = current_year - car_data["car_year_built"]

    condition_factor = {"new": -2, "used": 2}
    condition_score = condition_factor.get(car_data["car_state"], 0)

    loan_term_risk = car_data["car_loan_term"] / 120.0

    risk_score = (ltv_ratio * 50) + ((age / 15.0) * 15) + (condition_score * 5) + (loan_term_risk * 10)
    return max(1, min(5, int(risk_score / 15)))


def gen_applicant_car_data(applicant_id, fnm, car_index: int = 1, showLog: int = 0):
    sTime = time.time()
    car_data = gen_car_data()
    risk_score = compute_risk_score(car_data)

    output_data = {"applicant_id": applicant_id, "car_id": car_index, "risk_score": risk_score, **car_data}
    fieldnames = list(output_data.keys())

    file_exists = os.path.isfile(fnm)
    os.makedirs(os.path.dirname(fnm), exist_ok=True)

   
    with open(fnm, "a", newline="", encoding="utf-8") as csvfile:
        csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            csv_writer.writeheader()
        csv_writer.writerow(output_data)

    if showLog:
        dTime = time.time() - sTime
        print(f"Done in {dTime:.2f} seconds! Data for applicant {applicant_id} saved in {fnm}")

    return risk_score