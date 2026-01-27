
import csv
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
REALESTATE_STATS = _STATS.get('real_estate_data', {})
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
from faker import Faker

fake = Faker("de_DE")
today = date.today()
current_year = today.year


def gen_house_data():
    house_type = random.choices(["residential", "commercial"], weights=[0.9, 0.1], k=1)[0]
    house_owner = fake.name()
    house_address = fake.address().replace("\n", ", ")

    house_year_built = random.randint(1950, current_year - 1)

    if house_type == "residential":
        house_stories = random.choices([0, 1, 2, 3, 4], weights=[0.3, 0.4, 0.15, 0.1, 0.05], k=1)[0]
        house_property_size = random.randint(150, 2000)
        house_living_space = random.randint(60, min(500, int(house_property_size * 0.8)))
    else:
        house_stories = random.randint(1, 10)
        house_property_size = random.randint(500, 10000)
        house_living_space = random.randint(200, int(house_property_size * 0.9))

    house_n_rooms = max(1, int(house_living_space / random.randint(20, 30)))
    house_land_value = random.randint(150, 2500)

    age = current_year - house_year_built
    building_value_per_sqm = random.uniform(1800, 3500) * ((1 - 0.005) ** age)
    estimated_building_value = house_living_space * building_value_per_sqm
    estimated_land_value = house_property_size * house_land_value
    house_value_estimated = int(estimated_building_value + estimated_land_value)

    house_sales_value = int(house_value_estimated * random.uniform(0.95, 1.1))
    house_loan_value = int(house_sales_value * random.uniform(0.6, 0.9))

    house_usage = random.choices(["self", "rented"], weights=[0.7, 0.3], k=1)[0]
    if house_usage == "rented":
        rent_per_sqm = random.uniform(8, 22)
        house_rent_current = int(house_living_space * rent_per_sqm)
    else:
        house_rent_current = 0

    if house_loan_value < 150000:
        house_number_installments = random.choice([120, 180, 240])
    elif house_loan_value < 400000:
        house_number_installments = random.choice([240, 300, 360])
    else:
        house_number_installments = random.choice([300, 360, 420])

    return {
        "house_owner": house_owner,
        "house_address": house_address,
        "house_type": house_type,
        "house_living_space": house_living_space,
        "house_property_size": house_property_size,
        "house_land_value": house_land_value,
        "house_n_rooms": house_n_rooms,
        "house_stories": house_stories,
        "house_year_built": house_year_built,
        "house_value_estimated": house_value_estimated,
        "house_usage": house_usage,
        "house_rent_current": house_rent_current,
        "house_sales_value": house_sales_value,
        "house_loan_value": house_loan_value,
        "house_number_Installments": house_number_installments,
    }


def compute_risk_score(house_data):
    ltv = house_data["house_loan_value"] / house_data["house_sales_value"] if house_data["house_sales_value"] > 0 else 1
    ltv_risk = (ltv - 0.6) / 0.3

    age = current_year - house_data["house_year_built"]
    age_risk = min(age / 50, 1)

    type_risk = 0.2 if house_data["house_type"] == "commercial" else 0
    usage_risk = -0.1 if house_data["house_usage"] == "rented" else 0

    risk_score = (ltv_risk * 0.5) + (age_risk * 0.3) + (type_risk * 0.1) + (usage_risk * 0.1)
    return round(1 + (risk_score * 4), 0)


def gen_applicant_house_data(applicant_id, fnm, showLog=0):
    sTime = time.time()
    house_data = gen_house_data()
    risk_score = compute_risk_score(house_data)

    output_data = {"applicant_id": applicant_id, "risk_score": risk_score, **house_data}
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