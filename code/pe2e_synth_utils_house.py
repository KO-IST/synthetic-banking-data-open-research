import csv
import json
import os
import random
import numpy as np
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional
from faker import Faker
_CACHED_CONFIG = None
_CACHED_STATS = None

def load_config(config_file: str) -> Dict[str, Any]:
    global _CACHED_CONFIG
    if _CACHED_CONFIG is None:
        with open(config_file, "r", encoding="utf-8") as f:
            _CACHED_CONFIG = json.load(f)
    return _CACHED_CONFIG
def _load_stats(stats_file: str) -> Dict[str, Any]:
    global _CACHED_STATS
    if _CACHED_STATS is None:
        with open(stats_file, "r", encoding="utf-8") as f:
            _CACHED_STATS = json.load(f)
    return _CACHED_STATS
def _require(cfg: Dict[str, Any], path: str) -> Any:
    cur: Any = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(f"Missing required config key: {path}")
        cur = cur[k]
    return cur
def _require_any(cfg: Dict[str, Any], paths) -> Any:
    last: Optional[Exception] = None
    for p in paths:
        try:
            return _require(cfg, p)
        except Exception as e:
            last = e
    raise KeyError(f"Missing required config key (tried: {paths})") from last
def _resolve_config_path() -> str:
    env = os.getenv("SYNTH_CONFIG_FILE")
    if env:
        return env
    return str(Path(__file__).with_name("synth_config.json"))
def _sample_lognormal(mean: float, std: float) -> float:
    variance = std**2
    mu = np.log((mean**2) / np.sqrt(variance + mean**2))
    sigma = np.sqrt(np.log(1 + (variance / (mean**2))))
    return float(np.random.lognormal(mu, sigma))
def _sample_from_dist(dist: Dict[str, Any]) -> Any:
    dt = dist.get("distribution_type")
    if dt == "fixed":
        return dist.get("value")
    if dt == "probability":
        return random.random() < float(dist["probability"])
    if dt == "categorical":
        cats = dist.get("categories") or {}
        keys = list(cats.keys())
        probs = [float(cats[k]) for k in keys]
        return random.choices(keys, weights=probs, k=1)[0]
    if dt == "normal":
        v = float(np.random.normal(float(dist["mean"]), float(dist["std"])))
        v = float(np.clip(v, float(dist.get("min", v)), float(dist.get("max", v))))
        return v
    if dt == "lognormal":
        v = _sample_lognormal(float(dist["mean"]), float(dist["std"]))
        v = float(np.clip(v, float(dist.get("min", v)), float(dist.get("max", v))))
        return v
    if dt == "uniform":
        return random.uniform(float(dist["min"]), float(dist["max"]))
    if dt == "beta":
        alpha = float(dist.get("alpha", 2.0))
        beta = float(dist.get("beta", 2.0))
        mn = float(dist.get("min", 0.0))
        mx = float(dist.get("max", 1.0))
        x = np.random.beta(alpha, beta)
        return float(mn + x * (mx - mn))  
    if dt == "beta_scaled":
        alpha = float(dist.get("alpha", 2))
        beta_param = float(dist.get("beta", 5))
        min_val = float(dist.get("min", 0))
        max_val = float(dist.get("max", 1))
        value = np.random.beta(alpha, beta_param)
        scaled_value = value * (max_val - min_val) + min_val
        return float(scaled_value)    
    if dt == "truncated_normal":
        mean = float(dist["mean"])
        std = float(dist["std"])
        min_val = float(dist.get("min", mean - 3*std))
        max_val = float(dist.get("max", mean + 3*std))
        max_attempts = 100
        for _ in range(max_attempts):
            value = np.random.normal(mean, std)
            if min_val <= value <= max_val:
                return float(value)
        return float(np.clip(np.random.normal(mean, std), min_val, max_val))
    raise ValueError(f"Unsupported distribution_type: {dt}")
def _sample_factor(cfg_range: Dict[str, Any]) -> float:
    return random.uniform(float(cfg_range["min"]), float(cfg_range["max"]))
def _pick_house_loan_term(stats: Dict[str, Any], house_cfg: Dict[str, Any], loan_value: float) -> int:
    la = (stats.get("loan_applications") or {}).get("house_loan_terms") or {}
    buckets = []
    for key in ("small_loan", "medium_loan", "large_loan"):
        b = la.get(key)
        if isinstance(b, dict) and "threshold" in b and "terms" in b:
            buckets.append(b)
    if buckets:
        buckets = sorted(buckets, key=lambda x: float(x.get("threshold", 0)))
        chosen = buckets[-1]
        for b in buckets:
            if loan_value < float(b["threshold"]):
                chosen = b
                break
        terms = [int(t) for t in chosen.get("terms", [])]
        weights = chosen.get("weights")
        if terms and isinstance(weights, list) and len(weights) == len(terms):
            return int(random.choices(terms, weights=[float(w) for w in weights], k=1)[0])
        return int(random.choice(terms)) if terms else int(random.choice(_require(house_cfg, "fallbacks.house_loan_terms.large_terms")))
    fb = _require(house_cfg, "fallbacks.house_loan_terms")
    small_thr = float(_require(fb, "small_threshold"))
    med_thr = float(_require(fb, "medium_threshold"))
    if loan_value < small_thr:
        return int(random.choice(list(_require(fb, "small_terms"))))
    if loan_value < med_thr:
        return int(random.choice(list(_require(fb, "medium_terms"))))
    return int(random.choice(list(_require(fb, "large_terms"))))
def gen_applicant_house_data(
    applicant_id: str,
    house_fnm: str,
    stats_manager=None,
    cfg: Optional[Dict[str, Any]] = None,
) -> float:
    config_file = _resolve_config_path()
    if cfg is None:
        cfg = load_config(config_file)
    stats_file = str(_require_any(cfg, ["paths.stats_file", "stats_file"]))
    stats = _load_stats(stats_file)
    house_cfg = cfg.get("house") or {}
    if not house_cfg:
        raise KeyError("Missing 'house' section in synth_config.json")
    faker_locale = str(_require_any(cfg, ["faker.locale", "faker_locale"]))
    fake = Faker(faker_locale)
    ref = cfg.get("reference_date", None)
    if ref:
        y, m, d = [int(x) for x in str(ref).split("-")]
        today = date(y, m, d)
    else:
        today = date.today()
    current_year = today.year
    type_weights = _require(house_cfg, "type_weights")
    house_types = list(type_weights.keys())
    house_type = random.choices(house_types, weights=[float(type_weights[k]) for k in house_types], k=1)[0]
    house_owner = fake.name()
    house_address = fake.address().replace("\n", ", ")
    year_built_min = int(_require(house_cfg, "year_built_min"))
    year_built_max_offset = int(_require(house_cfg, "year_built_max_offset"))
    year_built_max = current_year - year_built_max_offset
    house_year_built = random.randint(year_built_min, max(year_built_min, year_built_max))
    re_stats = stats.get("real_estate_data") or {}
    living_space_dist = re_stats.get("living_space")
    if house_type == "residential":
        rcfg = _require(house_cfg, "residential")
        stories_choices = _require(rcfg, "stories_choices")
        stories_weights = _require(rcfg, "stories_weights")
        house_stories = random.choices(stories_choices, weights=[float(x) for x in stories_weights], k=1)[0]
        prop_min = int(_require(rcfg, "property_size_min"))
        prop_max = int(_require(rcfg, "property_size_max"))
        house_property_size = random.randint(prop_min, prop_max)
        if isinstance(living_space_dist, dict):
            house_living_space = int(round(_sample_from_dist(living_space_dist)))
        else:
            ls_min = int(_require(rcfg, "living_space_min"))
            cap_ratio = float(_require(rcfg, "living_space_cap_ratio"))
            ls_cap = int(_require(rcfg, "living_space_max_cap"))
            max_ls = min(ls_cap, int(house_property_size * cap_ratio))
            house_living_space = random.randint(ls_min, max(ls_min, max_ls))
    else:
        ccfg = _require(house_cfg, "commercial")
        house_stories = random.randint(int(_require(ccfg, "stories_min")), int(_require(ccfg, "stories_max")))
        prop_min = int(_require(ccfg, "property_size_min"))
        prop_max = int(_require(ccfg, "property_size_max"))
        house_property_size = random.randint(prop_min, prop_max)
        if isinstance(living_space_dist, dict):
            house_living_space = int(round(_sample_from_dist(living_space_dist)))
        else:
            ls_min = int(_require(ccfg, "living_space_min"))
            cap_ratio = float(_require(ccfg, "living_space_cap_ratio"))
            max_ls = int(house_property_size * cap_ratio)
            house_living_space = random.randint(ls_min, max(ls_min, max_ls))
    rooms_cfg = _require(house_cfg, "rooms")
    sqm_per_room = random.randint(int(_require(rooms_cfg, "sqm_per_room_min")), int(_require(rooms_cfg, "sqm_per_room_max")))
    house_n_rooms = max(1, int(house_living_space / max(1, sqm_per_room)))
    land_dist = re_stats.get("cost_building_land_per_sqm")
    if isinstance(land_dist, dict):
        land_value_per_sqm = float(_sample_from_dist(land_dist))
    else:
        fb = _require(house_cfg, "fallbacks.land_value_per_sqm")
        land_value_per_sqm = float(random.uniform(float(_require(fb, "min")), float(_require(fb, "max"))))
    house_land_value = int(round(land_value_per_sqm))
    age = max(0, current_year - house_year_built)
    depreciation = float((_require(house_cfg, "building_depreciation")).get("annual_rate", 0.0))

    if house_type == "residential" and isinstance(re_stats.get("value_per_sqm_flats"), dict):
        base_per_sqm = float(_sample_from_dist(re_stats["value_per_sqm_flats"]))
    elif isinstance(re_stats.get("cost_per_sqm_buildings"), dict):
        base_per_sqm = float(_sample_from_dist(re_stats["cost_per_sqm_buildings"]))
    else:
        fb = _require(house_cfg, "fallbacks.building_value_per_sqm")
        base_per_sqm = float(random.uniform(float(_require(fb, "min")), float(_require(fb, "max"))))
    base_per_sqm = base_per_sqm * ((1.0 - depreciation) ** age)
    estimated_building_value = float(house_living_space) * base_per_sqm
    estimated_land_value = float(house_property_size) * float(house_land_value)
    house_value_estimated = int(round(estimated_building_value + estimated_land_value))
    sales_factor = _sample_factor(_require(house_cfg, "sales_value_factor"))
    house_sales_value = int(round(house_value_estimated * sales_factor))
    loan_factor = _sample_factor(_require(house_cfg, "loan_value_factor"))
    house_loan_value = int(round(house_sales_value * loan_factor))
    usage_weights = _require(house_cfg, "usage_weights")
    usage_keys = list(usage_weights.keys())
    house_usage = random.choices(usage_keys, weights=[float(usage_weights[k]) for k in usage_keys], k=1)[0]
    house_rent_current = 0
    if house_usage == "rented":
        rent_dist = ((stats.get("expenses") or {}).get("rent_amount"))
        if isinstance(rent_dist, dict):
            house_rent_current = int(round(_sample_from_dist(rent_dist)))
        else:
            fb = _require(house_cfg, "fallbacks.rent_per_sqm")
            rent_per_sqm = float(random.uniform(float(_require(fb, "min")), float(_require(fb, "max"))))
            house_rent_current = int(round(house_living_space * rent_per_sqm)) 
    house_number_installments = _pick_house_loan_term(stats, house_cfg, float(house_loan_value))
    risk_cfg = _require(house_cfg, "risk")
    ltv = (house_loan_value / house_sales_value) if house_sales_value > 0 else 1.0
    ltv_base = float(_require(risk_cfg, "ltv_base"))
    ltv_span = float(_require(risk_cfg, "ltv_span"))
    ltv_risk = (ltv - ltv_base) / max(1e-9, ltv_span)  
    age_cap = float(_require(risk_cfg, "age_cap_years"))
    age_risk = min(age / max(1.0, age_cap), 1.0) 
    type_risk = float(_require(risk_cfg, "type_risk_commercial")) if house_type == "commercial" else 0.0
    usage_risk = float(_require(risk_cfg, "usage_risk_rented")) if house_usage == "rented" else 0.0
    w = _require(risk_cfg, "weights")
    score_raw = (
        float(_require(w, "ltv")) * ltv_risk
        + float(_require(w, "age")) * age_risk
        + float(_require(w, "type")) * type_risk
        + float(_require(w, "usage")) * usage_risk
    )
    risk_score = float(round(1 + (score_raw * 4), 0))
    risk_score = max(1.0, min(5.0, risk_score))
    out = {
        "applicant_id": applicant_id,
        "property_id": f"{applicant_id}-HOUSE01",
        "risk_score": risk_score,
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
        "house_number_installments": house_number_installments,
    }
    fieldnames = list(_require(house_cfg, "fieldnames"))
    file_exists = Path(house_fnm).exists()
    Path(house_fnm).parent.mkdir(parents=True, exist_ok=True)
    with open(house_fnm, "a", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            wcsv.writeheader()
        wcsv.writerow({k: out.get(k, "") for k in fieldnames})
    return risk_score, house_loan_value, house_number_installments

