import csv
import json
import os
import random
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
_CACHED_CONFIG = None
_CACHED_CAR_DATA = None

def load_config(config_file: str) -> Dict[str, Any]:
    global _CACHED_CONFIG
    if _CACHED_CONFIG is None:
        with open(config_file, "r", encoding="utf-8") as f:
            _CACHED_CONFIG = json.load(f)
    return _CACHED_CONFIG

def _load_car_data(car_data_path: Path) -> Dict[str, Any]:
    global _CACHED_CAR_DATA
    if _CACHED_CAR_DATA is None:
        with open(car_data_path, "r", encoding="utf-8") as f:
            _CACHED_CAR_DATA = json.load(f)
    return _CACHED_CAR_DATA

def _require(cfg: Dict[str, Any], path: str) -> Any:
    cur: Any = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(f"Missing required config key: {path}")
        cur = cur[k]
    return cur

def _require_any(cfg: Dict[str, Any], paths: List[str]) -> Any:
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

def _sample_from_categories(categories: Dict[str, float]) -> str:
    if not isinstance(categories, dict) or not categories:
        raise ValueError("categories must be a non-empty dict")
    keys = list(categories.keys())
    weights = [float(categories[k]) for k in keys]
    return str(random.choices(keys, weights=weights, k=1)[0])

def _cfg_get(cfg: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def _sample_bool_yes_no(dist: Dict[str, float], default_yes: float = 0.5) -> bool:
    if not isinstance(dist, dict) or not dist:
        return random.random() < float(default_yes)
    d = {str(k).strip().lower(): float(v) for k, v in dist.items()}
    yes = d.get("yes", d.get("true", None))
    no = d.get("no", d.get("false", None))
    if yes is None and no is None:
        keys = list(d.keys())
        return random.random() < float(d[keys[0]])
    if yes is None:
        yes = 1.0 - float(no)
    return random.random() < float(yes)

def sample_car_state_and_financing(car_cfg: Dict[str, Any]) -> Tuple[str, bool]:
    is_used_block = car_cfg.get("is_used", {})
    is_used_dist = _cfg_get(is_used_block, "distribution", None)
    if isinstance(is_used_dist, dict) and is_used_dist:
        state = _sample_from_categories(is_used_dist)  
    else:
        state_cats = _require(car_cfg, "state_distribution.categories")
        state = _sample_from_categories(state_cats)
    state = str(state).strip().lower()
    if state not in ("new", "used"):
        state = "used"
    if state == "new":
        block = car_cfg.get("is_financed_new_car", {})
    else:
        block = car_cfg.get("is_financed_used_car", {})

    dist = _cfg_get(block, "distribution", None)
    is_financed = _sample_bool_yes_no(dist, default_yes=0.4)
    return state, bool(is_financed)

def _sample_uniform_int(a: int, b: int) -> int:
    return int(random.randint(int(a), int(b)))

def _clamp_int(x: int, lo: int, hi: int) -> int:
    return int(max(int(lo), min(int(hi), int(x))))

def _clamp_float(x: float, lo: float, hi: float) -> float:
    return float(max(float(lo), min(float(hi), float(x))))

def _pick_weighted_entry(entries: List[Dict[str, Any]], weight_key: str = "weight") -> Dict[str, Any]:
    if not entries:
        raise ValueError("entries is empty")
    weights: List[float] = []
    for e in entries:
        try:
            weights.append(float(e.get(weight_key, 1.0)))
        except Exception:
            weights.append(1.0)
    return random.choices(entries, weights=weights, k=1)[0]

def _pick_brand_model_by_type(car_data: Dict[str, Any], car_type: str) -> Tuple[str, str, float]:

    bam = car_data.get("car_brands_and_models")
    if not isinstance(bam, list) or not bam:
        raise KeyError("car_data_de.json missing or invalid 'car_brands_and_models' list")
    eligible: List[Dict[str, Any]] = []
    for b in bam:
        if not isinstance(b, dict):
            continue
        brand = b.get("brand")
        models = b.get("models")
        if not brand or not isinstance(models, list) or not models:
            continue
        brand_weight = float(b.get("weight", 1.0) or 1.0)
        for m in models:
            if not isinstance(m, dict):
                continue
            if str(m.get("type", "")).strip().lower() != str(car_type).strip().lower():
                continue
            model_name = m.get("model")
            msrp = m.get("msrp")
            if not model_name or msrp is None:
                continue
            model_weight = float(m.get("weight", 1.0) or 1.0)
            eligible.append(
                {
                    "brand": str(brand),
                    "model": str(model_name),
                    "msrp": float(msrp),
                    "weight": brand_weight * model_weight,
                }
            )

    if not eligible:
        raise KeyError(f"No eligible models found for car_type='{car_type}' in car_data_de.json")
    picked = _pick_weighted_entry(eligible, weight_key="weight")
    return str(picked["brand"]), str(picked["model"]), float(picked["msrp"])

def _pick_retailer(car_data: Dict[str, Any], car_type: str, car_make: str) -> str:
    if str(car_type).lower() in ("car", "truck"):
        retailers = car_data.get("car_retailers", [])
    else:
        retailers = car_data.get("motorbike_retailers", [])
    if not isinstance(retailers, list) or not retailers:
        raise KeyError("car_data_de.json missing/empty retailers list for this vehicle type")
    generic_dealers = {str(x).strip().lower() for x in car_data.get("generic_dealers", [])}
    make_l = str(car_make).strip().lower()
    brand_matches = []
    generic_matches = []
    others = []
    for r in retailers:
        if isinstance(r, dict) and r.get("name"):
            name = str(r["name"]).strip()
        else:
            name = str(r).strip()
        name_l = name.lower()
        if name_l == make_l:
            brand_matches.append(name)
        elif name_l in generic_dealers:
            generic_matches.append(name)
        else:
            others.append(name)
    pool = brand_matches or generic_matches or others
    return random.choice(pool)

def gen_car_data_from_config(car_data: Dict[str, Any], car_cfg: Dict[str, Any], forced_state: Optional[str] = None) -> Dict[str, Any]:
    today = date.today()
    current_year = today.year
    type_cats = _require(car_cfg, "type_distribution.categories")
    car_type = _sample_from_categories(type_cats)
    car_make, car_model, base_msrp = _pick_brand_model_by_type(car_data, car_type)
    if forced_state:
        car_state = str(forced_state).strip().lower()
    else:
        state_cats = _require(car_cfg, "state_distribution.categories")
        car_state = _sample_from_categories(state_cats)
    mileage_cfg = _require(car_cfg, "mileage")
    year_cfg = _require(car_cfg, "year")
    used_years_back_max = int(_require(year_cfg, "used_years_back_max"))
    if car_state == "new":
        car_year_built = current_year
        new_min = int(_require(mileage_cfg, "new_min"))
        new_max = int(_require(mileage_cfg, "new_max"))
        car_mileage = _sample_uniform_int(new_min, new_max)
    else:
        lo_year = current_year - used_years_back_max
        hi_year = current_year - 1
        if hi_year < lo_year:
            hi_year = lo_year
        car_year_built = _sample_uniform_int(lo_year, hi_year)
        avg_yearly_by_type = _require(mileage_cfg, "avg_yearly_by_type")
        if not isinstance(avg_yearly_by_type, dict) or car_type not in avg_yearly_by_type:
            raise KeyError("car.mileage.avg_yearly_by_type must contain keys for car/motorcycle/truck")
        avg_yearly = float(avg_yearly_by_type[car_type])
        age_years = max(0, current_year - int(car_year_built))
        base_mileage = age_years * avg_yearly
        noise_ratio = float(_require(mileage_cfg, "noise_ratio"))
        noisy = int(base_mileage + random.gauss(0, base_mileage * noise_ratio))
        if noisy <= 0:
            fb_min = int(_require(mileage_cfg, "fallback_min"))
            fb_max = int(_require(mileage_cfg, "fallback_max"))
            car_mileage = _sample_uniform_int(fb_min, fb_max)
        else:
            car_mileage = noisy
    pricing_cfg = _require(car_cfg, "pricing")
    age_depr = float(_require(pricing_cfg, "age_depreciation_rate"))
    cond_factor_map = _require(pricing_cfg, "condition_factor")
    if not isinstance(cond_factor_map, dict) or car_state not in cond_factor_map:
        raise KeyError("car.pricing.condition_factor must contain {new:..., used:...}")
    cond_factor = float(cond_factor_map[car_state])
    variance_min = float(_require(pricing_cfg, "variance_min"))
    variance_max = float(_require(pricing_cfg, "variance_max"))
    price_variance = random.uniform(variance_min, variance_max)
    age_years = max(0, current_year - int(car_year_built))
    sales_price_factor = ((1.0 - age_depr) ** age_years) * cond_factor
    car_sales_price = int(base_msrp * sales_price_factor * price_variance)
    floor_min = int(_require(pricing_cfg, "floor_min"))
    floor_max = int(_require(pricing_cfg, "floor_max"))
    if car_sales_price < floor_min:
        car_sales_price = _sample_uniform_int(floor_min, floor_max)
    loan_cfg = _require(car_cfg, "loan")
    ltv_min = float(_require(loan_cfg, "ltv_min"))
    ltv_max = float(_require(loan_cfg, "ltv_max"))
    ltv = random.uniform(ltv_min, ltv_max)
    car_loan_value = int(car_sales_price * ltv)
    term_buckets = _require(loan_cfg, "term_buckets")
    if not isinstance(term_buckets, list) or not term_buckets:
        raise KeyError("car.loan.term_buckets must be a non-empty list")
    picked_terms: Optional[List[int]] = None
    for b in term_buckets:
        if not isinstance(b, dict):
            continue
        max_value = b.get("max_value")
        terms = b.get("terms")
        if max_value is None or not isinstance(terms, list) or not terms:
            continue
        if car_loan_value <= float(max_value):
            picked_terms = [int(t) for t in terms]
            break
    if not picked_terms:  
        picked_terms = [72, 84, 96, 120]
    car_loan_term = int(random.choice(picked_terms)) 
    car_retailer = _pick_retailer(car_data, car_type, car_make)
    return {
        "car_type": car_type,
        "car_make": car_make,
        "car_model": car_model,
        "car_year_built": int(car_year_built),
        "car_mileage": int(car_mileage),
        "car_state": car_state,
        "car_msrp": int(round(base_msrp)),
        "car_retailer": car_retailer,
        "car_sales_price": int(car_sales_price),
        "car_loan_value": int(car_loan_value),
        "car_loan_term": int(car_loan_term),
    }

def compute_risk_score_from_config(car_row: Dict[str, Any], risk_cfg: Dict[str, Any]) -> int:
    today = date.today()
    current_year = today.year
    sales_price = float(car_row.get("car_sales_price", 0) or 0)
    loan_value = float(car_row.get("car_loan_value", 0) or 0)
    year_built = int(car_row.get("car_year_built", current_year) or current_year)
    car_state = str(car_row.get("car_state", "used") or "used")
    ltv_ratio = (loan_value / sales_price) if sales_price > 0 else 5.0
    age_years = max(0, current_year - year_built)
    condition_score_map = _require(risk_cfg, "condition_score")
    if not isinstance(condition_score_map, dict):
        raise KeyError("car.risk_model.condition_score must be a dict")
    condition_score = float(condition_score_map.get(car_state, 0))
    loan_term = float(car_row.get("car_loan_term", 0) or 0)
    loan_term_divisor = float(_require(risk_cfg, "loan_term_divisor"))
    loan_term_risk = (loan_term / loan_term_divisor) if loan_term_divisor > 0 else 0.0
    age_divisor = float(_require(risk_cfg, "age_divisor"))
    age_term = (age_years / age_divisor) if age_divisor > 0 else 0.0
    weights = _require(risk_cfg, "weights")
    w_ltv = float(_require(weights, "ltv"))
    w_age = float(_require(weights, "age"))
    w_cond = float(_require(weights, "condition"))
    w_term = float(_require(weights, "loan_term"))
    raw = (ltv_ratio * w_ltv) + (age_term * w_age) + (condition_score * w_cond) + (loan_term_risk * w_term)
    final_div = float(_require(risk_cfg, "final_divisor"))
    scaled = (raw / final_div) if final_div > 0 else raw
    min_score = int(_require(risk_cfg, "min_score"))
    max_score = int(_require(risk_cfg, "max_score"))
    return _clamp_int(int(scaled), min_score, max_score)

def gen_applicant_car_data(applicant_id: int, fnm: str, car_index: int = 1, showLog: int = 0) -> int:
    t0 = time.time()
    config_file = _resolve_config_path()
    cfg = load_config(config_file)
    car_cfg = cfg.get("car") or {}
    if not isinstance(car_cfg, dict) or not car_cfg:
        raise KeyError("Missing required config section: car")
    car_data_file = str(_require_any(cfg, ["paths.car_data_file", "car.data_file"]))
    car_data_path = Path(config_file).parent / car_data_file
    car_data = _load_car_data(car_data_path)
    fieldnames = list(_require(car_cfg, "fieldnames"))
    car_row = gen_car_data_from_config(car_data, car_cfg)
    risk_cfg = _require(car_cfg, "risk_model")
    risk_score = compute_risk_score_from_config(car_row, risk_cfg)
    output_data = {
        "applicant_id": int(applicant_id),
        "car_id": f"{int(applicant_id)}-CAR{int(car_index):02d}",
        "risk_score": int(risk_score),
        **car_row,
    }  
    Path(fnm).parent.mkdir(parents=True, exist_ok=True)
    file_exists = Path(fnm).exists()
    with open(fnm, "a", newline="", encoding="utf-8") as csvfile:
        w = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        w.writerow({k: output_data.get(k, "") for k in fieldnames})
    if showLog:
        dt = time.time() - t0
        print(f"[car] applicant={applicant_id} car_index={car_index} risk={risk_score} written in {dt:.2f}s")
    return int(risk_score)
