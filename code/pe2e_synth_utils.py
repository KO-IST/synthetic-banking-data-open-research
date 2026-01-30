import os
import csv
import json
import random
import math
from datetime import date, timedelta,datetime

from typing import Dict, List, Tuple, Optional, Any

import numpy as np
from faker import Faker


def load_config(config_file: str) -> Dict[str, Any]:
    with open(config_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _cfg_get(cfg: Dict[str, Any], path: str, default: Any = None) -> Any:
 
    cur: Any = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _safe_add_years(d: date, years: int, day_cap: int = 28) -> date:
    y = d.year + int(years)
    m = d.month
    dd = min(d.day, int(day_cap))
    dd = min(dd, 28)
    return date(y, m, dd)

def map_employment_to_job_type(employment_status: str) -> str:
    """Map detailed employment status to simplified job_type labels."""
    if employment_status in ("employee_subject_to_social_insurance", "employee_not_subject_to_social_insurance"):
        return "employee"
    if employment_status == "self_employed":
        return "self_employed"
    if employment_status in ("civil_servant", "pensionaire", "soldier"):
        return employment_status
    return "other"


def normalize_gender(g: str) -> str:
    """Normalize gender to 'male' / 'female' / 'other'."""
    s = str(g).strip().lower()
    if s in ("m", "male", "man"):
        return "male"
    if s in ("f", "female", "woman"):
        return "female"
    return "other"


def _norm_cdf(x: float, mu: float, sigma: float) -> float:
    """Normal CDF using math.erf (no SciPy)."""
    if sigma <= 0:
        return 1.0 if x >= mu else 0.0
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def _discretize_normal_to_0_3(dist_cfg: Dict) -> Dict[int, float]:
    mu = float(dist_cfg.get("mean", 1.0))
    sigma = float(dist_cfg.get("std", 0.5))

    min_v = dist_cfg.get("min", -float("inf"))
    max_v = dist_cfg.get("max", float("inf"))
    try:
        min_v = float(min_v)
    except Exception:
        min_v = -float("inf")
    try:
        max_v = float(max_v)
    except Exception:
        max_v = float("inf")

    bins = {
        0: (-float("inf"), 0.5),
        1: (0.5, 1.5),
        2: (1.5, 2.5),
        3: (2.5, float("inf")),
    }

    probs: Dict[int, float] = {}
    for k, (lo, hi) in bins.items():
        lo2 = max(lo, min_v)
        hi2 = min(hi, max_v)
        if lo2 >= hi2:
            probs[k] = 0.0
        else:
            probs[k] = max(0.0, _norm_cdf(hi2, mu, sigma) - _norm_cdf(lo2, mu, sigma))

    s = sum(probs.values())
    if s <= 0:
        kk = int(round(mu))
        kk = max(0, min(3, kk))
        return {i: (1.0 if i == kk else 0.0) for i in range(4)}

    return {k: v / s for k, v in probs.items()}

def _parse_reference_date(cfg: Dict[str, Any]) -> date:
    s = _cfg_get(cfg, "reference_date", None)
    if not s:
        return date.today()
    return datetime.strptime(str(s), "%Y-%m-%d").date()


class StatisticsManager:
    def __init__(
        self,
        stats_file: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.config = config or {}
        cfg_stats_file = _cfg_get(self.config, "stats_file", None) or _cfg_get(self.config, "paths.stats_file", None)
        self.stats_file = stats_file or cfg_stats_file or "german_banking_statistics.json"

        self.age_min = int(_cfg_get(self.config, "constraints.age_min", 18))
        self.age_max = int(_cfg_get(self.config, "constraints.age_max", 65))

        self.stats = self._load_statistics()
        self.today = _parse_reference_date(self.config)
        self.current_year = self.today.year

    def _load_statistics(self) -> Dict:
        try:
            with open(self.stats_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Statistics file not found: {self.stats_file}")
        except json.JSONDecodeError as e:
            raise ValueError(f"Statistics JSON invalid: {e}")

    def get_stat(self, category: str, attribute: str) -> Dict:
        return self.stats.get(category, {}).get(attribute, {}) or {}

    def sample_from_distribution(self, dist_config: Dict) -> Any:
        if not isinstance(dist_config, dict) or not dist_config:
            raise ValueError("Empty or invalid distribution config provided")

        dist_type = dist_config.get("distribution_type", "normal")

        if dist_type == "normal":
            value = np.random.normal(float(dist_config["mean"]), float(dist_config["std"]))
            return float(np.clip(value, dist_config.get("min", -np.inf), dist_config.get("max", np.inf)))

        if dist_type == "lognormal":
            mean = float(dist_config["mean"])
            std = float(dist_config["std"])
            if mean <= 0 or std <= 0:
                return float(dist_config.get("min", 0.0))
            sigma = np.sqrt(np.log(1 + (std / mean) ** 2))
            mu = np.log(mean) - sigma**2 / 2
            value = np.random.lognormal(mu, sigma)
            return float(np.clip(value, dist_config.get("min", 0), dist_config.get("max", np.inf)))

        if dist_type == "beta":
            alpha = float(dist_config.get("alpha", 2))
            beta = float(dist_config.get("beta", 5))
            min_val = float(dist_config.get("min", 0))
            max_val = float(dist_config.get("max", 1))
            value = np.random.beta(alpha, beta)
            return float(value * (max_val - min_val) + min_val)

        if dist_type == "poisson":
            lambda_val = float(dist_config.get("lambda", 1))
            value = np.random.poisson(lambda_val)
            return float(np.clip(value, dist_config.get("min", 0), dist_config.get("max", np.inf)))

        if dist_type == "categorical":
            categories = dist_config.get("categories", {})
            if not isinstance(categories, dict) or not categories:
                raise ValueError("categorical distribution missing 'categories'")

            keys = list(categories.keys())
            weights = []
            for k in keys:
                try:
                    w = float(categories[k])
                except Exception:
                    w = 0.0
                weights.append(max(0.0, w))

            s = sum(weights)
            if s <= 0:
                return random.choice(keys)

            weights = [w / s for w in weights]
            return random.choices(keys, weights=weights, k=1)[0]

        if dist_type == "probability":
            prob = float(dist_config.get("probability", 0.0))
            return random.random() < prob

        if dist_type == "fixed":
            return dist_config.get("value")

        raise ValueError(f"Unknown distribution type: {dist_type}")

    def save_statistics(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.stats, f, indent=2, ensure_ascii=False)

class DataGenerator:
    def __init__(self, stats_manager: StatisticsManager, fake: Faker, config: Optional[Dict[str, Any]] = None):
        self.stats = stats_manager
        self.fake = fake
        self.config = config or stats_manager.config or {}
        self.age_min = int(_cfg_get(self.config, "constraints.age_min", 18))
        self.age_max = int(_cfg_get(self.config, "constraints.age_max", 65))
        self.pension_age_years = int(_cfg_get(self.config, "constraints.pension_age_years", 65))
        self.min_employment_age_years = int(_cfg_get(self.config, "constraints.min_employment_age_years", 18))
        self.min_marriage_age_years = int(_cfg_get(self.config, "constraints.min_marriage_age_years", 18))
        self.dob_day_max = int(_cfg_get(self.config, "constraints.dob_day_max",
                                        _cfg_get(self.config, "defaults.dob_day_max", 28)))
        self.default_country = str(_cfg_get(self.config, "defaults.country", "Deutschland"))
        self.income_currency = str(_cfg_get(self.config, "defaults.income_currency", "EUR"))
        self.min_cost_of_living = float(_cfg_get(self.config, "defaults.min_cost_of_living", 800.0))
        self.cost_of_living_ratio_fallback = float(_cfg_get(self.config, "defaults.cost_of_living_ratio_fallback", 0.70))
        self.tax_id_length = int(_cfg_get(self.config, "defaults.tax_id_length", 11))

        self.birthplace_same_citizenship_prob = float(_cfg_get(self.config, "defaults.birthplace_same_citizenship_prob", 0.9))
        self.citizenship_is_germany_prob = float(_cfg_get(self.config, "defaults.citizenship_is_germany_prob", 0.9))

        self.marriage_take_partner_f = float(_cfg_get(self.config, "defaults.marriage_partner_take_prob_female", 0.75))
        self.marriage_take_partner_m = float(_cfg_get(self.config, "defaults.marriage_partner_take_prob_male", 0.25))
        self.marriage_combined_f = float(_cfg_get(self.config, "defaults.marriage_combined_prob_female", 0.30))
        self.marriage_combined_m = float(_cfg_get(self.config, "defaults.marriage_combined_prob_male", 0.10))
        self.divorced_keep_birth_prob = float(_cfg_get(self.config, "defaults.divorced_keep_birth_prob", 0.50))

        self.probation_days = int(_cfg_get(self.config, "constraints.probation_days", 182))
        self.fixed_term_contract_days_min = int(_cfg_get(self.config, "constraints.fixed_term_contract_days_min", 180))
        self.fixed_term_contract_days_max = int(_cfg_get(self.config, "constraints.fixed_term_contract_days_max", 730))
        self.max_future_contract_end_days = int(_cfg_get(self.config, "constraints.max_future_contract_end_days", 365))

        self.max_cars = int(_cfg_get(self.config, "limits.max_cars", 3))
        self.securities_min = int(_cfg_get(self.config, "limits.securities_count.min", 0))
        self.securities_max = int(_cfg_get(self.config, "limits.securities_count.max", 10))
        self.liabilities_min = int(_cfg_get(self.config, "limits.liabilities_count.min", 0))
        self.liabilities_max = int(_cfg_get(self.config, "limits.liabilities_count.max", 5))

    @staticmethod
    def _parse_age_key(key: str) -> Tuple[Optional[int], Optional[int]]:
        s = str(key).strip().lower()
        s = s.replace("over_", "over ").replace("under_", "under ")
        if s.endswith("+"):
            try:
                return int(s[:-1]), None
            except Exception:
                return None, None
        if s.startswith("over "):
            try:
                return int(s.split(" ", 1)[1].strip()), None
            except Exception:
                return None, None
        if s.startswith("under "):
            try:
                hi = int(s.split(" ", 1)[1].strip()) - 1
                return 0, hi
            except Exception:
                return None, None
        if "-" in s:
            a, b = s.split("-", 1)
            try:
                return int(a.strip()), int(b.strip())
            except Exception:
                return None, None
        return None, None

    def _sample_categorical_by_age(self, cfg: Dict, age: int, fallback_dist: Optional[Dict] = None) -> Optional[str]:
        if not isinstance(cfg, dict) or cfg.get("distribution_type") != "categorical_by_age":
            if fallback_dist:
                try:
                    return self.stats.sample_from_distribution(fallback_dist)
                except Exception:
                    return None
            return None

        groups = cfg.get("age_groups", {})
        if not isinstance(groups, dict) or not groups:
            if fallback_dist:
                try:
                    return self.stats.sample_from_distribution(fallback_dist)
                except Exception:
                    return None
            return None

        for k, catmap in groups.items():
            lo, hi = self._parse_age_key(k)
            if lo is None and hi is None:
                continue
            ok = (age >= lo) if hi is None else (lo <= age <= hi)
            if ok and isinstance(catmap, dict) and catmap:
                keys = list(catmap.keys())
                weights = list(catmap.values())
                return random.choices(keys, weights=weights, k=1)[0]

        if fallback_dist:
            try:
                return self.stats.sample_from_distribution(fallback_dist)
            except Exception:
                return None
        return None

    def _clamp_age(self, age: int) -> int:
        return int(np.clip(int(age), self.age_min, self.age_max))

    def gen_gender(self) -> str:
        dist = self.stats.get_stat("demographics", "gender_distribution")
        return self.stats.sample_from_distribution(dist)

    def gen_age(self) -> int:
        age_group_cfg = self.stats.get_stat("demographics", "age_group_distribution")
        if isinstance(age_group_cfg, dict) and age_group_cfg.get("distribution_type") == "categorical":
            bucket = self.stats.sample_from_distribution(age_group_cfg)  # "18-29" etc.
            lo, hi = self.age_min, self.age_max
            try:
                if isinstance(bucket, str) and "-" in bucket:
                    a, b = bucket.split("-", 1)
                    lo, hi = int(a.strip()), int(b.strip())
                elif isinstance(bucket, str) and bucket.endswith("+"):
                    lo, hi = int(bucket[:-1]), self.age_max
            except Exception:
                lo, hi = self.age_min, self.age_max

            age = random.randint(max(lo, self.age_min), min(hi, self.age_max))
            return self._clamp_age(age)

        dist = self.stats.get_stat("demographics", "age_distribution") or {}
        if not dist:
            return self._clamp_age((self.age_min + self.age_max) // 2)

        x = float(self.stats.sample_from_distribution(dist))
        age = int(np.round(x))

        try:
            dist_min = int(np.floor(float(dist.get("min", self.age_min))))
        except Exception:
            dist_min = self.age_min
        try:
            dist_max = int(np.ceil(float(dist.get("max", self.age_max))))
        except Exception:
            dist_max = self.age_max

        age = int(np.clip(age, dist_min, dist_max))
        return self._clamp_age(age)



    def gen_date_of_birth(self, age: Optional[int] = None) -> date:
    
        if age is None:
            age = self.gen_age()
        age = self._clamp_age(age)
        y = self.stats.current_year - age
        max_month = self.stats.today.month
        month = random.randint(1, max_month)

        if month < max_month:
            max_day = self.dob_day_max
        else:
            max_day = min(self.stats.today.day, self.dob_day_max)

        day = random.randint(1, max(1, max_day))
        day = min(day, 28) 
        return date(y, month, day)

    def gen_is_pensioneer(self, age: int) -> bool:
        age = self._clamp_age(age)
        if age < self.pension_age_years:
            return False
        pension_cfg = self.stats.get_stat("employment", "pensioner_probability")
        if isinstance(pension_cfg, dict) and pension_cfg.get("distribution_type") == "probability":
            return bool(self.stats.sample_from_distribution(pension_cfg))
        return False

    def _age_on(self, dob: date, ref: date) -> int:
        years = ref.year - dob.year
        if (ref.month, ref.day) < (dob.month, dob.day):
            years -= 1
        return years

    def gen_marital_status(self, date_of_birth: date) -> Tuple[str, Optional[date], Optional[str]]:
        age = self._clamp_age(self._age_on(date_of_birth, self.stats.today))

        by_age_cfg = self.stats.get_stat("demographics", "marital_status_by_age")
        fallback_cfg = self.stats.get_stat("demographics", "marital_status_distribution")

        if age < self.age_min:
            marital_status = "single"
        else:
            ms = self._sample_categorical_by_age(by_age_cfg, age, fallback_dist=fallback_cfg)
            marital_status = ms if ms else (self.stats.sample_from_distribution(fallback_cfg) if fallback_cfg else "single")

        married_since: Optional[date] = None
        marital_property_regime: Optional[str] = None

        if marital_status == "married":
            if age < self.min_marriage_age_years:
                marital_status = "single"
                married_since = None
                marital_property_regime = None
            else:
                earliest_marriage_date = _safe_add_years(
                    date_of_birth,
                    self.min_marriage_age_years,
                    day_cap=self.dob_day_max
                )
                latest_marriage_date = self.stats.today - timedelta(days=1)
                if earliest_marriage_date > latest_marriage_date:
                    married_since = latest_marriage_date
                else:
                    married_since = self.fake.date_between(
                        start_date=earliest_marriage_date,
                        end_date=latest_marriage_date
                    )
                regime_dist = self.stats.get_stat("demographics", "marital_property_regime")
                if regime_dist:
                    marital_property_regime = self.stats.sample_from_distribution(regime_dist)
        return marital_status, married_since, marital_property_regime

    def gen_names(self, gender: str, marital_status: str) -> Tuple[str, str, str]:
        g = normalize_gender(gender)
        if g == "male":
            first_name = self.fake.first_name_male()
        elif g == "female":
            first_name = self.fake.first_name_female()
        else:
            first_name = random.choice([self.fake.first_name_male(), self.fake.first_name_female()])

        birth_name = self.fake.last_name()
        surname = birth_name

        if marital_status in ["married", "divorced"]:
            partner_surname = self.fake.last_name()

            if marital_status == "married":
                prob_take_partner = self.marriage_take_partner_f if g == "female" else self.marriage_take_partner_m
                if random.random() < prob_take_partner:
                    surname = partner_surname
                    prob_combined = self.marriage_combined_f if g == "female" else self.marriage_combined_m
                    if random.random() < prob_combined:
                        surname = f"{birth_name}-{partner_surname}"
            elif marital_status == "divorced":
                surname = birth_name if random.random() < self.divorced_keep_birth_prob else partner_surname

        return first_name, surname, birth_name

    def gen_citizenship(self) -> str:
        citizen_dist = self.stats.get_stat("demographics", "citizenship_distribution")
        citizenship_type = self.stats.sample_from_distribution(citizen_dist) if citizen_dist else self.default_country
        if str(citizenship_type) == "Deutschland":
            return "Deutschland"
        if random.random() < self.citizenship_is_germany_prob:
            return "Deutschland"
        return self.fake.country()

    def gen_place_of_birth(self, citizenship: str) -> str:
        return citizenship if random.random() < self.birthplace_same_citizenship_prob else self.fake.country()

    def gen_address(self) -> Tuple[str, str, str, str]:

        city_zip_map = _cfg_get(self.config, "german_addresses.city_zip_mapping", None)
        if city_zip_map and isinstance(city_zip_map, dict) and city_zip_map:
            city = random.choice(list(city_zip_map.keys()))
            zipcode = random.choice(city_zip_map[city])
        else:
            city = self.fake.city()
            zipcode = self.fake.postcode()
        street = self.fake.street_name()
        house_number = self._gen_german_house_number()
        return street, house_number, zipcode, city
    
    def _gen_german_house_number(self) -> str:
        rand = random.random()
        beta_sample = random.betavariate(2, 5)  
        base_num = int(1 + beta_sample * 199)
        if rand < 0.70:
            return str(base_num)
        elif rand < 0.90:
            letter = random.choice(['a', 'b', 'c', 'd'])
            return f"{base_num}{letter}"
        elif rand < 0.98:
            span = random.choice([2, 2, 4])
            end_num = base_num + span
            if base_num % 2 != end_num % 2:
                end_num += 1
            return f"{base_num}-{end_num}"
        else:
            if base_num % 2 == 1:
                base_num += 1
            second_num = base_num + 2
            return f"{base_num}/{second_num}"

    def gen_tax_id(self) -> str:
        cfg = _cfg_get(self.config, "identifiers.tax_id", {}) or {}
        length = int(cfg.get("length", 11))
        if length != 11:
            raise ValueError(f"German Steuer-ID (IdNr) must be length 11, got {length}")
        digits = list(range(10))
        random.shuffle(digits)
        triple_digit = digits.pop()   
        double_digit = digits.pop()  
        digits.pop()
        digits.pop()
        digits.pop()
        single_digits = digits  
        first_ten = (
            [triple_digit] * 3 +
            [double_digit] * 2 +
            single_digits
        )
        random.shuffle(first_ten)
        product = 10
        for d in first_ten:
            s = (d + product) % 10
            if s == 0:
                s = 10
            product = (2 * s) % 11
        checksum = 11 - product
        if checksum in (10, 11):
            checksum = 0
        tax_id = "".join(map(str, first_ten)) + str(checksum)
        return tax_id.zfill(11)
    
    def gen_employment_status(self, age: int, is_pensioneer: bool) -> str:
        age = self._clamp_age(age)

        if is_pensioneer:
            return "pensionaire"

        by_age_cfg = self.stats.get_stat("employment", "employment_status_by_age")
        fallback_cfg = self.stats.get_stat("employment", "employment_status")

        v = self._sample_categorical_by_age(by_age_cfg, age, fallback_dist=fallback_cfg)
        if v:
            if v == "pensionaire":
             return "not_employed"
            return v

        if not fallback_cfg:
            return "not_employed"

        status = str(self.stats.sample_from_distribution(fallback_cfg))
        if status == "pensionaire":
            return "not_employed"

        allowed = set((fallback_cfg.get("categories") or {}).keys())
        if allowed and status not in allowed:
            return "not_employed"

        return status


    def gen_job(self, employment_status: str) -> Optional[str]:
        if employment_status in {"unemployed", "not_employed"}:
            return "unemployed"
        if employment_status == "pensionaire":
            return "pensionaire"
        if employment_status in {"civil_servant", "soldier", "self_employed"}:
            return employment_status
        return self.fake.job()

    def gen_employer(self, employment_status: str) -> str:
        if employment_status in ["civil_servant", "soldier"]:
            return "state"
        if employment_status in ["self_employed", "unemployed", "not_employed", "pensionaire"]:
            return "None"
        return self.fake.company()

    def gen_job_dates(
        self,
        employment_status: str,
        date_of_birth: date
    ) -> Tuple[Optional[date], bool, Optional[date], Optional[date]]:
        employed_since = None
        fixed_term_employment = False
        end_of_contract = None
        probation_end = None

        if employment_status not in ["unemployed", "not_employed","pensionaire"]:
            earliest_employment_date = _safe_add_years(date_of_birth, self.min_employment_age_years, day_cap=self.dob_day_max)
            if earliest_employment_date >= self.stats.today:
                return None, False, None, None
            days_range = (self.stats.today - earliest_employment_date).days
            if days_range <= 0:
                return None, False, None, None
            random_days = random.randint(0, days_range)
            employed_since = earliest_employment_date + timedelta(days=random_days)

            fixed_term_prob = self.stats.get_stat("employment", "fixed_term_employment_rate")
            fixed_term_employment = bool(self.stats.sample_from_distribution(fixed_term_prob)) if fixed_term_prob else False

            if fixed_term_employment:
                contract_duration = timedelta(days=random.randint(self.fixed_term_contract_days_min, self.fixed_term_contract_days_max))

                if employed_since < self.stats.today - timedelta(days=730):  
                    future_days = random.randint(30, self.max_future_contract_end_days)
                    end_of_contract = self.stats.today + timedelta(days=future_days)
                else:
                    end_of_contract = min(employed_since + contract_duration, self.stats.today + timedelta(days=self.max_future_contract_end_days))

            probation_end = employed_since + timedelta(days=self.probation_days)

        return employed_since, bool(fixed_term_employment), end_of_contract, probation_end

    def gen_income_from_employment(self, employment_status: str) -> float:
        if employment_status in {"unemployed", "not_employed", "pensionaire"}:
            return 0.0

        income_key = f"income_{employment_status}"
        if income_key not in (self.stats.stats.get("income", {}) or {}):
            income_key = "income_employee"

        income_dist = self.stats.get_stat("income", income_key)
        if not income_dist:
            return 0.0

        monthly_income = self.stats.sample_from_distribution(income_dist)
        return round(float(monthly_income), 2)

    def gen_income_from_pension(self, is_pensioneer: bool) -> float:
        if not is_pensioneer:
            return 0.0
        pension_dist = self.stats.get_stat("income", "income_pension")
        return round(float(self.stats.sample_from_distribution(pension_dist)), 2) if pension_dist else 0.0

    def gen_income_from_rent(self) -> float:
        rent_prob = self.stats.get_stat("income", "income_rent_probability")
        has_rent_income = bool(self.stats.sample_from_distribution(rent_prob)) if rent_prob else False
        if has_rent_income:
            rent_dist = self.stats.get_stat("income", "income_rent_amount")
            return round(float(self.stats.sample_from_distribution(rent_dist)), 2) if rent_dist else 0.0
        return 0.0

    def gen_income_from_capital_gains(self) -> float:
        capital_prob = self.stats.get_stat("income", "income_capital_probability")
        has_capital_income = bool(self.stats.sample_from_distribution(capital_prob)) if capital_prob else False
        if has_capital_income:
            capital_dist = self.stats.get_stat("income", "income_capital_amount")
            return round(float(self.stats.sample_from_distribution(capital_dist)), 2) if capital_dist else 0.0
        return 0.0

    def gen_expenses_cost_of_living(self, total_income: float) -> float:
        exp_dist = self.stats.get_stat("expenses", "monthly_expenses")
        if exp_dist:
            val = float(self.stats.sample_from_distribution(exp_dist))
            return round(val, 2)

        ratio_dist = self.stats.get_stat("expenses", "cost_of_living_ratio")
        ratio = float(self.stats.sample_from_distribution(ratio_dist)) if ratio_dist else self.cost_of_living_ratio_fallback
        expenses = float(total_income) * ratio
        return round(max(expenses, self.min_cost_of_living), 2)

    def gen_expenses_for_rent(self) -> float:
        rent_prob = self.stats.get_stat("expenses", "rent_probability")
        pays_rent = bool(self.stats.sample_from_distribution(rent_prob)) if rent_prob else False
        if pays_rent:
            rent_dist = self.stats.get_stat("expenses", "rent_amount")
            return round(float(self.stats.sample_from_distribution(rent_dist)), 2) if rent_dist else 0.0
        return 0.0

    def gen_expenses_cars(self, n_cars: int) -> float:
        if int(n_cars) <= 0:
            return 0.0
        car_expense_dist = self.stats.get_stat("expenses", "car_expenses_per_car")
        expense_per_car = float(self.stats.sample_from_distribution(car_expense_dist)) if car_expense_dist else 0.0
        return round(int(n_cars) * expense_per_car, 2)

    def gen_expenses_loans(self) -> float:
        loan_prob = self.stats.get_stat("expenses", "other_loan_expenses_probability")
        has_loans = bool(self.stats.sample_from_distribution(loan_prob)) if loan_prob else False
        if has_loans:
            loan_dist = self.stats.get_stat("expenses", "other_loan_expenses_amount")
            return round(float(self.stats.sample_from_distribution(loan_dist)), 2) if loan_dist else 0.0
        return 0.0

    def gen_n_cars(self) -> int:
        cars_dist = self.stats.get_stat("assets_liabilities", "number_of_cars")
        if not cars_dist:
            return 0

        dist_type = cars_dist.get("distribution_type")

        if dist_type == "categorical":
            v = self.stats.sample_from_distribution(cars_dist)
            try:
                return int(np.clip(int(v), 0, self.max_cars))
            except Exception:
                return 0

        if dist_type == "normal":
            probs = _discretize_normal_to_0_3(cars_dist)
            keys = list(probs.keys())
            weights = [probs[k] for k in keys]
            return int(np.clip(int(random.choices(keys, weights=weights, k=1)[0]), 0, self.max_cars))

        x = float(self.stats.sample_from_distribution(cars_dist))
        n_cars = int(np.round(x))
        return int(np.clip(n_cars, 0, self.max_cars))

    def gen_debt_proceedings(self) -> bool:
        debt_prob = self.stats.get_stat("assets_liabilities", "debt_proceedings_probability")
        return bool(self.stats.sample_from_distribution(debt_prob)) if debt_prob else False

    def _write_to_csv(self, fnm: str, data_list: List[Dict], write_header: bool):
        if not data_list:
            return
        file_exists = os.path.isfile(fnm)
        with open(fnm, "a", newline="", encoding="utf-8") as csvfile:
            fieldnames = list(data_list[0].keys())
            w = csv.DictWriter(csvfile, fieldnames=fieldnames)
            if (not file_exists) or write_header:
                w.writeheader()
            w.writerows(data_list)

    def gen_number_of_securities(self, applicant_id: int, fnm: str) -> Tuple[int, float]:
        securities_dist = self.stats.get_stat("assets_liabilities", "number_of_securities")
        n_securities = int(self.stats.sample_from_distribution(securities_dist)) if securities_dist else 0
        n_securities = int(np.clip(n_securities, self.securities_min, self.securities_max))

        total_value = 0.0
        if n_securities > 0:
            security_type_dist = self.stats.get_stat("assets_liabilities", "security_type_distribution")
            security_value_dist = self.stats.get_stat("assets_liabilities", "security_value")

            rows = []
            for i in range(n_securities):
                sec_type = self.stats.sample_from_distribution(security_type_dist) if security_type_dist else "other"
                sec_value = float(self.stats.sample_from_distribution(security_value_dist)) if security_value_dist else 0.0
                rows.append(
                    {
                        "id": i + 1,
                        "applicant_id": applicant_id,
                        "name": f"{sec_type}_{i+1}",
                        "value": round(sec_value, 2),
                        "security_type": sec_type,
                    }
                )
                total_value += sec_value

            self._write_to_csv(fnm, rows, write_header=(applicant_id == 1))

        return n_securities, round(total_value, 2)

    def gen_number_of_liabilities(self, applicant_id: int, fnm: str) -> Tuple[int, float]:
        liabilities_dist = self.stats.get_stat("assets_liabilities", "number_of_liabilities")
        n_liabilities = int(self.stats.sample_from_distribution(liabilities_dist)) if liabilities_dist else 0
        n_liabilities = int(np.clip(n_liabilities, self.liabilities_min, self.liabilities_max))

        total_value = 0.0
        if n_liabilities > 0:
            liability_type_dist = self.stats.get_stat("assets_liabilities", "liability_type_distribution")

            rows = []
            for i in range(n_liabilities):
                liab_type = self.stats.sample_from_distribution(liability_type_dist) if liability_type_dist else "other_loans"

                if liab_type == "mortgage_loan":
                    value_dist = self.stats.get_stat("assets_liabilities", "mortgage_loan_value")
                elif liab_type == "consumer_loan":
                    value_dist = self.stats.get_stat("assets_liabilities", "consumer_loan_value")
                elif liab_type == "credit_card":
                    value_dist = self.stats.get_stat("assets_liabilities", "credit_card_debt")
                else:
                    value_dist = self.stats.get_stat("assets_liabilities", "consumer_loan_value")

                liab_value = float(self.stats.sample_from_distribution(value_dist)) if value_dist else 0.0
                rows.append(
                    {
                        "id": i + 1,
                        "applicant_id": applicant_id,
                        "name": f"{liab_type}_{i+1}",
                        "value": round(liab_value, 2),
                        "liability_type": liab_type,
                    }
                )
                total_value += liab_value

            self._write_to_csv(fnm, rows, write_header=(applicant_id == 1))

        return n_liabilities, round(total_value, 2)

    
    def _age_adjustment_from_config(self, age: int, cfg: Dict) -> float:
        if not cfg:
            return 0.0
        mapping = cfg.get("age_groups") or cfg.get("categories") or {}
        if not isinstance(mapping, dict) or not mapping:
            return 0.0

        for k, v in mapping.items():
            lo, hi = self._parse_age_key(k)
            if lo is None and hi is None:
                continue
            if hi is None:
                if age >= lo:
                    return float(v)
            else:
                if lo <= age <= hi:
                    return float(v)
        return 0.0

    def _zip_adjustment_from_config(self, zipcode: str, cfg: Dict) -> float:
        if not cfg:
            return 0.0

        z = str(zipcode or "")
        high_prefixes = cfg.get("high_risk_prefixes")
        low_prefixes = cfg.get("low_risk_prefixes")
        if isinstance(high_prefixes, list) or isinstance(low_prefixes, list):
            penalty = float(cfg.get("high_risk_penalty", -1.0))
            bonus = float(cfg.get("low_risk_bonus", 1.0))

            if isinstance(high_prefixes, list):
                for p in high_prefixes:
                    if z.startswith(str(p)):
                        return penalty
            if isinstance(low_prefixes, list):
                for p in low_prefixes:
                    if z.startswith(str(p)):
                        return bonus
        return 0.0

    def gen_schufa_score(self, applicant_id: int, fnm: str, atts: Dict, showLog: int = 0) -> float:
        base_score_dist = self.stats.get_stat("credit_scoring", "schufa_base_score")
        basis_score = float(self.stats.sample_from_distribution(base_score_dist)) if base_score_dist else 50.0

        birthdate = atts.get("birthdate")
        if isinstance(birthdate, date):
            age = self._clamp_age(self._age_on(birthdate, self.stats.today))

        else:
            try:
                age = self._clamp_age(int(atts.get("age", (self.age_min + self.age_max) // 2)))
            except Exception:
                age = self._clamp_age((self.age_min + self.age_max) // 2)

        age_adj_cfg = self.stats.get_stat("credit_scoring", "age_score_adjustment")
        basis_score += self._age_adjustment_from_config(age, age_adj_cfg)

        zip_cfg = self.stats.get_stat("credit_scoring", "zip_code_risk_adjustments")
        basis_score += self._zip_adjustment_from_config(atts.get("zip_code", ""), zip_cfg)

        schufa_score = round(float(np.clip(basis_score, 0.0, 100.0)), 2)

        schufa_data = {
            "applicant_id": applicant_id,
            "name": atts.get("name", ""),
            "surname": atts.get("surname", ""),
            "birthname": atts.get("birth_name", ""),
            "gender": atts.get("gender", ""),
            "birthdate": atts.get("birthdate", ""),
            "birthplace": atts.get("birthplace", ""),
            "street": atts.get("street", ""),
            "housenumber": atts.get("housenumber", ""),
            "city": atts.get("city", ""),
            "zip_code": atts.get("zip_code", ""),
            "basis_score": schufa_score,
        }

        file_exists = os.path.isfile(fnm)
        with open(fnm, "a", newline="", encoding="utf-8") as csvfile:
            w = csv.DictWriter(csvfile, fieldnames=list(schufa_data.keys()))
            if (not file_exists) or (applicant_id == 1):
                w.writeheader()
            w.writerow(schufa_data)

        risk_score = 5 - int((schufa_score / 100) * 5)
        return risk_score

    def gen_risk(
        self,
        atts: Dict,
        securities_value: float,
        liabilities_value: float,
        risk_car: float,
        risk_house: float,
        risk_schufa: float,
    ) -> str:
        risk_score = 0.0

        total_income = (
            float(atts.get("income_work", 0) or 0)
            + float(atts.get("income_rent", 0) or 0)
            + float(atts.get("income_pension", 0) or 0)
            + float(atts.get("income_capital", 0) or 0)
            + float(atts.get("income_other", 0) or 0)
        )

        total_expenses = (
            float(atts.get("expenses_cost_of_living", 0) or 0)
            + float(atts.get("expenses_loans_other", 0) or 0)
            + float(atts.get("expenses_rent", 0) or 0)
            + float(atts.get("expenses_car", 0) or 0)
            + float(atts.get("expenses_other", 0) or 0)
        )

        income_expense_ratio = (total_expenses / total_income) if total_income > 0 else 999.0

        thresholds = self.stats.get_stat("risk_calculation", "income_to_expenses_thresholds") or {}
        if income_expense_ratio > float(thresholds.get("high_risk", 0.75)):
            risk_score += 5
        elif income_expense_ratio > float(thresholds.get("medium_risk", 0.50)):
            risk_score += 3
        elif income_expense_ratio > float(thresholds.get("low_risk", 0.25)):
            risk_score += 1

        employment_weights = self.stats.get_stat("risk_calculation", "employment_risk_weights") or {}
        job_type = atts.get("job_type", "other")
        risk_score += float(employment_weights.get(job_type, 0))

        if bool(atts.get("fixed_term_employment", False)):
            risk_score += float(employment_weights.get("fixed_term", 2))

        debt_asset_ratio = (float(liabilities_value) / float(securities_value)) if securities_value > 0 else 999.0
        debt_thresholds = self.stats.get_stat("risk_calculation", "debt_to_asset_thresholds") or {}

        if debt_asset_ratio > float(debt_thresholds.get("high_risk", 1.0)):
            risk_score += 5
        elif debt_asset_ratio > float(debt_thresholds.get("medium_risk", 0.5)):
            risk_score += 3
        elif debt_asset_ratio > float(debt_thresholds.get("low_risk", 0.3)):
            risk_score += 1

        if bool(atts.get("debt_proceedings", False)):
            risk_score += 3

        risk_score += float(risk_car or 0)
        risk_score += float(risk_house or 0)
        risk_score += float(risk_schufa or 0)

        overall_thresholds = self.stats.get_stat("risk_calculation", "overall_risk_threshold") or {}
        high_min = float(overall_thresholds.get("high_risk_min", 20))
        medium_min = float(overall_thresholds.get("medium_risk_min", 10))
        if risk_score >= high_min:
            return "High"
        elif risk_score >= medium_min:
            return "Medium"
        else:
            return "Low"
