import os
import csv
import json
import random
import math
import re
import numpy as np
from pathlib import Path
from datetime import date, timedelta, datetime
from typing import Dict, List, Tuple, Optional, Any
from faker import Faker
from functools import lru_cache
from typing import Optional, Dict
from faker import Faker
from faker.config import AVAILABLE_LOCALES
try:
    from babel import Locale
except ImportError:
    Locale = None
from unidecode import unidecode
try:
    from pypinyin import lazy_pinyin
except Exception:
    lazy_pinyin = None
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
def transliterate_to_english(s: str) -> str:
    s = str(s or "").strip()
    if not s:
        return s
    if _CJK_RE.search(s):
        if lazy_pinyin is not None:
            out_parts = []
            buf = []
            for ch in s:
                if _CJK_RE.match(ch):
                    buf.append(ch)
                else:
                    if buf:
                        out_parts.append("".join(lazy_pinyin("".join(buf))))
                        buf = []
                    out_parts.append(ch)
            if buf:
                out_parts.append("".join(lazy_pinyin("".join(buf))))
            s2 = "".join(out_parts)
        else:
            s2 = unidecode(s)
    else:
        s2 = unidecode(s)
    s2 = re.sub(r"\s+", " ", s2).strip()
    s2 = re.sub(r"[^A-Za-z0-9\-\s']", "", s2).strip()
    s2 = " ".join([w.capitalize() if w else w for w in s2.split(" ")])
    return s2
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
    if employment_status in (
        "employee_subject_to_social_insurance",
        "employee_not_subject_to_social_insurance",
    ):
        return "employee"
    if employment_status == "self_employed":
        return "self_employed"
    if employment_status in ("civil_servant", "pensionaire", "soldier"):
        return employment_status
    return "other"
def normalize_gender(g: str) -> str:
    s = str(g).strip().lower()
    if s in ("m", "male", "man"):
        return "male"
    if s in ("f", "female", "woman"):
        return "female"
    return "other"
def _norm_cdf(x: float, mu: float, sigma: float) -> float:
    if sigma <= 0:
        return 1.0 if x >= mu else 0.0
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))
def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
def _truncnorm_moments(mu: float, sigma: float, lo: float, hi: float) -> Tuple[float, float]:
    if sigma <= 0:
        m = min(max(mu, lo), hi)
        return m, 0.0
    a = (lo - mu) / sigma
    b = (hi - mu) / sigma
    Fa = _norm_cdf(lo, mu, sigma)
    Fb = _norm_cdf(hi, mu, sigma)
    Z = Fb - Fa
    if Z <= 0:
        m = min(max(mu, lo), hi)
        return m, 0.0
    phi_a = _norm_pdf(a)
    phi_b = _norm_pdf(b)
    mean = mu + sigma * (phi_a - phi_b) / Z
    var = sigma * sigma * (
        1.0 + (a * phi_a - b * phi_b) / Z - ((phi_a - phi_b) / Z) ** 2
    )
    var = max(0.0, var)
    return mean, math.sqrt(var)
def _solve_sigma_for_trunc_std(mu: float, target_std: float, lo: float, hi: float) -> float:
    target_std = float(target_std)
    if target_std <= 0:
        return 1e-9
    lo_sig = 1e-6
    hi_sig = max(1.0, target_std * 5.0)
    for _ in range(60):
        _, s = _truncnorm_moments(mu, hi_sig, lo, hi)
        if s >= target_std * 0.999:
            break
        hi_sig *= 1.5
    for _ in range(80):
        mid = 0.5 * (lo_sig + hi_sig)
        _, s = _truncnorm_moments(mu, mid, lo, hi)
        if s < target_std:
            lo_sig = mid
        else:
            hi_sig = mid
    return hi_sig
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
def normalize_osm_housenumber(hn: str) -> str:
    s = str(hn or "").strip()
    if not s:
        return s
    s = re.sub(r"\s+", " ", s)
    if ";" in s:
        s = s.split(";", 1)[0].strip()
    s = s.replace(" / ", "/").replace("/ ", "/").replace(" /", "/")
    return s
def _repair_mojibake(s: str) -> str:
    s = str(s or "")
    if not s:
        return s
    if any(x in s for x in ("Ã", "Â", "Ð", "Ñ", "�")):
        try:
            fixed = s.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
            if fixed and fixed != s:
                return fixed
        except Exception:
            pass
    return s
@lru_cache(maxsize=8)
def _territory_name_to_code(lang: str) -> Dict[str, str]:
    if Locale is None:
        return {}
    loc = Locale(lang)
    m = {}
    for code, name in loc.territories.items():
        if isinstance(code, str) and len(code) == 2 and code.isalpha():
            m[str(name).strip().lower()] = code.upper()
    return m
@lru_cache(maxsize=2048)
def _best_faker_locale_for_territory(alpha2: str) -> Optional[str]:
    if not alpha2:
        return None
    alpha2 = alpha2.upper()
    matches = [loc for loc in AVAILABLE_LOCALES if loc.upper().endswith("_" + alpha2)]
    if not matches:
        return None
    preferred_prefixes = ["en_", "de_", "fr_", "es_", "pt_", "it_", "nl_", "ar_", "hi_", "tr_"]
    for pref in preferred_prefixes:
        for loc in matches:
            if loc.lower().startswith(pref):
                return loc
    return matches[0]

class NamePoolManager:
    def __init__(self, pool_dir: str, min_given: int = 1, min_last: int = 80):
        self.pool_dir = Path(pool_dir)
        self.min_given = int(min_given)
        self.min_last = int(min_last)
        self._cache: Dict[str, Optional[Dict[str, List[str]]]] = {}
    def load_pool(self, iso2: str) -> Optional[Dict[str, List[str]]]:
        iso2 = str(iso2 or "").upper().strip()
        if not iso2:
            return None
        if iso2 in self._cache:
            return self._cache[iso2]
        fp = self.pool_dir / f"{iso2}.json"
        if not fp.exists():
            self._cache[iso2] = None
            return None
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            self._cache[iso2] = None
            return None
        male_first = data.get("male_first")
        female_first = data.get("female_first")
        last = data.get("last")
        given = data.get("given")
        if isinstance(given, list) and (not isinstance(male_first, list)) and (not isinstance(female_first, list)):
            male_first = list(given)
            female_first = list(given)
        if not isinstance(last, list):
            self._cache[iso2] = None
            return None
        if not isinstance(male_first, list):
            male_first = []
        if not isinstance(female_first, list):
            female_first = []
        _qid_re = re.compile(r"^Q\d+$", re.IGNORECASE)
        def _clean_list(lst):
            out = []
            for x in lst:
                s = str(x).strip()
                if not s:
                    continue
                if _qid_re.match(s):
                    continue
                out.append(s)
            return list(dict.fromkeys(out))
        male_first = _clean_list(male_first)
        female_first = _clean_list(female_first)
        last = _clean_list(last)
        given_count = len(male_first) + len(female_first)
        if given_count < self.min_given or len(last) < self.min_last:
            self._cache[iso2] = None
            return None
        self._cache[iso2] = {"male_first": male_first, "female_first": female_first, "last": last}
        return self._cache[iso2]
    def sample_first_last(self, iso2: str, gender: str = "other") -> Optional[Tuple[str, str]]:
        pool = self.load_pool(iso2)
        if not pool:
            return None
        g = normalize_gender(gender)
        if g == "male" and pool["male_first"]:
            first = random.choice(pool["male_first"])
        elif g == "female" and pool["female_first"]:
            first = random.choice(pool["female_first"])
        else:
            candidates = (pool["male_first"] + pool["female_first"]) or pool["male_first"] or pool["female_first"]
            if not candidates:
                return None
            first = random.choice(candidates)
        last = random.choice(pool["last"]) if pool["last"] else None
        if not last:
            return None
        return first, last
class LocaleAwareNameFactory:
    def __init__(self, default_locale: str = "de_DE", config: Optional[Dict[str, Any]] = None):
        self.default_locale = default_locale
        self.config = config or {}
        self._faker_cache: Dict[str, Faker] = {}
    def _get_faker(self, locale: str) -> Faker:
        if locale not in self._faker_cache:
            self._faker_cache[locale] = Faker(locale)
        return self._faker_cache[locale]
    def _first_available_locale(self, candidates):
        for loc in candidates or []:
            if loc in AVAILABLE_LOCALES:
                return loc
        return None
    def faker_for_citizenship(self, citizenship: str) -> Faker:
        c = _repair_mojibake(str(citizenship or "").strip())
        if not c:
            return self._get_faker(self.default_locale)
        if c.lower() in {"deutschland", "germany"}:
            return self._get_faker("de_DE")
        special = _cfg_get(self.config, "faker.citizenship.special_name_to_code", {}) or {}
        regional_fallbacks = _cfg_get(self.config, "faker.citizenship.regional_fallback_locales", {}) or {}
        special = {str(k).lower(): v for k, v in special.items()}
        val = special.get(c.lower())
        if isinstance(val, str) and "_" in val:
            return self._get_faker(val)
        alpha2 = val
        if not alpha2:
            name2code_de = _territory_name_to_code("de")
            alpha2 = name2code_de.get(c.lower())
        if not alpha2:
            name2code_en = _territory_name_to_code("en")
            alpha2 = name2code_en.get(c.lower())
        if not alpha2:
            return self._get_faker(self.default_locale)
        loc = _best_faker_locale_for_territory(alpha2)
        if not loc:
            alpha2 = str(alpha2).upper()
            fallback_list = regional_fallbacks.get(alpha2, [])
            loc = self._first_available_locale(fallback_list)
        return self._get_faker(loc or self.default_locale)

class SpecialPoolManager:
    def __init__(self):
        self._cache: Dict[str, Optional[Dict[str, List[str]]]] = {}
    def load_pool(self, filepath: str) -> Optional[Dict[str, List[str]]]:
        fp = str(filepath)
        if fp in self._cache:
            return self._cache[fp]
        p = Path(fp)
        if not p.exists():
            self._cache[fp] = None
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            self._cache[fp] = None
            return None
        if not isinstance(data, dict) or not data:
            self._cache[fp] = None
            return None
        given = data.get("given")
        male_first = data.get("male_first")
        female_first = data.get("female_first")
        last = data.get("last")
        def _clean(lst) -> List[str]:
            if not isinstance(lst, list):
                return []
            out: List[str] = []
            for x in lst:
                s = str(x).strip()
                if s:
                    out.append(s)
            return list(dict.fromkeys(out))
        last_clean = _clean(last)
        given_clean = _clean(given)
        male_clean = _clean(male_first)
        female_clean = _clean(female_first)
        if not given_clean and (male_clean or female_clean):
            given_clean = list(dict.fromkeys(male_clean + female_clean))
        if not last_clean or not (given_clean or male_clean or female_clean):
            self._cache[fp] = None
            return None
        pool = {
            "given": given_clean,
            "male_first": male_clean,
            "female_first": female_clean,
            "last": last_clean,
        }
        self._cache[fp] = pool
        return pool
    def sample_first_last(self, filepath: str, gender: str = "other") -> Optional[Tuple[str, str]]:
        pool = self.load_pool(filepath)
        if not pool:
            return None
        g = normalize_gender(gender)
        if g == "male" and pool.get("male_first"):
            first_choices = pool["male_first"]
        elif g == "female" and pool.get("female_first"):
            first_choices = pool["female_first"]
        else:
            first_choices = pool.get("given") or (pool.get("male_first", []) + pool.get("female_first", []))
        last_choices = pool.get("last", [])
        if not first_choices or not last_choices:
            return None
        return random.choice(first_choices), random.choice(last_choices)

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
        if dist_type == "beta_scaled":
            alpha = float(dist_config.get("alpha", 2))
            beta_param = float(dist_config.get("beta", 5))
            min_val = float(dist_config.get("min", 0))
            max_val = float(dist_config.get("max", 1))
            value = np.random.beta(alpha, beta_param)
            scaled_value = value * (max_val - min_val) + min_val
            return float(scaled_value)
        if dist_type == "truncated_normal":
            mu = float(dist_config["mean"])
            target_trunc_std = float(dist_config["std"])
            lo = float(dist_config.get("min", mu - 3 * target_trunc_std))
            hi = float(dist_config.get("max", mu + 3 * target_trunc_std))
            sigma = float(dist_config.get("sigma_solved", 0.0) or 0.0)
            if sigma <= 0.0:
                sigma = _solve_sigma_for_trunc_std(mu, target_trunc_std, lo, hi)
                dist_config["sigma_solved"] = sigma  # cache
            for _ in range(200):
                x = np.random.normal(mu, sigma)
                if lo <= x <= hi:
                    return float(x)
            return float(np.clip(np.random.normal(mu, sigma), lo, hi))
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
        self.age_min = int(_cfg_get(self.config, "constraints.age_min"))
        self.age_max = int(_cfg_get(self.config, "constraints.age_max"))
        self.pension_age_years = int(_cfg_get(self.config, "constraints.pension_age_years"))
        self.min_employment_age_years = int(_cfg_get(self.config, "constraints.min_employment_age_years"))
        self.min_marriage_age_years = int(_cfg_get(self.config, "constraints.min_marriage_age_years"))
        self.dob_day_max = int(_cfg_get(self.config, "constraints.dob_day_max", _cfg_get(self.config, "defaults.dob_day_max")))
        self.invalid_birthplaces = set(_cfg_get(self.config, "demographics.invalid_birthplaces", ["Antarktis"]))
        self.default_country = str(_cfg_get(self.config, "defaults.country"))
        self.income_currency = str(_cfg_get(self.config, "defaults.income_currency"))
        self.min_cost_of_living = float(_cfg_get(self.config, "defaults.min_cost_of_living.value"))
        self.cost_of_living_ratio_fallback = float(_cfg_get(self.config, "defaults.cost_of_living_ratio_fallback.value"))
        self.tax_id_length = int(_cfg_get(self.config, "defaults.tax_id_length", 11))
        self.name_factory = LocaleAwareNameFactory(default_locale="de_DE", config=self.config)
        self.marriage_take_partner_f = float(_cfg_get(self.config, "defaults.marriage_partner_take_prob_female.value"))
        self.marriage_take_partner_m = float(_cfg_get(self.config, "defaults.marriage_partner_take_prob_male.value"))
        self.marriage_combined_f = float(_cfg_get(self.config, "defaults.marriage_combined_prob_female.value"))
        self.marriage_combined_m = float(_cfg_get(self.config, "defaults.marriage_combined_prob_male.value"))
        self.divorced_keep_birth_prob = float(_cfg_get(self.config, "defaults.divorced_keep_birth_prob.value"))
        self.probation_days = int(_cfg_get(self.config, "constraints.probation_days"))
        self.fixed_term_contract_days_min = int(_cfg_get(self.config, "constraints.fixed_term_contract_days_min"))
        self.fixed_term_contract_days_max = int(_cfg_get(self.config, "constraints.fixed_term_contract_days_max"))
        self.max_future_contract_end_days = int(_cfg_get(self.config, "constraints.max_future_contract_end_days"))
        self.max_cars = int(_cfg_get(self.config, "limits.max_cars"))
        self.securities_min = int(_cfg_get(self.config, "limits.securities_count.min"))
        self.securities_max = int(_cfg_get(self.config, "limits.securities_count.max"))
        self.liabilities_min = int(_cfg_get(self.config, "limits.liabilities_count.min"))
        self.liabilities_max = int(_cfg_get(self.config, "limits.liabilities_count.max"))
        self.osm_pool_enabled = bool(_cfg_get(self.config, "address.osm_pool.enabled", True))
        self.osm_pool_path = str(_cfg_get(self.config, "address.osm_pool.path", "data/osm_address_pool_de.json"))
        self.osm_pool_country_only = bool(_cfg_get(self.config, "address.osm_pool.only_for_germany", True))
        self._osm_pool: Optional[List[Dict[str, str]]] = None
        self.city_weights_enabled = bool(_cfg_get(self.config, "address.city_weights.enabled", False))
        self.city_weights_file = str(_cfg_get(self.config, "address.city_weights.file", "city_population_weights_destatis.json"))
        self._city_weights: Optional[Dict[str, float]] = None
        self._osm_pool_by_city: Optional[Dict[str, List[Dict[str, str]]]] = None
        self._city_list: Optional[List[str]] = None
        self._city_wts: Optional[List[float]] = None
        self.country_aliases = {str(k).strip().lower(): str(v).strip().upper()for k, v in (self.config.get("country_aliases_de_to_iso2", {}) or {}).items()}
        self.name_style_from = str(_cfg_get(self.config, "names.style_from", "birthplace")).strip().lower()
        self.name_pool_dir = str(_cfg_get(self.config, "names.pool_dir", "data/name_pools_lang"))
        self.name_pool_min_given = int(_cfg_get(self.config, "names.min_given", 1))
        self.name_pool_min_last = int(_cfg_get(self.config, "names.min_last", 80))
        self.name_pool = NamePoolManager(pool_dir=self.name_pool_dir,min_given=self.name_pool_min_given,min_last=self.name_pool_min_last,)
        self.special_pool = SpecialPoolManager()
        self.special_pools_cfg = _cfg_get(self.config, "names.special_pools", {}) or {}
        self._iso2_label_map: Dict[str, str] = {}
        self._iso2_to_en_label: Dict[str, str] = {}
        try:
            p = Path(str(_cfg_get(self.config, "names.countries_iso2_file", "data/wikidata_countries_iso2_report.json")))
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                ok = raw.get("ok", {}) if isinstance(raw, dict) else {}
                for iso2, meta in ok.items():
                    lab = str((meta or {}).get("label", "")).strip()
                    if lab:
                        self._iso2_to_en_label[iso2.upper()] = lab
                for iso2, lab in self._iso2_to_en_label.items():
                    self._iso2_label_map[lab.strip().lower()] = iso2
        except Exception:
            pass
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
    def _canonical_country_label(self, name: str, lang: str = "de") -> str:
        s = _repair_mojibake(str(name or "")).strip()
        if not s:
            return s
        iso2 = self._country_to_iso2(s)
        if not iso2:
            return s
        if Locale is None:
            return iso2 
        loc = Locale(lang)
        return str(loc.territories.get(iso2, s))
    def _load_osm_pool(self) -> List[Dict[str, str]]:
        if self._osm_pool is not None:
            return self._osm_pool
        p = Path(self.osm_pool_path)
        if not p.exists():
            raise FileNotFoundError(f"OSM address pool not found: {self.osm_pool_path}. "f"Generate it first (osm_address_pool.py).")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            raise RuntimeError(f"Failed to parse OSM pool JSON: {self.osm_pool_path} ({e})")
        if not isinstance(data, list) or not data:
            raise ValueError(f"OSM pool is empty/invalid list: {self.osm_pool_path}")
        clean: List[Dict[str, str]] = []
        for x in data:
            if not isinstance(x, dict):
                continue
            street = str(x.get("street") or "").strip()
            housenumber = str(x.get("housenumber") or "").strip()
            zip_code = str(x.get("zip_code") or "").strip()
            city = str(x.get("city") or "").strip()
            if street and housenumber and zip_code and city:
                clean.append({"street": street,"housenumber": housenumber,"zip_code": zip_code,"city": city,"country": str(x.get("country") or "Deutschland").strip(),})
        if not clean:
            raise ValueError(f"OSM pool contains no usable rows (missing street/hn/zip/city): {self.osm_pool_path}")
        self._osm_pool = clean
        return self._osm_pool
    def _load_city_weights(self) -> Dict[str, float]:
        if self._city_weights is not None:
            return self._city_weights
        p = Path(self.city_weights_file)
        if not p.exists():
            raise FileNotFoundError(f"City weights file not found: {self.city_weights_file}")
        w = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(w, dict) or not w:
            raise ValueError(f"Invalid city weights JSON: {self.city_weights_file}")
        weights: Dict[str, float] = {}
        for k, v in w.items():
            city = str(k).strip()
            try:
                val = float(v)
            except Exception:
                continue
            if city and val > 0:
                weights[city] = val
        s = sum(weights.values())
        if s <= 0:
            raise ValueError("City weights sum to 0")
        weights = {k: v / s for k, v in weights.items()}
        self._city_weights = weights
        self._city_list = list(weights.keys())
        self._city_wts = list(weights.values())
        return self._city_weights
    def _index_osm_pool_by_city(self) -> Dict[str, List[Dict[str, str]]]:
        if self._osm_pool_by_city is not None:
            return self._osm_pool_by_city
        pool = self._load_osm_pool()
        by_city: Dict[str, List[Dict[str, str]]] = {}
        for row in pool:
            c = str(row.get("city") or "").strip()
            if not c:
                continue
            by_city.setdefault(c, []).append(row)

        self._osm_pool_by_city = by_city
        return by_city
    def _sample_osm_address_weighted_by_city(self) -> Dict[str, str]:
        weights = self._load_city_weights()
        by_city = self._index_osm_pool_by_city()
        common_cities = [c for c in weights.keys() if c in by_city]
        if not common_cities:
            return self._sample_osm_address()
        wts = [weights[c] for c in common_cities]
        s = sum(wts)
        wts = [x / s for x in wts]
        city = random.choices(common_cities, weights=wts, k=1)[0]
        return random.choice(by_city[city])
    def _sample_osm_address(self) -> Dict[str, str]:
        if not self.osm_pool_enabled:
            raise RuntimeError("OSM pool is disabled in config, but you requested OSM-only addresses.")
        if self.city_weights_enabled:
            return self._sample_osm_address_weighted_by_city()
        pool = self._load_osm_pool()
        return random.choice(pool)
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
    def _safe_fake_country(self, max_tries: int = 30) -> str:
        for _ in range(max_tries):
            c = str(self.fake.country() or "").strip()
            if c and c not in self.invalid_birthplaces:
                return c
        return "Deutschland"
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
                earliest_marriage_date = _safe_add_years(date_of_birth,self.min_marriage_age_years,day_cap=self.dob_day_max,)
                latest_marriage_date = self.stats.today - timedelta(days=1)
                if earliest_marriage_date > latest_marriage_date:
                    married_since = latest_marriage_date
                else:
                    married_since = self.fake.date_between(start_date=earliest_marriage_date,end_date=latest_marriage_date,)
                regime_dist = self.stats.get_stat("demographics", "marital_property_regime")
                if regime_dist:
                    marital_property_regime = self.stats.sample_from_distribution(regime_dist)
        return marital_status, married_since, marital_property_regime
    def _country_to_iso2(self, country_name: str) -> Optional[str]:
        s = _repair_mojibake(str(country_name or "")).strip()
        if not s:
            return None
        if len(s) == 2 and s.isalpha():
            return s.upper()
        sl = s.lower()
        iso2 = self.country_aliases.get(sl)
        if iso2:
            return str(iso2).upper()
        special = _cfg_get(self.config, "faker.citizenship.special_name_to_code", {}) or {}
        special = {str(k).lower(): v for k, v in special.items()}
        iso2 = special.get(sl)
        if iso2:
            iso2 = str(iso2).upper()
            if len(iso2) == 2 and iso2.isalpha():
                return iso2
            if len(iso2) == 2:
                return iso2
            return None
        name2code_de = _territory_name_to_code("de")
        if sl in name2code_de:
            return name2code_de[sl]
        name2code_en = _territory_name_to_code("en")
        if sl in name2code_en:
            return name2code_en[sl]
        iso2 = self._iso2_label_map.get(sl)
        if iso2:
            return str(iso2).upper()
        return None
    def gen_names(self, gender: str, marital_status: str, citizenship: str, birthplace: Optional[str] = None):
        g = normalize_gender(gender)
        driver = citizenship
        iso2 = self._country_to_iso2(driver)
        ARABIC_PERSIAN_ISO = {"AE","SA","QA","OM","BH","KW","YE","IQ","SY","JO","LB","PS","EG","SD","LY","TN","DZ","MA","MR","AF","IR"}
        def _names_from_pool(pool_iso2: str) -> Optional[Tuple[str, str, str]]:
            pooled = self.name_pool.sample_first_last(pool_iso2, gender=g) if pool_iso2 else None
            if not pooled:
                return None
            first_name, birth_last = pooled
            birth_name = birth_last
            surname = birth_last
            partner_last = birth_last
            if marital_status in ["married", "divorced"] and pool_iso2:
                partner = self.name_pool.sample_first_last(pool_iso2, gender="other")
                if partner:
                    partner_last = partner[1]
            if marital_status == "married":
                prob_take_partner = self.marriage_take_partner_f if g == "female" else self.marriage_take_partner_m
                if random.random() < prob_take_partner:
                    surname = partner_last
                prob_combined = self.marriage_combined_f if g == "female" else self.marriage_combined_m
                if random.random() < prob_combined:
                    surname = f"{birth_last}-{partner_last}"
            elif marital_status == "divorced":
                surname = birth_last
            return transliterate_to_english(first_name), transliterate_to_english(surname), transliterate_to_english(birth_name)
        def _names_from_special_pool() -> Optional[Tuple[str, str, str]]:
            if not (iso2 and isinstance(self.special_pools_cfg, dict)):
                return None
            for _, meta in self.special_pools_cfg.items():
                try:
                    pool_file = meta.get("file")
                    iso2_list = meta.get("iso2", [])
                except Exception:
                    continue
                iso2_list = [str(x).upper().strip() for x in (iso2_list or [])]
                if not (pool_file and iso2.upper() in iso2_list):
                    continue
                pick = self.special_pool.sample_first_last(pool_file, gender=g)
                if not pick:
                    continue
                first_name, birth_last = pick
                birth_name = birth_last
                surname = birth_last
                partner_last = birth_last
                partner_pick = self.special_pool.sample_first_last(pool_file, gender="other")
                if partner_pick:
                    partner_last = partner_pick[1]
                if marital_status == "married":
                    prob_take_partner = self.marriage_take_partner_f if g == "female" else self.marriage_take_partner_m
                    if random.random() < prob_take_partner:
                        surname = partner_last
                    prob_combined = self.marriage_combined_f if g == "female" else self.marriage_combined_m
                    if random.random() < prob_combined:
                        surname = f"{birth_last}-{partner_last}"
                elif marital_status == "divorced":
                    surname = birth_last
                return transliterate_to_english(first_name), transliterate_to_english(surname), transliterate_to_english(birth_name)
            return None
        if iso2 in ARABIC_PERSIAN_ISO:
            sp = _names_from_special_pool()
            if sp:
                return sp
            pooled = _names_from_pool(iso2)
            if pooled:
                return pooled
            raise ValueError(f"Name pool missing or invalid for {iso2}. "f"Arabic/Persian names must come ONLY from pool.")
        if iso2:
            faker_locale = _best_faker_locale_for_territory(iso2)
            if not faker_locale:
                pooled = _names_from_pool(iso2)
                if pooled:
                    return pooled
        f = self.name_factory.faker_for_citizenship(driver)
        try:
            if g == "male":
                first_name = getattr(f, "first_name_male", f.first_name)()
            elif g == "female":
                first_name = getattr(f, "first_name_female", f.first_name)()
            else:
                first_name = f.first_name()
            birth_name = f.last_name()
            surname = birth_name
            if marital_status in ["married", "divorced"]:
                partner_surname = f.last_name()
                if marital_status == "married":
                    prob_take_partner = self.marriage_take_partner_f if g == "female" else self.marriage_take_partner_m
                    if random.random() < prob_take_partner:
                        surname = partner_surname
                    prob_combined = self.marriage_combined_f if g == "female" else self.marriage_combined_m
                    if random.random() < prob_combined:
                        surname = f"{birth_name}-{partner_surname}"
                elif marital_status == "divorced":
                    surname = birth_name
            first_name = transliterate_to_english(first_name)
            surname = transliterate_to_english(surname)
            birth_name = transliterate_to_english(birth_name)
            if first_name and surname and birth_name:
                return first_name, surname, birth_name
        except Exception:
            pass  
        sp = _names_from_special_pool()
        if sp:
            return sp
        if iso2:
            pooled = _names_from_pool(iso2)
            if pooled:
                return pooled
        pooled = _names_from_pool("DE")
        if pooled:
            return pooled
        raise ValueError(f"Could not generate name for citizenship={citizenship} (iso2={iso2}) using faker or pools.")
    def gen_citizenship(self) -> str:
        citizen_dist = self.stats.get_stat("demographics", "citizenship_distribution")
        ctype = self.stats.sample_from_distribution(citizen_dist) if citizen_dist else "Deutschland"
        if str(ctype).strip() in {"Deutschland", "Germany"}:
            return "Deutschland"
        if str(ctype).strip().lower() == "foreign":
            foreign_dist = self.stats.get_stat("demographics", "foreign_citizenship_distribution") or {}
            cats = foreign_dist.get("categories", {}) if isinstance(foreign_dist, dict) else {}
            keys = []
            weights = []
            for k, v in (cats or {}).items():
                k = str(k).strip()
                if not k or k.lower() == "other":
                    continue
                try:
                    w = float(v)
                except Exception:
                    continue
                if w > 0:
                    keys.append(self._canonical_country_label(k, lang="de"))
                    weights.append(w)
            if keys and sum(weights) > 0:
                s = sum(weights)
                weights = [w / s for w in weights]
                return random.choices(keys, weights=weights, k=1)[0]
            return self._safe_fake_country()
        c = str(ctype).strip()
        return c if (c and c not in self.invalid_birthplaces) else "Deutschland"
    def gen_place_of_birth(self, citizenship: str) -> str:
        c = str(citizenship or "").strip()
        if c == "Deutschland":
            return "Deutschland" if random.random() < 0.97 else self._canonical_country_label(self._safe_fake_country(), lang="de")
        cfg = self.stats.get_stat("demographics", "born_in_germany_probability_by_citizenship") or {}
        pmap = cfg.get("map", {}) or {}
        p_default = float(cfg.get("default", 0.10))
        p_born_de = float(pmap.get(c, p_default))
        if random.random() < p_born_de:
            return "Deutschland"
        if c.lower().startswith("stateless"):
            return self._canonical_country_label(self._safe_fake_country(), lang="de")
        if c and c not in self.invalid_birthplaces:
            return self._canonical_country_label(c, lang="de")
        return self._canonical_country_label(self._safe_fake_country(), lang="de")
    def gen_address(self) -> Tuple[str, str, str, str]:
        osm = self._sample_osm_address()
        street = str(osm.get("street") or "").strip()
        house_number = normalize_osm_housenumber(osm.get("housenumber"))
        zipcode = str(osm.get("zip_code") or "").strip()
        city = str(osm.get("city") or "").strip()
        if not (street and house_number and zipcode and city):
            raise ValueError(f"Invalid OSM address row: {osm}")
        return street, house_number, zipcode, city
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
        first_ten = ([triple_digit] * 3 + [double_digit] * 2 + single_digits)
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

    def gen_job_dates(self,employment_status: str,date_of_birth: date) -> Tuple[Optional[date], bool, Optional[date], Optional[date]]:
        employed_since = None
        fixed_term_employment = False
        end_of_contract = None
        probation_end = None
        if employment_status not in ["unemployed", "not_employed", "pensionaire"]:
            earliest_employment_date = _safe_add_years(date_of_birth,self.min_employment_age_years,day_cap=self.dob_day_max,)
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
                    end_of_contract = min(employed_since + contract_duration,self.stats.today + timedelta(days=self.max_future_contract_end_days),)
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
    def gen_number_of_liabilities(
        self,
        applicant_id: int,
        fnm: str,
        loan_purpose: str = "others",
        house_loan_value: float = 0.0,
    ) -> Tuple[int, float]:
        purpose = str(loan_purpose or "others").strip().lower()
        needs_mortgage = purpose in {"house", "both"} and float(house_loan_value or 0) > 0
        forbid_mortgage = purpose in {"car", "others", ""}

        if needs_mortgage:
            forbid_mortgage = True

        liabilities_dist = self.stats.get_stat("assets_liabilities", "number_of_liabilities")
        n_liabilities = int(self.stats.sample_from_distribution(liabilities_dist)) if liabilities_dist else 0
        n_liabilities = int(np.clip(n_liabilities, self.liabilities_min, self.liabilities_max))

        if needs_mortgage and n_liabilities < 1:
            n_liabilities = 1
        total_value = 0.0
        rows: List[Dict[str, Any]] = []
        if n_liabilities > 0:
            liability_type_dist = self.stats.get_stat("assets_liabilities", "liability_type_distribution")
            def _sample_type() -> str:
                t = str(self.stats.sample_from_distribution(liability_type_dist)) if liability_type_dist else "other_loans"
                t = str(t).strip().lower()
                if t in {"mortgage", "mortgage loan"}:
                    t = "mortgage_loan"
                elif t in {"consumer", "consumer loan"}:
                    t = "consumer_loan"
                elif t in {"creditcard", "credit card"}:
                    t = "credit_card"
                return t
            next_id = 1
            if needs_mortgage:
                liab_value = float(house_loan_value or 0.0)
                rows.append(
                    {
                        "id": next_id,
                        "applicant_id": applicant_id,
                        "name": f"mortgage_loan_{next_id}",
                        "value": round(liab_value, 2),
                        "liability_type": "mortgage_loan",
                    }
                )
                total_value += liab_value
                next_id += 1

            remaining = n_liabilities - (1 if needs_mortgage else 0)
            for _ in range(remaining):
                liab_type = _sample_type()
                if forbid_mortgage and liab_type == "mortgage_loan":
                    for _try in range(10):
                        liab_type = _sample_type()
                        if liab_type != "mortgage_loan":
                            break
                    if liab_type == "mortgage_loan":
                        liab_type = "consumer_loan"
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
                        "id": next_id,
                        "applicant_id": applicant_id,
                        "name": f"{liab_type}_{next_id}",
                        "value": round(liab_value, 2),
                        "liability_type": liab_type,
                    }
                )
                total_value += liab_value
                next_id += 1
        if rows:
            self._write_to_csv(fnm, rows, write_header=(applicant_id == 1))
        return int(len(rows)), round(total_value, 2)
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
        schufa_data = {"applicant_id": applicant_id,"name": atts.get("name", ""),"surname": atts.get("surname", ""),"birthname": atts.get("birth_name", ""),"gender": atts.get("gender", ""),"birthdate": atts.get("birthdate", ""),"birthplace": atts.get("birthplace", ""),"street": atts.get("street", ""),"housenumber": atts.get("housenumber", ""),"city": atts.get("city", ""),"zip_code": atts.get("zip_code", ""),"basis_score": schufa_score,}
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
        car_monthly_installment: float = 0.0,
        house_monthly_installment: float = 0.0,
    ) -> str:
        risk_score = 0.0
        total_income = (float(atts.get("income_work", 0) or 0)+ float(atts.get("income_rent", 0) or 0)+ float(atts.get("income_pension", 0) or 0)+ float(atts.get("income_capital", 0) or 0)+ float(atts.get("income_other", 0) or 0))
        total_expenses = (float(atts.get("expenses_cost_of_living", 0) or 0)+ float(atts.get("expenses_loans_other", 0) or 0)+ float(atts.get("expenses_rent", 0) or 0)+ float(atts.get("expenses_car", 0) or 0)+ float(atts.get("expenses_other", 0) or 0))
        purpose = str(atts.get("loan_purpose", "others") or "others").strip().lower()
        loan_cfg = self.config.get("loan", {}) if isinstance(self.config, dict) else {}
        house_triggers = set([str(x).lower() for x in loan_cfg.get("house_trigger_types", ["house", "both"])])
        car_triggers = set([str(x).lower() for x in loan_cfg.get("car_trigger_types", ["car", "both"])])
        if purpose in car_triggers:
            total_expenses += float(car_monthly_installment or 0)
        if purpose in house_triggers:
            total_expenses += float(house_monthly_installment or 0)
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
        if purpose in car_triggers:
            risk_score += float(risk_car or 0)
        if purpose in house_triggers:
            risk_score += float(risk_house or 0)
        risk_score += float(risk_schufa or 0)
        overall_thresholds = self.stats.get_stat("risk_calculation", "overall_risk_threshold") or {}
        high_min = float(overall_thresholds.get("high_risk_min", 20))
        medium_min = float(overall_thresholds.get("medium_risk_min", 10))
        if risk_score >= high_min:
            return "High"
        elif risk_score >= medium_min:
            return "Medium"
        return "Low"