import argparse
import json
import math
import time
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def _load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cfg_get(cfg: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def cfg_require(cfg: Dict[str, Any], path: str) -> Any:
    v = cfg_get(cfg, path, None)
    if v is None:
        raise KeyError(f"Missing required config key: {path}")
    return v


def _format_tpl(template: str, n_samples: int) -> str:
    try:
        return template.format(n_samples=n_samples, n=n_samples)
    except Exception:
        return template


def resolve_synth_dir(cfg: Dict[str, Any]) -> str:
    return str(cfg_get(cfg, "paths.data_path", None) or cfg_require(cfg, "data_path"))


def resolve_stats_file(cfg: Dict[str, Any]) -> str:
    return str(cfg_get(cfg, "paths.stats_file", None) or cfg_require(cfg, "stats_file"))


def build_main_data_path(cfg: Dict[str, Any], n_samples: int) -> str:
    syn_dir = resolve_synth_dir(cfg)
    tpl = str(cfg_require(cfg, "output_files.main"))
    return str(Path(syn_dir) / _format_tpl(tpl, n_samples))


def resolve_eval_out_dir(cfg: Dict[str, Any]) -> str:
  
    return str(cfg_get(cfg, "evaluation.out_dir", "data/evaluation/"))


def reference_date_from_cfg(cfg: Dict[str, Any]) -> pd.Timestamp:

    ref = cfg_get(cfg, "reference_date", None)

    if isinstance(ref, str) and ref.strip().lower() == "today":
        return pd.Timestamp.today().normalize()

    return pd.to_datetime(ref, errors="raise").normalize()


def _safe_to_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def _safe_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _normalize_gender(x: str) -> str:
    s = str(x).strip().lower()
    if s in ("m", "male", "man"):
        return "male"
    if s in ("f", "female", "woman"):
        return "female"
    return "other"


def _normalize_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    ss = s.astype(str).str.strip().str.lower()
    return ss.isin(["true", "1", "yes", "y", "t"]).astype(float)


def _rel_err_pct(target: float, generated: float) -> float:
    if target == 0:
        return np.nan
    return abs(target - generated) / abs(target) * 100.0


def _fmt_pct(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "nan"
    return f"{x:.{digits}f}"


def _fmt_num(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "nan"
    return f"{x:.{digits}f}"


def _terminal_width(default: int = 120) -> int:
    try:
        return shutil.get_terminal_size((default, 20)).columns
    except Exception:
        return default


def _print_ratio_line(label: str, observed_pct: float, expected_pct: Optional[float]):
    if expected_pct is None or (isinstance(expected_pct, float) and np.isnan(expected_pct)):
        print(f"{label:<26}: {_fmt_pct(observed_pct):>10}")
    else:
        print(f"{label:<26}: {_fmt_pct(observed_pct):>10} vs {_fmt_pct(expected_pct):>10}")


def _norm_cdf(x: float, mu: float, sigma: float) -> float:
    if sigma <= 0:
        return 1.0 if x >= mu else 0.0
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def _discretize_normal_to_0_3(dist_cfg: Dict) -> Optional[Dict[str, float]]:
    """Convert a normal(mean,std,min,max) cars distribution into discrete bins 0..3."""
    if not isinstance(dist_cfg, dict):
        return None
    if dist_cfg.get("distribution_type") != "normal":
        return None

    mu = float(dist_cfg.get("mean", 0.0))
    sigma = float(dist_cfg.get("std", 1.0))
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
        "0": (-float("inf"), 0.5),
        "1": (0.5, 1.5),
        "2": (1.5, 2.5),
        "3": (2.5, float("inf")),
    }

    probs: Dict[str, float] = {}
    for k, (lo, hi) in bins.items():
        lo2 = max(lo, min_v)
        hi2 = min(hi, max_v)
        if lo2 >= hi2:
            probs[k] = 0.0
            continue
        p = _norm_cdf(hi2, mu, sigma) - _norm_cdf(lo2, mu, sigma)
        probs[k] = float(max(p, 0.0))

    s = sum(probs.values())
    if s <= 0:
        kk = int(round(mu))
        kk = max(0, min(3, kk))
        return {str(i): (1.0 if i == kk else 0.0) for i in range(4)}
    return {k: v / s for k, v in probs.items()}


def _pick_first_existing(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _age_from_birthdate(
    df: pd.DataFrame,
    cfg: Dict[str, Any],
    birthdate_col: str = "birthdate",
) -> pd.Series:
    if birthdate_col not in df.columns:
        return pd.Series([pd.NA] * len(df), index=df.index, dtype="Int64")

    birth = _safe_to_datetime(df[birthdate_col])
    ref_date = reference_date_from_cfg(cfg)
    days_per_year = float(cfg_get(cfg, "constants.days_per_year", 365.2425))

    delta_days = (ref_date - birth).dt.days
    age = (delta_days / days_per_year).floordiv(1).astype("Int64")
    age = age.mask(age < 0, pd.NA)
    age = age.mask(birth.isna(), pd.NA)

    return age



def _filter_df_to_age_constraints(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    age_min = int(cfg_require(cfg, "constraints.age_min"))
    age_max = int(cfg_require(cfg, "constraints.age_max"))

    dfx = df.copy()
    if "birthdate" in dfx.columns:
        age = _age_from_birthdate(dfx, cfg, "birthdate")
        dfx["age"] = age
    elif "age" in dfx.columns:
        age = _safe_num(dfx["age"])
    else:
        age = pd.Series([np.nan] * len(dfx), index=dfx.index)
    mask = age.between(age_min, age_max, inclusive="both")
    mask = mask.fillna(False)
    return dfx.loc[mask].copy()


def _bucketize_age_working(age: float, cfg: Dict[str, Any]) -> Optional[str]:
    if age is None or (isinstance(age, float) and np.isnan(age)):
        return None

    a = float(age)
    age_min = int(cfg_require(cfg, "constraints.age_min"))
    age_max = int(cfg_require(cfg, "constraints.age_max"))

    if a < age_min or a > age_max:
        return None

    if a <= 29:
        return "18-29"
    if a <= 44:
        return "30-44"
    return "45-65"  

class SyntheticDataEvaluator:
    def __init__(self, stats_file: str, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.target_stats = _load_json(stats_file)
        self.generated_stats: Dict = {}
        self.comparison_results: pd.DataFrame = pd.DataFrame()

        self.age_min = int(cfg_require(cfg, "constraints.age_min"))
        self.age_max = int(cfg_require(cfg, "constraints.age_max"))

        self.min_adult_age = self.age_min

        self.work_age_range: Tuple[int, int] = (self.age_min, min(64, self.age_max))

    def collect_statistics(self, df: pd.DataFrame) -> Dict:
        dfx = _filter_df_to_age_constraints(df, self.cfg)

        stats: Dict = {
            "demographics": {},
            "employment": {},
            "income": {},
            "expenses": {},
            "assets_liabilities": {},
        }

        if "birthdate" in dfx.columns:
            age = _age_from_birthdate(dfx, self.cfg, "birthdate")
            dfx["age"] = age
        elif "age" in dfx.columns:
            age = _safe_num(dfx["age"])
        else:
            age = pd.Series([np.nan] * len(dfx), index=dfx.index)

        dfx["_age_eval"] = age

        ages = dfx["_age_eval"].dropna()
        if len(ages):
            stats["demographics"]["age_distribution"] = {
                "mean": float(ages.mean()),
                "std": float(ages.std()),
                "min": float(ages.min()),
                "max": float(ages.max()),
                "notes": f"Computed on {self.age_min}<=age<={self.age_max} (inclusive)",
            }

        gcol = _pick_first_existing(dfx, ["gender", "sex"])
        if gcol:
            g = dfx[gcol].apply(_normalize_gender)
            stats["demographics"]["gender_distribution"] = {
                "categories": g.value_counts(normalize=True).to_dict()
            }

        rcol = _pick_first_existing(
            dfx, ["residence", "state", "bundesland", "federal_state", "region", "city"]
        )
        if rcol:
            r = dfx[rcol].astype(str).str.strip()
            stats["demographics"]["residence_distribution"] = {
                "categories": r.value_counts(normalize=True).to_dict()
            }

        if "marital_status" in dfx.columns:
            ms = dfx["marital_status"].astype(str).str.strip().str.lower()
            ms = ms.replace({"not_married": "single", "not married": "single"})
            adult_mask = dfx["_age_eval"].ge(self.min_adult_age)
            ms_adult = ms.loc[adult_mask & ms.notna()]
            if len(ms_adult):
                stats["demographics"]["marital_status_distribution"] = {
                    "categories": ms_adult.value_counts(normalize=True).to_dict(),
                    "notes": f"Computed on age >= {self.min_adult_age}",
                }

            tmp = dfx.loc[ms.notna(), ["_age_eval"]].copy()
            tmp["bucket"] = dfx["_age_eval"].apply(lambda a: _bucketize_age_working(a, self.cfg))
            tmp["marital_status"] = ms
            by_bucket = {}
            for b, sub in tmp.dropna(subset=["bucket"]).groupby("bucket"):
                by_bucket[b] = sub["marital_status"].value_counts(normalize=True).to_dict()
            if by_bucket:
                stats["demographics"]["marital_status_by_age_generated"] = by_bucket

        emp_col = _pick_first_existing(dfx, ["employment_status", "job_type"])
        if emp_col:
            lo, hi = self.work_age_range
            work_mask = dfx["_age_eval"].between(lo, hi, inclusive="both")
            pension_flag_col = _pick_first_existing(
                dfx, ["is_pensioner", "pensioner", "is_pensioneer", "pensioneer"]
            )
            if pension_flag_col is not None:
                try:
                    non_pension = ~_normalize_bool_series(dfx[pension_flag_col]).astype(bool)
                    work_mask = work_mask & non_pension
                except Exception:
                    pass

            sub = dfx.loc[work_mask]
            if len(sub):
                stats["employment"]["employment_status"] = {
                    "categories": sub[emp_col].astype(str).str.strip().value_counts(normalize=True).to_dict(),
                    "notes": f"Computed on {lo}<=age<={hi} (inclusive) and excluding pensioners when flag exists",
                }

            tmp = dfx.loc[dfx[emp_col].notna(), ["_age_eval", emp_col]].copy()
            tmp["bucket"] = tmp["_age_eval"].apply(lambda a: _bucketize_age_working(a, self.cfg))
            tmp[emp_col] = tmp[emp_col].astype(str).str.strip()
            by_bucket = {}
            for b, sub in tmp.dropna(subset=["bucket"]).groupby("bucket"):
                by_bucket[b] = sub[emp_col].value_counts(normalize=True).to_dict()
            if by_bucket:
                stats["employment"]["employment_status_by_age_generated"] = by_bucket

        if "fixed_term_employment" in dfx.columns:
            mask = pd.Series([True] * len(dfx), index=dfx.index)
            if "employment_status" in dfx.columns:
                employed_statuses = {
                    "employee_subject_to_social_insurance",
                    "employee_not_subject_to_social_insurance",
                    "self_employed",
                    "civil_servant",
                    "soldier",
                }
                mask = dfx["employment_status"].astype(str).str.strip().isin(employed_statuses)
            if mask.any():
                stats["employment"]["fixed_term_employment_rate"] = {
                    "probability": float(_normalize_bool_series(dfx.loc[mask, "fixed_term_employment"]).mean())
                }

        rlbl = _pick_first_existing(dfx, ["risk", "default", "risk_label", "schufa_class", "risk_class"])
        if rlbl:
            rr = dfx[rlbl].astype(str).str.strip()
            stats["assets_liabilities"]["risk_label_distribution"] = {
                "categories": rr.value_counts(normalize=True).to_dict()
            }

        if "monthly_income" in dfx.columns:
            vals = _safe_num(dfx["monthly_income"]).dropna()
            if (vals > 0).any():
                v = vals[vals > 0]
                stats["income"]["monthly_income"] = {
                    "mean": float(v.mean()),
                    "std": float(v.std()),
                    "min": float(v.min()),
                    "max": float(v.max()),
                }

        for col in ["income_work", "income_pension", "income_rent", "income_capital"]:
            if col in dfx.columns:
                vals = _safe_num(dfx[col])
                vals = vals[vals > 0].dropna()
                if len(vals):
                    stats["income"][col] = {
                        "mean": float(vals.mean()),
                        "std": float(vals.std()),
                        "min": float(vals.min()),
                        "max": float(vals.max()),
                    }

        for col in ["monthly_expenses", "expenses_cost_of_living", "expenses_rent", "expenses_car"]:
            if col in dfx.columns:
                vals = _safe_num(dfx[col])
                vals = vals[vals > 0].dropna()
                if len(vals):
                    stats["expenses"][col] = {
                        "mean": float(vals.mean()),
                        "std": float(vals.std()),
                        "min": float(vals.min()),
                        "max": float(vals.max()),
                    }

        car_col = _pick_first_existing(dfx, ["n_cars", "number_of_cars"])
        if car_col:
            c = _safe_num(dfx[car_col]).fillna(0).astype(int)
            stats["assets_liabilities"]["number_of_cars"] = {
                "categories": {str(k): float(v) for k, v in c.value_counts(normalize=True).to_dict().items()}
            }

        if "debt_proceedings" in dfx.columns:
            stats["assets_liabilities"]["debt_proceedings_probability"] = {
                "probability": float(_normalize_bool_series(dfx["debt_proceedings"]).mean())
            }

        self.generated_stats = stats
        return stats

    def _target_value(self, category: str, attribute: str, stat: str) -> Optional[float]:
        obj = self.target_stats.get(category, {}).get(attribute, {})
        if not isinstance(obj, dict):
            return None
        v = obj.get(stat, None)
        if v is None:
            return None
        try:
            return float(v)
        except Exception:
            return None

    def compare_continuous(self, category: str, attribute: str, stat: str) -> Optional[Dict]:
        target = self._target_value(category, attribute, stat)
        gen_obj = self.generated_stats.get(category, {}).get(attribute, {})
        generated = gen_obj.get(stat, None) if isinstance(gen_obj, dict) else None
        if target is None or generated is None:
            return None
        generated = float(generated)
        return {
            "category": category,
            "attribute": attribute,
            "subcategory": "",
            "statistic": stat,
            "target": float(target),
            "generated": generated,
            "absolute_error": abs(float(target) - generated),
            "relative_error_pct": _rel_err_pct(float(target), generated),
            "evaluated": True,
        }

    def compare_probability(self, category: str, attribute: str, key: str = "probability") -> Optional[Dict]:
        tgt_obj = self.target_stats.get(category, {}).get(attribute, {})
        gen_obj = self.generated_stats.get(category, {}).get(attribute, {})
        if not isinstance(tgt_obj, dict) or not isinstance(gen_obj, dict):
            return None
        if key not in tgt_obj or key not in gen_obj:
            return None
        t = float(tgt_obj[key])
        g = float(gen_obj[key])
        return {
            "category": category,
            "attribute": attribute,
            "subcategory": "",
            "statistic": key,
            "target": t,
            "generated": g,
            "absolute_error": abs(t - g),
            "relative_error_pct": _rel_err_pct(t, g),
            "evaluated": True,
        }

    def compare_categorical(
        self,
        category: str,
        attribute: str,
        target_override: Optional[Dict[str, float]] = None,
        target_from: Optional[Dict] = None,
        generated_from: Optional[Dict] = None,
    ) -> List[Dict]:
        if target_from is None:
            target_from = self.target_stats.get(category, {}).get(attribute, {})
        if generated_from is None:
            generated_from = self.generated_stats.get(category, {}).get(attribute, {})

        target_cats_raw = (
            target_override
            if target_override is not None
            else (target_from.get("categories", {}) if isinstance(target_from, dict) else {})
        )
        gen_cats_raw = generated_from.get("categories", {}) if isinstance(generated_from, dict) else {}

        if not isinstance(target_cats_raw, dict) or not target_cats_raw:
            return []

        target_cats = {str(k): float(v) for k, v in target_cats_raw.items()}
        gen_cats = {str(k): float(v) for k, v in (gen_cats_raw or {}).items()}

        out: List[Dict] = []
        for cat_key in sorted(target_cats.keys()):
            t = target_cats.get(cat_key, 0.0)
            g = gen_cats.get(cat_key, np.nan)
            out.append(
                {
                    "category": category,
                    "attribute": attribute,
                    "subcategory": cat_key,
                    "statistic": "proportion",
                    "target": t,
                    "generated": float(g) if pd.notna(g) else np.nan,
                    "absolute_error": abs(t - float(g)) if pd.notna(g) else np.nan,
                    "relative_error_pct": _rel_err_pct(t, float(g)) if (pd.notna(g) and t != 0) else np.nan,
                    "evaluated": bool(pd.notna(g) and t != 0),
                }
            )
        return out

    def compare_categorical_by_age(self, category: str, json_key: str, gen_key: str, label_prefix: str) -> List[Dict]:
        cfg = self.target_stats.get(category, {}).get(json_key, {})
        if not isinstance(cfg, dict) or cfg.get("distribution_type") != "categorical_by_age":
            return []

        target_groups = cfg.get("age_groups", {})
        gen_groups = self.generated_stats.get(category, {}).get(gen_key, {})

        if not isinstance(target_groups, dict) or not isinstance(gen_groups, dict):
            return []

        out: List[Dict] = []
        for bucket, target_cats in target_groups.items():
            gen_cats = gen_groups.get(bucket, {})
            out.extend(
                self.compare_categorical(
                    category=category,
                    attribute=f"{label_prefix} [{bucket}]",
                    target_from={"categories": target_cats},
                    generated_from={"categories": gen_cats},
                )
            )
        return out

    def evaluate_all(self) -> pd.DataFrame:
        comps: List[Dict] = []

        comps += [r for r in [
            self.compare_continuous("demographics", "age_distribution", "mean"),
            self.compare_continuous("demographics", "age_distribution", "std"),
        ] if r]

        for cat, attr in [
            ("demographics", "gender_distribution"),
            ("demographics", "marital_status_distribution"),
            ("demographics", "residence_distribution"),
            ("employment", "employment_status"),
            ("assets_liabilities", "risk_label_distribution"),
        ]:
            comps.extend(self.compare_categorical(cat, attr))

        comps.extend(
            self.compare_categorical_by_age(
                category="demographics",
                json_key="marital_status_by_age",
                gen_key="marital_status_by_age_generated",
                label_prefix="marital_status",
            )
        )
        comps.extend(
            self.compare_categorical_by_age(
                category="employment",
                json_key="employment_status_by_age",
                gen_key="employment_status_by_age_generated",
                label_prefix="employment_status",
            )
        )

        for cat, attr in [
            ("employment", "fixed_term_employment_rate"),
            ("assets_liabilities", "debt_proceedings_probability"),
        ]:
            r = self.compare_probability(cat, attr)
            if r:
                comps.append(r)

        cars_cfg = self.target_stats.get("assets_liabilities", {}).get("number_of_cars", {})
        target_override = None
        if isinstance(cars_cfg, dict) and cars_cfg.get("distribution_type") == "normal":
            target_override = _discretize_normal_to_0_3(cars_cfg)
        comps.extend(self.compare_categorical("assets_liabilities", "number_of_cars", target_override=target_override))

        income_map = [
            ("income_work", "income_employee"),
            ("income_pension", "income_pension"),
            ("income_rent", "income_rent_amount"),
            ("income_capital", "income_capital_amount"),
            ("monthly_income", "monthly_income"),
        ]
        for gen_attr, json_attr in income_map:
            if gen_attr in self.generated_stats.get("income", {}):
                self.generated_stats["income"][json_attr] = self.generated_stats["income"][gen_attr]
            for stat in ["mean", "std"]:
                r = self.compare_continuous("income", json_attr, stat)
                if r:
                    r["attribute"] = f"{json_attr} (from {gen_attr})"
                    comps.append(r)

        if "expenses_cost_of_living" in self.generated_stats.get("expenses", {}):
            self.generated_stats["expenses"]["monthly_expenses"] = self.generated_stats["expenses"]["expenses_cost_of_living"]
        for stat in ["mean", "std"]:
            r = self.compare_continuous("expenses", "monthly_expenses", stat)
            if r:
                r["attribute"] = "monthly_expenses (from expenses_cost_of_living)"
                comps.append(r)

        df = pd.DataFrame(comps)
        self.comparison_results = df
        return df

    def print_synth_report(self, n_rows: int, processing_seconds: float, df_raw: Optional[pd.DataFrame] = None):
        w = _terminal_width(120)
        print("=" * w)
        print(" GERMAN BANKING SYNTHETIC DATA - EVALUATION REPORT")
        print("=" * w)
        print()
        print(f"processing time in seconds: {processing_seconds:.3f}")
        print()
        print(f"Total applicants (after age filter {self.age_min}-{self.age_max}): {n_rows:,}")
        print()

        scored = self.comparison_results.dropna(subset=["relative_error_pct"]).copy()
        if len(scored):
            avg = float(scored["relative_error_pct"].mean())
            med = float(scored["relative_error_pct"].median())
            mx = float(scored["relative_error_pct"].max())
            print("----------- Overall Quality -----------")
            print(f"Average Relative Error : {_fmt_pct(avg)} %")
            print(f"Median  Relative Error : {_fmt_pct(med)} %")
            print(f"Maximum Relative Error : {_fmt_pct(mx)} %")
            print()

        print("----------- Ratios / Distributions -----------")

        def _print_cat_block(category: str, attribute: str, title: str, top_k: Optional[int] = None):
            tgt = self.target_stats.get(category, {}).get(attribute, {})
            gen = self.generated_stats.get(category, {}).get(attribute, {})
            tgt_c = tgt.get("categories", {}) if isinstance(tgt, dict) else {}
            gen_c = gen.get("categories", {}) if isinstance(gen, dict) else {}
            if not isinstance(gen_c, dict) or not gen_c:
                return

            if isinstance(tgt_c, dict) and tgt_c:
                order = sorted(tgt_c.items(), key=lambda kv: -float(kv[1]))
                keys = [k for k, _ in order]
            else:
                order = sorted(gen_c.items(), key=lambda kv: -float(kv[1]))
                keys = [k for k, _ in order]

            if top_k is not None:
                keys = keys[:top_k]

            print(title)
            for k in keys:
                obs = float(gen_c.get(k, 0.0)) * 100.0
                exp = float(tgt_c.get(k, np.nan)) * 100.0 if isinstance(tgt_c, dict) and k in tgt_c else None
                _print_ratio_line(f" {k}", obs, exp)
            print()

        _print_cat_block("demographics", "gender_distribution", "Gender ratios:")
        _print_cat_block("demographics", "marital_status_distribution", "Marital status:")
        _print_cat_block("employment", "employment_status", f"Employment status ({self.work_age_range[0]}-{self.work_age_range[1]}):")
        _print_cat_block("assets_liabilities", "risk_label_distribution", "Risk label distribution:")

        cars_tgt_cfg = self.target_stats.get("assets_liabilities", {}).get("number_of_cars", {})
        tgt_cars = cars_tgt_cfg.get("categories", {})
        if isinstance(cars_tgt_cfg, dict) and cars_tgt_cfg.get("distribution_type") == "normal":
            tgt_cars = _discretize_normal_to_0_3(cars_tgt_cfg) or {}

        gen_cars = self.generated_stats.get("assets_liabilities", {}).get("number_of_cars", {}).get("categories", {})
        if isinstance(gen_cars, dict) and gen_cars:
            print("Number of cars:")
            for k in ["0", "1", "2", "3"]:
                obs = float(gen_cars.get(k, 0.0)) * 100.0
                exp = float(tgt_cars.get(k, np.nan)) * 100.0 if isinstance(tgt_cars, dict) and k in tgt_cars else None
                _print_ratio_line(f" cars={k}", obs, exp)
            print()

        
        def _print_prob_line(category: str, attribute: str, label: str):
            tgt = self.target_stats.get(category, {}).get(attribute, {})
            gen = self.generated_stats.get(category, {}).get(attribute, {})
            if not isinstance(gen, dict) or "probability" not in gen:
                return
            obs = float(gen["probability"]) * 100.0
            exp = float(tgt.get("probability", np.nan)) * 100.0 if isinstance(tgt, dict) and "probability" in tgt else None
            _print_ratio_line(label, obs, exp)

        _print_prob_line("employment", "fixed_term_employment_rate", "Fixed-term employment rate")
        _print_prob_line("assets_liabilities", "debt_proceedings_probability", "Debt proceedings rate")
        print()
  
  
          # ----------- Counts Summary (18–65) -----------
        print("----------- Counts Summary (18–65) -----------")

        if df_raw is None:
            print("Raw df not provided; cannot compute counts.")
        else:
            df_tmp = _filter_df_to_age_constraints(df_raw, self.cfg)

            # Gender counts
            gcol = _pick_first_existing(df_tmp, ["gender", "sex"])
            if gcol:
                g = df_tmp[gcol].apply(_normalize_gender)
                vc = g.value_counts(dropna=False)
                print("Gender counts:")
                for k in ["male", "female", "other"]:
                    print(f" {k:<10}: {int(vc.get(k, 0)):,}")
                print()

            # Birthplace counts
            if "birthplace" in df_tmp.columns:
                bp = df_tmp["birthplace"].astype(str).str.strip()
                vc = bp.value_counts()
                print("Birthplace counts (top 15):")
                for k, v in vc.head(15).items():
                    print(f" {k:<25}: {int(v):,}")
                print()
            else:
                print("Birthplace counts: column 'birthplace' not found.\n")

            # Pensioner counts
            pension_flag_col = _pick_first_existing(
                df_tmp, ["is_pensioner", "pensioner", "is_pensioneer", "pensioneer"]
            )
            if pension_flag_col:
                p = _normalize_bool_series(df_tmp[pension_flag_col]).astype(bool)
                print(f"Pensioners: {int(p.sum()):,} (out of {len(df_tmp):,})")
                print()
            else:
                print("Pensioners: no pension flag column found.\n")

            # Married counts + married by gender
            if "marital_status" in df_tmp.columns and gcol:
                ms = df_tmp["marital_status"].astype(str).str.strip().str.lower()
                ms = ms.replace({"not_married": "single", "not married": "single"})
                married_mask = (ms == "married")

                married_total = int(married_mask.sum())
                print(f"Married total: {married_total:,}")

                g = df_tmp[gcol].apply(_normalize_gender)
                married_by_gender = g.loc[married_mask].value_counts()
                print("Married by gender:")
                for k in ["male", "female", "other"]:
                    print(f" {k:<10}: {int(married_by_gender.get(k, 0)):,}")
                print()
            else:
                print("Married counts: need 'marital_status' and gender column.\n")

        
        print("----------- Continuous Statistics -----------")

        def _print_cont_block(category: str, attribute: str, label: str):
            tgt = self.target_stats.get(category, {}).get(attribute, {})
            gen = self.generated_stats.get(category, {}).get(attribute, {})
            if not isinstance(gen, dict) or "mean" not in gen:
                return

            g_mean = gen.get("mean", np.nan)
            g_std = gen.get("std", np.nan)
            g_min = gen.get("min", np.nan)
            g_max = gen.get("max", np.nan)

            t_mean = tgt.get("mean", np.nan) if isinstance(tgt, dict) else np.nan
            t_std = tgt.get("std", np.nan) if isinstance(tgt, dict) else np.nan
            t_min = tgt.get("min", np.nan) if isinstance(tgt, dict) else np.nan
            t_max = tgt.get("max", np.nan) if isinstance(tgt, dict) else np.nan

            print(
                f"{label} Mean STD: {_fmt_num(g_mean):>10} {_fmt_num(g_std):>10} vs {_fmt_num(t_mean):>10} {_fmt_num(t_std):>10}"
            )
            if pd.notna(g_min) and pd.notna(g_max):
                print(
                    f"{label} Min Max : {_fmt_num(g_min):>10} {_fmt_num(g_max):>10} vs {_fmt_num(t_min):>10} {_fmt_num(t_max):>10}"
                )
            print()

        _print_cont_block("demographics", "age_distribution", "Age")

        for gen_key, json_key, label in [
            ("income_work", "income_employee", "Income (employee)"),
            ("income_pension", "income_pension", "Income (pension)"),
            ("income_rent", "income_rent_amount", "Income (rent)"),
            ("income_capital", "income_capital_amount", "Income (capital)"),
            ("monthly_income", "monthly_income", "Monthly income"),
        ]:
            if gen_key in self.generated_stats.get("income", {}):
                self.generated_stats["income"][json_key] = self.generated_stats["income"][gen_key]
                _print_cont_block("income", json_key, label)

        if "expenses_cost_of_living" in self.generated_stats.get("expenses", {}):
            self.generated_stats["expenses"]["monthly_expenses"] = self.generated_stats["expenses"]["expenses_cost_of_living"]
            _print_cont_block("expenses", "monthly_expenses", "Monthly expenses")

        # ----------- Risk % per Age group -----------
        print("----------- Risk % per Age group -----------")
        if df_raw is None:
            print("Raw df not provided; cannot compute age×risk.")
        else:
            df_tmp = _filter_df_to_age_constraints(df_raw, self.cfg)
            if "age" not in df_tmp.columns:
                df_tmp["age"] = _age_from_birthdate(df_tmp, self.cfg, "birthdate")

            rcol = _pick_first_existing(df_tmp, ["risk", "default", "risk_label", "schufa_class", "risk_class"])
            if rcol is None:
                print("No risk column found.")
            else:
                d = df_tmp[["age", rcol]].dropna()
                d["age"] = _safe_num(d["age"])
                d = d.dropna(subset=["age"])

                age_bins = [18, 30, 45, 66]  
                age_labels = ["18-29", "30-44", "45-65"]

                d["age_group"] = pd.cut(d["age"], bins=age_bins, labels=age_labels, right=False)
                counts = d.groupby(["age_group", rcol], observed=False).size().unstack(fill_value=0)
                pct = counts.div(counts.sum(axis=1), axis=0) * 100.0
                print(pct.round(2).to_string())
        print()

        # Age group distribution 
        print("----------- Age group percentages -----------")
        if df_raw is None:
            print("Raw df not provided; cannot compute age buckets.")
        else:
            df_tmp = _filter_df_to_age_constraints(df_raw, self.cfg)
            if "age" in df_tmp.columns:
                ages2 = _safe_num(df_tmp["age"])
            else:
                ages2 = _age_from_birthdate(df_tmp, self.cfg, "birthdate")

            buckets = ages2.apply(lambda a: _bucketize_age_working(a, self.cfg)).dropna()
            if len(buckets) == 0:
                print("No valid ages found to bucketize.")
            else:
                pct_obs = (buckets.value_counts(normalize=True) * 100.0).to_dict()

                tgt_age_cfg = (
                    self.target_stats.get("demographics", {})
                    .get("age_group_distribution", {})
                    .get("categories", {})
                )

                for k in ["18-29", "30-44", "45-65"]:

                    obs = float(pct_obs.get(k, 0.0))
                    exp = None
                    if isinstance(tgt_age_cfg, dict) and k in tgt_age_cfg:
                        try:
                            exp = float(tgt_age_cfg[k]) * 100.0
                        except Exception:
                            exp = None
                    _print_ratio_line(f" {k}", obs, exp)
        print()

        if len(scored):
            print("----------- Largest discrepancies (top 10) -----------")
            worst = scored.nlargest(10, "relative_error_pct")[
                ["category", "attribute", "subcategory", "target", "generated", "relative_error_pct"]
            ]
            for r in worst.itertuples(index=False):
                print(
                    f"- {r.category}.{r.attribute} [{r.subcategory}] "
                    f"target={_fmt_num(r.target,4)} gen={_fmt_num(r.generated,4)} err%={_fmt_pct(r.relative_error_pct,2)}"
                )
            print()

        print("=" * w)

    # -------------------------------------------------------------------------
    #                           Plots 
    # -------------------------------------------------------------------------
    def create_visualizations(self, df_raw: pd.DataFrame, out_dir: str):
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        df = _filter_df_to_age_constraints(df_raw, self.cfg)

        if "age" not in df.columns:
            df["age"] = _age_from_birthdate(df, self.cfg, "birthdate")

        # 0) Age group distribution
        ages = _safe_num(df["age"]).dropna()
        buckets = ages.apply(lambda a: _bucketize_age_working(a, self.cfg)).dropna()
        if len(buckets):
            pct = (
                (buckets.value_counts(normalize=True) * 100.0)
                .reindex(["18-29", "30-44", "45-65"])
                .fillna(0)
            )
            plt.figure(figsize=(10, 6))
            plt.bar(pct.index.astype(str), pct.values, edgecolor="black")
            plt.xlabel("Age group")
            plt.ylabel("Percentage (%)")
            plt.title("Age group distribution (generated) [18–65]")
            plt.tight_layout()
            plt.savefig(str(Path(out_dir) / "chart_age_groups_generated.png"), dpi=200)
            plt.close()

        risk_col = _pick_first_existing(df, ["risk", "default", "risk_label", "schufa_class", "risk_class"])
        income_col = _pick_first_existing(df, ["monthly_income", "income_work", "income_employee", "income"])
        residence_col = _pick_first_existing(df, ["residence", "state", "bundesland", "federal_state", "region", "city"])

        # 1) Age group × Risk
        if risk_col and "age" in df.columns:
            d = df[["age", risk_col]].dropna()
            if len(d):
                age_bins = [18, 30, 45, 66]
                age_labels = ["18-29", "30-44", "45-65"]
                d["age_group"] = pd.cut(d["age"], bins=age_bins, labels=age_labels, right=False)

                counts = d.groupby(["age_group", risk_col]).size().unstack(fill_value=0)
                percentages = counts.div(counts.sum(axis=1), axis=0) * 100.0

                percentages.plot(kind="bar", stacked=True, figsize=(10, 6), edgecolor="black")
                plt.xlabel("Age group")
                plt.ylabel("Risk percentage (%)")
                plt.title("Risk distribution by age group [18–65]")
                plt.legend(title="Risk label")
                plt.tight_layout()
                plt.savefig(str(Path(out_dir) / "chart_age_group_risk.png"), dpi=200)
                plt.close()

        # 2) Income vs risk
        if risk_col and income_col:
            d = df[[income_col, risk_col]].copy()
            d[income_col] = _safe_num(d[income_col])
            d[risk_col] = d[risk_col].astype(str).str.strip()
            d = d.dropna(subset=[income_col, risk_col])
            d = d[d[income_col] > 0]

            if len(d):
                g = d.groupby(risk_col)[income_col]
                stats = pd.DataFrame({
                    "median": g.median(),
                    "q1": g.quantile(0.25),
                    "q3": g.quantile(0.75),
                    "n": g.size()
                }).sort_values("median")

                x = np.arange(len(stats))
                y = stats["median"].values
                yerr_low = (stats["median"] - stats["q1"]).values
                yerr_high = (stats["q3"] - stats["median"]).values

                plt.figure(figsize=(10, 6))
                plt.bar(x, y, edgecolor="black")
                plt.errorbar(x, y, yerr=[yerr_low, yerr_high], fmt="none", capsize=4)
                plt.xticks(x, [f"{k}\n(n={int(n)})" for k, n in zip(stats.index, stats["n"])])
                plt.xlabel("Risk label")
                plt.ylabel(income_col)
                plt.title("Median income by risk label (IQR error bars)")
                plt.tight_layout()
                plt.savefig(str(Path(out_dir) / "chart_2_income_by_risk.png"), dpi=200)
                plt.close()

        # 3) Residence distribution
        if residence_col:
            vc = df[residence_col].astype(str).value_counts().head(10)
            if len(vc):
                plt.figure(figsize=(10, 6))
                vc.sort_values().plot(kind="barh", edgecolor="black")
                plt.xlabel("Count")
                plt.ylabel(residence_col)
                plt.title("Top residences (count)")
                plt.tight_layout()
                plt.savefig(str(Path(out_dir) / "chart_3_residence_top10.png"), dpi=200)
                plt.close()

        # 4) Error distribution
        scored = self.comparison_results.dropna(subset=["relative_error_pct"]).copy()
        if len(scored):
            plt.figure(figsize=(10, 6))
            plt.hist(scored["relative_error_pct"], bins=30, edgecolor="black", alpha=0.7)
            plt.xlabel("Relative Error (%)")
            plt.ylabel("Frequency")
            plt.title("Distribution of relative errors (targets vs generated)")
            plt.tight_layout()
            plt.savefig(str(Path(out_dir) / "chart_0_error_distribution.png"), dpi=200)
            plt.close()

        print(f"✓ Saved plots to {out_dir}")

    def save_results(self, out_dir: str):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        if self.comparison_results is not None and not self.comparison_results.empty:
            self.comparison_results.to_csv(str(Path(out_dir) / "evaluation_results.csv"), index=False)
        with open(str(Path(out_dir) / "generated_statistics.json"), "w", encoding="utf-8") as f:
            json.dump(self.generated_stats, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved results to {out_dir}")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_file", default="synth_config.json", help="Path to synth_config.json")
    ap.add_argument("--n_samples", type=int, default=None, help="Overrides run.default_n_samples")
    ap.add_argument("--data", default=None, help="Overrides config output_files.main resolution")
    ap.add_argument("--stats", default=None, help="Overrides config stats_file resolution")
    ap.add_argument("--out_dir", default=None, help="Overrides config evaluation.out_dir")
    ap.add_argument("--reference_date", default=None, help="Overrides reference_date (YYYY-MM-DD or 'today')")
    return ap.parse_args()

def main():
    args = parse_args()
    cfg = _load_json(args.config_file)
    n_samples = args.n_samples
    if n_samples is None:
        n_samples = cfg_get(cfg, "run.default_n_samples", None)
        if n_samples is None:
            raise KeyError("Provide --n_samples or set run.default_n_samples in synth_config.json")
    n_samples = int(n_samples)
    stats_file = args.stats or resolve_stats_file(cfg)

    if args.reference_date:
        cfg["reference_date"] = args.reference_date

    data_file = args.data or build_main_data_path(cfg, n_samples)

    out_dir = Path(args.out_dir or resolve_eval_out_dir(cfg))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log_banking.txt"

    start = time.time()

    print("=" * _terminal_width(120))
    print("SYNTHETIC GERMAN BANKING DATA EVALUATION")
    print("=" * _terminal_width(120))
    print()

    df = pd.read_csv(data_file)
    print(f"Loaded file: {data_file}")
    print(f"Records (raw): {len(df):,}")
    print()

    df_eval = _filter_df_to_age_constraints(df, cfg)
    print(
        f"Records (age-filtered {int(cfg_require(cfg,'constraints.age_min'))}-{int(cfg_require(cfg,'constraints.age_max'))}): "
        f"{len(df_eval):,}"
    )
    print()

    evaluator = SyntheticDataEvaluator(stats_file, cfg)
    evaluator.collect_statistics(df_eval)
    evaluator.evaluate_all()
    processing_seconds = time.time() - start

    from contextlib import redirect_stdout
    import io

    buf = io.StringIO()
    with redirect_stdout(buf):
        evaluator.print_synth_report(n_rows=len(df_eval), processing_seconds=processing_seconds, df_raw=df_eval)
    report_text = buf.getvalue()

    print(report_text)
    log_path.write_text(report_text, encoding="utf-8")
    print(f"\nSaved log: {log_path}")

    print("\n----------- Creating charts -----------")
    evaluator.create_visualizations(df_raw=df_eval, out_dir=str(out_dir))

    print("\n----------- Saving outputs -----------")
    evaluator.save_results(str(out_dir))

    print("\nAll tasks are done!")


if __name__ == "__main__":
    main()
