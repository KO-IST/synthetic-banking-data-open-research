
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


def _norm_ppf(p: float) -> float:
    if p <= 0.0:
        return -float("inf")
    if p >= 1.0:
        return float("inf")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow = 0.02425
    phigh = 1 - plow
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(
            (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    )

def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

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
    var = sigma * sigma * (1.0 + (a * phi_a - b * phi_b) / Z - ((phi_a - phi_b) / Z) ** 2)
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

def _pick_first_existing(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


EMPLOYEE_ONLY_STATUSES = {
    "employee_subject_to_social_insurance",
    "employee_not_subject_to_social_insurance",
}


def _mask_employee_only(dfx: pd.DataFrame) -> pd.Series:
    if "employment_status" not in dfx.columns:
        return pd.Series([True] * len(dfx), index=dfx.index)
    s = dfx["employment_status"].astype(str).str.strip()
    return s.isin(EMPLOYEE_ONLY_STATUSES)


def _age_from_birthdate(df: pd.DataFrame, cfg: Dict[str, Any], birthdate_col: str = "birthdate") -> pd.Series:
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


def _tvd(target: Dict[str, float], gen: Dict[str, float]) -> float:
    keys = set(target.keys()) | set(gen.keys())
    s = 0.0
    for k in keys:
        s += abs(float(target.get(k, 0.0)) - float(gen.get(k, 0.0)))
    return 0.5 * s


def _poisson_truncated_pmf(lam: float, min_v: int, max_v: int) -> Dict[str, float]:
    ks = np.arange(min_v, max_v + 1)
    pmf = np.exp(-lam) * np.power(lam, ks) / np.array([math.factorial(int(k)) for k in ks], dtype=float)
    s = float(pmf.sum())
    if s <= 0:
        return {str(int(k)): 0.0 for k in ks}
    pmf = pmf / s
    return {str(int(k)): float(p) for k, p in zip(ks, pmf)}


def _beta_scaled_sample_quantiles(alpha: float, beta: float, lo: float, hi: float, qs=(0.1, 0.5, 0.9), n=200000) -> Dict[str, float]:
    x = np.random.beta(alpha, beta, size=n)
    x = lo + (hi - lo) * x
    return {"q10": float(np.quantile(x, qs[0])), "q50": float(np.quantile(x, qs[1])), "q90": float(np.quantile(x, qs[2]))}


def _ensure_normal_quantiles(obj: Dict[str, Any]) -> None:
    if not isinstance(obj, dict):
        return
    mu = obj.get("mean", None)
    sigma = obj.get("std", None)
    if mu is None or sigma is None:
        return
    try:
        mu = float(mu)
        sigma = float(sigma)
    except Exception:
        return
    if sigma <= 0:
        obj.setdefault("median", mu)
        obj.setdefault("q50", mu)
        obj.setdefault("q10", mu)
        obj.setdefault("q90", mu)
        return
    if obj.get("median", None) is None and obj.get("q50", None) is None:
        obj["median"] = mu
        obj["q50"] = mu
    obj.setdefault("q10", mu + sigma * _norm_ppf(0.10))
    obj.setdefault("q90", mu + sigma * _norm_ppf(0.90))


def _ensure_truncnorm_quantiles(obj: Dict[str, Any]) -> None:
    if not isinstance(obj, dict):
        return

    mu = obj.get("mean", None)
    target_std = obj.get("std", None)
    if mu is None or target_std is None:
        return

    try:
        mu = float(mu)
        target_std = float(target_std)
    except Exception:
        return

    lo = obj.get("min", None)
    hi = obj.get("max", None)
    if lo is None or hi is None:
        _ensure_normal_quantiles(obj)
        return

    try:
        lo = float(lo)
        hi = float(hi)
    except Exception:
        _ensure_normal_quantiles(obj)
        return

    if hi <= lo:
        _ensure_normal_quantiles(obj)
        return
    sigma = _solve_sigma_for_trunc_std(mu, target_std, lo, hi)
    Fa = _norm_cdf(lo, mu, sigma)
    Fb = _norm_cdf(hi, mu, sigma)
    Z = Fb - Fa
    if Z <= 0:
        _ensure_normal_quantiles(obj)
        return

    def q_trunc(p: float) -> float:
        u = Fa + p * Z
        z = _norm_ppf(u)
        return mu + sigma * z

    if obj.get("median", None) is None and obj.get("q50", None) is None:
        obj["median"] = q_trunc(0.50)
        obj["q50"] = obj["median"]

    obj.setdefault("q10", q_trunc(0.10))
    obj.setdefault("q90", q_trunc(0.90))
    obj.setdefault("sigma_solved", sigma)


def _ensure_lognormal_quantiles(obj: Dict[str, Any]) -> None:
    if not isinstance(obj, dict):
        return
    if obj.get("q10", None) is not None and (obj.get("median", None) is not None or obj.get("q50", None) is not None) and obj.get("q90", None) is not None:
        return
    m = obj.get("mean", None)
    s = obj.get("std", None)
    if m is None or s is None:
        return
    try:
        m = float(m)
        s = float(s)
    except Exception:
        return
    if m <= 0 or s < 0:
        return
    if s == 0:
        obj.setdefault("median", m)
        obj.setdefault("q50", m)
        obj.setdefault("q10", m)
        obj.setdefault("q90", m)
        return
    sigma2 = math.log(1.0 + (s * s) / (m * m))
    sigma = math.sqrt(sigma2)
    mu = math.log(m) - 0.5 * sigma2
    q10 = math.exp(mu + sigma * _norm_ppf(0.10))
    q50 = math.exp(mu)
    q90 = math.exp(mu + sigma * _norm_ppf(0.90))
    obj.setdefault("q10", q10)
    if obj.get("median", None) is None:
        obj["median"] = q50
    obj.setdefault("q50", obj.get("median", q50))
    obj.setdefault("q90", q90)

_ALLOWED_MARITAL = {"single", "married", "divorced"}
_MARITAL_MAP = {
    "not_married": "single",
    "not married": "single",
    "never_married": "single",
    "never married": "single",
    "unmarried": "single",
    "separated": "divorced", 
}


def _normalize_marital_status(x: Any) -> Optional[str]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip().lower()
    if s == "" or s in ("nan", "none", "null"):
        return None
    s = _MARITAL_MAP.get(s, s)
    if s in _ALLOWED_MARITAL:
        return s
    return "other"

def derive_overall_from_by_age_cfg(
    by_age_cfg: Dict[str, Any],
    age_bucket_weights: Dict[str, float],
    allowed: Optional[List[str]] = None,
) -> Dict[str, float]:
    if allowed is None:
        allowed = ["single", "married", "divorced"]

    age_groups = by_age_cfg.get("age_groups", {}) if isinstance(by_age_cfg, dict) else {}
    out = {k: 0.0 for k in allowed}

    if not isinstance(age_groups, dict) or not age_groups:
        return out

    for bucket, w in (age_bucket_weights or {}).items():
        try:
            w = float(w)
        except Exception:
            continue
        if w <= 0:
            continue
        dist = age_groups.get(bucket, {})
        if not isinstance(dist, dict) or not dist:
            continue
        for ms in allowed:
            try:
                out[ms] += w * float(dist.get(ms, 0.0))
            except Exception:
                out[ms] += 0.0

    s = sum(out.values())
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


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
        self._df_last: Optional[pd.DataFrame] = None
        self._age_bucket_weights_eval: Dict[str, float] = {}
        self._derived_marital_target_overall: Optional[Dict[str, float]] = None
        self._autofill_target_quantiles()

    def _autofill_target_quantiles(self) -> None:
        if not isinstance(self.target_stats, dict):
            return
        for category, attrs in self.target_stats.items():
            if not isinstance(attrs, dict):
                continue
            for attribute, obj in attrs.items():
                if not isinstance(obj, dict):
                    continue
                dist = str(obj.get("distribution_type", "")).strip().lower()
                if dist == "lognormal":
                    _ensure_lognormal_quantiles(obj)
                elif dist == "normal":
                    _ensure_normal_quantiles(obj)
                elif dist == "truncated_normal":
                    _ensure_truncnorm_quantiles(obj)

    def _target_obj(self, category: str, attribute: str) -> Dict:
        obj = self.target_stats.get(category, {}).get(attribute, {})
        return obj if isinstance(obj, dict) else {}

    def _gen_obj(self, category: str, attribute: str) -> Dict:
        obj = self.generated_stats.get(category, {}).get(attribute, {})
        return obj if isinstance(obj, dict) else {}

    def collect_statistics(self, df: pd.DataFrame) -> Dict:
        dfx = _filter_df_to_age_constraints(df, self.cfg)
        self._df_last = dfx.copy()

        stats: Dict = {
            "demographics": {},
            "employment": {},
            "income": {},
            "expenses": {},
            "assets_liabilities": {},
            "credit_scoring": {},
        }
        if "birthdate" in dfx.columns:
            age = _age_from_birthdate(dfx, self.cfg, "birthdate")
            dfx["age"] = age
        elif "age" in dfx.columns:
            age = _safe_num(dfx["age"])
        else:
            age = pd.Series([np.nan] * len(dfx), index=dfx.index)
        dfx["_age_eval"] = age
        buckets = _safe_num(dfx["_age_eval"]).apply(lambda a: _bucketize_age_working(a, self.cfg)).dropna()
        if len(buckets):
            self._age_bucket_weights_eval = buckets.value_counts(normalize=True).to_dict()
        else:
            self._age_bucket_weights_eval = {}
        ages = _safe_num(dfx["_age_eval"]).dropna()
        if len(ages):
            stats["demographics"]["age_distribution"] = {
                "mean": float(ages.mean()),
                "std": float(ages.std()),
                "min": float(ages.min()),
                "max": float(ages.max()),
                "median": float(ages.median()),
                "q10": float(ages.quantile(0.10)),
                "q90": float(ages.quantile(0.90)),
                "notes": f"Computed on {self.age_min}<=age<={self.age_max} (inclusive)",
            }
        gcol = _pick_first_existing(dfx, ["gender", "sex"])
        if gcol:
            g = dfx[gcol].apply(_normalize_gender)
            stats["demographics"]["gender_distribution"] = {"categories": g.value_counts(normalize=True).to_dict()}
        if "marital_status" in dfx.columns:
            ms_norm = dfx["marital_status"].apply(_normalize_marital_status)
            adult_mask = dfx["_age_eval"].ge(self.min_adult_age)
            ms_adult = ms_norm.loc[adult_mask & ms_norm.notna()]
            if len(ms_adult):
                ms_main = ms_adult[ms_adult.isin(list(_ALLOWED_MARITAL))]
                if len(ms_main):
                    stats["demographics"]["marital_status_distribution"] = {
                        "categories": ms_main.value_counts(normalize=True).to_dict(),
                        "notes": f"Computed on age >= {self.min_adult_age}; restricted to {sorted(_ALLOWED_MARITAL)}",
                    }

                if (ms_adult == "other").any():
                    stats["demographics"]["marital_status_other_rate"] = {
                        "probability": float((ms_adult == "other").mean()),
                        "notes": "Fraction of marital_status values outside {single, married, divorced}",
                    }
            tmp = dfx.loc[ms_norm.notna(), ["_age_eval"]].copy()
            tmp["bucket"] = dfx["_age_eval"].apply(lambda a: _bucketize_age_working(a, self.cfg))
            tmp["marital_status"] = ms_norm
            by_bucket = {}
            for b, sub in tmp.dropna(subset=["bucket"]).groupby("bucket"):
                sub_main = sub[sub["marital_status"].isin(list(_ALLOWED_MARITAL))]
                if len(sub_main):
                    by_bucket[b] = sub_main["marital_status"].value_counts(normalize=True).to_dict()
            if by_bucket:
                stats["demographics"]["marital_status_by_age_generated"] = by_bucket
        emp_col = _pick_first_existing(dfx, ["employment_status", "job_type"])
        if emp_col:
            lo, hi = self.work_age_range
            work_mask = dfx["_age_eval"].between(lo, hi, inclusive="both")
            pension_flag_col = _pick_first_existing(dfx, ["is_pensioner", "pensioner", "is_pensioneer", "pensioneer"])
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
            for b, sub2 in tmp.dropna(subset=["bucket"]).groupby("bucket"):
                by_bucket[b] = sub2[emp_col].value_counts(normalize=True).to_dict()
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
            stats["assets_liabilities"]["risk_label_distribution"] = {"categories": rr.value_counts(normalize=True).to_dict()}

        emp_mask = _mask_employee_only(dfx)
        for col in ["income_work", "income_pension", "income_rent", "income_capital"]:
            if col in dfx.columns:
                vv = _safe_num(dfx[col])
                if col == "income_work":
                    vv = vv[emp_mask]
                v = vv.dropna()
                v = v[v > 0]
                if len(v):
                    stats["income"][col] = {
                        "mean": float(v.mean()),
                        "std": float(v.std()),
                        "min": float(v.min()),
                        "max": float(v.max()),
                        "median": float(v.median()),
                        "q10": float(v.quantile(0.10)),
                        "q90": float(v.quantile(0.90)),
                    }

        if "monthly_income" in dfx.columns:
            v = _safe_num(dfx["monthly_income"]).dropna()
            v = v[v > 0]
            if len(v):
                stats["income"]["monthly_income"] = {
                    "mean": float(v.mean()),
                    "std": float(v.std()),
                    "min": float(v.min()),
                    "max": float(v.max()),
                    "median": float(v.median()),
                    "q10": float(v.quantile(0.10)),
                    "q90": float(v.quantile(0.90)),
                }

        for col in ["expenses_cost_of_living", "expenses_rent", "expenses_car", "monthly_expenses"]:
            if col in dfx.columns:
                v = _safe_num(dfx[col]).dropna()
                if len(v):
                    stats["expenses"][col] = {
                        "mean": float(v.mean()),
                        "std": float(v.std()),
                        "min": float(v.min()),
                        "max": float(v.max()),
                        "median": float(v.median()),
                        "q10": float(v.quantile(0.10)),
                        "q90": float(v.quantile(0.90)),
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
        schufa_col = _pick_first_existing(dfx, ["schufa_base_score", "schufa_score", "credit_score"])
        if schufa_col:
            v = _safe_num(dfx[schufa_col]).dropna()
            if len(v):
                stats["credit_scoring"]["schufa_base_score"] = {
                    "mean": float(v.mean()),
                    "std": float(v.std()),
                    "min": float(v.min()),
                    "max": float(v.max()),
                    "median": float(v.median()),
                    "q10": float(v.quantile(0.10)),
                    "q90": float(v.quantile(0.90)),
                }
        tgt_by_age = self._target_obj("demographics", "marital_status_by_age")
        if isinstance(tgt_by_age, dict) and tgt_by_age.get("distribution_type") == "categorical_by_age" and self._age_bucket_weights_eval:
            self._derived_marital_target_overall = derive_overall_from_by_age_cfg(
                by_age_cfg=tgt_by_age,
                age_bucket_weights=self._age_bucket_weights_eval,
                allowed=["single", "married", "divorced"],
            )
        else:
            self._derived_marital_target_overall = None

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
        tgt_obj = self._target_obj(category, attribute)
        gen_obj = self._gen_obj(category, attribute)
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
            target_from = self._target_obj(category, attribute)
        if generated_from is None:
            generated_from = self._gen_obj(category, attribute)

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
                    "evaluated": bool(pd.notna(g)),
                }
            )

        out.append(
            {
                "category": category,
                "attribute": attribute,
                "subcategory": "",
                "statistic": "TVD",
                "target": 0.0,
                "generated": float(_tvd(target_cats, gen_cats)),
                "absolute_error": float(_tvd(target_cats, gen_cats)),
                "relative_error_pct": np.nan,
                "evaluated": True,
                "notes": "categorical distance (0 is best)",
            }
        )
        return out

    def compare_categorical_by_age(self, category: str, json_key: str, gen_key: str, label_prefix: str) -> List[Dict]:
        cfg = self._target_obj(category, json_key)
        if cfg.get("distribution_type") != "categorical_by_age":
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

    def compare_fixed(self, category: str, attribute: str) -> Optional[Dict]:
        tgt = self._target_obj(category, attribute)
        if tgt.get("distribution_type") != "fixed":
            return None
        if "value" not in tgt:
            return None

        gen = self._gen_obj(category, attribute)
        g = gen.get("median", gen.get("mean", None))
        if g is None:
            return None

        gmin, gmax = gen.get("min", np.nan), gen.get("max", np.nan)
        gstd = gen.get("std", np.nan)
        const_ok = (pd.notna(gmin) and pd.notna(gmax) and float(gmin) == float(gmax)) or (pd.notna(gstd) and float(gstd) < 1e-9)

        t = float(tgt["value"])
        g = float(g)

        return {
            "category": category,
            "attribute": attribute,
            "subcategory": "",
            "statistic": "value",
            "target": t,
            "generated": g,
            "absolute_error": abs(t - g),
            "relative_error_pct": _rel_err_pct(t, g),
            "evaluated": True,
            "notes": f"fixed value; const_ok={const_ok}",
        }

    def compare_mean_std(self, category: str, attribute: str) -> List[Dict]:
        out = []
        for stat in ["mean", "std"]:
            r = self.compare_continuous(category, attribute, stat)
            if r:
                out.append(r)
        return out

    def compare_quantiles(self, category: str, attribute: str, keys=("q10", "median", "q90")) -> List[Dict]:
        tgt = self._target_obj(category, attribute)
        gen = self._gen_obj(category, attribute)

        mapping = {"q10": ("q10", "q10"), "median": ("median", "median"), "q90": ("q90", "q90")}

        rows: List[Dict] = []
        for k in keys:
            tk, gk = mapping[k]
            t = tgt.get(tk, None)
            g = gen.get(gk, None)

            if k == "median":
                if t is None:
                    t = tgt.get("q50", None)
                if g is None:
                    g = gen.get("q50", None)

            if t is None or g is None:
                continue

            t = float(t)
            g = float(g)
            rows.append({
                "category": category,
                "attribute": attribute,
                "subcategory": "",
                "statistic": k,
                "target": t,
                "generated": g,
                "absolute_error": abs(t - g),
                "relative_error_pct": _rel_err_pct(t, g),
                "evaluated": True,
            })
        return rows

    def compare_poisson_from_series(self, category: str, attribute: str, series: pd.Series) -> List[Dict]:
        tgt = self._target_obj(category, attribute)
        if tgt.get("distribution_type") != "poisson":
            return []
        if "lambda" not in tgt:
            return []

        lam = float(tgt["lambda"])
        s = _safe_num(series).dropna()
        if len(s) == 0:
            return []

        out: List[Dict] = [{
            "category": category,
            "attribute": attribute,
            "subcategory": "",
            "statistic": "mean_vs_lambda",
            "target": lam,
            "generated": float(s.mean()),
            "absolute_error": abs(lam - float(s.mean())),
            "relative_error_pct": _rel_err_pct(lam, float(s.mean())),
            "evaluated": True,
        }]

        min_v = int(tgt.get("min", 0))
        max_v = int(tgt.get("max", max(int(s.max()), min_v)))
        max_v = max(min_v, max_v)

        target_pmf = _poisson_truncated_pmf(lam, min_v, max_v)
        s2 = s.clip(lower=min_v, upper=max_v).astype(int)
        gen_p = s2.value_counts(normalize=True).to_dict()
        gen_p = {str(int(k)): float(v) for k, v in gen_p.items()}

        for k in range(min_v, max_v + 1):
            kk = str(k)
            t = float(target_pmf.get(kk, 0.0))
            g = float(gen_p.get(kk, 0.0))
            out.append({
                "category": category,
                "attribute": attribute,
                "subcategory": kk,
                "statistic": "pmf",
                "target": t,
                "generated": g,
                "absolute_error": abs(t - g),
                "relative_error_pct": _rel_err_pct(t, g) if t != 0 else np.nan,
                "evaluated": True,
            })

        out.append({
            "category": category,
            "attribute": attribute,
            "subcategory": "",
            "statistic": "TVD",
            "target": 0.0,
            "generated": float(_tvd(target_pmf, gen_p)),
            "absolute_error": float(_tvd(target_pmf, gen_p)),
            "relative_error_pct": np.nan,
            "evaluated": True,
            "notes": "poisson pmf distance (0 is best)",
        })
        return out

    def compare_beta_scaled(self, category: str, attribute: str, series: Optional[pd.Series] = None) -> List[Dict]:
        tgt = self._target_obj(category, attribute)
        if tgt.get("distribution_type") != "beta_scaled":
            return []

        if not all(k in tgt for k in ("alpha", "beta", "min", "max")):
            return []

        alpha = float(tgt["alpha"])
        beta = float(tgt["beta"])
        lo = float(tgt["min"])
        hi = float(tgt["max"])

        q_expected = _beta_scaled_sample_quantiles(alpha, beta, lo, hi, qs=(0.1, 0.5, 0.9))

        q_gen: Dict[str, float] = {}
        if series is not None:
            s = _safe_num(series).dropna()
            if len(s):
                q_gen = {"q10": float(s.quantile(0.10)), "q50": float(s.quantile(0.50)), "q90": float(s.quantile(0.90))}
        else:
            gen = self._gen_obj(category, attribute)
            if "q10" in gen and ("median" in gen or "q50" in gen) and "q90" in gen:
                q_gen = {"q10": float(gen["q10"]), "q50": float(gen.get("median", gen.get("q50"))), "q90": float(gen["q90"])}

        if not q_gen:
            return []

        rows: List[Dict] = []
        for k in ("q10", "q50", "q90"):
            t = float(q_expected[k])
            g = float(q_gen[k])
            rows.append({
                "category": category,
                "attribute": attribute,
                "subcategory": "",
                "statistic": k,
                "target": t,
                "generated": g,
                "absolute_error": abs(t - g),
                "relative_error_pct": _rel_err_pct(t, g),
                "evaluated": True,
                "notes": "beta_scaled compared via simulated target quantiles",
            })
        return rows

    def evaluate_all(self) -> pd.DataFrame:
        comps: List[Dict] = []
        comps += self.compare_mean_std("demographics", "age_distribution")
        comps.extend(self.compare_categorical("demographics", "gender_distribution"))
        if self._derived_marital_target_overall is not None:
            comps.extend(self.compare_categorical(
                "demographics",
                "marital_status_distribution",
                target_override=self._derived_marital_target_overall
            ))
        else:
            comps.extend(self.compare_categorical("demographics", "marital_status_distribution"))
        for cat, attr in [
            ("employment", "employment_status"),
            ("assets_liabilities", "risk_label_distribution"),
        ]:
            comps.extend(self.compare_categorical(cat, attr))
        comps.extend(self.compare_categorical_by_age("demographics", "marital_status_by_age", "marital_status_by_age_generated", "marital_status"))
        comps.extend(self.compare_categorical_by_age("employment", "employment_status_by_age", "employment_status_by_age_generated", "employment_status"))
        for cat, attr in [
            ("employment", "fixed_term_employment_rate"),
            ("assets_liabilities", "debt_proceedings_probability"),
        ]:
            r = self.compare_probability(cat, attr)
            if r:
                comps.append(r)
        income_map = [
            ("income_work", "income_employee"),
            ("income_pension", "income_pension"),
            ("income_rent", "income_rent_amount"),
            ("income_capital", "income_capital_amount"),
            ("monthly_income", "monthly_income"),
        ]
        for gen_key, json_key in income_map:
            if gen_key in self.generated_stats.get("income", {}):
                self.generated_stats["income"][json_key] = self.generated_stats["income"][gen_key]

            tgt = self._target_obj("income", json_key)
            dist = str(tgt.get("distribution_type", "")).lower()

            if gen_key not in self.generated_stats.get("income", {}) and json_key not in self.generated_stats.get("income", {}):
                continue

            if dist == "fixed":
                r = self.compare_fixed("income", json_key)
                if r:
                    r["attribute"] = f"{json_key} (from {gen_key})"
                    comps.append(r)
            elif dist in ("normal", "truncated_normal"):
                rows = self.compare_mean_std("income", json_key)
                for rr in rows:
                    rr["attribute"] = f"{json_key} (from {gen_key})"
                comps += rows
                rows = self.compare_quantiles("income", json_key, keys=("q10", "median", "q90"))
                for rr in rows:
                    rr["attribute"] = f"{json_key} (from {gen_key})"
                comps += rows
            elif dist == "lognormal":
                rows = self.compare_quantiles("income", json_key, keys=("q10", "median", "q90"))
                for rr in rows:
                    rr["attribute"] = f"{json_key} (from {gen_key})"
                comps += rows
            else:
                rows = self.compare_mean_std("income", json_key)
                for rr in rows:
                    rr["attribute"] = f"{json_key} (from {gen_key})"
                comps += rows
        if "expenses_cost_of_living" in self.generated_stats.get("expenses", {}):
            self.generated_stats["expenses"]["monthly_expenses"] = self.generated_stats["expenses"]["expenses_cost_of_living"]
        tgt_exp = self._target_obj("expenses", "monthly_expenses")
        dist_exp = str(tgt_exp.get("distribution_type", "")).lower()
        if dist_exp == "fixed":
            r = self.compare_fixed("expenses", "monthly_expenses")
            if r:
                r["attribute"] = "monthly_expenses (from expenses_cost_of_living)"
                comps.append(r)
        else:
            rows = self.compare_mean_std("expenses", "monthly_expenses")
            for rr in rows:
                rr["attribute"] = "monthly_expenses (from expenses_cost_of_living)"
            comps += rows
            rows = self.compare_quantiles("expenses", "monthly_expenses", keys=("q10", "median", "q90"))
            for rr in rows:
                rr["attribute"] = "monthly_expenses (from expenses_cost_of_living)"
            comps += rows
        cars_tgt = self._target_obj("assets_liabilities", "number_of_cars")
        cars_dist = str(cars_tgt.get("distribution_type", "")).lower()
        if cars_dist == "poisson" and self._df_last is not None:
            car_col = _pick_first_existing(self._df_last, ["n_cars", "number_of_cars"])
            if car_col:
                comps += self.compare_poisson_from_series("assets_liabilities", "number_of_cars", self._df_last[car_col])
            else:
                comps += self.compare_categorical("assets_liabilities", "number_of_cars")
        else:
            comps += self.compare_categorical("assets_liabilities", "number_of_cars")
        schufa_tgt = self._target_obj("credit_scoring", "schufa_base_score")
        if str(schufa_tgt.get("distribution_type", "")).lower() == "beta_scaled" and self._df_last is not None:
            schufa_col = _pick_first_existing(self._df_last, ["schufa_base_score", "schufa_score", "credit_score"])
            if schufa_col:
                comps += self.compare_beta_scaled("credit_scoring", "schufa_base_score", self._df_last[schufa_col])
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

        scored = self.comparison_results.dropna(subset=["absolute_error"]).copy()
        scored_re = scored[scored["statistic"].isin(["mean", "std", "probability", "value", "q10", "q50", "q90", "median", "mean_vs_lambda", "pmf"])].copy()
        scored_re = scored_re.dropna(subset=["relative_error_pct"])

        if len(scored_re):
            avg = float(scored_re["relative_error_pct"].mean())
            med = float(scored_re["relative_error_pct"].median())
            mx = float(scored_re["relative_error_pct"].max())
            print("----------- Overall Quality (relative error metrics only) -----------")
            print(f"Average Relative Error : {_fmt_pct(avg)} %")
            print(f"Median  Relative Error : {_fmt_pct(med)} %")
            print(f"Maximum Relative Error : {_fmt_pct(mx)} %")
            print()

        print("----------- Ratios / Distributions (generated v/s target) -----------")

        def _print_cat_block(
            category: str,
            attribute: str,
            title: str,
            top_k: Optional[int] = None,
            force_keys: Optional[List[str]] = None,
            target_override: Optional[Dict[str, float]] = None,
        ):
            tgt = self._target_obj(category, attribute)
            gen = self._gen_obj(category, attribute)
            tgt_c = tgt.get("categories", {}) if isinstance(tgt, dict) else {}
            gen_c = gen.get("categories", {}) if isinstance(gen, dict) else {}
            if not isinstance(gen_c, dict) or not gen_c:
                return
            if target_override is not None:
                tgt_c = target_override

            if force_keys is not None:
                keys = force_keys
            else:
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
        
        marital_target_to_print = self._derived_marital_target_overall
        _print_cat_block(
            "demographics",
            "marital_status_distribution",
            "Marital status:",
            force_keys=["single", "married", "divorced"],
            target_override=marital_target_to_print
        )

        _print_cat_block("employment", "employment_status", "Employment status :")
        _print_cat_block("assets_liabilities", "number_of_cars", "Number of cars:", top_k=10)

        if "marital_status_other_rate" in self.generated_stats.get("demographics", {}):
            other_obj = self.generated_stats["demographics"]["marital_status_other_rate"]
            if isinstance(other_obj, dict) and "probability" in other_obj:
                print("Marital status (other/unknown labels):")
                _print_ratio_line(" other", float(other_obj["probability"]) * 100.0, None)
                print()

        def _print_prob_line(category: str, attribute: str, label: str):
            tgt = self._target_obj(category, attribute)
            gen = self._gen_obj(category, attribute)
            if "probability" not in gen:
                return
            obs = float(gen["probability"]) * 100.0
            exp = float(tgt.get("probability", np.nan)) * 100.0 if "probability" in tgt else None
            _print_ratio_line(label, obs, exp)

        _print_prob_line("employment", "fixed_term_employment_rate", "Fixed-term employment rate")
        _print_prob_line("assets_liabilities", "debt_proceedings_probability", "Debt proceedings rate")
        print()

        print("----------- Continuous / Quantiles -----------")

        def _print_cont_or_quant(category: str, attribute: str, label: str):
            tgt = self._target_obj(category, attribute)
            gen = self._gen_obj(category, attribute)
            dist = str(tgt.get("distribution_type", "")).lower()
            if not gen:
                return
            if dist == "fixed":
                t = tgt.get("value", np.nan)
                g = gen.get("median", gen.get("mean", np.nan))
                print(f"{label}: value gen={_fmt_num(g,2)} vs tgt={_fmt_num(t,2)}")
                return
            if dist == "lognormal":
                print(
                    f"{label}: "
                    f"q10={_fmt_num(gen.get('q10', np.nan),2)} "
                    f"med={_fmt_num(gen.get('median', np.nan),2)} "
                    f"q90={_fmt_num(gen.get('q90', np.nan),2)} "
                    f"vs tgt(q10/med/q90)=({_fmt_num(tgt.get('q10', np.nan),2)}/"
                    f"{_fmt_num(tgt.get('median', tgt.get('q50', np.nan)),2)}/"
                    f"{_fmt_num(tgt.get('q90', np.nan),2)})"
                )
                return
            if dist in ("normal", "truncated_normal"):
                print(
                    f"{label}: "
                    f"q10={_fmt_num(gen.get('q10', np.nan),2)} "
                    f"med={_fmt_num(gen.get('median', gen.get('q50', np.nan)),2)} "
                    f"q90={_fmt_num(gen.get('q90', np.nan),2)} "
                    f"vs tgt(q10/med/q90)=({_fmt_num(tgt.get('q10', np.nan),2)}/"
                    f"{_fmt_num(tgt.get('median', tgt.get('q50', np.nan)),2)}/"
                    f"{_fmt_num(tgt.get('q90', np.nan),2)})"
                )
                return

        _print_cont_or_quant("demographics", "age_distribution", "Age")
        for gen_key, json_key, label in [
            ("income_work", "income_employee", "Income (employee)"),
            ("income_pension", "income_pension", "Income (pension)"),
            ("income_rent", "income_rent_amount", "Income (rent)"),
            ("income_capital", "income_capital_amount", "Income (capital)"),
            ("monthly_income", "monthly_income", "Monthly income"),
        ]:
            if gen_key in self.generated_stats.get("income", {}):
                self.generated_stats["income"][json_key] = self.generated_stats["income"][gen_key]
                _print_cont_or_quant("income", json_key, label)

        if "expenses_cost_of_living" in self.generated_stats.get("expenses", {}):
            self.generated_stats["expenses"]["monthly_expenses"] = self.generated_stats["expenses"]["expenses_cost_of_living"]
            _print_cont_or_quant("expenses", "monthly_expenses", "Monthly expenses")

        print()
        tvd_rows = self.comparison_results[self.comparison_results["statistic"] == "TVD"].copy()
        if len(tvd_rows):
            print("----------- TVD Summary (lower is better) -----------")
            tvd_rows = tvd_rows.sort_values("generated", ascending=False).head(10)
            for r in tvd_rows.itertuples(index=False):
                print(f"- {r.category}.{r.attribute}: TVD={_fmt_num(r.generated,4)}")
            print()

        if len(scored_re):
            print("----------- Largest relative errors (top 10) -----------")
            worst = scored_re.nlargest(10, "relative_error_pct")[["category", "attribute", "subcategory", "statistic", "target", "generated", "relative_error_pct"]]
            for r in worst.itertuples(index=False):
                print(
                    f"- {r.category}.{r.attribute} [{r.subcategory}] stat={r.statistic} "
                    f"target={_fmt_num(r.target,4)} gen={_fmt_num(r.generated,4)} err%={_fmt_pct(r.relative_error_pct,2)}"
                )
            print()
        print("=" * w)


    def create_visualizations(self, df_raw: pd.DataFrame, out_dir: str):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        df = _filter_df_to_age_constraints(df_raw, self.cfg)
        if "age" not in df.columns:
            df["age"] = _age_from_birthdate(df, self.cfg, "birthdate")

        ages = _safe_num(df["age"]).dropna()
        buckets = ages.apply(lambda a: _bucketize_age_working(a, self.cfg)).dropna()
        if len(buckets):
            pct = (buckets.value_counts(normalize=True) * 100.0).reindex(["18-29", "30-44", "45-65"]).fillna(0)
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

        if risk_col and "age" in df.columns:
            d = df[["age", risk_col]].dropna()
            if len(d):
                age_bins = [18, 30, 45, 66]
                age_labels = ["18-29", "30-44", "45-65"]
                d["age_group"] = pd.cut(d["age"], bins=age_bins, labels=age_labels, right=False)
                risk_order = ["Low", "Medium", "High"]
                counts = (
                    d.groupby(["age_group", risk_col], observed=False)
                    .size()
                    .unstack(fill_value=0)
                    .reindex(columns=risk_order, fill_value=0)
                )
                percentages = counts.div(counts.sum(axis=1), axis=0) * 100.0
                ax = percentages.plot(kind="bar", stacked=True, figsize=(10, 6), edgecolor="black")
                plt.xlabel("Age group")
                plt.ylabel("Risk percentage (%)")
                plt.title("Risk distribution by age group [18–65]")
                plt.legend(title="Risk label")
                plt.ylim(0, 105)
                plt.tight_layout()
                plt.savefig(str(Path(out_dir) / "chart_age_group_risk.png"), dpi=200)
                plt.close()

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

        scored = self.comparison_results.copy()
        scored = scored[scored["statistic"] != "TVD"].dropna(subset=["relative_error_pct"])
        if len(scored):
            plt.figure(figsize=(10, 6))
            plt.hist(scored["relative_error_pct"], bins=30, edgecolor="black", alpha=0.7)
            plt.xlabel("Relative Error (%)")
            plt.ylabel("Frequency")
            plt.title("Distribution of relative errors (targets vs generated) [excluding TVD]")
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

    if args.reference_date:
        cfg["reference_date"] = args.reference_date

    stats_file = args.stats or resolve_stats_file(cfg)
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