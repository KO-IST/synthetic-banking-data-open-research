import os
import argparse
import json
from typing import Optional, List, Any, Dict, Tuple

import pandas as pd


def load_config(config_file: str) -> Dict[str, Any]:
    with open(config_file, "r", encoding="utf-8") as f:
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


def build_input_path(cfg: Dict[str, Any], key: str, n_samples: int) -> str:
    """
    key ∈ {"main","cars","house","securities","liabilities","schufa"}
    Uses config output_files.<key> and base synthetic data_path.
    """
    syn_dir = str(cfg_get(cfg, "paths.data_path", None) or cfg_require(cfg, "data_path"))
    tpl = str(cfg_require(cfg, f"output_files.{key}"))
    return os.path.join(syn_dir, _format_tpl(tpl, n_samples))


def resolve_processed_out(cfg: Dict[str, Any], n_samples: int, out_name_override: Optional[str]) -> Tuple[str, str]:
    out_dir = str(cfg_get(cfg, "preprocess.processed_dir", "data/processed/"))
    os.makedirs(out_dir, exist_ok=True)

    if out_name_override:
        out_name = out_name_override
    else:
        tpl = str(cfg_get(cfg, "preprocess.output_name_template", "banking_features_{n_samples}.csv"))
        out_name = _format_tpl(tpl, n_samples)

    return out_dir, os.path.join(out_dir, out_name)


def reference_date_from_cfg(cfg: Dict[str, Any]) -> pd.Timestamp:
    ref = cfg_get(cfg, "reference_date", "today")
    
    if isinstance(ref, str) and ref.strip().lower() == "today":
        return pd.Timestamp.today().normalize()

    return pd.to_datetime(ref, errors="raise").normalize()


def _read_csv_if_exists(path: str, dtype: Optional[dict] = None) -> Optional[pd.DataFrame]:
    if not path or not os.path.exists(path):
        return None
    return pd.read_csv(path, dtype=dtype)

def _safe_num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series([0] * len(df), index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0)


def _prefix_cols(df: pd.DataFrame, prefix: str, exclude: Optional[List[str]] = None) -> pd.DataFrame:
    exclude = set(exclude or [])
    ren = {c: f"{prefix}{c}" for c in df.columns if c not in exclude}
    return df.rename(columns=ren)


def _compute_age_years(
    birthdate_series: pd.Series,
    ref_date: pd.Timestamp,
    days_per_year: float,
) -> pd.Series:
    bd = pd.to_datetime(birthdate_series, errors="coerce")
    delta_days = (ref_date - bd).dt.days
    age = (delta_days / float(days_per_year)).floordiv(1)
    age = age.astype("Int64")
    age = age.mask(age < 0, pd.NA)
    return age



def _filter_by_age(base: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:

    age_min = int(cfg_require(cfg, "constraints.age_min"))
    age_max = int(cfg_require(cfg, "constraints.age_max"))
    ref_date = reference_date_from_cfg(cfg)
    drop_flag = bool(cfg_get(cfg, "preprocess.drop_out_of_range_age", True))
    days_per_year = float(cfg_get(cfg, "constants.days_per_year", 365.2425))

    if "birthdate" not in base.columns:
        return base

    base = base.copy()
    base["_age_years"] = _compute_age_years(base["birthdate"], ref_date, days_per_year,)

    
    base["age"] = base["_age_years"].astype("Int64")


   
    in_range = base["_age_years"].between(age_min, age_max, inclusive="both")

    if drop_flag:
       
        base = base[in_range.fillna(False)].copy()
    else:
       
        base = base[in_range | base["_age_years"].isna()].copy()

    return base.drop(columns=["_age_years"], errors="ignore")


def agg_securities(securities: pd.DataFrame) -> pd.DataFrame:
    if securities is None or securities.empty:
        return pd.DataFrame(columns=["applicant_id"])

    sec = securities.copy()
    if "applicant_id" not in sec.columns:
        return pd.DataFrame(columns=["applicant_id"])

    sec["value_num"] = _safe_num(sec, "value")

    out = sec.groupby("applicant_id", as_index=False).agg(
        securities_count=("value_num", "size"),
        securities_total_value=("value_num", "sum"),
        securities_mean_value=("value_num", "mean"),
        securities_max_value=("value_num", "max"),
    )

    if "security_type" in sec.columns:
        type_counts = (
            sec.pivot_table(
                index="applicant_id",
                columns="security_type",
                values="value_num",
                aggfunc="size",
                fill_value=0,
            )
            .reset_index()
        )
        type_counts = _prefix_cols(type_counts, "securities_type_count_", exclude=["applicant_id"])
        out = out.merge(type_counts, on="applicant_id", how="left")

    return out


def agg_liabilities(liabilities: pd.DataFrame) -> pd.DataFrame:
    if liabilities is None or liabilities.empty:
        return pd.DataFrame(columns=["applicant_id"])

    liab = liabilities.copy()
    if "applicant_id" not in liab.columns:
        return pd.DataFrame(columns=["applicant_id"])

    liab["value_num"] = _safe_num(liab, "value")

    out = liab.groupby("applicant_id", as_index=False).agg(
        liabilities_count=("value_num", "size"),
        liabilities_total_value=("value_num", "sum"),
        liabilities_mean_value=("value_num", "mean"),
        liabilities_max_value=("value_num", "max"),
    )

    if "liability_type" in liab.columns:
        type_counts = (
            liab.pivot_table(
                index="applicant_id",
                columns="liability_type",
                values="value_num",
                aggfunc="size",
                fill_value=0,
            )
            .reset_index()
        )
        type_counts = _prefix_cols(type_counts, "liabilities_type_count_", exclude=["applicant_id"])
        out = out.merge(type_counts, on="applicant_id", how="left")

    return out


def agg_cars(cars: pd.DataFrame) -> pd.DataFrame:
    if cars is None or cars.empty:
        return pd.DataFrame(columns=["applicant_id"])

    c = cars.copy()
    if "applicant_id" not in c.columns:
        return pd.DataFrame(columns=["applicant_id"])

    for col in ["loan_value", "sales_price", "msrp", "mileage", "risk", "risk_score", "car_risk"]:
        if col in c.columns:
            c[f"{col}_num"] = _safe_num(c, col)

    risk_col = None
    for rc in ["risk_score_num", "car_risk_num", "risk_num"]:
        if rc in c.columns:
            risk_col = rc
            break

    loan_col = "loan_value_num" if "loan_value_num" in c.columns else None

    gb = c.groupby("applicant_id", as_index=False)

    out = gb.size().rename(columns={"size": "car_count"})

    if loan_col:
        out = out.merge(
            gb.agg(
                car_total_loan_value=(loan_col, "sum"),
                car_mean_loan_value=(loan_col, "mean"),
                car_max_loan_value=(loan_col, "max"),
            ),
            on="applicant_id",
            how="left",
        )

    if risk_col:
        out = out.merge(
            gb.agg(
                car_max_risk=(risk_col, "max"),
                car_mean_risk=(risk_col, "mean"),
            ),
            on="applicant_id",
            how="left",
        )

    return out


def agg_house(house: pd.DataFrame) -> pd.DataFrame:
    if house is None or house.empty:
        return pd.DataFrame(columns=["applicant_id"])

    h = house.copy()
    if "applicant_id" not in h.columns:
        return pd.DataFrame(columns=["applicant_id"])

    for col in ["value", "market_value", "loan_value", "risk", "risk_score", "house_risk"]:
        if col in h.columns:
            h[f"{col}_num"] = _safe_num(h, col)

    gb = h.groupby("applicant_id", as_index=False)
    out = gb.size().rename(columns={"size": "house_count"})

    value_col = None
    for vc in ["value_num", "market_value_num", "loan_value_num"]:
        if vc in h.columns:
            value_col = vc
            break

    risk_col = None
    for rc in ["risk_score_num", "house_risk_num", "risk_num"]:
        if rc in h.columns:
            risk_col = rc
            break

    if value_col:
        out = out.merge(
            gb.agg(
                house_total_value=(value_col, "sum"),
                house_mean_value=(value_col, "mean"),
                house_max_value=(value_col, "max"),
            ),
            on="applicant_id",
            how="left",
        )

    if risk_col:
        out = out.merge(
            gb.agg(
                house_max_risk=(risk_col, "max"),
                house_mean_risk=(risk_col, "mean"),
            ),
            on="applicant_id",
            how="left",
        )

    return out


def prep_schufa(schufa: pd.DataFrame) -> pd.DataFrame:
    if schufa is None or schufa.empty:
        return pd.DataFrame(columns=["applicant_id"])

    s = schufa.copy()
    if "applicant_id" not in s.columns:
        return pd.DataFrame(columns=["applicant_id"])

    keep = ["applicant_id"]
    if "basis_score" in s.columns:
        keep.append("basis_score")

    s = s[keep].copy()

    if "basis_score" in s.columns:
        s["basis_score"] = pd.to_numeric(s["basis_score"], errors="coerce")

    return s.drop_duplicates(subset=["applicant_id"], keep="last")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_file", default="synth_config.json", help="Path to synth_config.json")
    ap.add_argument("--n_samples", type=int, default=None, help="Dataset size used in generation (overrides config)")
    ap.add_argument("--synthetic_dir", default=None, help="Overrides config synthetic dir (data_path)")
    ap.add_argument("--out_dir", default=None, help="Overrides config preprocess.processed_dir")
    ap.add_argument("--out_name", default=None, help="Optional output filename override")
    ap.add_argument("--reference_date", default=None, help="Overrides preprocess.reference_date (YYYY-MM-DD or 'today')")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config_file)

    n = args.n_samples
    if n is None:
        n = cfg_get(cfg, "run.default_n_samples", None)
        if n is None:
            raise KeyError("Provide --n_samples or set run.default_n_samples in synth_config.json")
    n = int(n)

    if args.synthetic_dir:
        cfg.setdefault("paths", {})
        cfg["paths"]["data_path"] = args.synthetic_dir
        cfg["data_path"] = args.synthetic_dir

    if args.out_dir:
        cfg.setdefault("preprocess", {})
        cfg["preprocess"]["processed_dir"] = args.out_dir

    if args.reference_date:
        cfg["reference_date"] = args.reference_date
        cfg.setdefault("preprocess", {})
        cfg["preprocess"]["reference_date"] = args.reference_date

    base_path = build_input_path(cfg, "main", n)
    cars_path = build_input_path(cfg, "cars", n)
    house_path = build_input_path(cfg, "house", n)
    sec_path = build_input_path(cfg, "securities", n)
    liab_path = build_input_path(cfg, "liabilities", n)
    schufa_path = build_input_path(cfg, "schufa", n)

    print("=" * 80)
    print("SYNTHETIC GERMAN BANK DATA PREPROCESS")
    print("=" * 80)

    base = _read_csv_if_exists(base_path)
    if base is None or base.empty:
        raise FileNotFoundError(f"Base file not found or empty: {base_path}")

    if "id" not in base.columns:
        raise ValueError("Base file must contain 'id' column")

    base = base.copy().rename(columns={"id": "applicant_id"})

    base_before = len(base)
    base = _filter_by_age(base, cfg)
    base_after = len(base)

    valid_ids = set(base["applicant_id"].tolist())

    cars = _read_csv_if_exists(cars_path)
    if cars is not None and "applicant_id" in cars.columns:
        cars = cars[cars["applicant_id"].isin(valid_ids)].copy()

    house = _read_csv_if_exists(house_path)
    if house is not None and "applicant_id" in house.columns:
        house = house[house["applicant_id"].isin(valid_ids)].copy()

    securities = _read_csv_if_exists(sec_path)
    if securities is not None and "applicant_id" in securities.columns:
        securities = securities[securities["applicant_id"].isin(valid_ids)].copy()

    liabilities = _read_csv_if_exists(liab_path)
    if liabilities is not None and "applicant_id" in liabilities.columns:
        liabilities = liabilities[liabilities["applicant_id"].isin(valid_ids)].copy()

    schufa = _read_csv_if_exists(schufa_path)
    if schufa is not None and "applicant_id" in schufa.columns:
        schufa = schufa[schufa["applicant_id"].isin(valid_ids)].copy()

    sec_agg = agg_securities(securities)
    liab_agg = agg_liabilities(liabilities)
    car_agg = agg_cars(cars)
    house_agg = agg_house(house)
    schufa_1 = prep_schufa(schufa)

    df = base
    for extra in [sec_agg, liab_agg, car_agg, house_agg, schufa_1]:
        if extra is not None and not extra.empty and "applicant_id" in extra.columns:
            df = df.merge(extra, on="applicant_id", how="left")

    numeric_cols = df.select_dtypes(include=["number"]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    risk_default = str(cfg_get(cfg, "defaults.risk_default", "Low"))
    if "risk" in df.columns:
        df["risk"] = df["risk"].fillna(risk_default)

    out_dir, out_path = resolve_processed_out(cfg, n, args.out_name)
    df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"✓ Loaded base applicants: {base_before:,}")
    print(f"✓ After age filter (18–65 inclusive): {base_after:,}  (dropped {base_before - base_after:,})")
    print(f"✓ Output rows: {len(df):,}  columns: {df.shape[1]:,}")
    print(f"✓ Saved: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
