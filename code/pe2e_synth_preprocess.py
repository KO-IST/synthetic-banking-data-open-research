import os
import argparse
from typing import Optional, List

import pandas as pd


def _read_csv_if_exists(path: str, dtype: Optional[dict] = None) -> Optional[pd.DataFrame]:
    if not path or not os.path.exists(path):
        return None
    return pd.read_csv(path, dtype=dtype)


def _safe_num(df: pd.DataFrame, col: str) -> pd.Series:
    """Coerce column to numeric safely."""
    if col not in df.columns:
        return pd.Series([0] * len(df), index=df.index)
    return pd.to_numeric(df[col], errors="coerce").fillna(0)


def _prefix_cols(df: pd.DataFrame, prefix: str, exclude: Optional[List[str]] = None) -> pd.DataFrame:
    exclude = set(exclude or [])
    ren = {c: f"{prefix}{c}" for c in df.columns if c not in exclude}
    return df.rename(columns=ren)


def agg_securities(securities: pd.DataFrame) -> pd.DataFrame:
    # Expected: applicant_id, value, security_type (maybe)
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
    # Expected: applicant_id, value, liability_type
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

    agg_map = {
        "car_count": ("applicant_id", "size"),
    }

    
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
    for col in ["basis_score", "zip_code", "city"]:
        if col in s.columns:
            keep.append(col)

    s = s[keep].copy()

    if "basis_score" in s.columns:
        s["basis_score"] = pd.to_numeric(s["basis_score"], errors="coerce")

    
    s = s.drop_duplicates(subset=["applicant_id"], keep="last")
    return s



def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=100000, help="Dataset size used in generation (e.g., 100000)")
    ap.add_argument("--synthetic_dir", default="data/synthetic/", help="Folder containing generated CSVs")
    ap.add_argument("--out_dir", default="data/processed/", help="Output folder for merged features")
    ap.add_argument("--out_name", default=None, help="Optional output filename (default: banking_features_{n}.csv)")
    return ap.parse_args()


def main():
    args = parse_args()
    n = args.n_samples

    syn_dir = args.synthetic_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    base_path = os.path.join(syn_dir, f"banking_synth_{n}.csv")
    cars_path = os.path.join(syn_dir, f"cars_synth_{n}.csv")
    house_path = os.path.join(syn_dir, f"house_synth_{n}.csv")
    sec_path = os.path.join(syn_dir, f"securities_synth_{n}.csv")
    liab_path = os.path.join(syn_dir, f"liabilities_synth_{n}.csv")
    schufa_path = os.path.join(syn_dir, f"schufa_synth_{n}.csv")

    print("=" * 80)
    print("SYNTHETIC GERMAN BANK DATA PREPROCESSED")
    print("=" * 80)

    base = _read_csv_if_exists(base_path)
    if base is None or base.empty:
        raise FileNotFoundError(f"Base file not found or empty: {base_path}")

    
    if "id" not in base.columns:
        raise ValueError("Base file must contain 'id' column")

    base = base.copy()
    base = base.rename(columns={"id": "applicant_id"})

    cars = _read_csv_if_exists(cars_path)
    house = _read_csv_if_exists(house_path)
    securities = _read_csv_if_exists(sec_path)
    liabilities = _read_csv_if_exists(liab_path)
    schufa = _read_csv_if_exists(schufa_path)

    # Aggregate
    sec_agg = agg_securities(securities)
    liab_agg = agg_liabilities(liabilities)
    car_agg = agg_cars(cars)
    house_agg = agg_house(house)
    schufa_1 = prep_schufa(schufa)

    
    df = base
    for extra in [sec_agg, liab_agg, car_agg, house_agg, schufa_1]:
        if extra is not None and not extra.empty and "applicant_id" in extra.columns:
            df = df.merge(extra, on="applicant_id", how="left")

    # Fill common numeric NaNs with 0
    numeric_cols = df.select_dtypes(include=["number"]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    
    if "risk" in df.columns:
        df["risk"] = df["risk"].fillna("Low")

    out_name = args.out_name or f"banking_features_{n}.csv"
    out_path = os.path.join(out_dir, out_name)
    df.to_csv(out_path, index=False, encoding="utf-8")

    print(f"✓ Loaded base applicants: {len(base):,}")
    print(f"✓ Output rows: {len(df):,}  columns: {df.shape[1]:,}")
    print(f"✓ Saved: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
