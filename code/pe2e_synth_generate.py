import os
import time
import csv
import json
import random
from typing import Any, Dict, Optional
from pathlib import Path
from faker import Faker
from pe2e_synth_utils import (StatisticsManager,DataGenerator,map_employment_to_job_type,)
from pe2e_synth_utils_car import gen_car_data_from_config, compute_risk_score_from_config, load_config as load_car_config
from pe2e_synth_utils_house import gen_applicant_house_data

class BatchedCSVWriter:
    
    def __init__(self, filepath: str, fieldnames: list, batch_size: int = 1000):
        self.filepath = Path(filepath)
        self.fieldnames = fieldnames
        self.batch_size = batch_size
        self.batch = []
        self.header_written = False
        
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        if self.filepath.exists():
            self.filepath.unlink()
    
    def add(self, row: Dict):
        self.batch.append(row)
        if len(self.batch) >= self.batch_size:
            self.flush()
    
    def flush(self):
        if not self.batch:
            return
        
        mode = 'w' if not self.header_written else 'a'
        with open(self.filepath, mode, newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            if not self.header_written:
                writer.writeheader()
                self.header_written = True
            writer.writerows(self.batch)
        self.batch = []
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.flush()


def load_config(config_file: str) -> Dict[str, Any]:
    with open(config_file, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def cfg_get(cfg: Dict[str, Any], path: str, default: Optional[Any] = None) -> Any:
    cur: Any = cfg
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def cfg_require(cfg: Dict[str, Any], path: str) -> Any:
    val = cfg_get(cfg, path, None)
    if val is None:
        raise KeyError(f"Missing required config key: {path}")
    return val


def resolve_data_path(cfg: Dict[str, Any]) -> str:
    return str(cfg_get(cfg, "paths.data_path", None) or cfg_require(cfg, "data_path"))


def resolve_stats_file(cfg: Dict[str, Any]) -> str:
    return str(cfg_get(cfg, "paths.stats_file", None) or cfg_require(cfg, "stats_file"))


def build_output_path(data_path: str, template: str, n_samples: int) -> str:
    fn = template.format(n_samples=n_samples)
    return os.path.join(data_path, fn)


def main(
    n_samples: Optional[int] = None,
    config_file: str = "synth_config.json",
):
    cfg = load_config(config_file)

    if n_samples is None:
        n_samples = cfg_get(cfg, "run.default_n_samples", None)
        if n_samples is None:
            raise KeyError(
                "Missing n_samples. Provide n_samples to main(...) or set run.default_n_samples in synth_config.json"
            )
    n_samples = int(n_samples)

    print("=" * 80)
    print("SYNTHETIC GERMAN BANKING DATA GENERATION")
    print("=" * 80)

    locale = cfg_get(cfg, "faker.locale", None) or cfg_require(cfg, "faker_locale")
    fake = Faker(str(locale))

    stats_file = resolve_stats_file(cfg)
    stats_manager = StatisticsManager(stats_file, config=cfg)
    generator = DataGenerator(stats_manager, fake, config=cfg)

    data_path = resolve_data_path(cfg)
    os.makedirs(data_path, exist_ok=True)

    out_main_tpl = cfg_require(cfg, "output_files.main")
    out_sec_tpl = cfg_require(cfg, "output_files.securities")
    out_liab_tpl = cfg_require(cfg, "output_files.liabilities")
    out_cars_tpl = cfg_require(cfg, "output_files.cars")
    out_house_tpl = cfg_require(cfg, "output_files.house")
    out_schufa_tpl = cfg_require(cfg, "output_files.schufa")

    base_fnm = build_output_path(data_path, out_main_tpl, n_samples)
    securities_fnm = build_output_path(data_path, out_sec_tpl, n_samples)
    liabilities_fnm = build_output_path(data_path, out_liab_tpl, n_samples)
    cars_fnm = build_output_path(data_path, out_cars_tpl, n_samples)
    house_fnm = build_output_path(data_path, out_house_tpl, n_samples)
    schufa_fnm = build_output_path(data_path, out_schufa_tpl, n_samples)

    cleanup = bool(cfg_get(cfg, "run.cleanup_outputs", True))
    if cleanup:
        for fnm in [base_fnm, securities_fnm, liabilities_fnm, cars_fnm, house_fnm, schufa_fnm]:
            if os.path.exists(fnm):
                os.remove(fnm)

    FIELDNAMES = cfg_get(cfg, "schema.base_fieldnames", None) or cfg_require(cfg, "fieldnames")
    
    car_cfg = cfg.get("car", {})
    car_fieldnames = car_cfg.get("fieldnames", [])
    house_cfg = cfg.get("house", {})
    house_fieldnames = house_cfg.get("fieldnames", [])

    car_data_file = str(cfg_get(cfg, "paths.car_data_file", None) or car_cfg.get("data_file", "car_data_de.json"))
    car_data_path = Path(car_data_file)
    with open(car_data_path, "r", encoding="utf-8-sig") as f:
        car_data = json.load(f)

    print(f"\nGenerating {n_samples:,} synthetic German bank records...")
    start_time = time.time()

    default_country = cfg_require(cfg, "defaults.country")
    default_income_currency = cfg_require(cfg, "defaults.income_currency")
    default_income_other = cfg_require(cfg, "defaults.income_other")
    default_expenses_other = cfg_require(cfg, "defaults.expenses_other")

    house_trigger_types = cfg_get(cfg, "loan.house_trigger_types", []) or []
    car_trigger_types = cfg_get(cfg, "loan.car_trigger_types", []) or []
   
    risk_house = cfg_get(cfg,"defaults.risk_house")
    house_loan_value = cfg_get(cfg,"defaults.house_loan_value")
    house_term = cfg_get(cfg,"defaults.loan_runtime.house_term")

    if not isinstance(house_trigger_types, list):
        raise ValueError("Config key loan.house_trigger_types must be a list")
    if not isinstance(car_trigger_types, list):
        raise ValueError("Config key loan.car_trigger_types must be a list")

    house_trigger_types = [str(x).strip().lower() for x in house_trigger_types]
    car_trigger_types = [str(x).strip().lower() for x in car_trigger_types]

    progress_every = int(cfg_get(cfg, "logging.progress_every"))
    loan_type_fallback = cfg_get(cfg, "defaults.loan_type_fallback")

    batch_size = 1000
    
    with BatchedCSVWriter(base_fnm, FIELDNAMES, batch_size=batch_size) as main_writer, \
         BatchedCSVWriter(cars_fnm, car_fieldnames, batch_size=batch_size) as car_writer, \
         BatchedCSVWriter(house_fnm, house_fieldnames, batch_size=batch_size) as house_writer:
        
        for applicant_id in range(1, n_samples + 1):
            row = {k: None for k in FIELDNAMES}

            row["income_currency"] = default_income_currency
            row["income_other"] = float(default_income_other)
            row["expenses_other"] = float(default_expenses_other)

            row["id"] = applicant_id
            row["gender"] = generator.gen_gender()

            age = generator.gen_age()
            row["birthdate"] = generator.gen_date_of_birth(age)
            
            age = generator._clamp_age(generator._age_on(row["birthdate"], stats_manager.today))
            row["age"] = age 

            is_pensioneer = generator.gen_is_pensioneer(age)
            row["is_pensioner"] = bool(is_pensioneer)

            marital_status, married_since, regime = generator.gen_marital_status(row["birthdate"])
            row["marital_status"] = marital_status
            row["married_since"] = married_since
            row["marital_property_regime"] = regime
            
            row["citizenship"] = generator.gen_citizenship()
            row["birthplace"] = generator.gen_place_of_birth(row["citizenship"])
           
            first_name, surname, birth_name = generator.gen_names(row["gender"], marital_status,row["citizenship"],row["birthplace"],)
            row["name"] = first_name
            row["surname"] = surname
            row["birth_name"] = birth_name

            

            street, house_no, zipcode, city = generator.gen_address()
            row["street"] = street
            row["housenumber"] = house_no
            row["zip_code"] = zipcode
            row["city"] = city
            row["country"] = default_country
            row["tax_id"] = generator.gen_tax_id()

            employment_status = generator.gen_employment_status(age, is_pensioneer)
            row["employment_status"] = employment_status
            row["job_type"] = map_employment_to_job_type(employment_status)
            row["job"] = generator.gen_job(employment_status)
            row["employer"] = generator.gen_employer(employment_status)

            employed_since, fixed_term, end_of_contract, probation_end = generator.gen_job_dates(
                employment_status, row["birthdate"]
            )

            if employed_since is None and employment_status not in ["unemployed", "not_employed", "pensionaire"]:
                employment_status = "not_employed"
                row["employment_status"] = employment_status
                row["job_type"] = "other"
                row["job"] = "unemployed"
                row["employer"] = "None"
                employed_since, fixed_term, end_of_contract, probation_end = (None, False, None, None)

            row["employed_since"] = employed_since
            row["fixed_term_employment"] = fixed_term
            row["fixed_term_employment_to"] = end_of_contract
            row["probationary_period_end"] = probation_end

            row["income_work"] = generator.gen_income_from_employment(employment_status)
            row["income_pension"] = generator.gen_income_from_pension(is_pensioneer)
            row["income_rent"] = generator.gen_income_from_rent()
            row["income_capital"] = generator.gen_income_from_capital_gains()

            total_income = (
                float(row["income_work"])
                + float(row["income_pension"])
                + float(row["income_rent"])
                + float(row["income_capital"])
                + float(row["income_other"])
            )

            loan_type_dist = stats_manager.get_stat("loan_applications", "loan_type_distribution")
            loan_type = stats_manager.sample_from_distribution(loan_type_dist) if loan_type_dist else loan_type_fallback
            loan_type = str(loan_type or loan_type_fallback).strip().lower()
            row["loan_purpose"] = loan_type

            row["expenses_cost_of_living"] = generator.gen_expenses_cost_of_living(total_income)
           
            n_owned = int(generator.gen_n_cars())
            row["n_cars_owned"] = n_owned
            row["n_cars"] = n_owned

            if loan_type in car_trigger_types and n_owned > 0:
                row["n_cars_financed"] = random.randint(1, n_owned)  
            else:
                row["n_cars_financed"] = 0
            row["expenses_car"] = generator.gen_expenses_cars(int(row["n_cars"]))

            car_risks = []
            car_installments_total = 0.0 

            if int(row["n_cars_financed"]) > 0:
                for car_idx in range(1, int(row["n_cars_financed"]) + 1):
                    car_row_data = gen_car_data_from_config(car_data, car_cfg)
                    risk_cfg = car_cfg.get("risk_model", {})
                    risk_score = compute_risk_score_from_config(car_row_data, risk_cfg)
                    loan_val = float(car_row_data.get("car_loan_value", 0) or 0)
                    term_m = float(car_row_data.get("car_loan_term", 0) or 0)
                    if term_m > 0:
                        car_installments_total += (loan_val / term_m)
                    car_row = {
                        "applicant_id": applicant_id,
                        "car_id": f"{applicant_id}-CAR{car_idx:02d}",
                        "risk_score": risk_score,
                        **car_row_data
                    }
                    car_writer.add(car_row)
                    car_risks.append(risk_score)
            risk_car_assets = max(car_risks) if car_risks else 0

            row["expenses_rent"] = generator.gen_expenses_for_rent()
            row["expenses_loans_other"] = generator.gen_expenses_loans()
            row["debt_proceedings"] = generator.gen_debt_proceedings()
            house_loan_value = 0.0
            house_term = 0.0
            risk_house = 0.0
            house_installment = 0.0
            if loan_type in house_trigger_types:
                risk_house, house_loan_value, house_term = gen_applicant_house_data(applicant_id, house_fnm)
                house_loan_value = float(house_loan_value or 0)
                house_term = float(house_term or 0)
                if house_term > 0:
                    house_installment = house_loan_value / house_term

            n_securities, securities_value = generator.gen_number_of_securities(applicant_id, securities_fnm)
            row["securities"] = n_securities

            n_liabilities, liabilities_value = generator.gen_number_of_liabilities(applicant_id, liabilities_fnm,loan_purpose=loan_type,house_loan_value=house_loan_value,)
            row["liabilities"] = n_liabilities
            if n_liabilities == 0:
                row["expenses_loans_other"] = 0.0

            risk_schufa = generator.gen_schufa_score(applicant_id, schufa_fnm, row)

            row["risk"] = generator.gen_risk(row, securities_value, liabilities_value, risk_car_assets, risk_house, risk_schufa, car_monthly_installment=car_installments_total,house_monthly_installment=house_installment,)
            
            main_writer.add(row)

            if progress_every > 0 and applicant_id % progress_every == 0:
                print(f"  Generated {applicant_id:,}/{n_samples:,} records... ")                  
    duration = time.time() - start_time
    rate = n_samples / duration
    
    print(f"\n✓ Generation complete!")
    print(f"  Time: {duration:.2f} seconds")
    print(f"  Rate: {rate:.0f} records/second")
    print(f"\nOutput files:")
    print(f"  Main: {base_fnm}")
    print(f"  Securities: {securities_fnm}")
    print(f"  Liabilities: {liabilities_fnm}")
    print(f"  Cars: {cars_fnm}")
    print(f"  House: {house_fnm}")
    print(f"  SCHUFA: {schufa_fnm}")
    print("=" * 80)

if __name__ == "__main__":
    main(n_samples=None, config_file="synth_config.json")
