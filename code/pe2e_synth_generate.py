import os
import time
import csv
from faker import Faker

from pe2e_synth_utils import (
    StatisticsManager,
    DataGenerator,
    map_employment_to_job_type,
)


from pe2e_synth_utils_car import gen_applicant_car_data
from pe2e_synth_utils_house import gen_applicant_house_data


def main(n_samples: int = 1000, data_path: str = "data/synthetic/"):
    print("=" * 80)
    print("SYNTHETIC GERMAN BANKING DATA GENERATION")
    print("=" * 80)

    fake = Faker("de_DE")
    stats_manager = StatisticsManager("german_banking_statistics.json")
    generator = DataGenerator(stats_manager, fake)

    os.makedirs(data_path, exist_ok=True)

    base_fnm = f"{data_path}banking_synth_{n_samples}.csv"
    securities_fnm = f"{data_path}securities_synth_{n_samples}.csv"
    liabilities_fnm = f"{data_path}liabilities_synth_{n_samples}.csv"
    cars_fnm = f"{data_path}cars_synth_{n_samples}.csv"
    house_fnm = f"{data_path}house_synth_{n_samples}.csv"
    schufa_fnm = f"{data_path}schufa_synth_{n_samples}.csv"

    
    for fnm in [base_fnm, securities_fnm, liabilities_fnm, cars_fnm, house_fnm, schufa_fnm]:
        if os.path.exists(fnm):
            os.remove(fnm)

    FIELDNAMES = [
        "id",
        "name",
        "surname",
        "birth_name",
        "gender",
        "birthdate",
        "birthplace",
        "street",
        "housenumber",
        "city",
        "zip_code",
        "country",
        "citizenship",
        "tax_id",
        "is_pensioner",
        "job_type",
        "employment_status",
        "job",
        "employer",
        "employed_since",
        "fixed_term_employment",
        "fixed_term_employment_to",
        "probationary_period_end",
        "marital_status",
        "marital_property_regime",
        "married_since",
        "n_cars",
        "income_currency",
        "income_work",
        "income_rent",
        "income_pension",
        "income_capital",
        "income_other",
        "expenses_cost_of_living",
        "expenses_loans_other",
        "expenses_rent",
        "expenses_car",
        "expenses_other",
        "debt_proceedings",
        "securities",
        "liabilities",
        "risk",
    ]

    with open(base_fnm, "w", newline="", encoding="utf-8") as csvfile:
        w = csv.DictWriter(csvfile, fieldnames=FIELDNAMES)
        w.writeheader()

    print(f"\nGenerating {n_samples} synthetic German bank records...")
    start_time = time.time()

    for applicant_id in range(1, n_samples + 1):
        row = {k: None for k in FIELDNAMES}
        row["income_currency"] = "EUR"
        row["income_other"] = 0
        row["expenses_other"] = 0

        # Demographics
        row["id"] = applicant_id
        row["gender"] = generator.gen_gender()
        age = generator.gen_age()
        row["birthdate"] = generator.gen_date_of_birth(age)

        is_pensioneer = generator.gen_is_pensioneer(row["birthdate"])
        row["is_pensioner"] = bool(is_pensioneer)


        marital_status, married_since, regime = generator.gen_marital_status(row["birthdate"])
        row["marital_status"] = marital_status
        row["married_since"] = married_since
        row["marital_property_regime"] = regime

        first_name, surname, birth_name = generator.gen_names(row["gender"], marital_status)
        row["name"] = first_name
        row["surname"] = surname
        row["birth_name"] = birth_name

        row["citizenship"] = generator.gen_citizenship()
        row["birthplace"] = generator.gen_place_of_birth(row["citizenship"])

        street, house_no, zipcode, city = generator.gen_address()
        row["street"] = street
        row["housenumber"] = house_no
        row["zip_code"] = zipcode
        row["city"] = city
        row["country"] = "Deutschland"
        row["tax_id"] = generator.gen_tax_id()

        # Employment
        employment_status = generator.gen_employment_status(age, is_pensioneer)
        row["employment_status"] = employment_status
        row["job_type"] = map_employment_to_job_type(employment_status)
        row["job"] = generator.gen_job(employment_status)
        row["employer"] = generator.gen_employer(employment_status)

        employed_since, fixed_term, end_of_contract, probation_end = generator.gen_job_dates(employment_status, row["birthdate"])

        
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

        # Income
        row["income_work"] = generator.gen_income_from_employment(employment_status)
        row["income_pension"] = generator.gen_income_from_pension(is_pensioneer)
        row["income_rent"] = generator.gen_income_from_rent()
        row["income_capital"] = generator.gen_income_from_capital_gains()

        total_income = (
            float(row["income_work"]) +
            float(row["income_pension"]) +
            float(row["income_rent"]) +
            float(row["income_capital"]) +
            float(row["income_other"])
        )

        # Expenses
        row["expenses_cost_of_living"] = generator.gen_expenses_cost_of_living(total_income)
        row["n_cars"] = generator.gen_n_cars()
        row["expenses_car"] = generator.gen_expenses_cars(int(row["n_cars"]))

        # Vehicles
        car_risks = []
        if row["n_cars"] and int(row["n_cars"]) > 0:
            for car_idx in range(1, int(row["n_cars"]) + 1):
                car_risks.append(gen_applicant_car_data(applicant_id, cars_fnm, car_index=car_idx))
        risk_car_assets = max(car_risks) if car_risks else 0

        row["expenses_rent"] = generator.gen_expenses_for_rent()
        row["expenses_loans_other"] = generator.gen_expenses_loans()

        # Assets & Liabilities
        row["debt_proceedings"] = generator.gen_debt_proceedings()
        n_securities, securities_value = generator.gen_number_of_securities(applicant_id, securities_fnm, 0, 10)
        row["securities"] = n_securities

        n_liabilities, liabilities_value = generator.gen_number_of_liabilities(applicant_id, liabilities_fnm, 0, 5)
        row["liabilities"] = n_liabilities

        
        loan_type_dist = stats_manager.get_stat("loan_applications", "loan_type_distribution")
        loan_type = stats_manager.sample_from_distribution(loan_type_dist) if loan_type_dist else "others"

        risk_house = 0
        if loan_type in ["house", "both"]:
            risk_house = gen_applicant_house_data(applicant_id, house_fnm)

        # SCHUFA
        risk_schufa = generator.gen_schufa_score(applicant_id, schufa_fnm, row)

        # Overall risk
        row["risk"] = generator.gen_risk(row, securities_value, liabilities_value, risk_car_assets, risk_house, risk_schufa)

        
        with open(base_fnm, "a", newline="", encoding="utf-8") as csvfile:
            w = csv.DictWriter(csvfile, fieldnames=FIELDNAMES)
            w.writerow(row)

        if applicant_id % 1000 == 0:
            print(f"  Generated {applicant_id}/{n_samples} records...")

    duration = time.time() - start_time
    print(f"\n✓ Generation complete!")
    print(f"  Time: {duration:.2f} seconds")
    print(f"  Rate: {n_samples/duration:.0f} records/second")
    print(f"\nOutput files:")
    print(f"  Main: {base_fnm}")
    print(f"  Securities: {securities_fnm}")
    print(f"  Liabilities: {liabilities_fnm}")
    print(f"  Cars: {cars_fnm}")
    print(f"  House: {house_fnm}")
    print(f"  SCHUFA: {schufa_fnm}")
    print("=" * 80)


if __name__ == "__main__":
    main(n_samples=100000, data_path="data/synthetic/")
