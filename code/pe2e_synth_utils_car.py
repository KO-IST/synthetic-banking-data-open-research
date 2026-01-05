# -*- coding: utf-8 -*-

import  os, os.path , time, datetime, random, csv, json
from datetime import date

today = date.today()
current_year = today.year

# car_type: enum{car, truck, motorcycle}
# car_make
# car_model
# car_year_built
# car_mileage
# car_state: enum{new,used}
# car_msrp
# car_retailer
# car_loan_value
# car_sales_price
# car_loan_term

 
def gen_car_data():
    # Generates a dictionary of synthetic vehicle data based on the provided JSON file.

    # Read the vehicle data from the JSON file
    try:
        with open('car_data_de.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Error: 'car_data_de.json' not found.")
        return None

    brands_data = data["car_brands_and_models"]

    # Step 1: Select a vehicle type based on new enum {car, truck, motorcycle}
    car_types = ['car', 'motorcycle', 'truck']
    car_types_weights = [0.85, 0.10, 0.05] # Cars are most common, then motorcycles, then trucks
    car_type = random.choices(car_types, weights=car_types_weights, k=1)[0]

    # Step 2: Filter brands and models to match the selected vehicle type
    eligible_models = []
    for brand in brands_data:
        for model in brand["models"]:
            if model["type"] == car_type:
                eligible_models.append({
                    "brand": brand["brand"],
                    "model": model["model"],
                    "msrp": model["msrp"],
                    "weight": model["weight"]
                })

    if not eligible_models:
        print(f"Error: No models found for car type '{car_type}'. Check JSON file.")
        return None

    # Step 3: Choose a model from the filtered list
    model_weights = [item["weight"] for item in eligible_models]
    selected_model = random.choices(eligible_models, weights=model_weights, k=1)[0]

    car_make = selected_model["brand"]
    car_model = selected_model["model"]
    base_msrp = selected_model["msrp"]

    # Step 4: Generate other data based on new enums and logic
    # car_state: enum{new,used}
    car_states = ["new", "used"]
    car_state_weights = [0.15, 0.85]
    car_state = random.choices(car_states, weights=car_state_weights, k=1)[0]

    # Year built and mileage logic
    if car_state == "new":
        car_year_built = current_year
        car_mileage = random.randint(10, 500)
    else:
        car_year_built = random.randint(current_year - 15, current_year - 1)
        # Differentiated mileage based on vehicle type
        if car_type == 'car':
            avg_yearly_mileage = 15000
        elif car_type == 'motorcycle':
            avg_yearly_mileage = 5000
        else: # truck
            avg_yearly_mileage = 80000
        
        base_mileage = (current_year - car_year_built) * avg_yearly_mileage
        car_mileage = int(base_mileage + random.gauss(0, base_mileage * 0.1))
        if car_mileage <= 0:
            car_mileage = random.randint(1000, 5000)

    # Calculate sales price based on age and new/used state
    age_depreciation_rate = 0.06
    condition_factor = {"new": 1.0, "used": 0.85}
    
    sales_price_factor = (1 - (current_year - car_year_built) * age_depreciation_rate) * condition_factor.get(car_state, 0.7)
    price_variance = random.uniform(0.95, 1.05)
    car_sales_price = int(base_msrp * sales_price_factor * price_variance)
    
    # Ensure a minimum price
    if car_sales_price < 1500:
      car_sales_price = random.randint(1500, 4000)

    # Loan value is always less than sales price
    car_loan_value = int(car_sales_price * random.uniform(0.6, 0.95))

    # Tiered loan terms based on loan value
    if car_loan_value < 10000:
        car_loan_term = random.choice([12, 24, 36, 48])
    elif car_loan_value < 30000:
        car_loan_term = random.choice([48, 60, 72])
    else:
        car_loan_term = random.choice([72, 84, 96, 120])

    # Select retailer based on vehicle type
    if car_type in ['car', 'truck']:
        retailer = random.choice(data["car_retailers"])
    else: # motorcycle
        retailer = random.choice(data["motorbike_retailers"])

    car_data = {
        "car_type": car_type,
        "car_make": car_make,
        "car_model": car_model,
        "car_year_built": car_year_built,
        "car_mileage": car_mileage,
        "car_state": car_state,
        "car_msrp": int(base_msrp),
        "car_retailer": retailer["name"],
        "car_sales_price": car_sales_price,
        "car_loan_value": car_loan_value,
        "car_loan_term": car_loan_term
    }

    return car_data

def compute_risk_score(car_data):
    # Computes a simple loan risk score based on the loan amount and vehicle data.

    ltv_ratio = car_data['car_loan_value'] / car_data['car_sales_price'] if car_data['car_sales_price'] > 0 else 5
    age = current_year - car_data['car_year_built']

    # Simplified condition score for new/used
    condition_factor = {"new": -2, "used": 2}
    condition_score = condition_factor.get(car_data['car_state'], 0)

    loan_term_risk = car_data['car_loan_term'] / 120.0

    risk_score = (
        (ltv_ratio * 50) +
        ((age / 15.0) * 15) +
        (condition_score * 5) +
        (loan_term_risk * 10)
    )

    # Scale the score to be between 1 and 5
    final_risk_score = max(1, min(5, int(risk_score / 15)))
    return final_risk_score

def gen_applicant_car_data(applicant_id, fnm, showLog=0):
    # Generates vehicle data for an applicant, computes a risk score, and saves it to a CSV file.
    sTime = time.time()

    car_data = gen_car_data()
    if car_data is None:
        return -1

    risk_score = compute_risk_score(car_data)

    # Prepare data for CSV writing, ensuring correct column order
    output_data = {
        'applicant_id': applicant_id,
        'risk_score': risk_score,
        **car_data
    }

    fieldnames = list(output_data.keys())

    # Write to CSV, creating the file with a header for the first applicant
    file_exists = os.path.isfile(fnm)

    if not (file_exists or applicant_id <= 1): 
       with open(fnm, 'w', newline='', encoding='utf-8') as csvfile:
            csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            csv_writer.writeheader()
    else :        
       with open(fnm, 'a', newline='', encoding='utf-8') as csvfile:
            csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            csv_writer.writerow(output_data)

    if showLog:
        eTime = time.time()
        dTime = eTime - sTime
        print(f"Done in {dTime:.2f} seconds! Data for applicant {applicant_id} saved in {fnm}")

    return risk_score

if __name__ == "__main__":
    # Example of how to run the function
    output_filename = 'synthetic_car_loans.csv'
    # Clear file for a fresh run
    if os.path.exists(output_filename):
        os.remove(output_filename)

    for i in range(1, 101): # Generate data for 100 applicants
        gen_applicant_car_data(i, output_filename, showLog=True)