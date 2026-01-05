# -*- coding: utf-8 -*-

import  os, os.path , time, datetime, random, csv, json
from datetime import date
from faker import Faker

# Initialize Faker for German data
fake = Faker('de_DE')

today = date.today()
current_year = today.year

# house_owner              
# house_type    ['residential','commercial']
# house_addess
# house_living_space      (sqm)
# house_property_size     (sqm)
# house_land_value         Official Estimate (Euro per sqm)
# house_n_rooms
# house_stories
# house_year_built
# house_value_estimated
# house_usage  ['self','rented']
# house_rent_current     Current or anticipated in the near future
# house_sales_value
# house_loan_value
# house_number_Installments

def gen_house_data():

    # Generates a dictionary of synthetic house data based on realistic German market statistics.

    house_data = {}

    # --- Basic Property Type and Location ---
    house_type = random.choices(['residential', 'commercial'], weights=[0.9, 0.1], k=1)[0]
    house_data['house_owner']   = fake.name()
    house_data['house_address'] = fake.address().replace('\n', ', ')
    house_data['house_type']    = house_type

    # --- Physical Characteristics ---
    house_data['house_year_built'] = random.randint(1950, current_year - 1)
    
    if house_type == 'residential':
        house_data['house_stories'] = random.choices([ 0, 1, 2, 3, 4], weights=[0.3, 0.4, 0.15, 0.1, 0.05], k=1)[0]
        # Property size must be larger than living space
        house_data['house_property_size'] = random.randint(150, 2000)
        house_data['house_living_space'] = random.randint(60, min(500, int(house_data['house_property_size'] * 0.8)))
    else: # Commercial
        house_data['house_stories'] = random.randint(1, 10)
        house_data['house_property_size'] = random.randint(500, 10000)
        house_data['house_living_space'] = random.randint(200, int(house_data['house_property_size'] * 0.9))

    # Number of rooms is correlated with living space
    house_data['house_n_rooms'] = max(1, int(house_data['house_living_space'] / random.randint(20, 30)))

    # --- Financial Valuation ---
    # Land value varies greatly by location. Simulating this with a wide random range.
    house_data['house_land_value'] = random.randint(150, 2500) # Euro per sqm

    # Estimated value based on land, building age, and size
    age = current_year - house_data['house_year_built']
    building_value_per_sqm = random.uniform(1800, 3500) * ((1 - 0.005) ** age) # Simple depreciation
    estimated_building_value = house_data['house_living_space'] * building_value_per_sqm
    estimated_land_value = house_data['house_property_size'] * house_data['house_land_value']
    house_data['house_value_estimated'] = int(estimated_building_value + estimated_land_value)

    # Sales value is the estimated value with market fluctuation
    house_data['house_sales_value'] = int(house_data['house_value_estimated'] * random.uniform(0.95, 1.1))

    # Loan value is always a fraction of the sales value (Loan-to-Value ratio)
    house_data['house_loan_value'] = int(house_data['house_sales_value'] * random.uniform(0.6, 0.9))

    # --- Usage and Loan Terms ---
    house_data['house_usage'] = random.choices(['self', 'rented'], weights=[0.7, 0.3], k=1)[0]

    if house_data['house_usage'] == 'rented':
        # Calculate rent based on a realistic price per square meter ("Mietspiegel")
        rent_per_sqm = random.uniform(8, 22)
        house_data['house_rent_current'] = int(house_data['house_living_space'] * rent_per_sqm)
    else:
        house_data['house_rent_current'] = 0

    # Loan term (in months) is often tied to the loan amount
    if house_data['house_loan_value'] < 150000:
        house_data['house_number_Installments'] = random.choice([120, 180, 240]) # 10, 15, 20 years
    elif house_data['house_loan_value'] < 400000:
        house_data['house_number_Installments'] = random.choice([240, 300, 360]) # 20, 25, 30 years
    else:
        house_data['house_number_Installments'] = random.choice([300, 360, 420]) # 25, 30, 35 years

    return house_data

def compute_risk_score(house_data):

    # Computes a simple loan risk score based on the loan amount and the house data.

    # 1. Loan-to-Value (LTV) Ratio Risk (higher LTV is riskier)
    ltv = house_data['house_loan_value'] / house_data['house_sales_value'] if house_data['house_sales_value'] > 0 else 1
    ltv_risk = (ltv - 0.6) / 0.3 # Normalize LTV to a 0-1 scale
    
    # 2. Property Age Risk (older properties can have higher maintenance costs)
    age = current_year - house_data['house_year_built']
    age_risk = min(age / 50, 1) # Normalize age, capping at 50 years for risk calculation

    # 3. Property Type Risk (commercial can be seen as slightly higher risk)
    type_risk = 0.2 if house_data['house_type'] == 'commercial' else 0

    # 4. Usage Type (rented properties generating income can be lower risk)
    usage_risk = -0.1 if house_data['house_usage'] == 'rented' else 0

    # Combine factors with weights
    risk_score = (ltv_risk * 0.5) + (age_risk * 0.3) + (type_risk * 0.1) + (usage_risk * 0.1)
    
    # Scale final score to be between 1 and 5
    final_risk_score = round(1 + (risk_score * 4),0)
    
    return final_risk_score


def gen_applicant_house_data(applicant_id, fnm, showLog=0):
    # Generates house data for an applicant, computes a risk score, and saves it to a CSV file.

    sTime = time.time()
    
    house_data = gen_house_data()
    if house_data is None:
        return -1
        
    risk_score = compute_risk_score(house_data)
    
    # Prepare data for CSV writing, ensuring correct column order
    output_data = {
        'applicant_id': applicant_id,
        'risk_score': risk_score,
        **house_data
    }
    fieldnames = list(output_data.keys())

    # Check if file exists to determine if we need to write the header
    file_exists = os.path.isfile(fnm)

    with open(fnm, 'a', newline='', encoding='utf-8') as csvfile:
        csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            csv_writer.writeheader()
        csv_writer.writerow(output_data)

    if showLog:
        eTime = time.time()
        dTime = eTime - sTime
        print(f"Done in {dTime:.2f} seconds! Data for applicant {applicant_id} saved in {fnm}")
    
    return risk_score
        
if __name__ == "__main__":
    # Example of how to run the function
    output_filename = 'synthetic_house_loans.csv'
    # Clear file for a fresh run
    if os.path.exists(output_filename):
        os.remove(output_filename)
        
    for i in range(1, 101): # Generate data for 100 applicants
        gen_applicant_house_data(i, output_filename, showLog=True)