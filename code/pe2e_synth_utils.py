# -*- coding: utf-8 -*-

import  os, os.path , time, datetime, random, csv
from datetime import date


today = date.today()
current_year = today.year
age_pension = datetime.timedelta(days=23506) #Average retirement age of 64.4 years

def gen_gender():
    genderStatus = ['m', 'f','o'] # we can add more 
    genderWeights = [0.49, 0.50,0.01] # The probabilities must sum to 1, but they don't have to.
    gender = random.choices(genderStatus, weights=genderWeights, k=1)[0] # We canselect multiple item,k=1 t select one item only
    return gender

def gen_date_of_birth(fake):
    date_of_birth = fake.date_of_birth(minimum_age=18,maximum_age=70)
    return  date_of_birth

def gen_is_pensioneer(date_of_birth):
    is_pensioneer = (date.today() - date_of_birth) > age_pension
    return  is_pensioneer


def gen_is_pensioneer(date_of_birth):
    is_pensioneer = (date.today() - date_of_birth) > age_pension
    return  is_pensioneer

def gen_marital_status(date_of_birth, fake):
    married_since = None    # default 
    age = date.today().year - date_of_birth.year
    mStatus = ['married', 'single', 'divorced'] # we can add more 
    mWeights = [0.44, 0.20, 0.36] # The probabilities must sum to 1, but they don't have to.
    marital_status = random.choices(mStatus, weights=mWeights, k=1)[0] # We canselect multiple item,k=1 t select one item only
    minimum_age_interval_mariage = datetime.timedelta(days=6570) #Ensures that the marriage did not take place before the person was 18 years old.
    if marital_status=='married':
        married_since = fake.date_between(start_date=date_of_birth+minimum_age_interval_mariage,end_date=date.today())
        #Marital property regime (no data available)

    # https://www.diw.de/de/diw_01.c.933079.de/publikationen/externe_referierte_aufsaetze/2022_0003/who_opts_out__the_customisation_of_marriage_in_the_german_matrimonial_property_regime.html
    # The study states that 95% of all married couples use the default matrimonial property regime by not signing a contract.
    # However, it also says that 31% of the 5% who do sign a contract still choose to modify the default regime.
    # To get the most accurate total probability for Zugewinngemeinschaft, we have to combine both groups 0.95 + (0.05*0.31)
    marital_property_regime_list =["Zugewinngemeinschaft","Gütertrennung","Gütergemeinschaft", "others"]
    marital_property_regime_probabilities_list =[0.9655, 0.02, 0.001, 0.0135]
    marital_property_regime = random.choices( marital_property_regime_list, weights=marital_property_regime_probabilities_list,  k=1 )[0]
 
    return  marital_status, married_since, marital_property_regime
             
def gen_names(gender, marital_status, fake):
    # Generate base names
    first_name = fake.first_name_male() if gender == 'm' else fake.first_name_female()
    birth_name = fake.last_name()
    surname = birth_name  # Start with surname being the birth name

    # 2. Handle name changes based on marital status
    if marital_status in ["married", "divorced"]:
        partner_surname = fake.last_name()
        if marital_status == "married":
            # Model the decision to take a partner's name. ~75% of couples take the man's name.
            prob_to_take_partners_name = 0.75 if gender == 'f' else 0.25            
            if random.random() < prob_to_take_partners_name:
                surname = partner_surname               
                # Model the combined name, assuming for women (~30%), men (~10%).
                prob_to_combined = 0.30 if gender == 'f' else 0.10
                if random.random() < prob_to_combined:
                    surname = f"{birth_name}-{partner_surname}"

        elif marital_status == "divorced":
            # a person who took a partner's name might revert, ssuming 50% chance
            surname = birth_name if random.random() < 0.50 else partner_surname

    return first_name, surname, birth_name

#TODO: fix this 
def gen_income_from_employment(job,fake ):
    minValue = 2400
    maxValue = 10000  if job =="self_employed" else 7000 
    income_from_employment = 0 # unemployed pensioneer
    if not (job =="unemployed" or job=="pensioneer"):
       income_from_employment = fake.pyint(min_value=minValue,max_value=maxValue,step=1) #Income does not take job into account
    
    return income_from_employment

def gen_income_from_pension (is_pensioneer, fake):
    income_from_pension = 0 if not is_pensioneer else fake.pyint(min_value=300,max_value=3000,step=1)  
    return income_from_pension


# job_type
# enum{employee, civil_servant, pensionaire, soldier, self_employed, other}
def gen_income_source(job):
    income_source = "other"
    match job:
        case ("civil_servant" | "soldier" | "self_employed" | "pensionnaire" ):
             income_source = job
        case ("unemployed" ):
             income_source = None
        case _:  
           income_source = "employee" # selfemploed, unemployed or pensionaire    
    return income_source

def gen_employer(job, fake):
    match job:
        case ("civil_servant" | "soldier"):
            employer = "state"
        case ("self_employed"|"unemployed"|"pensionnaire"):
           employer = "None" # selfemploed, unemployed or pensionaire
        case _:  
            employer = fake.company() #Does not take occupation into account. (e.g., a police officer is assigned to a company)
    return employer

# enum{employee, civil_servant, pensionaire, soldier, self_employed, other}     
def gen_job(is_pensioneer, fake):   
    is_employed = fake.boolean(chance_of_getting_true=78) #78% of people in Germany are employed  
    if is_employed:
       job = fake.job_male()
       civil_servant_num = random.random()
       job = 'civil_servant' if civil_servant_num > 0.95 and civil_servant_num <= 0.995 else job
       job = 'soldier'       if civil_servant_num > 0.995 else job 
    elif is_pensioneer:
        job = 'pensionaire' 
    else:
        is_self_employed = fake.boolean(chance_of_getting_true=10) #2% of people in Germany are self employed
        if is_self_employed:
           job = "self_employed"  
        else:
           job = "unemployed"
    return job

#TODO: fix this 
def gen_job_dates(job, date_of_birth, fake):
    employed_since=None
    fixed_term_employment = None
    end_of_contract = None
    probation_interval= None
    end_of_probation = None

    if not (job=="unemployed" or job == "pensioneer"):
        minimum_age_interval_work = datetime.timedelta(days=5840) #Ensures that work does not begin before individuals are 16 years old
        employed_since = fake.date_between(start_date=date_of_birth+minimum_age_interval_work)
        fixed_term_interval = datetime.timedelta(days=730) #Assumption that in most cases only employment contracts of less than two years are fixed-term contracts
        if (date.today() - employed_since) < fixed_term_interval:
            fixed_term_employment = fake.boolean(chance_of_getting_true=75) #Assumption regarding the proportion of contracts with a term of less than two years that are fixed-term (75% in this case)
            if fixed_term_employment == True:
                end_of_contract = employed_since + fixed_term_interval
            else:
                end_of_contract = None
        else:
            fixed_term_employment = False
            end_of_contract = None
        probation_interval = datetime.timedelta(days=182) #Assumption that the probationary period lasts 6 months
        end_of_probation = employed_since + probation_interval  # date 

    job_Dates = [employed_since, fixed_term_employment, end_of_contract, probation_interval, end_of_probation ]
    return job_Dates

def gen_place_of_birth(citizenship, fake):
    #TODO: find stats
    # assuming same citizenship country for 90% 
    place_of_birth = citizenship if  random.random()  < 0.9 else fake.country()       
    return  place_of_birth      

def gen_address(fake):
    street = fake.street_name()
    house_number = fake.building_number()
    zipcode = fake.postcode() 
    city = fake.city() 
    address = [street,house_number, zipcode, city ]
    return address

def gen_citizenship(fake):
    # country (only samples fake address for one country)
    # Takes into account that most of the people are german (90% in this case)
    # TODO: get list of most foriegn residents and their probabilities 
    # TODO: get list of risk countries e.g. countries that has no deplomatic cooperation with Germany 
    citizenship = 'Deutschland' if  random.random()  < 0.9 else fake.country()       
    return citizenship

def gen_tax_id():
    # TODO: find the correct format 
    #tax_id = random.randint(10000000000, 99999999999)
    tax_id = random.sample(range(1,10), 1)
    n_num = 1
    d_num = False
    t_num = False
    while n_num < 10:
        rand_num = random.sample(range(0,10),1)
        if tax_id.count(rand_num[0]) == 0:
            tax_id = tax_id + rand_num
            n_num = n_num + 1
        elif tax_id.count(rand_num[0]) == 1 and d_num == False:
            tax_id = tax_id + rand_num
            d_num = True
            d_number = rand_num[0]
            n_num = n_num + 1
        elif tax_id.count(rand_num[0]) == 2 and rand_num[0]==d_number and tax_id[n_num-1]!=rand_num[0] and t_num == False:
            tax_id = tax_id + rand_num
            t_num = True
            n_num = n_num + 1
    prod = 10
    for n in tax_id:
        sum = (n + prod) % 10
        if sum == 0:
            sum = 10
        prod = (sum * 2) % 11
    pruef = 11 - prod
    if pruef == 10:
        pruef = 0
    tax_id = tax_id + list(map(int,str(pruef)))
    tax_id = int(''.join(map(str, tax_id)))
    return tax_id
        
def gen_n_cars(fake):
    n_cars = fake.pyint(min_value=0,max_value=3,step=1)
    return n_cars

def gen_income_from_rent(fake):
    is_landlord = fake.boolean(chance_of_getting_true=12) #12 % of private individuals in Germany rent out real estate
    if is_landlord == True:
        income_from_rent = fake.pyint(min_value=0,max_value=16000,step=1)
    else:
        income_from_rent = 0
    return income_from_rent

def gen_income_from_capital_gains(fake):
    #income_from_capital_gains (no statistics available)
    income_from_capital_gains = fake.pyint(min_value=0,max_value=16000,step=1)
    return income_from_capital_gains

def gen_expenses_for_rent(fake):
    has_rent_expenses = fake.boolean(chance_of_getting_true=59) #59 % of private individuals in Germany rent real estate
    if has_rent_expenses == True:
        expenses_for_rent = fake.pyint(min_value=300,max_value=1200,step=1)
    else:
        expenses_for_rent = 0
    return expenses_for_rent


def gen_expenses_cost_of_living(total_income, fake):
    expenses_cost_of_living = fake.pyint(min_value=0,max_value=(total_income),step=1) #Assumption that expenditure is always lower than income
    return expenses_cost_of_living

def gen_expenses_loans():   
    # Check if the number is less than or equal to 0.35 (35%)
    has_other_loans = random.random() <= 0.35
    expenses_loans = 282 if has_other_loans == True  else 0 #Average monthly payments in Germany
    return  expenses_loans

def gen_expenses_cars(n_cars):
    expenses_cars = n_cars * 325 #Average cost of a car in Germany
    return  expenses_cars
 
def gen_debt_proceedings(fake):
    debt_proceedings = fake.boolean(chance_of_getting_true=9) #Assumption that 9 % of people are in debt
    return debt_proceedings

def gen_total_expenses(expenses_for_rent, expenses_cars, expenses_loans, expenses_cost_of_living):
    total_expenses = expenses_for_rent + expenses_cars + expenses_loans + expenses_cost_of_living
    return total_expenses


#TODO double check the source and the logic 
def gen_number_of_securities(applicant_id, fnm, minSecItems=0, maxSecItems=11, showLog=0):
    # Statistics Source:
    # Deutsche Bundesbank Household wealth survey 2023: https://www.bundesbank.de/resource/blob/908924/3ef9d9a4eaeae8a8779ccec3ac464970/mL/2023-04-vermoegensbefragung-data.pdf
    # Hypo.org on LTV ratios: https://hypo.org/app/uploads/sites/3/2022/09/Germany.pdf

    # list of dicts (name: str, value: float, security_type {real_estate, other})
    
    # 60% of households have securities (including real estate).
    # This weighted choice determines if the applicant has any securities.
    has_securities = random.choices([True, False], weights=[0.6, 0.4], k=1)[0]    
    n_samples = random.randint(minSecItems, maxSecItems)    if has_securities else 0 
    total_value = 0     

    if n_samples > 0:
        if showLog:
            sTime = time.time()
            print("Start generation for ", n_samples, " rows")

        sec = dict([
            ('id', None),
            ('applicant_id', None),
            ('name', None),
            ('value', None),
            ('security_type', None),
        ])

        # Check if the file exists
        file_exists = os.path.isfile(fnm)
        
        # If the file doesn't exist, create it and write the header.
        # This handles the initial creation and also the case where id=1,
        # ensuring a fresh start for a new run.
        if not file_exists or applicant_id == 1:
            with open(fnm, 'w', newline='', encoding='utf-8') as csvfile:
                csv_writer = csv.writer(csvfile)
                csv_writer.writerow(sec.keys())
            if showLog:
                print(f"Created a new file and header at '{fnm}'")
        
        # Define security types and weights based on real-world data
        security_types = ["real_estate", "other"]
        security_types_weights = [0.8, 0.2]

        security_names_real_estate = ["Apartment", "Single-family house", "Multi-family house", "Commercial property", "Undeveloped land"]
        security_names_weights_real_estate = [0.3, 0.4, 0.1, 0.1, 0.1]

        security_names_other = ["Car", "Stocks", "Bonds", "Investment fund shares", "Life insurance policy", "Savings account"]
        security_names_weights_other = [0.25, 0.2, 0.15, 0.2, 0.1, 0.1]

        if showLog:
            print("Start security list generation for ", n_samples, " rows")

        # Collect all generated rows in a list
        security_list = []
        for id in range(n_samples):
            sec_row = sec.copy()
            sec_row['id'] = id + 1
            sec_row['applicant_id'] = applicant_id

            sec_type = random.choices(security_types, security_types_weights, k=1)[0]
            sec_row['security_type'] = sec_type

            if sec_type == "real_estate":
                sec_row['name'] = random.choices(security_names_real_estate, security_names_weights_real_estate, k=1)[0]
                # Value generation for real estate
                sec_row['value'] = random.randint(150000, 1500000)
            else:
                sec_row['name'] = random.choices(security_names_other, security_names_weights_other, k=1)[0]
                # Value generation for other assets
                sec_row['value'] = random.randint(1000, 100000)
            total_value = total_value + sec_row['value']
            security_list.append(sec_row)

        # Now, open the file in append mode ('a') to add the new rows
        with open(fnm, 'a', newline='', encoding='utf-8') as csvfile:
            fieldnames = sec.keys()
            csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            csv_writer.writerows(security_list)

        if showLog:
            eTime = time.time()
            dTime = eTime - sTime
            print("Done in ", dTime, " seconds! Dataset file is saved in ", fnm)
    return n_samples, 0

#TODO double check the source and the logic 
def gen_number_of_liabilities(applicant_id, fnm, minLibItems=0, maxLibItems=5, showLog=0):
    # Statistics Source:
    # Eurostat on household financial liabilities: https://ec.europa.eu/eurostat/statistics-explained/index.php/Households_-_statistics_on_financial_assets_and_liabilities
    # SCHUFA on consumer loans in Germany: https://www.schufa.de/en/newsroom/press-releases/many-germans-loans/

    # list of dicts (name: str, value: float, liability_type {mortgage, consumer_loan, other})
    
    # 59% of households have liabilities.
    # This weighted choice determines if the applicant has any liabilities.
    has_liabilities = random.choices([True, False], weights=[0.59, 0.41], k=1)[0]
    n_samples = random.randint(minLibItems, maxLibItems)    if has_liabilities else 0 
    total_value = 0

    if n_samples > 0:
        if showLog:
            sTime = time.time()
            print("Start generation for ", n_samples, " rows")

        lib = dict([
            ('id', None),
            ('applicant_id', None),
            ('name', None),
            ('value', None),
            ('liability_type', None),
        ])

        # Check if the file exists or if it's a new run (applicant_id=1) to create/overwrite the header.
        file_exists = os.path.isfile(fnm)
        if not file_exists or applicant_id == 1:
            with open(fnm, 'w', newline='', encoding='utf-8') as csvfile:
                csv_writer = csv.writer(csvfile)
                csv_writer.writerow(lib.keys())
            if showLog:
                print(f"Created a new file and header at '{fnm}'")

        # Define liability types and weights based on statistics
        liability_types = ["mortgage_loan", "consumer_loan", "other_loans", "other_liabilities"]
        # Mortgages dominate household liabilities
        liability_types_weights = [0.75, 0.15, 0.08, 0.02]

        # Define specific liability names and their weights
        liab_names_mortgage = ["Residential Mortgage", "Home Equity Loan", "Renovation Loan"]
        liab_weights_mortgage = [0.6, 0.2, 0.2]

        liab_names_consumer = ["Car Loan", "Installment Loan", "Personal Loan"]
        liab_weights_consumer = [0.4, 0.4, 0.2]

        liab_names_other_loans = ["Credit Card Debt", "Overdraft", "Student Loan"]
        liab_weights_other_loans = [0.5, 0.3, 0.2]

        liab_names_other_liab = ["Accounts Payable", "Utilities Bill"]
        liab_weights_other_liab = [0.5, 0.5]

        if showLog:
            print("Start liabilities list generation for ", n_samples, " rows")

        liabilities_list = []
        for id in range(n_samples):
            lib_row = lib.copy()
            lib_row['id'] = id + 1
            lib_row['applicant_id'] = applicant_id

            # Choose a liability type based on weights
            liab_type = random.choices(liability_types, liability_types_weights, k=1)[0]
            lib_row['liability_type'] = liab_type

            # Choose a specific name and value based on the selected type
            if liab_type == "mortgage_loan":
                lib_row['name'] = random.choices(liab_names_mortgage, liab_weights_mortgage, k=1)[0]
                lib_row['value'] = random.randint(100000, 800000)
            elif liab_type == "consumer_loan":
                lib_row['name'] = random.choices(liab_names_consumer, liab_weights_consumer, k=1)[0]
                # A mix of smaller and larger consumer loans
                lib_row['value'] = random.randint(500, 50000)
            elif liab_type == "other_loans":
                lib_row['name'] = random.choices(liab_names_other_loans, liab_weights_other_loans, k=1)[0]
                lib_row['value'] = random.randint(500, 5000)
            else: # Other liabilities
                lib_row['name'] = random.choices(liab_names_other_liab, liab_weights_other_liab, k=1)[0]
                lib_row['value'] = random.randint(100, 1000)

            total_value = total_value + lib_row['value']
            liabilities_list.append(lib_row)

        # Write all generated rows to the CSV file in append mode
        with open(fnm, 'a', newline='', encoding='utf-8') as csvfile:
            fieldnames = lib.keys()
            csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            csv_writer.writerows(liabilities_list)

        if showLog:
            eTime = time.time()
            dTime = eTime - sTime
            print("Done in ", dTime, " seconds! Dataset file is saved in ", fnm)

    return n_samples, total_value


def gen_schufa_data(applicant_id, fnm, atts, showLog=0):
    #TODO: add stats and other debt factoes
    schufa_score = 0 
    schufa_data= dict([
     ('id'           , applicant_id), 
     ('name'         , atts['name']), 
     ('surname'      , atts['surname']), 
     ('birthname'    , atts['birth_name']), 
     ('gender'       , atts['gender']), 
     ('birthdate'    , atts['birthdate']), 
     ('birthplace'   , atts['birthplace']), 
     ('street'       , atts['street']), 
     ('housenumber'  , atts['housenumber']), 
     ('city'         , atts['city']), 
     ('zip_code'     , atts['zip_code']),   #“01001” – “95999”
     ('basis_score'  , schufa_score),   # 0.00%-100.00%, The actual SCHUFA score is an integer up to 999. 
    ])

    # Check if the file exists or if it's a new run (applicant_id=1) to create/overwrite the header.
    file_exists = os.path.isfile(fnm)
    if not file_exists or applicant_id == 1:
       with open(fnm, 'w', newline='', encoding='utf-8') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(schufa_data.keys())
    
    
    # most people have a good credit score.
    basis_score = random.uniform(70.0, 99.0)

    # 1. Age and credit history stability (older is sometimes better).
    try:
        birth_year =  atts['birthdate'].year
        age = current_year - birth_year
        if age > 40:
            # Add a small bonus for a long history of financial stability
            basis_score += random.uniform(0.5, 1.5)
        elif age < 25:
            # Young age might mean less credit history, so a slight penalty
            basis_score -= random.uniform(0.9, 1.0)
    except (ValueError, TypeError):
        # Handle cases where birthdate is missing or in the wrong format
        print("error related to schufa and age")
        return -1
    
    # 2. Geographic location. SCHUFA considers payment behavior in a person's neighborhood.
    # TODO: get a list 
    zip_code = atts['zip_code']
    if zip_code.startswith('10'): # e.g., a penalty for inner-city Berlin
        basis_score -= random.uniform(0.9, 1.0)
    elif zip_code.startswith('80'): # e.g., a bonus for Munich
        basis_score += random.uniform(0.5, 1.0)

    # Ensure the score stays within the valid range (0.00% to 100.00%)
    schufa_score = round(max(0.0, min(100.0, basis_score)),0)
    schufa_data['basis_score'] = schufa_score
    # TODO: improve this part
    final_risk_score = 5 - int((schufa_score/100)*5) # for total risk calculation


    # Write all generated rows to the CSV file in append mode
    with open(fnm, 'a', newline='', encoding='utf-8') as csvfile:
            fieldnames = schufa_data.keys()
            csv_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            csv_writer.writerow(schufa_data)

    return final_risk_score

def gen_risk(atts, securities_value, liabilities_value, risk_car, risk_house, risk_schufa, risk_threshold=2):
    
    # Computes a loan risk score based on an applicant data 

    risk_score = 0
    
    # 1. Income and expenses analysis
    total_income = atts['income_work'] + atts['income_rent'] + atts['income_pension'] + atts['income_capital'] + atts['income_other']
    total_expenses = atts['expenses_cost_of_living'] + atts['expenses_loans_other'] + atts['expenses_rent'] + atts['expenses_car'] + atts['expenses_other']

    net_income = total_income - total_expenses
    income_to_expenses_ratio = total_expenses / total_income if total_income != 0 else -1
    
    if income_to_expenses_ratio > 0.25:
       risk_score += 4  # High expenses relative to income
    else:
        risk_score += 0  # Low expenses

    # No income, high risk
    risk_score += 5 if net_income < 0 else risk_score

    # 2. Employment stability
    job_type = atts['job_type']
    if job_type in ['unemployed', 'self_employed', 'pensionaire', 'other']:
        risk_score += 3  # Higher risk due to unstable or low income
    elif atts['fixed_term_employment']:
        risk_score += 2  # Fixed-term contract is riskier
    elif job_type in ['employee', 'civil_servant', 'soldier']:
        risk_score += -1  # Stable job, low risk

    # 3. Debt-to-Asset ratio
    debt_to_asset_ratio = liabilities_value / securities_value if securities_value != 0 else -1     

    if debt_to_asset_ratio > 1:
        risk_score += 4 # Liabilities exceed assets
    elif debt_to_asset_ratio > 0.5:
        risk_score += 2 # High debt relative to assets

    # 4. Debt proceedings
    if atts['debt_proceedings']:
        risk_score += 2  # A clear indicator of high risk
        
    # 5. Car risk score integration
    risk_score += risk_car

    # 5. House risk score integration
    risk_score += risk_house

    # 6. Schufa risk score integration
    risk_score += risk_schufa

    # Final risk determination
    risk = 'High' if risk_score >= risk_threshold else 'Low'
    return risk
        
if __name__ == "__main__":
     pass


