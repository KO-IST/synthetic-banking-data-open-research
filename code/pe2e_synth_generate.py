# -*- coding: utf-8 -*-

import os,  time, datetime
from datetime import date
import csv
import random
from faker import Faker
from pe2e_synth_utils import (gen_gender, gen_date_of_birth, gen_is_pensioneer, gen_marital_status, gen_names, gen_place_of_birth,
                              gen_income_from_employment, gen_income_from_pension, gen_income_source, gen_employer, 
                              gen_job, gen_employer, gen_employer, gen_job, gen_job_dates, gen_address,gen_citizenship, 
                              gen_tax_id, gen_n_cars, gen_income_from_rent, gen_income_from_capital_gains, gen_expenses_for_rent,
                              gen_expenses_cost_of_living,gen_expenses_loans,gen_expenses_cars,gen_debt_proceedings,gen_risk,
                              gen_number_of_securities, gen_number_of_liabilities,gen_schufa_data)

from pe2e_synth_utils_car import gen_applicant_car_data
from pe2e_synth_utils_house import gen_applicant_house_data

# TODOS:
#  - Add missing attributes
#  - Review stats
#  - Optimize
#  
#  - Add missing datasets
#  - Preprocess data


# List of attributes
atts = dict([
     ('id'                       , None), # 0
     ('name'                     , None), # 1     
     ('surname'                  , None), # 2     
     ('birth_name'               , None), # 3     
     ('gender'                   , None), # 4     
     ('birthdate'                , None), # 5     
     ('birthplace'               , None), # 6     
     ('street'                   , None), # 7     
     ('housenumber'              , None), # 8     
     ('city'                     , None), # 9     
     ('zip_code'                 , None), # 10     
     ('country'                  , None), # 11     
     ('citizenship'              , None), # 12     
     ('tax_id'                   , None), # 13     
     ('job_type'                 , None), # 14     
     ('job'                      , None), # 15     
     ('employer'                 , None), # 16     
     ('employed_since'           , None), # 17     
     ('fixed_term_employment'    , None), # 18     
     ('fixed_term_employment_to' , None), # 19     
     ('probationary_period_end'  , None), # 20     
     ('marital_status'           , None), # 21     
     ('marital_property_regime'  , None), # 22     
     ('married_since'            , None), # 23     
     ('n_cars'                   , None), # 24     
     ('income_currency'          , None), # 25     
     ('income_work'              , None), # 26     
     ('income_rent'              , None), # 27     
     ('income_pension'           , None), # 28     
     ('income_capital'           , None), # 29     
     ('income_other'             , None), # 30     
     ('expenses_cost_of_living'  , None), # 31     
     ('expenses_loans_other'     , None), # 32     
     ('expenses_rent'            , None), # 33     
     ('expenses_car'             , None), # 34     
     ('expenses_other'           , None), # 35     
     ('debt_proceedings'         , None), # 36     
     ('securities'               , None), # 37     
     ('liabilities'              , None), # 38     
     ('risk'                     , "High"), # 39     
     ])
 
def main(fake, n_samples, atts,  fnms):
    fnm             = fnms[0]
    securities_fnm  = fnms[1]
    liabilities_fnm = fnms[2]
    cars_loan_fnm   = fnms[3]
    house_loan_fnm  = fnms[4]
    schufa_fnm      = fnms[5]

    today = date.today()
    current_year = today.year
    age_pension = datetime.timedelta(days=23506) #Average retirement age of 64.4 years
    sTime = time.time()


    with open(fnm, 'w', newline='',encoding='utf-8') as csvfile:
            csv_writer = csv.writer(csvfile)
            csv_writer.writerow(atts.keys())
    print(f"Created '{fnm}'")

    print("Start generation for ",n_samples, " rows")
    for id in range(n_samples):
        atts['id']                       = id+1     
        atts['gender']                   = gen_gender()
        atts['birthdate']                = gen_date_of_birth(fake) 
        marital_data                     = gen_marital_status(atts['birthdate'],fake )
        atts['marital_status']           = marital_data[0] 
        atts['married_since']            = marital_data[1] 
        atts['marital_property_regime']  = marital_data[2] 
        names                            = gen_names(atts['gender'], atts['marital_status'], fake)
        atts['name']                     = names[0]
        atts['surname']                  = names[1]
        atts['birth_name']               = names[2]
        atts['citizenship']              = gen_citizenship(fake) 
        atts['birthplace']               = gen_place_of_birth(atts['citizenship'] , fake)     
        address                          = gen_address(fake)
        atts['street']                   = address[0]     
        atts['housenumber']              = address[1]     
        atts['city']                     = address[3]     
        atts['zip_code']                 = address[2]     
        atts['country']                  = "Deutschland" # assumin all in Germany
        atts['tax_id']                   = gen_tax_id()     
        is_pensioneer                    = gen_is_pensioneer(atts['birthdate'])
        atts['job']                      = gen_job(is_pensioneer, fake)
        atts['job_type']                 = gen_income_source(atts['job'])
        atts['employer']                 = gen_employer(atts['job'] ,fake)     
        job_Dates                        = gen_job_dates(atts['job'],atts['birthdate'], fake)
        atts['employed_since']           = job_Dates[0]     
        atts['fixed_term_employment']    = job_Dates[1]     
        atts['fixed_term_employment_to'] = job_Dates[2]  
        # probation_interval               = job_Dates[3]   # not included
        atts['probationary_period_end']  = job_Dates[4] 
        atts['n_cars']                   = gen_n_cars(fake)     
        atts['income_currency']          = 0 # TODO          
        atts['income_work']              = gen_income_from_employment(atts['job'] ,fake)       
        atts['income_rent']              = gen_income_from_rent(fake)     
        atts['income_pension']           = gen_income_from_pension(is_pensioneer,fake)     
        atts['income_capital']           = gen_income_from_capital_gains(fake)
        atts['income_other']             = 0 # TODO          
        total_income                     = atts['income_currency'] + atts['income_work']  + atts['income_rent']  + atts['income_pension']  + atts['income_capital']  + atts['income_other']
        atts['expenses_cost_of_living']  = gen_expenses_cost_of_living(total_income, fake)     
        atts['expenses_loans_other']     = gen_expenses_loans()     
        atts['expenses_rent']            = gen_expenses_for_rent(fake)      
        atts['expenses_car']             = gen_expenses_cars(atts['n_cars'])     
        atts['expenses_other']           = 0    
        atts['debt_proceedings']         = gen_debt_proceedings(fake)    
        n_securities, securities_value   = gen_number_of_securities( id+1, securities_fnm,  0, 10)
        atts['securities']               = n_securities
        n_liabilities, liabilities_value = gen_number_of_liabilities(id+1, liabilities_fnm, 0,  5) 
        atts['liabilities']              = n_liabilities        
        risk_car   = 0
        risk_house = 0 
        loan_types = ["house", "car", "others", "both"]
        #Source: Bankenfachverband (German Banking Federation) and Deutsche Bundesbank reports for 2024.
        # Weights are normalized for clarity, reflecting approximate proportions of new loan business.
        loan_types_weights = [0.65, 0.20, 0.14, 0.01]
        loan_type = random.choices(loan_types, loan_types_weights, k=1)[0]
        if (loan_type == "car") or (loan_type == "both"):
           risk_car                         = gen_applicant_car_data(id+1, cars_loan_fnm) 
        elif (loan_type == "house") or (loan_type == "both"):
           risk_house                       = gen_applicant_house_data(id+1, house_loan_fnm) 

        schufa_score                        = gen_schufa_data(id+1, schufa_fnm, atts, showLog=0)
 
        atts['risk']                      = gen_risk(atts, securities_value, liabilities_value, risk_car,risk_house, schufa_score, risk_threshold=1)       

        with open(fnm, 'a', newline='',encoding='utf-8') as csvfile:
             csv_writer = csv.writer(csvfile)
             csv_writer.writerow(atts.values())

    eTime = time.time()
    dTime = eTime - sTime
    print("Done in ",dTime," seconds! Datset file is saved in ",fnm)
     
# --- Example Usage ---
if __name__ == "__main__":
    print("=========================================")
    print("       Synthetic Data Generation              ")
    print("=========================================")
    fake = Faker('de_DE')     
    n_samples = 100000
    dataPath = "data/synthetic/"
    
    fnms = [] 
    for x in ["","securities_","liabilities_","cars_","house_","schufa_"]:
        fnm             = dataPath + "banking_synth_dataset_"+x+str(n_samples)+".csv"
        try:
           os.remove(fnm)
        except FileNotFoundError:
           print(f"File '{fnm}' does not exist., a new one will be created!")
        fnms.append(fnm)

    main(fake, n_samples, atts,  fnms)        