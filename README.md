# Synthetic Banking Data for Open Research

Research in fields such as artificial intelligence (AI), big data, data privacy, and financing lack of a public realistic, high-quality banking data. The available existing datasets are often outdated, limited in size, and low in dimensionality.
Furthermore, current open-source data generation tools are often inaccurate and cannot replicate the complex, high-dimensional nature of real financial information or the secrecy surrounding loan decision-making algorithms.This scarcity of robust data hinders the development and validation of new methods in data-driven research.

This repository contains a Python framework for generating large-scale, privacy-preserving synthetic banking loan datasets using official aggregated statistics — without requiring any real banking microdata.


### To run
```bash python
code/ python pe2e_synth_generate.py
```


The framework reconstructs realistic demographic, financial, and asset-related structures based entirely on publicly available statistical sources.

The tool generates a synthetic dataset containing 100,000 applicants (scalable) representing the German population, including:

- Demographic attributes  
- Income structure  
- Liabilities  
- Securities  
- Real estate  
- Vehicle ownership  
- Credit risk indicators  

The synthetic data closely follow official German statistics (e.g., Destatis, Bundesagentur für Arbeit, Kraftfahrt-Bundesamt) while ensuring full privacy-by-design compliance.

---

## Features

- No need for real banking datasets (only official aggregated statistics are required)
- Fully privacy-preserving (no individual-level microdata used)
- Generates 100,000+ applicants in seconds
- Multi-relational dataset structure
- Configuration-driven generation (JSON-based statistical backbone)
- Supports conditional and age-dependent modeling
- Distribution-aware evaluation (Relative Error, TVD, quantiles)
- Multi-run stability validation
- Easy to extend by modifying configuration files

---

## Dataset Structure

The generated dataset follows a relational multi-table design:

- **Applicants** – Core demographic and financial attributes  
- **Liabilities** – One-to-many debt relationships  
- **Securities** – One-to-many financial asset records  
- **Real Estate** – Property ownership and housing loans  
- **Vehicles** – Vehicle ownership and financing  
- **Risk Indicators** – Credit risk proxy variables  

Referential integrity is preserved using synthetic identifiers.

---
## Generated Dataset
The dataset can be found in the results/ folder.
These generated tables represent a multi-relational synthetic dataset containing demographic, financial, and asset-related information.

The dataset size is scalable. By modifying the configuration parameters in synth_config.json, users can generate datasets with different numbers of applicants.

The default configuration generates: n = 100000 applicants, but larger or smaller datasets can easily be produced by adjusting the generation parameters.

## Methodological Approach

The framework follows a **statistics-driven and rule-based generation strategy**:

### 1. Statistics-Driven Modeling
Official aggregated statistics are transformed into:

- Categorical probability distributions  
- Lognormal income models  
- Truncated normal distributions  
- Age-dependent employment probabilities  
- Asset ownership distributions  

### 2. Rule-Based Dependency Encoding
The generator enforces realistic structural constraints:

- Age–employment consistency  
- Pension income restricted to retirement age  
- Income–expense proportionality  
- Debt-to-asset plausibility checks  
- Loan-term constraints  

---

## Privacy Design

This framework strictly follows privacy-by-design principles:

- No real customer data is used  
- No individual-level records are reconstructed  
- No model is trained on confidential banking data  
- All inputs originate from publicly available aggregated statistics  

The generated dataset is suitable for open research, benchmarking, and reproducible financial AI experimentation.

---

## Intended Use Cases

- Credit risk model benchmarking  
- Financial AI research  
- Fairness analysis in lending  
- Synthetic data evaluation research  
- Reproducible academic studies  

---

## Contribution
- An open-source framework that can be used to reproduce the banking dataset or generate similar datasets for different applications. 
- The primary contribution is the dataset itself, which is designed to be flexible in size and to provide a rich set of realistic attributes. 

## Repository Structure
```
synthetic-banking-data-open-research/
│
├── code/
│   ├── pe2e_synth_generate.py        # Main dataset generation script
│   ├── pe2e_synth_evaluate.py        # Evaluation pipeline
│   ├── pe2e_synth_preprocess.py      # Preprocessing module
│   ├── pe2e_synth_utils.py           # Core utilities
│   ├── pe2e_synth_utils_car.py       # Vehicle modeling logic
│   ├── pe2e_synth_utils_house.py     # Real estate modeling logic
│   ├── osm_address_pool.py           # Address generation (OSM-based)
│   ├── wikidata_all_name_pools.py    # Multinational name pools
│   ├── wikidata_country_list.py      # Country mapping utilities
│   │
│   ├── synth_config.json             # Main configuration file
│   ├── german_banking_statistics.json
│   ├── city_population_weights_destatis.json
│   ├── car_data_de.json
│   ├── requirements.txt
│   │
│   ├── data/
│   │   ├── models/
│   │   │   ├── csv/                  # Model feature definitions (CSV)
│   │   │   ├── xlsx/                 # Model feature definitions (Excel)
│   │   │   └── validation/           # Validation artifacts
│   │   │
│   │   ├── synthetic/                # Generated synthetic datasets
│   │   ├── evaluation/               # Evaluation outputs
│   │   └── processed/                # Processed intermediate data
│   │
│   └── statistics_code/
│       ├── csv/                      # Official statistical reference data
│       ├── plots/                    # Statistical visualization scripts
│       ├── income_employee.py
│       ├── income_self_employed.py
│       ├── monthly_income.py
│       ├── yearly_gross_income.py
│       ├── employment_status.py
│       ├── age_gender.py
│       ├── marital_status_distribution.py
│       └── ...
│
├── data/
│   ├── name_pools_lang/
│   ├── wikidata_countries_iso2.json
│   └── osm_address_pool_de.json
│
├── results/                          # Final synthetic dataset (100k applicants)
│   ├── banking_synth_100000.csv
│   ├── cars_synth_100000.csv
│   ├── house_synth_100000.csv
│   ├── liabilities_synth_100000.csv
│   ├── schufa_synth_100000.csv
│   └── securities_synth_100000.csv
│
├── cache/                            # OSM API cache (not version controlled)
│
├── README.md
└── LICENSE
```






