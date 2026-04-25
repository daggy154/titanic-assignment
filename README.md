# Titanic Survival Prediction - Feature Engineering & Analysis

## Project Overview
This project performs comprehensive data cleaning, feature engineering, and feature selection on the Titanic dataset to build an effective predictive model for passenger survival.

## Project Structure
C:\Users\HP\Documents\Titanic_Assignment
│   README.md
│   requirements.txt
│
├───.ipynb_checkpoints
│       README-checkpoint.md
│       Titanic_Feature_Engineering-checkpoint.ipynb
│       Untitled1-checkpoint.ipynb
│
├───data
│       test (1).csv
│       train (1).csv
│
├───notebooks
│   │   Titanic_Feature_Engineering.ipynb
│   │
│   └───.ipynb_checkpoints
│           Titanic_Feature_Engineering-checkpoint.ipynb
│
└───scripts
    │   data_cleaning.py
    │   feature_engineering.py
    │   feature_selection.py
    │
    └───.ipynb_checkpoints
            data_cleaning-checkpoint.py
            feature_engineering-checkpoint.py
            feature_selection-checkpoint.py


## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt

## Run Jupyter Notebook
jupyter notebook notebooks/Titanic_Feature_Engineering.ipynb

## Run scripts
cd scripts
python data_cleaning.py
python feature_engineering.py  
python feature_selection.py

## Approach
## Data Cleaning Decisions
Column	Missing %	Strategy	Justification
Cabin	77%	Extract Deck + Missing indicator	Too much missing for imputation, but first letter provides value
Age	20%	Impute by Title median	Different titles have different age distributions
Embarked	0.2%	Mode imputation ('S')	Only 2 missing values, negligible impact
Fare	0%	Cap at 99th percentile	Outliers exist but are real (rich passengers)

## Features Engineered
### Basic Derived Features
FamilySize = SibSp + Parch + 1 - Captures group survival dynamics
IsAlone = 1 if FamilySize == 1 - Solo travelers had lower survival
Title (Mr/Mrs/Miss/Master/Rare) - Extracted from Name, indicates social status
Deck (A-G/Unknown) - Extracted from Cabin, upper decks had better survival
AgeGroup (Child/Teen/Adult/Senior) - Different survival patterns by age

### Advanced Features
FarePerPerson = Fare / FamilySize - Actual individual spending
Pclass_Fare - Interaction of class and wealth
Age_Title - Age interaction with social title
### Transformations
Log transform: Fare, FarePerPerson, Pclass_Fare (reduced skewness from 4-5 to <1)
Standardization: All numerical features (mean=0, std=1)
### Encoding
One-hot encoding: Sex, Embarked, Title, Deck, AgeGroup
Ordinal encoding: Pclass (kept as 1,2,3)

## Key Findings
Gender Effect: Females had ~74% survival vs ~19% for males
Class Effect: 1st class (~63% survival) >> 3rd class (~24% survival)
Family Size: Size 2-4 had best survival (~50-60%), alone had worst (~30%)
Age Pattern: Children had highest survival (~55%), seniors lowest (~35%)
Deck Effect: Decks B, C, D (upper decks) had ~50-60% survival vs ~30% for unknown
Title Effect: Mrs/Miss had ~75-79% survival, Mr had ~16%