"""
Data Cleaning Module for Titanic Dataset
Handles missing values, outliers, and data consistency
"""

import pandas as pd
import numpy as np
import os

def load_data(filepath):
    """Load Titanic dataset"""
    return pd.read_csv(filepath)

def extract_title(df):
    """Extract title from Name column"""
    df['Title'] = df['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    
    title_mapping = {
        'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master',
        'Dr': 'Rare', 'Rev': 'Rare', 'Col': 'Rare', 'Major': 'Rare',
        'Mlle': 'Miss', 'Mme': 'Mrs', 'Ms': 'Miss', 'Lady': 'Rare',
        'Countess': 'Rare', 'Sir': 'Rare', 'Jonkheer': 'Rare', 'Don': 'Rare'
    }
    df['Title'] = df['Title'].map(title_mapping)
    return df

def handle_missing_age(df):
    """Impute missing Age values using median by title"""
    # Create missing indicator
    df['Age_Missing'] = df['Age'].isnull().astype(int)
    
    # Impute by title median
    age_by_title = df.groupby('Title')['Age'].median()
    for title in age_by_title.index:
        mask = (df['Title'] == title) & (df['Age'].isnull())
        df.loc[mask, 'Age'] = age_by_title[title]
    
    return df

def handle_missing_embarked(df):
    """Fill missing Embarked with mode"""
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    return df

def extract_deck(df):
    """Extract Deck from Cabin and create missing indicator"""
    df['Deck'] = df['Cabin'].str[0].fillna('Unknown')
    df['Cabin_Missing'] = df['Cabin'].isnull().astype(int)
    return df

def cap_outliers(df, column, upper_percentile=99):
    """Cap outliers at specified percentile"""
    upper = df[column].quantile(upper_percentile/100)
    df[column] = df[column].clip(lower=None, upper=upper)
    return df

def clean_data(df):
    """Main cleaning function"""
    # Make a copy
    df_clean = df.copy()
    
    # Extract title first (needed for age imputation)
    df_clean = extract_title(df_clean)
    
    # Handle missing values
    df_clean = handle_missing_age(df_clean)
    df_clean = handle_missing_embarked(df_clean)
    df_clean = extract_deck(df_clean)
    
    # Cap outliers
    df_clean = cap_outliers(df_clean, 'Fare', upper_percentile=99)
    
    # Drop unnecessary columns
    if 'Cabin' in df_clean.columns:
        df_clean = df_clean.drop(['Cabin', 'Name'], axis=1)
    else:
        df_clean = df_clean.drop(['Name'], axis=1)
    
    return df_clean

if __name__ == "__main__":
    # Get the absolute path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, 'data', 'train.csv')
    
    # Check if file exists
    if os.path.exists(data_path):
        print(f"Loading data from: {data_path}")
        train_df = pd.read_csv(data_path)
        print(f"Data loaded successfully. Shape: {train_df.shape}")
        
        # Clean the data
        cleaned_df = clean_data(train_df)
        
        # Save cleaned data
        output_path = os.path.join(project_dir, 'data', 'train_cleaned.csv')
        cleaned_df.to_csv(output_path, index=False)
        print(f"Cleaned data saved to: {output_path}")
        print(f"Cleaned shape: {cleaned_df.shape}")
    else:
        print(f"Error: File not found at {data_path}")
        print("Make sure train.csv is in the data folder")