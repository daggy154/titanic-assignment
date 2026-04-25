"""
Feature Engineering Module for Titanic Dataset
Creates derived features and handles transformations
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def create_family_features(df):
    """Create FamilySize and IsAlone features"""
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    return df

def create_age_groups(df):
    """Create age group categories"""
    def age_group(age):
        if age < 13:
            return 'Child'
        elif age < 20:
            return 'Teen'
        elif age < 60:
            return 'Adult'
        else:
            return 'Senior'
    
    df['AgeGroup'] = df['Age'].apply(age_group)
    return df

def create_fare_features(df):
    """Create Fare per person feature"""
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']
    return df

def create_interaction_features(df):
    """Create interaction features"""
    df['Pclass_Fare'] = df['Pclass'] * df['Fare']
    
    # Age-Title interaction
    if 'Title' in df.columns:
        title_weights = {'Mr': 1, 'Miss': 2, 'Mrs': 3, 'Master': 4, 'Rare': 5}
        df['Title_Weight'] = df['Title'].map(title_weights).fillna(3)  # Default to 3
        df['Age_Title'] = df['Age'] * df['Title_Weight']
    
    return df

def encode_categorical(df):
    """One-hot encode categorical features"""
    # Only encode columns that exist
    categorical_cols = ['Sex', 'Embarked', 'Title', 'Deck', 'AgeGroup']
    existing_categorical = [col for col in categorical_cols if col in df.columns]
    
    if existing_categorical:
        # One-hot encode
        df_encoded = pd.get_dummies(df, columns=existing_categorical, drop_first=False)
    else:
        df_encoded = df.copy()
    
    return df_encoded

def transform_features(df):
    """Apply log transform and standardization"""
    # Log transform skewed features (only numeric columns)
    skewed_features = ['Fare', 'FarePerPerson', 'Pclass_Fare']
    for feature in skewed_features:
        if feature in df.columns and pd.api.types.is_numeric_dtype(df[feature]):
            # Add small constant to avoid log(0)
            df[f'{feature}_log'] = np.log1p(df[feature])
    
    # Standardize numerical features
    numerical_features = ['Age', 'Fare_log', 'FamilySize', 'FarePerPerson_log', 
                          'Pclass_Fare_log', 'Age_Title']
    
    # Only standardize if all features exist and are numeric
    existing_features = []
    for f in numerical_features:
        if f in df.columns and pd.api.types.is_numeric_dtype(df[f]):
            existing_features.append(f)
    
    if existing_features:
        # Handle infinite or NaN values
        for feature in existing_features:
            df[feature] = df[feature].replace([np.inf, -np.inf], np.nan)
            df[feature] = df[feature].fillna(df[feature].median())
        
        scaler = StandardScaler()
        df[existing_features] = scaler.fit_transform(df[existing_features])
    
    return df

def drop_non_numeric_columns(df):
    """Drop any remaining non-numeric columns except PassengerId and Survived"""
    # Identify columns to keep
    keep_cols = ['PassengerId', 'Survived'] if 'Survived' in df.columns else ['PassengerId']
    
    # Select only numeric columns plus the ones we want to keep
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    keep_cols = [col for col in keep_cols if col in numeric_cols or col in df.columns]
    
    # Also keep any columns that start with encoded prefixes
    encoded_cols = [col for col in df.columns if any(prefix in col for prefix in 
                    ['Sex_', 'Embarked_', 'Title_', 'Deck_', 'AgeGroup_'])]
    
    final_cols = list(set(keep_cols + numeric_cols + encoded_cols))
    final_cols = [col for col in final_cols if col in df.columns]
    
    return df[final_cols]

def engineer_features(df):
    """Main feature engineering pipeline"""
    df_fe = df.copy()
    
    print("Creating family features...")
    df_fe = create_family_features(df_fe)
    
    print("Creating age groups...")
    df_fe = create_age_groups(df_fe)
    
    print("Creating fare features...")
    df_fe = create_fare_features(df_fe)
    
    print("Creating interaction features...")
    df_fe = create_interaction_features(df_fe)
    
    print("Encoding categorical variables...")
    df_fe = encode_categorical(df_fe)
    
    print("Applying transformations...")
    df_fe = transform_features(df_fe)
    
    print("Dropping non-numeric columns...")
    df_fe = drop_non_numeric_columns(df_fe)
    
    return df_fe

if __name__ == "__main__":
    # Get the absolute path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    cleaned_path = os.path.join(project_dir, 'data', 'train_cleaned.csv')
    
    # Check if cleaned file exists
    if os.path.exists(cleaned_path):
        print(f"Loading cleaned data from: {cleaned_path}")
        cleaned_df = pd.read_csv(cleaned_path)
        print(f"Data loaded successfully. Shape: {cleaned_df.shape}")
        print(f"Columns: {cleaned_df.columns.tolist()}")
        
        # Engineer features
        engineered_df = engineer_features(cleaned_df)
        
        # Save engineered data
        output_path = os.path.join(project_dir, 'data', 'train_engineered.csv')
        engineered_df.to_csv(output_path, index=False)
        print(f"Engineered data saved to: {output_path}")
        print(f"Engineered shape: {engineered_df.shape}")
        print(f"Engineered columns (first 20): {engineered_df.columns.tolist()[:20]}")
        print(f"All columns numeric: {engineered_df.select_dtypes(include=[np.number]).shape[1] == engineered_df.shape[1]}")
    else:
        print(f"Error: File not found at {cleaned_path}")
        print("First run data_cleaning.py to create train_cleaned.csv")