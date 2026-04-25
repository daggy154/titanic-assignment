"""
Feature Selection Module for Titanic Dataset
Selects most predictive features using multiple methods
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
import os

def convert_to_numeric(df):
    """Convert all columns to numeric, encoding categorical as needed"""
    df_numeric = df.copy()
    
    for col in df_numeric.columns:
        if col not in ['PassengerId', 'Survived']:  # Keep these as is
            if not pd.api.types.is_numeric_dtype(df_numeric[col]):
                # Try to convert to numeric, if fails, use label encoding
                try:
                    df_numeric[col] = pd.to_numeric(df_numeric[col])
                except (ValueError, TypeError):
                    # Label encode categorical columns
                    le = LabelEncoder()
                    df_numeric[col] = le.fit_transform(df_numeric[col].astype(str))
    
    return df_numeric

def correlation_analysis(X, y, threshold=0.8):
    """Identify features with high correlation to target"""
    # Ensure X is all numeric
    X_numeric = X.select_dtypes(include=[np.number])
    
    if X_numeric.shape[1] == 0:
        print("Warning: No numeric columns found for correlation analysis")
        return pd.Series(), []
    
    correlations = X_numeric.corrwith(y).sort_values(ascending=False)
    
    # Find highly correlated feature pairs
    corr_matrix = X_numeric.corr()
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                high_corr_pairs.append({
                    'feature1': corr_matrix.columns[i],
                    'feature2': corr_matrix.columns[j],
                    'correlation': corr_matrix.iloc[i, j]
                })
    
    return correlations, high_corr_pairs

def random_forest_importance(X, y, n_estimators=100):
    """Get feature importance using Random Forest"""
    # Convert any non-numeric columns
    X_numeric = X.select_dtypes(include=[np.number])
    
    if X_numeric.shape[1] == 0:
        raise ValueError("No numeric columns found for Random Forest")
    
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(X_numeric, y)
    
    importance_df = pd.DataFrame({
        'Feature': X_numeric.columns,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    return importance_df, rf

def mutual_information_selection(X, y):
    """Get mutual information scores"""
    X_numeric = X.select_dtypes(include=[np.number])
    
    if X_numeric.shape[1] == 0:
        raise ValueError("No numeric columns found for Mutual Information")
    
    mi_scores = mutual_info_classif(X_numeric, y, random_state=42)
    mi_df = pd.DataFrame({
        'Feature': X_numeric.columns,
        'MI_Score': mi_scores
    }).sort_values('MI_Score', ascending=False)
    
    return mi_df

def recursive_feature_elimination(X, y, n_features=15, step=2):
    """Perform RFE to select top features"""
    X_numeric = X.select_dtypes(include=[np.number])
    
    if X_numeric.shape[1] == 0:
        raise ValueError("No numeric columns found for RFE")
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    n_features = min(n_features, X_numeric.shape[1])
    rfe = RFE(estimator=rf, n_features_to_select=n_features, step=step)
    rfe.fit(X_numeric, y)
    
    selected_features = X_numeric.columns[rfe.support_]
    return selected_features, rfe

def select_final_features(X, y, importance_df, mi_df, n_features=15):
    """Select final features based on multiple criteria"""
    
    # Get top features from each method
    top_importance = set(importance_df.head(n_features)['Feature'].tolist())
    top_mi = set(mi_df.head(n_features)['Feature'].tolist())
    
    # Take intersection for most robust features
    robust_features = list(top_importance.intersection(top_mi))
    
    # If we don't have enough features, take from importance
    if len(robust_features) < 10:
        robust_features = list(top_importance)[:n_features]
    
    # Also include Pclass and Sex which are known strong predictors
    must_include = ['Pclass', 'Sex_female', 'Sex_male', 'Sex']
    for feat in must_include:
        if feat in X.columns and feat not in robust_features:
            robust_features.append(feat)
    
    # Ensure we only return features that exist
    robust_features = [f for f in robust_features if f in X.columns]
    
    return robust_features[:n_features]  # Limit to n_features

def evaluate_selected_features(X_selected, y):
    """Evaluate performance with selected features"""
    # Ensure all data is numeric
    X_selected_numeric = X_selected.select_dtypes(include=[np.number])
    
    if X_selected_numeric.shape[1] == 0:
        return 0.5, 0.0
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    cv_scores = cross_val_score(rf, X_selected_numeric, y, cv=5, scoring='accuracy')
    
    return cv_scores.mean(), cv_scores.std()

if __name__ == "__main__":
    # Get the absolute path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    engineered_path = os.path.join(project_dir, 'data', 'train_engineered.csv')
    
    # Check if engineered file exists
    if os.path.exists(engineered_path):
        print(f"Loading engineered data from: {engineered_path}")
        df = pd.read_csv(engineered_path)
        print(f"Data loaded successfully. Shape: {df.shape}")
        print(f"Data types: {df.dtypes.value_counts()}")
        
        # Separate features and target
        target = 'Survived'
        if target not in df.columns:
            print(f"Error: '{target}' column not found in the data")
            print(f"Available columns: {df.columns.tolist()[:10]}...")
        else:
            feature_cols = [col for col in df.columns if col != target]
            X = df[feature_cols]
            y = df[target]
            
            print(f"Initial features: {X.shape[1]}")
            print(f"Numeric features: {X.select_dtypes(include=[np.number]).shape[1]}")
            
            # Convert to numeric
            print("\nConverting all features to numeric...")
            X = convert_to_numeric(X)
            
            # Perform feature selection
            print("\nPerforming correlation analysis...")
            correlations, high_corr = correlation_analysis(X, y)
            if len(correlations) > 0:
                print(f"Top 5 correlations:\n{correlations.head()}")
            
            print("\nCalculating Random Forest importance...")
            importance_df, rf_model = random_forest_importance(X, y)
            print(f"Top 5 features by importance:\n{importance_df.head()}")
            
            print("\nCalculating Mutual Information...")
            mi_df = mutual_information_selection(X, y)
            print(f"Top 5 features by MI:\n{mi_df.head()}")
            
            print("\nPerforming RFE...")
            try:
                rfe_features, rfe_model = recursive_feature_elimination(X, y, n_features=15)
                print(f"RFE selected features: {list(rfe_features)}")
            except Exception as e:
                print(f"RFE failed: {e}")
                rfe_features = []
            
            # Select final features
            final_features = select_final_features(X, y, importance_df, mi_df)
            print(f"\nSelected {len(final_features)} features: {final_features}")
            
            # Evaluate
            X_selected = X[final_features]
            mean_acc, std_acc = evaluate_selected_features(X_selected, y)
            print(f"\nCross-validation Accuracy: {mean_acc:.4f} (+/- {std_acc:.4f})")
            
            # Save results
            output_path = os.path.join(project_dir, 'data', 'selected_features.txt')
            pd.Series(final_features).to_csv(output_path, index=False, header=False)
            print(f"\nSelected features saved to: {output_path}")
            
            # Save final dataset
            final_dataset = pd.concat([X_selected, y], axis=1)
            final_dataset_path = os.path.join(project_dir, 'data', 'train_final_features.csv')
            final_dataset.to_csv(final_dataset_path, index=False)
            print(f"Final feature dataset saved to: {final_dataset_path}")
    else:
        print(f"Error: File not found at {engineered_path}")
        print("First run feature_engineering.py to create train_engineered.csv")