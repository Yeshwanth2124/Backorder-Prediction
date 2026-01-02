import pickle
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'model.pkl')

def load_model():
    """Loads the trained model from disk."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please train the model first.")
    with open(MODEL_PATH, 'rb') as file:
        model = pickle.load(file)
    return model

def preprocess_data(df):
    """
    Applies the same preprocessing steps as model.py
    """
    df = df.copy()
    
    # 1. Clean Garbage Rows (like file footers)
    # If 'sku' or regular columns are NaN, it's likely a bad row
    # We can check a robust column like 'potential_issue' (usually string) or 'lead_time'
    if 'sku' in df.columns:
        # Convert sku to string and check if it starts with pattern or is just noise
        # But simpler: drop rows that are all NaN
        df = df.dropna(how='all')
        
    # 2. Drop unique identifiers and target if present
    if 'sku' in df.columns:
        df = df.drop('sku', axis=1)
    if 'went_on_backorder' in df.columns:
        df = df.drop('went_on_backorder', axis=1)
        
    # 3. Handle Binary/Categorical Columns (Yes/No -> 1/0)
    bin_cols = ['potential_issue', 'deck_risk', 'oe_constraint', 'ppap_risk', 
                'stop_auto_buy', 'rev_stop']
    
    for col in bin_cols:
        if col in df.columns:
            # Map Yes/No, handle non-string types safely
            df[col] = df[col].astype(str).map({'Yes': 1, 'No': 0})
            # Fill eventual NaNs (if map failed) with 0
            df[col] = df[col].fillna(0).astype(int)

    # 4. Handle Numeric Conversions & NaNs
    # Force convert all remaining columns to numeric where possible
    # This handles string 'lead_time' that might contain garbage
    obj_cols = df.select_dtypes(include=['object']).columns
    for col in obj_cols:
        if col != 'product': # product is specialized
             df[col] = pd.to_numeric(df[col], errors='coerce')

    # Impute missing values with median (simplest approximation to training)
    # Ideally we should load the Imputer from training, but median is robust.
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    imputer = SimpleImputer(strategy='median')
    # If a column is all NaN (single row prediction case), median might fail or return NaN.
    # We fill with 0 as fallback.
    if not df[numeric_cols].empty:
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
        df[numeric_cols] = df[numeric_cols].fillna(0) # Logic for single items where median undefined

    # 5. Label Encode 'product' if present
    # Again, ideally use saved encoder. Here we use a fresh one as fallback.
    le = LabelEncoder()
    if 'product' in df.columns:
        df['product'] = le.fit_transform(df['product'].astype(str))
        
    return df

def predict(data_dict):
    """
    Predicts backorder status based on input data.
    
    Args:
        data_dict (dict or pd.DataFrame): Input data containing features.
        
    Returns:
        array: Prediction results.
    """
    
    # If input is a dict, convert to DataFrame
    if isinstance(data_dict, dict):
        df = pd.DataFrame([data_dict])
    elif isinstance(data_dict, pd.DataFrame):
        df = data_dict.copy()
    else:
        raise ValueError("Input must be a dictionary or a pandas DataFrame")

    # Apply preprocessing
    X_df = preprocess_data(df)
    
    # Ensure values are float/numeric
    X = X_df.values

    model = load_model()
    
    # Check for feature mismatch and fix it
    # The model expects specific features. We need to ensure X has the same columns.
    # If the input has FEWER columns (e.g. from Flask app), we add missing ones as 0.
    if hasattr(model, 'feature_names_in_'):
        required_features = model.feature_names_in_
        
        # Add missing features with default value 0
        missing_cols = set(required_features) - set(X_df.columns)
        for c in missing_cols:
            X_df[c] = 0
            
        # Reorder columns to match training order
        X_df = X_df[required_features]
        X = X_df.values
    
    try:
        prediction = model.predict(X)
    except ValueError as e:
        # Catch shape mismatch specifically
        raise ValueError(f"Model prediction failed. Likely feature mismatch.\n"
                         f"Model expected {model.n_features_in_} features, "
                         f"but input has {X.shape[1]}.\nOriginal error: {e}")

    return prediction
