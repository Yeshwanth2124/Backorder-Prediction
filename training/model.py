import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

# Define paths
DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'Kaggle_Test_Dataset_v2.csv')
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')

def train_model():
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found at {DATA_PATH}")
        
    # Read CSV, handle mixed types if any
    df = pd.read_csv(DATA_PATH)
    
    print("Preprocessing data...")
    
    # 1. Drop useless columns
    if 'sku' in df.columns:
        df = df.drop('sku', axis=1)
        
    # 2. Handle missing values
    # Drop rows where target is missing (last row often empty in this dataset)
    df = df.dropna(subset=['went_on_backorder'])
    
    # Fill numeric NaNs with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    imputer = SimpleImputer(strategy='median')
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    # 3. Handle Categorical / Binary columns
    # Columns likely to be Yes/No
    bin_cols = ['potential_issue', 'deck_risk', 'oe_constraint', 'ppap_risk', 
                'stop_auto_buy', 'rev_stop', 'went_on_backorder']
    
    for col in bin_cols:
        if col in df.columns:
            # Map Yes/No to 1/0
            df[col] = df[col].map({'Yes': 1, 'No': 0})
            # If mapping failed (already numeric or other string), fill NaNs
            df[col] = df[col].fillna(0).astype(int)

    # 4. Feature Encoding (Product Type usually needs encoding if present)
    # The original script had 'product' column logic, but standard kaggle dataset might differ.
    # We will encode any remaining object columns.
    le = LabelEncoder()
    object_cols = df.select_dtypes(include=['object']).columns
    for col in object_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    print("Splitting data...")
    X = df.drop('went_on_backorder', axis=1)
    y = df['went_on_backorder']
    
    # Start with a smaller sample for speed if dataset is huge, otherwise full
    # For robust training use full, but let's ensure we handle class imbalance if possible
    # Given we are fixing the pipeline, simple split is fine.
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest...")
    # Using a simpler config for reliability first
    clf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    print("Score:", clf.score(X_test, y_test))
    
    print(f"Saving model to {MODEL_PATH}...")
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(clf, f)
        
    print("Done.")

if __name__ == "__main__":
    train_model()
