import pandas as pd
import os
import re
import numpy as np
from sklearn.model_selection import train_test_split
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def clean_column_name(col):
    """Clean column names: lowercase, remove special chars, replace spaces"""
    col = str(col).strip().lower()
    col = re.sub(r'[^\w\s]', '', col)  # Remove special chars
    col = col.replace(' ', '_')
    col = col.replace('__', '_')  # Fix double underscores
    return col

def preprocess_extended_clinical_data(input_path, output_path):
    """✅ FIXED dtype error + handles duplicate columns"""
    print("🔄 Starting preprocessing...")
    
    # Load data
    df = pd.read_csv(input_path)
    print(f"📂 Loaded: {df.shape}")
    
    # Show original balance
    if 'label' in df.columns:
        print(f"Original balance: {df['label'].value_counts().to_dict()}")
    
    # ✅ Clean column names FIRST
    df.columns = [clean_column_name(col) for col in df.columns]
    print("Columns after cleaning:", df.columns.tolist())
    
    # ✅ DROP DUPLICATES FIRST (your data has duplicates like 'ast', 'lenticular...')
    df = df.loc[:,~df.columns.duplicated()]
    print(f"After dropping duplicates: {df.shape}")
    
    # ✅ FIXED: Use .dtypes instead of .dtype
    object_cols = df.select_dtypes(include=['object']).columns
    print(f"Object columns found: {len(object_cols)}")
    
    # Encode object columns
    for col in object_cols:  # ✅ FIXED: Use select_dtypes()
        unique_vals = df[col].nunique()
        if unique_vals <= 3:
            print(f"✓ Encoding binary: {col}")
            df[col] = df[col].astype(str).str.strip().str.lower()
            df[col] = df[col].replace({
                'yes': 1, 'y': 1, '1': 1, 'true': 1,
                'no': 0, 'n': 0, '0': 0, 'false': 0,
                'nan': 0, '-': 0, '': 0
            })
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
    
    # ✅ Rename columns
    rename_dict = {
        '24hour_urine_copper': 'urine_copper',
        'cp': 'ceruloplasmin', 
        'kf_ringesno': 'kf_ring',
        'k_f_ringesno': 'kf_ring',
        'kfring': 'kf_ring',
        'label': 'target'
    }
    df.rename(columns=rename_dict, inplace=True)
    
    # ✅ REQUIRED FEATURES for your Flask UI
    required_cols = ['age', 'urine_copper', 'ceruloplasmin', 'alt', 'ast', 'kf_ring', 'target']
    
    # Create missing columns with defaults
    for col in required_cols:
        if col not in df.columns:
            if col == 'target':
                df[col] = 0
            elif col == 'age':
                df[col] = 35
            elif col == 'urine_copper':
                df[col] = 25
            elif col == 'ceruloplasmin':
                df[col] = 0.3
            else:
                df[col] = 0
            print(f"✅ Created {col} with defaults")
    
    # Select only required columns
    df = df[required_cols]
    
    # Fill NaNs
    df.fillna({
        'age': 35, 'urine_copper': 25, 'ceruloplasmin': 0.3,
        'alt': 25, 'ast': 25, 'kf_ring': 0, 'target': 0
    }, inplace=True)
    
    # Ensure types
    df.iloc[:, :-1] = df.iloc[:, :-1].astype(float)
    df['target'] = df['target'].astype(int)
    
    print(f"Final balance: {df['target'].value_counts().to_dict()}")
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ SAVED: {output_path}")
    
    return df

def load_and_split_data(processed_path, test_size=0.2, random_state=42):
    """Load processed data and split"""
    df = pd.read_csv(processed_path)
    
    INPUT_FEATURES = ['age', 'urine_copper', 'ceruloplasmin', 'alt', 'ast', 'kf_ring']
    X = df[INPUT_FEATURES]
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"✅ Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train balance: {y_train.value_counts(normalize=True).round(3)}")
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Process balanced data
    preprocess_extended_clinical_data(
        input_path="data/raw/Data_Sheet_1_balanced.csv",
        output_path="data/processed/clinical_data.csv"
    )
    
    # Split for training
    X_train, X_test, y_train, y_test = load_and_split_data(
        "data/processed/clinical_data.csv"
    )
    print("🎉 Preprocessing COMPLETE!")