import pandas as pd
import numpy as np
import os

# Your file path
FILE_PATH = r"C:\Users\Althaf\Downloads\WilsonDiseasePredictor\data\raw\Data_Sheet_1.csv"

# 1. Load your original data
print("📂 Loading your Data_Sheet_1.csv...")
df_original = pd.read_csv(FILE_PATH)
print(f"Original shape: {df_original.shape}")
print(f"Original normal (0): {len(df_original[df_original['label']==0])}")
print(f"Original Wilson (1): {len(df_original[df_original['label']==1])}")

# 2. Generate 100 NORMAL samples (double for better balance)
np.random.seed(42)
n_normal = 100

normal_data = pd.DataFrame({
    'Cirrhosis(es/No)': np.random.choice([0,1], n_normal, p=[0.85,0.15]),
    'Ascites(es/No)': np.random.choice([0,1], n_normal, p=[0.92,0.08]),
    'lenticular nucleus damage (es/No)': np.random.choice([0,1], n_normal, p=[0.97,0.03]),
    'Thalamus damage (es/No)': np.random.choice([0,1], n_normal, p=[0.97,0.03]),
    'Brainstem damage(es/No)': np.random.choice([0,1], n_normal, p=[0.97,0.03]),
    'Cerebral ventricular system dilation(es/No)': np.random.choice([0,1], n_normal, p=[0.95,0.05]),
    'Deepening of the sulci and fissures of the brain(es/No)': np.random.choice([0,1], n_normal, p=[0.95,0.05]),
    'Cerebral peduncle damage(es/No)': np.random.choice([0,1], n_normal, p=[0.98,0.02]),
    'Cerebral cortex damage(es/No)': np.random.choice([0,1], n_normal, p=[0.98,0.02]),
    'Qther brain regions damage(es/No)': np.random.choice([0,1], n_normal, p=[0.98,0.02]),
    'Liver capsule smoothing(es/No)': np.random.choice([0,1], n_normal, p=[0.90,0.10]),
    'Enhanced internal echo in the liver(es/No)': np.random.choice([0,1], n_normal, p=[0.85,0.15]),
    'Homogeneous echogenicity in the liver(es/No)': np.random.choice([0,1], n_normal, p=[0.90,0.10]),
    'Clear internal blood vessels in the liver(es/No)': np.random.choice([1,0], n_normal, p=[0.85,0.15]),
    'WBC': np.random.normal(5.5,1.2,n_normal).clip(3,10),
    'RBC': np.random.normal(4.5,0.4,n_normal).clip(3.5,5.5),
    'Hb': np.random.normal(130,15,n_normal).clip(110,160),
    'PLT': np.random.normal(220,60,n_normal).clip(100,400),
    'PT': np.random.normal(12,1,n_normal).clip(10,15),
    'INR': np.random.normal(1.0,0.1,n_normal).clip(0.8,1.3),
    'APTT': np.random.normal(31,4,n_normal).clip(25,40),
    'FBG': np.random.normal(5.2,0.8,n_normal).clip(4,7),
    'TT': np.random.normal(17,2,n_normal).clip(14,22),
    'ALT': np.random.normal(25,8,n_normal).clip(10,40),
    'AST': np.random.normal(25,8,n_normal).clip(10,40),
    'TBA': np.random.normal(5,3,n_normal).clip(1,15),
    'TBIL': np.random.normal(12,5,n_normal).clip(5,25),
    'DBIL': np.random.normal(4,2,n_normal).clip(1,10),
    'IBIL': np.random.normal(8,4,n_normal).clip(3,18),
    'TP': np.random.normal(65,5,n_normal).clip(55,75),
    'ALB': np.random.normal(40,4,n_normal).clip(35,50),
    'GGT': np.random.normal(25,15,n_normal).clip(10,60),
    'AKP': np.random.normal(90,30,n_normal).clip(40,150),
    'BUN': np.random.normal(5,2,n_normal).clip(2,10),
    'Cr': np.random.normal(80,20,n_normal).clip(50,120),
    '24-hour urine copper': np.random.normal(25,8,n_normal).clip(10,40),
    'CP': np.random.normal(0.3,0.08,n_normal).clip(0.2,0.5),
    'Psychiatric symptom score': np.random.choice([0,1], n_normal, p=[0.9,0.1]),
    'Liver symptom score': np.random.choice([0,1,2], n_normal, p=[0.8,0.15,0.05]),
    'Gender': np.random.choice([0,1], n_normal),
    'Age': np.random.randint(15,65,n_normal),
    'K-F ring(es/No)': 0,
    'label': 0
})

# 3. MERGE: Original + Normal data
df_merged = pd.concat([df_original, normal_data], ignore_index=True)
print(f"\n✅ MERGED shape: {df_merged.shape}")
print(f"New normal (0): {len(df_merged[df_merged['label']==0])}")
print(f"Wilson (1): {len(df_merged[df_merged['label']==1])}")

# 4. Save merged file
OUTPUT_PATH = r"C:\Users\Althaf\Downloads\WilsonDiseasePredictor\data\raw\Data_Sheet_1_balanced.csv"
df_merged.to_csv(OUTPUT_PATH, index=False)
print(f"\n💾 SAVED: {OUTPUT_PATH}")

# 5. Verify sample
print("\n📊 Sample merged data:")
print(df_merged[['Age','24-hour urine copper','CP','ALT','AST','K-F ring(es/No)','label']].head(10))
print("\n✅ READY FOR TRAINING!")