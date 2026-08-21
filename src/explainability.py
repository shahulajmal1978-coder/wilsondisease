import shap
import joblib
import matplotlib.pyplot as plt
import torch
import pandas as pd
from multimodal_model import TabularModel
import os
import numpy as np

# ==============================
# YOUR EXACT INPUT FEATURES
# ==============================
INPUT_FEATURES = [
    'age', 'urine_copper', 'ceruloplasmin', 
    'alt', 'ast', 'kf_ring'
]

def explain_svm_model(X, model_path="saved_models/svm_model.pkl", output_dir="outputs/shap_plots/"):
    """Generate SHAP explanations for SVM model - OPTIMIZED"""
    print("🔄 Generating SVM SHAP explanations...")
    os.makedirs(output_dir, exist_ok=True)
    
    model = joblib.load(model_path)
    scaler = joblib.load("saved_models/scaler.pkl")
    
    # Scale data
    X_scaled = scaler.transform(X)
    
    # Use kmeans background (50x faster)
    background = shap.kmeans(X_scaled, 50)
    
    def svm_proba_wrapper(x_scaled):
        return model.predict_proba(x_scaled)[:, 1]  # Wilson class probability
    
    explainer = shap.KernelExplainer(svm_proba_wrapper, background.data)
    shap_values = explainer.shap_values(X_scaled[:100])  # Sample for speed
    
    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_scaled[:100], 
                     feature_names=INPUT_FEATURES, show=False)
    plt.title("SVM Model - Feature Importance (Wilson Disease)", 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "svm_shap_summary.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ SVM SHAP saved!")

def explain_deep_model(X_df, model_path="saved_models/deep_model.pth", output_dir="outputs/shap_plots/"):
    """Generate SHAP explanations for Deep model - OPTIMIZED"""
    print("🔄 Generating Deep Learning SHAP explanations...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    model = TabularModel(len(INPUT_FEATURES))
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    
    def model_wrapper(x_numpy):
        with torch.no_grad():
            x_tensor = torch.tensor(x_numpy, dtype=torch.float32)
            logits = model(x_tensor)
            probs = torch.softmax(logits, dim=1)[:, 1]  # Wilson probability
            return probs.cpu().numpy()
    
    # kmeans background (much faster)
    background = shap.kmeans(X_df.values, 50)
    explainer = shap.KernelExplainer(model_wrapper, background.data)
    
    # Sample for reasonable speed
    shap_values = explainer.shap_values(X_df.values[:100])
    
    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_df.iloc[:100], 
                     feature_names=INPUT_FEATURES, show=False)
    plt.title("Deep Learning Model - Feature Importance (Wilson Disease)", 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "deep_shap_summary.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Deep SHAP saved!")

def explain_single_prediction(X_single, prediction, output_dir="outputs/shap_plots/"):
    """Explain single patient - FULLY FIXED"""
    print("🔄 Explaining single patient...")
    os.makedirs(output_dir, exist_ok=True)
    
    patient_data = X_single.iloc[0].to_dict()
    print(f"Patient: Age={patient_data['age']:.0f}, Urine Cu={patient_data['urine_copper']:.0f}, CP={patient_data['ceruloplasmin']:.2f}")
    
    # SVM Single explanation
    svm_model = joblib.load("saved_models/svm_model.pkl")
    scaler = joblib.load("saved_models/scaler.pkl")
    X_scaled = scaler.transform(X_single)
    
    def svm_wrapper(x_scaled):
        return svm_model.predict_proba(x_scaled)[:, 1]
    
    svm_explainer = shap.KernelExplainer(svm_wrapper, X_scaled)
    svm_shap_values = svm_explainer.shap_values(X_scaled)
    
    # Deep model single explanation - FIXED
    model = TabularModel(len(INPUT_FEATURES))
    model.load_state_dict(torch.load("saved_models/deep_model.pth", map_location='cpu'))
    model.eval()
    
    def deep_wrapper(x):
        with torch.no_grad():
            x_tensor = torch.tensor(x, dtype=torch.float32)
            logits = model(x_tensor)
            probs = torch.softmax(logits, dim=1)[:, 1]
            return probs.detach().cpu().numpy()
    
    deep_explainer = shap.KernelExplainer(deep_wrapper, X_single.values)
    deep_shap_values = deep_explainer.shap_values(X_single.values)
    
    # Create comparison plot
    fig = plt.figure(figsize=(16, 6))
    
    # SVM Waterfall
    plt.subplot(1, 2, 1)
    shap.waterfall_plot(shap.Explanation(
        values=svm_shap_values[0],
        base_values=svm_explainer.expected_value,
        data=X_single.iloc[0],
        feature_names=INPUT_FEATURES
    ), show=False, max_display=6)
    plt.title("SVM Explanation", fontsize=14, fontweight='bold')
    
    # Deep Waterfall
    plt.subplot(1, 2, 2)
    shap.waterfall_plot(shap.Explanation(
        values=deep_shap_values[0],
        base_values=deep_explainer.expected_value,
        data=X_single.iloc[0],
        feature_names=INPUT_FEATURES
    ), show=False, max_display=6)
    plt.title("Deep Model Explanation", fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "single_patient_shap.png"), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Single patient SHAP saved!")

if __name__ == "__main__":
    # Load processed dataset
    print("📂 Loading data...")
    df = pd.read_csv("data/processed/clinical_data.csv")
    X = df[INPUT_FEATURES]
    
    print(f"📊 Dataset: {X.shape[0]} patients, {len(INPUT_FEATURES)} features")
    print(f"Wilson cases: {len(df[df['target']==1])} ({len(df[df['target']==1])/len(df)*100:.1f}%)")
    
    # Create output directory
    os.makedirs("outputs/shap_plots", exist_ok=True)
    
    # Generate explanations
    explain_svm_model(X)
    explain_deep_model(X)
    
    # Explain first Wilson patient
    wilson_patients = df[df['target']==1][INPUT_FEATURES]
    if len(wilson_patients) > 0:
        print(f"\n🩺 Explaining Wilson patient:")
        print(wilson_patients.iloc[0])
        explain_single_prediction(wilson_patients.iloc[[0]], prediction=1)
    else:
        print("No Wilson cases found")
    
    # Explain first Normal patient  
    normal_patients = df[df['target']==0][INPUT_FEATURES]
    if len(normal_patients) > 0:
        print(f"\n✅ Explaining Normal patient:")
        print(normal_patients.iloc[0])
        explain_single_prediction(normal_patients.iloc[[0]], prediction=0)
    
    print("\n🎉 ALL SHAP plots saved to outputs/shap_plots/")
    print("📁 Files generated:")
    print("   • svm_shap_summary.png")
    print("   • deep_shap_summary.png") 
    print("   • single_patient_shap.png")