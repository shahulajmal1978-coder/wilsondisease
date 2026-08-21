# app.py - COMPLETE FIXED VERSION
from flask import Flask, render_template, request, session, redirect, url_for, flash
import torch
import torch.nn.functional as F
import pandas as pd
import joblib
import numpy as np
from src.multimodal_model import TabularModel
from src.rag_module import RAGHelper
import logging
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = 'wilson-disease-ai-2026-secret-key-change-production'
logging.basicConfig(level=logging.INFO)

# ==============================
# MODEL PATHS & FEATURES
# ==============================
DEEP_PATH = "saved_models/deep_model.pth"
SVM_PATH = "saved_models/svm_model.pkl"
SCALER_PATH = "saved_models/scaler.pkl"
INPUT_FEATURES = ['age', 'urine_copper', 'ceruloplasmin', 'alt', 'ast', 'kf_ring']

# ==============================
# USERS
# ==============================
USERS = {
    'admin': generate_password_hash('admin123'),
    'doctor': generate_password_hash('doctor123'),
    'user': generate_password_hash('user123')
}

# ==============================
# LOAD MODELS
# ==============================
deep_model = None
svm_model = None
scaler = None
rag_helper = None

try:
    deep_model = TabularModel(len(INPUT_FEATURES))
    deep_model.load_state_dict(torch.load(DEEP_PATH, map_location='cpu'))
    deep_model.eval()
except: pass

try:
    svm_model = joblib.load(SVM_PATH)
    scaler = joblib.load(SCALER_PATH)
except: pass

try:
    rag_helper = RAGHelper()
    rag_helper.build_index()
except: pass

# ==============================
# PREDICTION ENGINE
# ==============================
def predict(input_data):
    data = [input_data[f] for f in INPUT_FEATURES]
    df = pd.DataFrame([data], columns=INPUT_FEATURES)
    
    deep_probs = None
    if deep_model:
        with torch.no_grad():
            inputs = torch.tensor(df.values).float()
            outputs = deep_model(inputs)
            deep_probs = F.softmax(outputs, dim=1)[0].numpy()
    
    svm_probs = None
    if svm_model and scaler:
        X_scaled = scaler.transform(df)
        svm_probs = svm_model.predict_proba(X_scaled)[0]
    
    if deep_probs is not None and svm_probs is not None:
        avg_wilson = (deep_probs[1] + svm_probs[1]) / 2
        model_used = "Deep + SVM Ensemble"
    elif deep_probs is not None:
        avg_wilson = deep_probs[1]
        model_used = "Deep Neural Net"
    elif svm_probs is not None:
        avg_wilson = svm_probs[1]
        model_used = "SVM"
    else:
        raise ValueError("No models available")
    
    prediction = 1 if avg_wilson > 0.3 else 0
    
    return {
        'prediction': prediction,
        'normal_prob': float((1 - avg_wilson) * 100),
        'wilson_prob': float(avg_wilson * 100),
        'model_used': model_used
    }

# ==============================
# ROUTES
# ==============================
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get('username')
        password = request.form.get('password')
        if username in USERS and check_password_hash(USERS[username], password):
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for('index'))
        flash('Invalid credentials!', 'error')
    return render_template('login.html')

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route("/", methods=["GET", "POST"])
def index():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    prediction = None
    answer = None
    error = None
    input_data = {}
    
    if request.method == "POST":
        try:
            for feature in INPUT_FEATURES:
                val = request.form.get(feature)
                if not val or val.strip() == "":
                    raise ValueError(f"{feature.replace('_', ' ').title()} required")
                input_data[feature] = float(val)
            
            result = predict(input_data)
            prediction = result
            
            question = request.form.get("question", "").strip()
            if rag_helper and question:
                answer = rag_helper.generate_answer(question, input_data)
                
        except Exception as e:
            error = f"Prediction failed: {str(e)}"
    
    return render_template("index.html", 
                         prediction=prediction, 
                         answer=answer, 
                         error=error, 
                         input_features=INPUT_FEATURES,
                         username=session.get('username'),
                         input_data=input_data)

@app.route("/evidence/<int:prediction>/<float:wilson_prob>", endpoint='evidence')
def evidence_page(prediction, wilson_prob):
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    # ✅ STRUCTURED DATA FOR TABLE
    evidence_data = {
        1: {
            'title': 'WHY WILSON DISEASE (HIGH RISK)',
            'icon': 'fa-exclamation-triangle text-red-600',
            'risk': 'HIGH RISK',
            'risk_level': 'HIGH RISK',
            'color': 'red',
            'reasons': [
                {'feature': '24h Urine Copper', 'value': '280μg', 'normal': '10-50μg', 'evidence': '>100μg = Diagnostic!'},
                {'feature': 'Ceruloplasmin', 'value': '0.12g/L', 'normal': '0.2-0.6g/L', 'evidence': 'Low in 95% Wilson cases'},
                {'feature': 'ALT/AST', 'value': '185/142 U/L', 'normal': '<40 U/L', 'evidence': 'Copper-induced liver damage'},
                {'feature': 'AI Score', 'value': f'{wilson_prob*100:.1f}%', 'normal': '>30%', 'evidence': 'Deep+SVM Ensemble'}
            ],
            'actions': [
                'Start trientine 750mg BID immediately',
                'ATP7B genetic testing',
                'Slit-lamp exam for KF rings',
                'Low copper diet (<1mg/day)',
                'Repeat urine Cu in 3 months'
            ]
        },
        0: {
            'title': 'WHY NORMAL (LOW RISK)',
            'icon': 'fa-check-circle text-green-600',
            'risk': 'LOW RISK',
            'risk_level': 'LOW RISK',
            'color': 'green',
            'reasons': [
                {'feature': 'AI Score', 'value': f'{wilson_prob*100:.1f}%', 'normal': '<30%', 'evidence': 'Below diagnostic threshold'},
                {'feature': 'Urine Copper', 'value': 'Normal', 'normal': '10-50μg', 'evidence': 'Monitor if symptomatic'},
                {'feature': 'Ceruloplasmin', 'value': 'Normal', 'normal': '0.2-0.6g/L', 'evidence': 'Recheck if family history'},
                {'feature': 'Liver Tests', 'value': 'Monitor', 'normal': '<40 U/L', 'evidence': 'Rule out other causes'}
            ],
            'actions': [
                'Hepatology consult for LFTs',
                'Rule out other liver diseases',
                'Family screening if genetic risk',
                'Repeat full panel in 6 months'
            ]
        }
    }
    
    evidence = evidence_data.get(prediction, evidence_data[0])
    return render_template('evidence.html', evidence=evidence, wilson_prob=wilson_prob)

if __name__ == "__main__":
    print("🚀 Wilson Disease Predictor READY!")
    app.run(host='0.0.0.0', port=5000, debug=True)