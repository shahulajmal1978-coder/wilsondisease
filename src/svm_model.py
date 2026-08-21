from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os

def train_svm(X_train, y_train, X_test, y_test):

    print("\n📊 ORIGINAL CLASS DISTRIBUTION:")
    print(y_train.value_counts())

    # 🔥 SMOTE
    sm = SMOTE(random_state=42)
    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)

    print("\n📊 AFTER SMOTE:")
    print(y_train_bal.value_counts())

    # 🔥 SCALING
    scaler = StandardScaler()
    X_train_bal = scaler.fit_transform(X_train_bal)
    X_test_scaled = scaler.transform(X_test)

    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(scaler, "saved_models/scaler.pkl")

    # 🔥 CLASS WEIGHT
    model = SVC(probability=True, class_weight='balanced')

    model.fit(X_train_bal, y_train_bal)

    preds = model.predict(X_test_scaled)

    print("\n📊 MODEL PERFORMANCE")
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds, zero_division=1))

    joblib.dump(model, "saved_models/svm_model.pkl")
    print("✅ SVM model saved")