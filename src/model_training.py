import argparse
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
import numpy as np
import os
import joblib

from data_preprocessing import load_and_split_data
from multimodal_model import TabularModel


# ==============================
# ✅ SVM TRAINING
# ==============================

def train_svm(X_train, y_train, X_test, y_test):
    print("\n📊 ORIGINAL CLASS DISTRIBUTION:")
    print(y_train.value_counts())

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    print("\n📊 AFTER SMOTE:")
    print(np.bincount(y_train))

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(scaler, "saved_models/scaler.pkl")

    # SVM Model
    model = SVC(probability=True, class_weight='balanced')
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("\n📊 SVM PERFORMANCE")
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    joblib.dump(model, "saved_models/svm_model.pkl")
    print("✅ SVM model saved")


# ==============================
# ✅ DEEP LEARNING TRAINING
# ==============================

def train_deep_model(X_train, y_train, X_test, y_test):
    print("\n📊 ORIGINAL CLASS DISTRIBUTION:")
    print(y_train.value_counts())

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train, y_train = smote.fit_resample(X_train, y_train)

    print("\n📊 AFTER SMOTE:")
    print(np.bincount(y_train))

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    os.makedirs("saved_models", exist_ok=True)
    torch.save(scaler, "saved_models/scaler.pth")
    print("✅ Scaler saved")

    # Convert to tensor
    X_train = torch.tensor(X_train).float()
    y_train = torch.tensor(y_train.values).long()
    X_test = torch.tensor(X_test).float()
    y_test = torch.tensor(y_test.values).long()

    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabularModel(X_train.shape[1]).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # ✅ Class weights (fix imbalance)
    class_weights = torch.tensor([2.0, 1.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Training
    for epoch in range(15):
        model.train()
        total_loss = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            outputs = model(xb)
            loss = criterion(outputs, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/15 - Loss: {total_loss:.4f}")

    # Save model
    torch.save(model.state_dict(), "saved_models/deep_model.pth")
    print("✅ Deep model saved")

    # Evaluation
    model.eval()
    with torch.no_grad():
        outputs = model(X_test.to(device))
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

    print("\n📊 DEEP MODEL PERFORMANCE")
    print("Accuracy:", accuracy_score(y_test.numpy(), preds))
    print(classification_report(y_test.numpy(), preds))


# ==============================
# ✅ MAIN
# ==============================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["svm", "deep"], required=True)
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_and_split_data(
        "data/processed/clinical_data.csv"
    )

    if args.model == "svm":
        train_svm(X_train, y_train, X_test, y_test)

    elif args.model == "deep":
        train_deep_model(X_train, y_train, X_test, y_test)