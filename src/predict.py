import torch
import pandas as pd
from src.multimodal_model import TabularModel
from src.data_preprocessing import clean_column_name
from src.utils import save_predictions


def load_model(input_dim, model_path="saved_models/best_model_3features.pth"):
    model = TabularModel(input_dim)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    return model


def preprocess_input_data(filepath):
    df = pd.read_csv(filepath)
    df.columns = [clean_column_name(c) for c in df.columns]
    features = df.drop(columns=["target", "clinical_note"], errors="ignore")
    return features, df


def predict(filepath="data/processed/clinical_data.csv"):
    X, original_df = preprocess_input_data(filepath)
    model = load_model(X.shape[1])
    with torch.no_grad():
        inputs = torch.tensor(X.values).float()
        outputs = model(inputs)
        predicted = torch.argmax(outputs, dim=1).numpy()
    return predicted


if __name__ == "__main__":
    preds = predict()
    save_predictions(preds)
