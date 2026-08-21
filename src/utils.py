import os
import pandas as pd

def save_predictions(predictions, filename="outputs/predictions.csv"):
    os.makedirs("outputs", exist_ok=True)
    df = pd.DataFrame(predictions, columns=["prediction"])
    df.to_csv(filename, index=False)
    print(f"[INFO] Predictions saved to {filename}")
