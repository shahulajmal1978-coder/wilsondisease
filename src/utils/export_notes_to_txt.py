import pandas as pd
import os

def export_notes_to_txt(csv_path="data/clinical_notes/processed/clinical_notes.csv",
                        output_dir="data/clinical_notes/"):
    df = pd.read_csv(csv_path)

    os.makedirs(output_dir, exist_ok=True)

    for i, row in df.iterrows():
        note = row['clinical_note']
        label = row['target']
        filename = f"note_{i}_label_{label}.txt"

        with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as f:
            f.write(note)

    print(f"[✅] Exported {len(df)} clinical notes to {output_dir}")

if __name__ == "__main__":
    export_notes_to_txt()
