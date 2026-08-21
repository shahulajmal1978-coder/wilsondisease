
import pandas as pd

def generate_clinical_note(row):
    parts = []
    try:
        # Demographics
        gender = str(row['gender'])  # Convert to string
        age = int(row['age'])
        gender_str = 'male' if gender.lower() == 'male' else 'female'
        parts.append(f"The patient is a {age}-year-old {gender_str}.")

        # Liver-related
        if str(row['cirrhosisesno']).lower() == 'yes':
            parts.append("There are signs of cirrhosis.")
        if str(row['ascitesesno']).lower() == 'yes':
            parts.append("Ascites is present.")
        if str(row['liver_capsule_smoothingesno']).lower() == 'yes':
            parts.append("Liver capsule appears smooth.")
        if str(row['enhanced_internal_echo_in_the_liveresno']).lower() == 'yes':
            parts.append("Enhanced internal echo noted in liver.")
        if str(row['clear_internal_blood_vessels_in_the_liveresno']).lower() == 'yes':
            parts.append("Blood vessels within the liver appear clearly.")

        # Brain-related
        brain_damage_fields = [
            ('lenticular_nucleus_damage__esno', "lenticular nucleus"),
            ('thalamus_damage_esno', "thalamus"),
            ('brainstem_damageesno', "brainstem"),
            ('cerebral_ventricular_system_dilationesno', "cerebral ventricular system"),
            ('deepening_of_the_sulci_and_fissures_of_the_brainesno', "sulci and fissures"),
            ('cerebral_peduncle_damageesno', "cerebral peduncle"),
            ('cerebral_cortex_damageesno', "cerebral cortex"),
            ('qther_brain_regions_damageesno', "other brain regions"),
        ]
        for col, name in brain_damage_fields:
            if str(row[col]).lower() == 'yes':
                parts.append(f"Damage to the {name} observed.")

        # Copper-related
        if str(row['kf_ringesno']).lower() == 'yes':
            parts.append("Kayser-Fleischer ring is visible.")
        if row['cp'] < 20:
            parts.append(f"Ceruloplasmin is low ({row['cp']} mg/dL).")
        if row['24hour_urine_copper'] > 100:
            parts.append(f"Elevated 24-hour urine copper level: {row['24hour_urine_copper']} μg/day.")

        # Liver function (lab tests)
        if row['alt'] > 40 or row['ast'] > 40:
            parts.append(f"Liver enzymes are elevated (ALT: {row['alt']}, AST: {row['ast']}).")
        if row['alb'] < 35:
            parts.append(f"Albumin is low ({row['alb']} g/L).")

        # Scores
        parts.append(f"Psychiatric symptom score: {row['psychiatric_symptom_score']}.")
        parts.append(f"Liver symptom score: {row['liver_symptom_score']}.")

        # Conclusion
        if row['target'] == 1:
            parts.append("Findings are consistent with Wilson's Disease.")
        else:
            parts.append("Wilson's Disease not indicated based on current findings.")

        return " ".join(parts)

    except Exception as e:
        return f"Error generating note: {e}"

# Main execution
if __name__ == "__main__":
    
    input_path = "data/processed/clinical_data.csv"
    output_path = "data/clinical_notes/processed/clinical_notes.csv"

    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)

    print("Generating clinical notes...")
    df['clinical_note'] = df.apply(generate_clinical_note, axis=1)

    print(f"Saving clinical notes to {output_path}...")
    df[['clinical_note', 'target']].to_csv(output_path, index=False)

    print("✅ Clinical note generation complete.")
