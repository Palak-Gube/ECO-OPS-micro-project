# /home/workdir/attachments/predict_fixed.py
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Load original bundle
bundle = joblib.load(Path(__file__).resolve().parent / 'models_bundle.pkl')

# For inference: drop direct leak features
LEAKY = ["Weather Normalized Site EUI (kBtu/ft²)"]

def predict_eui(input_df: pd.DataFrame):
    # Ensure required engineered features
    if 'Building_Age' not in input_df.columns:
        input_df['Building_Age'] = 2026 - input_df['Year Built']
    if 'GFA_per_Year' not in input_df.columns:
        input_df['GFA_per_Year'] = input_df['Property GFA - Self-Reported (ft²)'] / (input_df['Building_Age'] + 1)
    
    # Drop leaky columns if present in input
    for col in LEAKY:
        if col in input_df.columns:
            input_df = input_df.drop(columns=[col])
    
    # Use ensemble if available, fallback to best single
    if isinstance(bundle, dict) and 'models' in bundle:
        models = bundle['models']
        weights = bundle['meta']['ensemble_weights']
        preds = {}
        for name, pipe in models.items():
            preds[name] = pipe.predict(input_df)
        ensemble = sum(w * preds[m] for m, w in weights.items() if m in preds)
        return float(np.clip(ensemble[0], 10, 300))  # realistic EUI bounds
    else:
        # Fallback for stacking model
        return float(np.clip(bundle.predict(input_df)[0], 10, 300))

# Example usage
if __name__ == "__main__":
    test = pd.DataFrame([{
        "Property GFA - Self-Reported (ft²)": 45000,
        "Occupancy": 85,
        "Year Built": 1985,
        "Borough": "MANHATTAN",
        "Primary Property Type - Portfolio Manager-Calculated": "Office"
    }])
    print("Predicted Site EUI:", predict_eui(test))