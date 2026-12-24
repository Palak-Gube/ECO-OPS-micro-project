import joblib
import pandas as pd
import numpy as np

# Load your existing model
model_path = "backend/models_bundle.pkl"   # or wherever your .pkl is
bundle = joblib.load(model_path)

def predict_site_eui(building_data: dict):
    df = pd.DataFrame([building_data])
    
    # Add engineered features
    df["Building_Age"] = 2026 - df["Year Built"]
    df["GFA_per_Year"] = df["Property GFA - Self-Reported (ft²)"] / (df["Building_Age"] + 1)
    
    # Drop direct leak if accidentally present
    if "Weather Normalized Site EUI (kBtu/ft²)" in df.columns:
        df = df.drop(columns=["Weather Normalized Site EUI (kBtu/ft²)"])
    
    # Predict
    if isinstance(bundle, dict) and "models" in bundle:
        # Ensemble path
        preds = {name: pipe.predict(df) for name, pipe in bundle["models"].items()}
        weights = bundle["meta"]["ensemble_weights"]
        final = sum(weights.get(name, 0) * preds[name] for name in preds)
        eui = float(final[0])
    else:
        # Direct model
        eui = float(bundle.predict(df)[0])
    
    return max(5, min(300, round(eui, 2)))  # realistic bounds

# Test it
test_building = {
    "Property GFA - Self-Reported (ft²)": 45000,
    "Occupancy": 85,
    "Year Built": 1985,
    "Borough": "MANHATTAN",
    "Primary Property Type - Portfolio Manager-Calculated": "Office"
}

print("Predicted Site EUI:", predict_site_eui(test_building))