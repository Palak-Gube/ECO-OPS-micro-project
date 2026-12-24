"""Paths and column names — edit RAW_CSV and any mismatched headers here."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "ll84_export.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CLEAN_CSV = OUTPUT_DIR / "cleaned.csv"
FEATURES_CSV = OUTPUT_DIR / "with_features.csv"

RANDOM_STATE = 42

# Portfolio Manager / NYC LL84 style headers (change string if your CSV differs)
COLUMNS = {
    "property_id": "Property Id",
    "calendar_year": "Calendar Year",
    "primary_type": "Primary Property Type - Portfolio Manager-Calculated",
    "year_built": "Year Built",
    "num_buildings": "Number of Buildings",
    "occupancy": "Occupancy",
    "gfa_largest": "Largest Property Use Type - Gross Floor Area (ft²)",
    "gfa_calculated": "Property GFA - Calculated (Buildings) (ft²)",
    "gfa_self": "Property GFA - Self-Reported (ft²)",
    "site_eui": "Site EUI (kBtu/ft²)",
    "wn_site_eui": "Weather Normalized Site EUI (kBtu/ft²)",
    "source_eui": "Source EUI (kBtu/ft²)",
    "energy_star": "ENERGY STAR Score",
    "borough": "Borough",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "water_total": "Water Use (All Water Sources) (kgal)",
    "total_ghg": "Total (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "direct_ghg": "Direct GHG Emissions (Metric Tons CO2e)",
    "indirect_ghg": "Indirect (Location-Based) GHG Emissions (Metric Tons CO2e)",
    "meter_gap": "Alert - Meter Data Entry Gap (Yes or No)",
    "meter_overlap": "Alert - Meter Overlap (Yes or No)",
    "less_12m": "Alert - Less than 12 Months of Data (Yes or No)",
    "missing_meters": "Alert - Missing Data - All Meters (Yes or No)",
    "zero_gfa": "Alert - Gross Floor Area is 0 (Yes or No)",
    "est_elec": "Estimated Data Flag - Electricity (Yes or No)",
    "est_gas": "Estimated Data Flag - Natural Gas (Yes or No)",
}
