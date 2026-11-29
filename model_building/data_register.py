import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tourism.csv"
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    missing = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if "ProdTaken" not in df or not set(df["ProdTaken"].dropna().unique()).issubset({0, 1}):
        raise ValueError("ProdTaken must contain binary values 0 and 1.")
    print(f"Dataset registered: {DATA_PATH}")
    print(f"Shape: {df.shape}")
    print(f"Missing values:\n{df.isna().sum()}")
    print(f"Target distribution:\n{df['ProdTaken'].value_counts(dropna=False)}")
    print(df.describe(include="all").transpose().to_string())

if __name__ == "__main__":
    main()
