import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tourism.csv"
OUTPUT_DIR = ROOT / "artifacts" / "data"

def main():
    df = pd.read_csv(DATA_PATH)
    # Remove dataset index and identifier: neither is a meaningful predictor.
    df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")
    df = df.drop_duplicates()
    df = df.dropna(subset=["ProdTaken"])
    df["ProdTaken"] = df["ProdTaken"].astype(int)
    # Numeric missing values are handled in the training pipeline with median imputation;
    # categorical missing values are handled with most-frequent imputation.
    X, y = df.drop(columns=["ProdTaken"]), df["ProdTaken"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train = X_train.copy(); train["ProdTaken"] = y_train
    test = X_test.copy(); test["ProdTaken"] = y_test
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)
    print(f"Train: {train.shape}; Test: {test.shape}")
    print(f"Saved splits to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
