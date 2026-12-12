
import pandas as pd
from pathlib import Path

def clean_data():
    project_dir = Path(__file__).resolve().parent.parent
    file_path = project_dir / "data" / "raw" / "Telco-Customer-Churn.csv"

    df = pd.read_csv(file_path)

    print("Original dataset shape:", df.shape)

    # Remove duplicate customer records
    df = df.drop_duplicates()

    # Convert TotalCharges to numeric values
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Remove rows with missing values
    df = df.dropna()

    # Remove customer IDs because they are identifiers,
    # not useful predictive measurements
    df = df.drop(columns=["customerID"])

    # Save the cleaned dataset
    output_path = project_dir / "data" / "cleaned"
    output_path.mkdir(parents=True, exist_ok=True)

    cleaned_file = output_path / "cleaned_churn.csv"
    df.to_csv(cleaned_file, index=False)

    print("Cleaned dataset shape:", df.shape)
    print("Missing values remaining:", df.isnull().sum().sum())
    print("Cleaned data saved to:", cleaned_file)

if __name__ == "__main__":
    clean_data()