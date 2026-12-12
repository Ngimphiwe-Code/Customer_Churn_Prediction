
import pandas as pd
from pathlib import Path


def extract_data():
    project_dir = Path(__file__).resolve().parent.parent
    file_path = project_dir / "data" / "raw" / "Telco-Customer-Churn.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    print("DATASET LOADED SUCCESSFULLY!")
    print("\nFirst 5 customer records:")
    print(df.head())

    print("\nDataset shape (rows, columns):")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    return df


if __name__ == "__main__":
    extract_data()
