import pandas as pd
from pathlib import Path


def explore_data():

    project_dir = Path(__file__).resolve().parent.parent
    file_path = project_dir / "data" / "raw" / "Telco-Customer-Churn.csv"

    df = pd.read_csv(file_path)

    print("DATASET INFORMATION")
    print("-------------------")
    print(df.info())

    print("\nMISSING VALUES")
    print("-------------------")
    print(df.isnull().sum())

    print("\nCHURN DISTRIBUTION")
    print("-------------------")
    print(df["Churn"].value_counts())

    print("\nSTATISTICAL SUMMARY")
    print("-------------------")
    print(df.describe())


if __name__ == "__main__":
    explore_data()