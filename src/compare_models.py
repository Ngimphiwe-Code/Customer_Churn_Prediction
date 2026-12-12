import joblib
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def compare_models():
    project_dir = Path(__file__).resolve().parent.parent

    data_path = project_dir / "data" / "cleaned" / "cleaned_churn.csv"
    df = pd.read_csv(data_path)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model_paths = {
        "Logistic Regression": (
            project_dir / "models" / "churn_model.joblib"
        ),
        "Random Forest": (
            project_dir / "models" / "random_forest_churn_model.joblib"
        )
    }

    results = []

    for name, model_path in model_paths.items():
        model = joblib.load(model_path)
        predictions = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": round(
                accuracy_score(y_test, predictions), 4
            ),
            "Churn Precision": round(
                precision_score(y_test, predictions), 4
            ),
            "Churn Recall": round(
                recall_score(y_test, predictions), 4
            ),
            "Churn F1 Score": round(
                f1_score(y_test, predictions), 4
            )
        })

    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print("================")
    print(results_df.to_string(index=False))

    report_dir = project_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / "model_comparison.csv"
    results_df.to_csv(report_path, index=False)

    print("\nComparison saved to:", report_path)


if __name__ == "__main__":
    compare_models()