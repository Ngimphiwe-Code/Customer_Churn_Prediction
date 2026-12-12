
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

def train_model():
    project_dir = Path(__file__).resolve().parent.parent
    file_path = project_dir / "data" / "cleaned" / "cleaned_churn.csv"

    df = pd.read_csv(file_path)

    # Separate the target from the input features
    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "bool"]
    ).columns.tolist()

    # Prepare numerical and categorical data
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # Split data before fitting the model
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("MODEL EVALUATION")
    print("----------------")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Stayed", "Left"]
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save the trained model
    model_path = project_dir / "models"
    model_path.mkdir(parents=True, exist_ok=True)

    import joblib
    joblib.dump(model, model_path / "churn_model.joblib")

    print("\nModel saved to:", model_path / "churn_model.joblib")

if __name__ == "__main__":
    train_model()