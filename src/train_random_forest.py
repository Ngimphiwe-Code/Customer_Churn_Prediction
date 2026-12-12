
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def train_random_forest():
    project_dir = Path(__file__).resolve().parent.parent
    file_path = project_dir / "data" / "cleaned" / "cleaned_churn.csv"

    df = pd.read_csv(file_path)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "bool"]
    ).columns.tolist()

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
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            max_depth=15,
            min_samples_leaf=2
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Training Random Forest model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nRANDOM FOREST RESULTS")
    print("---------------------")
    print("Accuracy:", round(
        accuracy_score(y_test, predictions), 4
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Stayed", "Left"]
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    model_dir = project_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "random_forest_churn_model.joblib"
    joblib.dump(model, model_path)

    print("\nRandom Forest model saved to:")
    print(model_path)


if __name__ == "__main__":
    train_random_forest()
