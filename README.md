# Customer Churn Prediction

## Project Overview

This project uses machine learning to predict whether a telecommunications customer is likely to leave a service.

The objective is to analyse customer data, identify patterns associated with customer churn, and compare machine learning models that can help businesses improve customer retention.

## Dataset

This project uses the IBM Telco Customer Churn sample dataset.

The dataset contains information about:
- Customer demographics
- Services subscribed to
- Contract types
- Monthly and total charges
- Customer tenure
- Churn status

**Original dataset:** 7,043 customer records.

**Data source:** [IBM Telco Customer Churn Dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Visual Studio Code
- Git and GitHub

## Project Workflow

1. Extract and explore the customer dataset.
2. Clean the data and handle missing values.
3. Prepare the data for machine learning.
4. Train a Logistic Regression model.
5. Train a Random Forest model.
6. Evaluate model performance using classification metrics.
7. Compare the models and visualise the results.

## Machine Learning Models

### 1. Logistic Regression

A classification algorithm used to estimate the likelihood that a customer will leave a service.

### 2. Random Forest

An ensemble learning algorithm that combines multiple decision trees to predict customer churn.

## Model Performance

The following results were obtained from the project's test dataset.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 72.57% | 75.48% |
| Churn Precision | 49.01% | 52.79% |
| Churn Recall | 79.68% | 73.26% |
| Churn F1-score | 66.69% | 61.37% |

### Results and Interpretation

- **Random Forest** achieved higher accuracy and precision.
- **Logistic Regression** achieved higher recall and F1-score for identifying customers who left.
- Logistic Regression may be more useful when identifying as many customers at risk of leaving as possible is the main priority.

These results are based on the current model configuration and test split. Further tuning may improve performance.

## Model Comparison Chart

The project generates a chart comparing the performance of both models.

![Customer Churn Model Comparison](reports/model_comparison.png)

## Project Structure

```text
Customer_Churn_Prediction/
├── data/
│   ├── raw/
│   └── cleaned/
├── models/
├── reports/
│   ├── model_comparison.csv
│   └── model_comparison.png
├── src/
│   ├── extract.py
│   ├── explore.py
│   ├── clean_data.py
│   ├── train_model.py
│   ├── train_random_forest.py
│   ├── compare_models.py
│   └── plot_results.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run the Project

1. Clone or download this repository.
2. Install Python.
3. Open the project folder in VS Code.
4. Install the required dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

5. Run the Python scripts in the appropriate workflow order to explore and clean the dataset, train the models, compare performance, and generate the chart.

## Future Improvements

- Improve model performance through hyperparameter tuning.
- Test additional machine learning algorithms.
- Improve churn recall while monitoring precision.
- Analyse the most influential churn predictors.
- Build an interactive customer churn prediction application.
- Explore deployment using a web application or cloud platform.

## Disclaimer

This project is for educational and portfolio purposes only. The dataset is a sample telecommunications dataset and is not evidence of actual business performance. Predictions should be evaluated carefully before being used for real business decisions.

## Author

Aspiring Data Scientist and Data Engineer

BSc Computer Science and Mathematics student
