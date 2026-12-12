Customer Churn Prediction

Project Overview

This project uses machine learning to predict whether a telecommunications customer is likely to leave a service. The goal is to help businesses identify customers at risk of churn and make better customer-retention decisions.

Dataset

The project uses the IBM Telco Customer Churn sample dataset, which contains customer information, subscribed services, contract details, billing information, and a target column named "Churn". The original dataset contains 7,043 customer records. "Dataset source: IBM GitHub repository" (https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv).

Tools and Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- VS Code
- Git and GitHub

Project Workflow

1. Load and explore the customer churn dataset.
2. Clean the data and check missing values.
3. Prepare features for machine learning.
4. Train a Logistic Regression model.
5. Train a Random Forest model.
6. Evaluate both models using accuracy, precision, recall, F1-score, and confusion matrices.
7. Compare the results and visualise model performance.

Model Comparison

Metric| Logistic Regression| Random Forest
Accuracy| 72.57%| 75.48%
Churn Precision| 49.01%| 52.79%
Churn Recall| 79.68%| 73.26%
Churn F1-score| 66.69%| 61.37%

Results Interpretation

Random Forest achieved higher accuracy and churn precision. Logistic Regression achieved higher churn recall and F1-score, meaning it identified a larger proportion of customers who actually left.

For a business focused on customer retention, Logistic Regression is a promising candidate because it misses fewer customers who churn. Further evaluation and model tuning may improve performance.

Model Comparison Visualisation

The chart below compares the performance of the two models.

"Customer Churn Model Comparison" (reports/model_comparison.png)

Project Structure

Customer_Churn_Prediction/
├── data/
│   └── cleaned/
│       └── cleaned_churn.csv
├── models/
│   ├── random_forest_churn_model.joblib
│   └── churn_model.joblib
├── reports/
│   ├── model_comparison.csv
│   └── model_comparison.png
├── src/
│   ├── clean_data.py
│   ├── explore.py
│   ├── train_model.py
│   ├── train_random_forest.py
│   ├── compare_models.py
│   └── plot_results.py
├── tests/
├── requirements.txt
└── README.md

Note: The folder structure above describes the intended project layout. Update filenames if your actual files differ.

How to Run the Project

1. Clone or download this repository.

2. Create and activate a Python virtual environment.

3. Install the dependencies:
   
   "python -m pip install -r requirements.txt"

4. Run the data-cleaning script.

5. Train the Logistic Regression and Random Forest models.

6. Compare the models and generate the chart.

Run scripts from the project root using the Python commands documented in the source files.

Future Improvements

- Tune model hyperparameters.
- Test additional classification algorithms.
- Improve churn recall while monitoring precision.
- Add feature importance analysis.
- Develop an interactive dashboard or prediction interface.

Disclaimer

This project is for educational and portfolio purposes. The dataset represents a sample telecommunications business and should not be treated as evidence of real-world business outcomes.