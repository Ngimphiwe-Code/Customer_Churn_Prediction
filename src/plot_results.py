
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def plot_results():
    project_dir = Path(__file__).resolve().parent.parent
    report_path = project_dir / "reports" / "model_comparison.csv"

    df = pd.read_csv(report_path)

    metrics = [
        "Accuracy",
        "Churn Precision",
        "Churn Recall",
        "Churn F1 Score"
    ]

    df.plot(
        x="Model",
        y=metrics,
        kind="bar",
        figsize=(11, 6)
    )

    plt.title("Customer Churn Model Comparison")
    plt.ylabel("Score")
    plt.xlabel("Machine Learning Model")
    plt.ylim(0, 1)
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()

    output_dir = project_dir / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    chart_path = output_dir / "model_comparison.png"
    plt.savefig(chart_path, dpi=300)
    plt.show()

    print("Chart saved to:", chart_path)

if __name__ == "__main__":
    plot_results()