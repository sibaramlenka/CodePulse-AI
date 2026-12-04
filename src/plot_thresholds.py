
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REPORT_DIR = ROOT / "reports"

df = pd.read_csv(
    REPORT_DIR / "threshold_analysis.csv"
)

metrics = [
    "precision",
    "recall",
    "f1"
]

for model_name in df["model"].unique():

    model_df = df[
        df["model"] == model_name
    ].sort_values("threshold")

    plt.figure(figsize=(9, 5))

    for metric in metrics:
        plt.plot(
            model_df["threshold"],
            model_df[metric],
            marker="o",
            label=metric.capitalize()
        )

    plt.xlabel("Prediction Threshold")
    plt.ylabel("Score")
    plt.title(f"{model_name} - Threshold Analysis")

    plt.xticks(model_df["threshold"])
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()

    output_file = (
        REPORT_DIR /
        f"{model_name.lower().replace(' ', '_')}_threshold_plot.png"
    )

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_file}")

print("\nThreshold plots generated successfully!")
