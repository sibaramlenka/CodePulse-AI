
import pandas as pd

# Load both SHAP rankings
numerical = pd.read_csv(
    "reports/corrected/shap_feature_ranking.csv"
)

hybrid = pd.read_csv(
    "reports/hybrid_early_stopping/shap_numerical_features.csv"
)

# Rename columns
numerical = numerical.rename(columns={
    "Mean_SHAP_Importance": "Numerical_Model_Importance"
})

hybrid = hybrid.rename(columns={
    "Mean_SHAP_Importance": "Hybrid_Model_Importance"
})

# Compare matching numerical features
comparison = numerical.merge(
    hybrid,
    on="Feature",
    how="inner"
)

comparison = comparison.sort_values(
    "Numerical_Model_Importance",
    ascending=False
)

print("\nNUMERICAL VS HYBRID SHAP COMPARISON")
print(comparison.to_string(index=False))

comparison.to_csv(
    "reports/hybrid_early_stopping/shap_model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")
