
import numpy as np

from hybrid_explainer import explain_hybrid_commit

X_val = np.load(
    "data/hybrid/final/X_validation.npy"
)

# Test using validation commit 42
result = explain_hybrid_commit(X_val[42])

print("\nREUSABLE HYBRID EXPLAINER TEST")
print("=" * 40)

print(
    f"Predicted risk: "
    f"{result['predicted_risk']:.2%}"
)

print("\nTop numerical factors:")

for item in result["numerical_explanations"][:5]:
    print(
        f"{item['name']}: "
        f"{item['impact']} "
        f"({item['shap_value']:.4f})"
    )

print("\nCodeBERT positive contribution:",
      round(result["codebert_positive_contribution"], 4))

print("CodeBERT negative contribution:",
      round(result["codebert_negative_contribution"], 4))

print("\nReusable explainer test completed!")
