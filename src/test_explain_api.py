
import json
import numpy as np
from urllib.request import Request, urlopen

# Load a real validation sample
X_val = np.load(
    "data/hybrid/final/X_validation.npy"
)

sample = X_val[42].tolist()

# Prepare request
payload = json.dumps({
    "features": sample
}).encode("utf-8")

request = Request(
    "http://127.0.0.1:8000/explain",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST"
)

# Call explainability API
with urlopen(request) as response:
    result = json.loads(
        response.read().decode("utf-8")
    )

print("\nCODEPULSE EXPLAINABILITY API")
print("=" * 45)

print(
    "Predicted bug risk:",
    f"{result['predicted_risk']:.2%}")

print("\nRISK-INCREASING FACTORS")

for item in result["risk_increasing_factors"]:
    print(
        f"- {item['name']}: "
        f"{item['shap_value']:.4f}"
    )

print("\nRISK-DECREASING FACTORS")

for item in result["risk_decreasing_factors"]:
    print(
        f"- {item['name']}: "
        f"{item['shap_value']:.4f}"
    )

print("\nCODEBERT CONTRIBUTION")
print(result["codebert_contribution"])

print("\nExplanation API test completed!")
