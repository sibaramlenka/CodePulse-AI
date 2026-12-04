
import json
import numpy as np
from urllib.request import Request, urlopen

# Load a real hybrid validation sample
X_val = np.load(
    "data/hybrid/final/X_validation.npy"
)

# Select one commit containing 781 features
sample = X_val[42].tolist()

# Prepare API request
payload = json.dumps({
    "features": sample
}).encode("utf-8")

request = Request(
    "http://127.0.0.1:8000/predict",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST"
)

# Send request and read response
with urlopen(request) as response:
    result = json.loads(response.read().decode("utf-8"))

print("\nCODEPULSE API TEST")
print("=" * 40)
print("Message:", result["message"])
print("Predicted bug risk:", result["predicted_bug_risk"])
print("Feature count:", result["feature_count"])
print("Model:", result["model"])
print("Status:", result["status"])
