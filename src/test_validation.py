
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

features = [0.1] * 781
features[10] = float("nan")

payload = json.dumps({
    "features": features
}).encode("utf-8")

request = Request(
    "http://127.0.0.1:8000/predict",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST"
)

try:
    with urlopen(request) as response:
        print("Unexpected success:", response.status)

except HTTPError as error:
    print("HTTP status:", error.code)
    print("Error response:")
    print(error.read().decode("utf-8"))
