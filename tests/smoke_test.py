"""Run after notebooks 01–05 and with the API server running."""
import json
from pathlib import Path
import joblib
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
required = [
    ROOT / "models/final_model_pipeline.pkl",
    ROOT / "models/feature_defaults.json",
    ROOT / "models/feature_metadata.json",
    ROOT / "models/final_metrics.json",
]
for path in required:
    assert path.exists(), f"Missing artifact: {path}"
pipeline = joblib.load(required[0])
metadata = json.loads(required[2].read_text())
defaults = json.loads(required[1].read_text())
frame = pd.DataFrame([{c: defaults[c] for c in metadata["feature_columns"]}])
prediction = float(pipeline.predict(frame)[0])
assert prediction > 0
health = requests.get("http://127.0.0.1:8000/health", timeout=5)
assert health.status_code == 200 and health.json()["model_loaded"] is True
valid = requests.post("http://127.0.0.1:8000/predict",
                      json={"features": {"Neighborhood": defaults["Neighborhood"],
                                         "Gr Liv Area": defaults["Gr Liv Area"]}}, timeout=15)
assert valid.status_code == 200, valid.text
invalid = requests.post("http://127.0.0.1:8000/predict",
                        json={"features": {"not_a_feature": 1}}, timeout=15)
assert invalid.status_code == 422, invalid.text
out_of_range = requests.post("http://127.0.0.1:8000/predict",
                             json={"features": {"Overall Qual": 99}}, timeout=15)
assert out_of_range.status_code == 422, out_of_range.text
print("PASS: artifacts, direct pipeline prediction, API health, prediction, unknown-feature and range validation.")
