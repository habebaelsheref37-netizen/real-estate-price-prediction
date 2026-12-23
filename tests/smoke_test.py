"""Run while the API server is running: python tests/smoke_test.py"""
import requests

URL = "http://127.0.0.1:8000"
health = requests.get(f"{URL}/health", timeout=5).json()
assert health["model_loaded"] and health["model_version"] == "1.1.0", health
ok = requests.post(f"{URL}/predict", json={"features": {"Neighborhood": "NAmes", "Gr Liv Area": 1600}}, timeout=15)
assert ok.status_code == 200 and ok.json()["predicted_sale_price_usd"] > 0, ok.text
for bad in ({"not_a_feature": 1}, {"Overall Qual": 99}):
    r = requests.post(f"{URL}/predict", json={"features": bad}, timeout=15)
    assert r.status_code == 422, r.text
assert requests.get(f"{URL}/monitoring/summary", timeout=5).json()["total_requests"] >= 3
print("PASS: health, prediction, validation, monitoring.")
