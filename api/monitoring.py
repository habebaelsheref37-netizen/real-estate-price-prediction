"""Append-only JSONL request log plus a small summary."""
import json
import logging
import os
import threading
from collections import Counter
from pathlib import Path

LOG_PATH = Path(os.getenv("MONITORING_LOG",
                          Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"))
_lock = threading.Lock()


def record(entry: dict) -> None:
    try:  # monitoring must never break a prediction
        with _lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        logging.getLogger(__name__).exception("Could not write monitoring log")


def summary() -> dict:
    rows = []
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    lat = sorted(r["latency_ms"] for r in rows)
    preds = [r["prediction_usd"] for r in rows if r.get("prediction_usd") is not None]
    missing = Counter(f for r in rows for f in r.get("missing_features", []))
    ok = sum(r["status_code"] == 200 for r in rows)
    return {
        "total_requests": len(rows), "successful": ok, "failed": len(rows) - ok,
        "latency_ms": {"mean": round(sum(lat) / len(lat), 2),
                       "p95": lat[max(0, -(-95 * len(lat) // 100) - 1)],
                       "max": lat[-1]} if lat else None,
        "missing_feature_counts": dict(missing),
        "predictions_usd": {"count": len(preds), "min": min(preds), "max": max(preds),
                            "mean": round(sum(preds) / len(preds), 2)} if preds else None,
    }
