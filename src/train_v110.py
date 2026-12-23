"""Train Gradient Boosting v1.1.0 on 15 features.  Run: python -m src.train_v110"""
import hashlib, json, platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .features import CATEGORICAL, FEATURES, MODEL_VERSION, NUMERIC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "versions" / f"v{MODEL_VERSION}"
SEED = 42


def build(**params):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), list(NUMERIC)),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CATEGORICAL),
    ])
    return Pipeline([("preprocess", prep),
                     ("model", GradientBoostingRegressor(random_state=SEED, **params))])


def score(model, X, y):
    p = model.predict(X)
    return {"MAE_USD": float(mean_absolute_error(y, p)),
            "RMSE_USD": float(mean_squared_error(y, p) ** 0.5),
            "R2": float(r2_score(y, p))}


def prepare(frame):
    """Same dtypes at training and serving time."""
    frame = frame[FEATURES].copy()
    for c in NUMERIC:
        frame[c] = frame[c].astype(float)
    for c in CATEGORICAL:
        frame[c] = frame[c].astype(object)
    return frame


def main():
    s = joblib.load(ROOT / "models" / "data_splits.pkl")  # same rows as v1.0.0
    Xtr, Xva, Xte = (prepare(s[k]) for k in ("X_train", "X_val", "X_test"))
    ytr, yva, yte = s["y_train"], s["y_val"], s["y_test"]
    cv = KFold(5, shuffle=True, random_state=SEED)

    default = build()
    d = cross_validate(default, Xtr, ytr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    default.fit(Xtr, ytr)

    search = RandomizedSearchCV(build(), {
        "model__n_estimators": [150, 250, 350, 500],
        "model__learning_rate": [0.01, 0.02, 0.04, 0.06, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__min_samples_leaf": [1, 3, 5, 10],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__max_features": [0.6, 0.8, 1.0],
        "model__loss": ["squared_error", "huber"],
    }, n_iter=30, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1)
    search.fit(Xtr, ytr)

    comparison = [
        {"candidate": "GB default", "cv_RMSE_USD": float(-d["test_score"].mean()), **score(default, Xva, yva)},
        {"candidate": "GB tuned", "cv_RMSE_USD": float(-search.best_score_), **score(search.best_estimator_, Xva, yva)},
    ]
    winner = min(comparison, key=lambda r: r["RMSE_USD"])["candidate"]  # by validation only
    params = ({k.split("__")[1]: v for k, v in search.best_params_.items()}
              if winner == "GB tuned" else {})

    X_fit, y_fit = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])
    final = build(**params).fit(X_fit, y_fit)
    test = score(final, Xte, yte)

    # Same test rows: v1.0.0 with all features, and v1.0.0 as the old GUI actually used it.
    old = joblib.load(ROOT / "models" / "final_model_pipeline.pkl")
    old_info = json.loads((ROOT / "models" / "final_model_info.json").read_text())
    if old_info["model_name"] == "Linear Regression":  # refit with the current sklearn version
        from sklearn.base import clone
        old = clone(old).fit(pd.concat([s["X_train"], s["X_val"]]), y_fit)
    defaults = json.loads((ROOT / "models" / "feature_defaults.json").read_text())
    only15 = s["X_test"].copy()
    for c in only15.columns:
        if c not in FEATURES:
            only15[c] = defaults[c]
    baselines = {"v1.0.0 (all features supplied)": score(old, s["X_test"], yte),
                 "v1.0.0 (only the 15 GUI fields + defaults)": score(old, only15, yte),
                 "v1.1.0 (15 features)": test}

    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT / "model.pkl"
    joblib.dump(final, model_path)

    data = pd.read_csv(ROOT / "data" / "AmesHousing.csv")
    metadata = {
        "model_name": "Gradient Boosting", "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURES, "numeric_features": list(NUMERIC), "categorical_features": CATEGORICAL,
        "numeric_ranges": {k: list(v) for k, v in NUMERIC.items()},
        "categories": {c: sorted(data[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL},
        "training_ranges": {c: [float(X_fit[c].min()), float(X_fit[c].max())] for c in NUMERIC},
        "params": params, "selected_candidate": winner, "target": "SalePrice", "random_state": SEED,
        "rows": {"train": len(Xtr), "validation": len(Xva), "test": len(Xte)},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    metrics = {"test": test, "validation_comparison": comparison, "test_comparison": baselines}
    (OUT / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    res = pd.DataFrame(search.cv_results_)
    res["cv_RMSE_USD"] = -res["mean_test_score"]
    cols = ["rank_test_score", "cv_RMSE_USD", "std_test_score"] + [c for c in res if c.startswith("param_")]
    res[cols].sort_values("rank_test_score").to_csv(ROOT / "reports" / "v1.1.0_hyperparameter_search.csv", index=False)
    print(json.dumps({"params": params, **metrics}, indent=2))


if __name__ == "__main__":
    main()
