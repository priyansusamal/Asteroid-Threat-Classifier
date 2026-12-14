"""Prediction + model-agnostic local explanation (occlusion)."""
from pathlib import Path
import joblib, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]


def load_best(exp="b"):
    p = ROOT / "models" / "best_model" / f"experiment_{exp.lower()}.joblib"
    return joblib.load(p) if p.exists() else None


def load_named(exp, fname):
    p = ROOT / "models" / f"experiment_{exp.lower()}" / f"{fname}.joblib"
    return joblib.load(p) if p.exists() else None


def _score(bundle, X):
    pipe = bundle["pipeline"]
    s = pipe.predict_proba(X)[:, 1] if hasattr(pipe, "predict_proba") else pipe.decision_function(X)
    return s


def predict_row(bundle, row: pd.Series):
    X = pd.DataFrame([row[bundle["features"]].astype(float)])
    s = float(_score(bundle, X)[0])
    return s, int(s >= bundle["threshold"])


def explain_row(bundle, row: pd.Series, reference: dict):
    """Occlusion: replace each feature with the training median; report score change."""
    feats = bundle["features"]
    X0 = pd.DataFrame([row[feats].astype(float)])
    base = float(_score(bundle, X0)[0])
    out = []
    for f in feats:
        X1 = X0.copy(); X1[f] = reference.get(f, 0.0)
        out.append((f, base - float(_score(bundle, X1)[0])))
    return pd.DataFrame(out, columns=["feature", "contribution"]).sort_values("contribution", key=abs, ascending=False)


def feature_importance(bundle):
    clf = bundle["pipeline"].named_steps["clf"]
    if hasattr(clf, "feature_importances_"): v = clf.feature_importances_
    elif hasattr(clf, "coef_"): v = np.abs(clf.coef_).ravel()
    else: return None
    return pd.DataFrame({"feature": bundle["features"], "importance": v}).sort_values("importance", ascending=False)
