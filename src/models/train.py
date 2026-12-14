"""Train Experiments A and B across eight algorithms.

Usage:  python -m src.models.train --data data/processed/asteroids_clean.csv [--fast]
Leakage control: stratified split BEFORE any fitting; imputer/scaler live inside the
Pipeline (fit on train only); identifiers and H-derived columns (diameter) are excluded.
"""
import argparse, json, shutil, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from src.preprocessing.pipeline import FEATURES_A, FEATURES_B, TARGET

ROOT = Path(__file__).resolve().parents[2]
SEED = 42


def make_models(pos_weight, fast=False):
    n = 100 if fast else 300
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=12, class_weight="balanced", random_state=SEED), False),
        "Random Forest": (RandomForestClassifier(n_estimators=n, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED), False),
        "XGBoost": (XGBClassifier(n_estimators=n, max_depth=6, learning_rate=0.1, scale_pos_weight=pos_weight,
                                  eval_metric="aucpr", n_jobs=-1, random_state=SEED), False),
        "SVM (RBF)": (SVC(kernel="rbf", class_weight="balanced", probability=False), True),
        "KNN": (KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1), True),
        "Gradient Boosting": (GradientBoostingClassifier(n_estimators=n // 2, random_state=SEED), False),
        "Extra Trees": (ExtraTreesClassifier(n_estimators=n, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED), False),
    }


def score_of(pipe, X):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


def best_threshold(y, s):
    """Pick the F1-optimal threshold on TRAIN-side scores (no test peeking)."""
    from sklearn.metrics import precision_recall_curve
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f))]) if len(t) else 0.5


def oof_threshold(pipe, X, y):
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    method = "predict_proba" if hasattr(pipe, "predict_proba") else "decision_function"
    oof = cross_val_predict(clone(pipe), X, y, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), method=method)
    return best_threshold(y, oof[:, 1] if oof.ndim == 2 else oof)


def run_experiment(df, feats, name, outdir, fast=False, svm_cap=15000):
    X, y = df[feats], df[TARGET].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    rows, curves = [], {}
    outdir.mkdir(parents=True, exist_ok=True)
    for mname, (est, scaled) in make_models(pos_weight, fast).items():
        steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scaled else [])
        pipe = Pipeline(steps + [("clf", est)])
        Xf, yf = Xtr, ytr
        if mname.startswith("SVM") and len(Xtr) > svm_cap:      # O(n^2) training cost -> stratified cap
            Xf, _, yf, _ = train_test_split(Xtr, ytr, train_size=svm_cap, stratify=ytr, random_state=SEED)
        t0 = time.time(); pipe.fit(Xf, yf); dt = time.time() - t0
        s_te = score_of(pipe, Xte)
        thr = oof_threshold(pipe, Xf, yf)   # out-of-fold on TRAIN only: tree models overfit in-sample scores
        pred = (s_te >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        rows.append({"experiment": name, "model": mname, "precision": precision_score(yte, pred, zero_division=0),
                     "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
                     "roc_auc": roc_auc_score(yte, s_te), "pr_auc": average_precision_score(yte, s_te),
                     "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": thr,
                     "train_seconds": round(dt, 2), "n_train": len(Xf), "n_test": len(Xte)})
        curves[mname] = {"y": yte.to_numpy(), "score": s_te}
        fname = mname.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump({"pipeline": pipe, "features": feats, "threshold": thr, "model": mname}, outdir / f"{fname}.joblib")
        print(f"[{name}] {mname:20s} F1={rows[-1]['f1']:.3f} PR-AUC={rows[-1]['pr_auc']:.3f} ({dt:.1f}s)")
    joblib.dump(curves, outdir / "curves.joblib")
    joblib.dump({"X_ref": Xtr.median(numeric_only=True).to_dict()}, outdir / "reference.joblib")
    return pd.DataFrame(rows)


def main(data, fast=False):
    df = pd.read_csv(data)
    df = df.dropna(subset=[TARGET])
    res = []
    for name, feats, sub in [("A", FEATURES_A, "experiment_a"), ("B", FEATURES_B, "experiment_b")]:
        res.append(run_experiment(df, feats, name, ROOT / "models" / sub, fast))
    allres = pd.concat(res, ignore_index=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    allres.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    best = {}
    for name, sub in [("A", "experiment_a"), ("B", "experiment_b")]:
        r = allres[allres.experiment == name].sort_values("pr_auc", ascending=False).iloc[0]
        fname = r.model.lower().replace(" ", "_").replace("(", "").replace(")", "")
        dst = ROOT / "models" / "best_model" / f"experiment_{name.lower()}.joblib"
        shutil.copy(ROOT / "models" / sub / f"{fname}.joblib", dst)
        best[name] = {"model": r.model, "pr_auc": float(r.pr_auc), "f1": float(r.f1)}
    (ROOT / "models" / "best_model" / "meta.json").write_text(json.dumps(best, indent=2))
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed/asteroids_clean.csv"))
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    main(a.data, a.fast)
