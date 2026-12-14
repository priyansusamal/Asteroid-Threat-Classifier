"""Schema validation + cleaning for asteroid datasets."""
import numpy as np
import pandas as pd

TARGET = "pha"
BASE = ["a", "e", "i", "om", "w", "ma"]            # minimum orbital elements
DERIVED = ["n", "q", "ad", "per"]                   # computable from a, e
FEATURES_B = BASE + DERIVED                         # Experiment B: orbital-only
FEATURES_A = FEATURES_B + ["moid", "H"]             # Experiment A: + defining features
CANON = {c.lower(): c for c in FEATURES_A + [TARGET, "pdes", "full_name", "diameter", "albedo", "epoch", "neo"]}

# Names used by the JPL website / other sources -> ASTRA names (exact, case-sensitive match)
ALIASES = {"node": "om", "peri": "w", "M": "ma", "Q": "ad", "P": "per",
           "Earth MOID (au)": "moid", "MOID": "moid", "moid_au": "moid",
           "prim. desig.": "pdes", "object fullname": "full_name", "Object": "full_name", "Name": "full_name"}
YEAR_COLS = ("per_y", "period (years)")             # periods given in years -> converted to days


def normalise_columns(df):
    new = {}
    for c in df.columns:
        s = str(c).strip()
        # exact, case-sensitive first: keeps q (perihelion) apart from Q (aphelion)
        new[c] = ALIASES[s] if s in ALIASES else (s if s in YEAR_COLS else CANON.get(s.lower(), s))
    df = df.rename(columns=new)
    if "per" not in df:
        for yc in YEAR_COLS:
            if yc in df:
                df["per"] = pd.to_numeric(df[yc], errors="coerce") * 365.256898
                break
    if "full_name" not in df and "pdes" in df:
        df["full_name"] = df["pdes"].astype(str)
    return df


def validate_schema(df):
    """Return dict describing whether the dataset can enter the ML pipeline."""
    df = normalise_columns(df)
    miss_base = [c for c in BASE if c not in df]
    miss_a = [c for c in ["moid", "H"] if c not in df]
    has_target = TARGET in df
    return {
        "has_target": has_target,
        "missing_base": miss_base,
        "missing_exp_a": miss_a,
        "experiment_b_ready": has_target and not miss_base,
        "experiment_a_ready": has_target and not miss_base and not miss_a,
    }


def _derive(df):
    df = df.copy()
    if "q" not in df: df["q"] = df["a"] * (1 - df["e"])
    if "ad" not in df: df["ad"] = df["a"] * (1 + df["e"])
    if "per" not in df: df["per"] = 365.256898 * np.abs(df["a"]) ** 1.5
    if "n" not in df: df["n"] = 360.0 / df["per"]
    return df


def clean(df):
    """Execute the cleaning pipeline; return (clean_df, report dict)."""
    df = normalise_columns(df)
    rep = {"rows_in": len(df)}
    # make sure numeric columns really are numeric (blanks / text -> NaN)
    for c in FEATURES_A + ["diameter", "albedo", "epoch"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    rep["missing_per_column"] = df.isna().sum().to_dict()
    rep["duplicates"] = int(df.duplicated().sum())
    df = df.drop_duplicates()
    if all(c in df for c in BASE):
        df = _derive(df)
    # invalid physical values: bound orbits only (a>0, 0<=e<1, 0<=i<=180)
    bad = pd.Series(False, index=df.index)
    if "a" in df: bad |= df["a"] <= 0
    if "e" in df: bad |= (df["e"] < 0) | (df["e"] >= 1)
    if "i" in df: bad |= (df["i"] < 0) | (df["i"] > 180)
    if "moid" in df: bad |= df["moid"] < 0
    rep["invalid_rows"] = int(bad.sum())
    df = df[~bad]
    if TARGET in df:
        df[TARGET] = df[TARGET].map({"Y": 1, "N": 0, 1: 1, 0: 0, True: 1, False: 0, "1": 1, "0": 0})
        rep["unlabelled_dropped"] = int(df[TARGET].isna().sum())
        df = df.dropna(subset=[TARGET])
        df[TARGET] = df[TARGET].astype(int)
    rep["rows_out"] = len(df)
    return df.reset_index(drop=True), rep