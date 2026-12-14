"""NASA/JPL data clients: SBDB query, Close Approach Data (CAD), Sentry, NeoWs."""
import os
import requests
import pandas as pd

SBDB_Q = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
CAD = "https://ssd-api.jpl.nasa.gov/cad.api"
SENTRY = "https://ssd-api.jpl.nasa.gov/sentry.api"
NEOWS = "https://api.nasa.gov/neo/rest/v1/feed"
FIELDS = "pdes,full_name,neo,pha,H,diameter,albedo,a,e,i,om,w,ma,n,q,ad,per,moid,epoch"
TIMEOUT = 60


class NasaAPIError(RuntimeError):
    pass


def _get(url, params=None):
    try:
        r = requests.get(url, params=params, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError) as exc:
        raise NasaAPIError(f"{url}: {exc}") from exc


def fetch_sbdb(group="neo", limit=None) -> pd.DataFrame:
    """Download asteroid orbital elements from the SBDB Query API."""
    params = {"fields": FIELDS, "sb-kind": "a", "sb-group": group}
    if limit:
        params["limit"] = limit
    js = _get(SBDB_Q, params)
    df = pd.DataFrame(js["data"], columns=js["fields"])
    for c in df.columns:
        if c not in ("pdes", "full_name", "neo", "pha"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_close_approaches(des=None, date_min="now", date_max="+60", dist_max="0.05") -> pd.DataFrame:
    """Past/future close approaches. dist in AU. If des is None, all NEOs."""
    params = {"date-min": date_min, "date-max": date_max, "dist-max": dist_max, "fullname": "true"}
    if des:
        params["des"] = des
    js = _get(CAD, params)
    df = pd.DataFrame(js.get("data", []), columns=js.get("fields", []))
    for c in ("dist", "dist_min", "dist_max", "v_rel", "v_inf", "h"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_sentry_list() -> pd.DataFrame:
    js = _get(SENTRY)
    df = pd.DataFrame(js.get("data", []))
    for c in ("ip", "ps_cum", "ps_max", "ts_max", "diameter", "h", "v_inf", "n_imp"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def fetch_sentry_object(des: str) -> dict:
    return _get(SENTRY, {"des": des})


def fetch_neows(start, end) -> pd.DataFrame:
    key = os.getenv("NASA_API_KEY", "DEMO_KEY")
    js = _get(NEOWS, {"start_date": start, "end_date": end, "api_key": key})
    rows = []
    for day, objs in js.get("near_earth_objects", {}).items():
        for o in objs:
            ca = o["close_approach_data"][0] if o["close_approach_data"] else {}
            rows.append({"date": day, "name": o["name"], "H": o["absolute_magnitude_h"],
                         "pha_flag": o["is_potentially_hazardous_asteroid"],
                         "diam_max_m": o["estimated_diameter"]["meters"]["estimated_diameter_max"],
                         "miss_km": float(ca.get("miss_distance", {}).get("kilometers", "nan")),
                         "v_kms": float(ca.get("relative_velocity", {}).get("kilometers_per_second", "nan"))})
    return pd.DataFrame(rows)


def status() -> dict:
    """Ping each service for the Mission Control status panel."""
    out = {}
    for name, url, p in [("SBDB", SBDB_Q, {"fields": "pdes", "limit": 1, "sb-kind": "a"}),
                         ("CAD", CAD, {"date-min": "now", "date-max": "+1", "dist-max": "0.05"}),
                         ("Sentry", SENTRY, {"des": "99942"})]:
        try:
            requests.get(url, params=p, timeout=8).raise_for_status()
            out[name] = True
        except requests.RequestException:
            out[name] = False
    return out
