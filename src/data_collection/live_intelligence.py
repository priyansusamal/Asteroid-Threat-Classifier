
"""ASTRA Live Intelligence: NASA/JPL feeds, snapshots and refresh history."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.data_collection import nasa


ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "live_intelligence.sqlite3"


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    """Create the database directory and return a SQLite connection."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def initialise_database():
    """Create the snapshot and refresh-history tables."""

    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                record_count INTEGER NOT NULL,
                payload TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_snapshots_source
            ON snapshots(source, id DESC)
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS refresh_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                refreshed_at TEXT NOT NULL,
                status TEXT NOT NULL,
                record_count INTEGER DEFAULT 0,
                message TEXT
            )
        """)


# ============================================================
# DATA SERIALISATION
# ============================================================

def dataframe_to_records(df):
    """Convert a DataFrame into JSON-safe records."""
    if df is None or df.empty:
        return []

    clean_json = df.to_json(
        orient="records",
        date_format="iso"
    )

    return json.loads(clean_json)


def records_to_dataframe(payload):
    """Convert stored JSON records back into a DataFrame."""
    if not payload:
        return pd.DataFrame()

    return pd.DataFrame(payload)


# ============================================================
# SNAPSHOT MANAGEMENT
# ============================================================

def save_snapshot(source, df):
    """Save a successful data retrieval as a new snapshot."""

    fetched_at = datetime.now(timezone.utc).isoformat()
    records = dataframe_to_records(df)

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO snapshots
            (source, fetched_at, record_count, payload)
            VALUES (?, ?, ?, ?)
            """,
            (
                source,
                fetched_at,
                len(records),
                json.dumps(records)
            )
        )

    return fetched_at


def get_latest_snapshot(source):
    """Retrieve the most recent successful snapshot for a source."""

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT * FROM snapshots
            WHERE source = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (source,)
        ).fetchone()

    if row is None:
        return None

    return {
        "id": row["id"],
        "source": row["source"],
        "fetched_at": row["fetched_at"],
        "record_count": row["record_count"],
        "data": records_to_dataframe(
            json.loads(row["payload"])
        )
    }


def get_snapshot_pair(source):
    """Return the latest two snapshots for comparison."""

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM snapshots
            WHERE source = ?
            ORDER BY id DESC
            LIMIT 2
            """,
            (source,)
        ).fetchall()

    if len(rows) < 2:
        return None, None

    latest = dict(rows[0])
    previous = dict(rows[1])

    latest["data"] = records_to_dataframe(
        json.loads(latest["payload"])
    )

    previous["data"] = records_to_dataframe(
        json.loads(previous["payload"])
    )

    return latest, previous


# ============================================================
# CHANGE DETECTION
# ============================================================

def detect_catalogue_additions():
    """
    Compare consecutive SBDB catalogue snapshots.

    New entries mean objects appearing in the newer snapshot.
    They do NOT necessarily mean newly discovered asteroids.
    """

    latest, previous = get_snapshot_pair("SBDB")

    if latest is None:
        return pd.DataFrame()

    current = latest["data"]
    old = previous["data"]

    if "pdes" not in current.columns:
        return pd.DataFrame()

    if "pdes" not in old.columns:
        return pd.DataFrame()

    current_ids = set(current["pdes"].dropna().astype(str))
    previous_ids = set(old["pdes"].dropna().astype(str))

    additions = current_ids - previous_ids

    return current[
        current["pdes"].astype(str).isin(additions)
    ].reset_index(drop=True)


def detect_sentry_changes():
    """Compare consecutive Sentry snapshots."""

    latest, previous = get_snapshot_pair("Sentry")

    if latest is None:
        return pd.DataFrame()

    current = latest["data"]
    old = previous["data"]

    if current.empty:
        return pd.DataFrame()

    # Sentry's designation field identifies an object.
    key = next(
        (
            column for column in ["des", "designation", "fullname"]
            if column in current.columns
            and column in old.columns
        ),
        None
    )

    if key is None:
        return pd.DataFrame()

    current = current.copy()
    old = old.copy()

    current[key] = current[key].astype(str)
    old[key] = old[key].astype(str)

    old_records = old.set_index(key).to_dict("index")
    changes = []

    for _, row in current.iterrows():
        designation = row[key]
        new_record = row.to_dict()

        if designation not in old_records:
            changes.append({
                "designation": designation,
                "change_type": "New Sentry entry",
                "details": "Object appeared in the latest Sentry snapshot."
            })
            continue

        old_record = old_records[designation]

        changed_fields = []

        for column in current.columns:
            if column == key:
                continue

            old_value = old_record.get(column)
            new_value = new_record.get(column)

            if pd.isna(old_value) and pd.isna(new_value):
                continue

            if str(old_value) != str(new_value):
                changed_fields.append(column)

        if changed_fields:
            changes.append({
                "designation": designation,
                "change_type": "Updated Sentry record",
                "details": ", ".join(changed_fields)
            })

    previous_ids = set(old[key])
    current_ids = set(current[key])

    for designation in previous_ids - current_ids:
        changes.append({
            "designation": designation,
            "change_type": "No longer listed",
            "details": (
                "Object is absent from the latest snapshot. "
                "This does not establish that it is harmless."
            )
        })

    return pd.DataFrame(changes)


# ============================================================
# REFRESH HISTORY
# ============================================================

def record_refresh(source, status, count=0, message=""):
    """Record the outcome of a source refresh."""

    refreshed_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO refresh_history
            (source, refreshed_at, status, record_count, message)
            VALUES (?, ?, ?, ?, ?)
            """,
            (source, refreshed_at, status, count, message)
        )


def get_refresh_history(limit=50):
    """Return recent refresh attempts."""

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT source, refreshed_at, status,
                   record_count, message
            FROM refresh_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return pd.DataFrame([dict(row) for row in rows])


# ============================================================
# SOURCE REFRESH
# ============================================================

def refresh_source(source):
    """
    Refresh one source.

    A failed refresh never overwrites the last successful snapshot.
    """

    today = datetime.now(timezone.utc).date()

    try:
        if source == "NeoWs":
            # NeoWs supports a maximum seven-day date range.
            end = today + timedelta(days=6)

            df = nasa.fetch_neows(
                today.isoformat(),
                end.isoformat()
            )

        elif source == "CAD":
            df = nasa.fetch_close_approaches(
                date_min="now",
                date_max="+60",
                dist_max="0.05"
            )

        elif source == "SBDB":
            # A bounded snapshot keeps the initial refresh manageable.
            df = nasa.fetch_sbdb(
                group="neo",
                limit=1000
            )

        elif source == "Sentry":
            df = nasa.fetch_sentry_list()

        else:
            raise ValueError(f"Unknown data source: {source}")

        if df is None:
            raise RuntimeError("The API returned no DataFrame.")

        timestamp = save_snapshot(source, df)

        record_refresh(
            source,
            "SUCCESS",
            len(df),
            f"Snapshot saved at {timestamp}"
        )

        return {
            "success": True,
            "source": source,
            "count": len(df),
            "fetched_at": timestamp,
            "message": "Refresh completed successfully."
        }

    except Exception as exc:
        message = str(exc)

        record_refresh(
            source,
            "FAILED",
            0,
            message
        )

        cached = get_latest_snapshot(source)

        return {
            "success": False,
            "source": source,
            "count": cached["record_count"] if cached else 0,
            "fetched_at": cached["fetched_at"] if cached else None,
            "message": message,
            "cached_available": cached is not None
        }


# ============================================================
# FULL REFRESH
# ============================================================

def refresh_all():
    """Refresh all four intelligence sources independently."""

    results = {}

    for source in ["NeoWs", "CAD", "SBDB", "Sentry"]:
        results[source] = refresh_source(source)

    return results


# ============================================================
# API HEALTH
# ============================================================

def get_api_health():
    """Check NASA/JPL service availability."""

    return nasa.status()


# ============================================================
# INITIALISE
# ============================================================

initialise_database()
