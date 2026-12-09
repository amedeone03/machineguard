import argparse

import pandas as pd
from psycopg.rows import dict_row

from machineguard.database.connection import get_connection
from machineguard.services.alerts import detect_alert_episodes
from machineguard.services.fleet import bearing_alert_states


def sync_alerts(bearing_id: int) -> int:
    """Persist confirmations and closures from the bearing's scored history."""
    with get_connection() as connection, connection.cursor() as cursor:
        # Serialize alert syncs for this bearing, including when there are no alerts yet.
        cursor.execute("SELECT id FROM bearings WHERE id = %s FOR UPDATE", (bearing_id,))
        if cursor.fetchone() is None:
            raise ValueError(f"Bearing {bearing_id} was not found.")
        cursor.execute(
            """SELECT timestamp, anomaly_score, anomaly_flag FROM measurements
               WHERE bearing_id = %s ORDER BY timestamp""",
            (bearing_id,),
        )
        measurements = cursor.fetchall()
        if not measurements:
            return 0

        timestamps, scores, flags = zip(*measurements, strict=True)
        index = pd.DatetimeIndex(timestamps)
        states = bearing_alert_states(
            bearing_id, pd.Series(scores, index=index, dtype=float), pd.Series(flags, index=index)
        )
        alerts = detect_alert_episodes(states)
        cursor.executemany(
            """INSERT INTO alerts (bearing_id, started_at, ended_at, severity)
               VALUES (%s, %s, %s, %s)
               ON CONFLICT (bearing_id, started_at) DO UPDATE SET ended_at = EXCLUDED.ended_at
               WHERE alerts.ended_at IS NULL AND EXCLUDED.ended_at IS NOT NULL
                 AND alerts.severity = EXCLUDED.severity""",
            [(bearing_id, alert.started_at, alert.ended_at, alert.severity) for alert in alerts],
        )
        return len(alerts)


def list_recent_alerts(bearing_id: int) -> list[dict]:
    with get_connection() as connection, connection.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """SELECT b.name AS bearing_name, a.severity, a.started_at, a.ended_at
               FROM alerts a JOIN bearings b ON b.id = a.bearing_id
               WHERE a.bearing_id = %s ORDER BY a.started_at DESC LIMIT 10""",
            (bearing_id,),
        )
        return cursor.fetchall()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synchronize persistent health alerts.")
    parser.add_argument("--bearing-id", type=int, default=1)
    args = parser.parse_args()
    count = sync_alerts(args.bearing_id)
    print(f"Reconciled {count} alert events for bearing {args.bearing_id}.")
