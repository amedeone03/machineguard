import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from machineguard.database.alerts import sync_alerts
from machineguard.database.connection import get_connection
from machineguard.features.extraction import extract_signal_features
from machineguard.models.inference import load_inference_pipeline
from machineguard.models.train import ML_FEATURES, fit_isolation_forest
from machineguard.services.fleet import BEARINGS, PRIMARY_BEARING


def extract_fleet_features(directory, bearings):
    snapshots = sorted(directory.glob("????.??.??.??.??.??"))
    if not snapshots:
        raise ValueError(f"No Set 1 snapshots found in {directory}.")
    features = {bearing.id: [] for bearing in bearings}
    channels = [bearing.channel_index for bearing in bearings]
    for path in snapshots:
        snapshot = pd.read_csv(path, sep="\t", header=None, usecols=channels)
        timestamp = datetime.strptime(path.name, "%Y.%m.%d.%H.%M.%S")
        for bearing in bearings:
            row = extract_signal_features(snapshot[bearing.channel_index])
            features[bearing.id].append({**row, "timestamp": timestamp})
    return {bearing_id: pd.DataFrame(rows) for bearing_id, rows in features.items()}


def score_features(features, pipeline):
    model, scaler, threshold = pipeline
    scores = model.decision_function(scaler.transform(features[ML_FEATURES]))
    return features.assign(anomaly_score=scores, anomaly_flag=scores < threshold)


def store_bearing_measurements(bearing, measurements):
    columns = ["timestamp", *ML_FEATURES, "anomaly_score", "anomaly_flag"]
    with get_connection() as connection, connection.cursor() as cursor:
        # Reserve catalog IDs without changing any existing asset or measurement.
        cursor.execute("LOCK TABLE bearings IN SHARE ROW EXCLUSIVE MODE")
        metadata = (bearing.name, bearing.experiment, f"{bearing.axis}-axis")
        cursor.execute(
            "SELECT id FROM bearings WHERE name = %s AND experiment = %s AND channel = %s AND id <> %s",
            (*metadata, bearing.id),
        )
        if cursor.fetchone() is not None:
            raise ValueError(f"{bearing.name} already exists under a different database ID.")
        cursor.execute(
            """INSERT INTO bearings (id, name, experiment, channel) VALUES (%s, %s, %s, %s)
               ON CONFLICT (id) DO NOTHING""",
            (bearing.id, *metadata),
        )
        added = cursor.rowcount
        cursor.execute("SELECT name, experiment, channel FROM bearings WHERE id = %s", (bearing.id,))
        if cursor.fetchone() != metadata:
            raise ValueError(f"Bearing ID {bearing.id} is assigned to different metadata.")
        if added:
            cursor.execute(
                """SELECT setval(pg_get_serial_sequence('bearings', 'id'),
                                 GREATEST((SELECT max(id) FROM bearings),
                                          (SELECT last_value FROM bearings_id_seq)))"""
            )
        placeholders = ", ".join(["%s"] * (len(columns) + 1))
        cursor.executemany(
            f"""INSERT INTO measurements (bearing_id, {', '.join(columns)})
                VALUES ({placeholders}) ON CONFLICT (bearing_id, timestamp) DO NOTHING""",
            [(bearing.id, *row) for row in measurements[columns].itertuples(index=False, name=None)],
        )
        return cursor.rowcount


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare the local NASA IMS Set 1 fleet.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/IMS/1st_test"))
    parser.add_argument("--bearing-id", type=int, choices=BEARINGS, action="append")
    args = parser.parse_args(argv)
    selected = list(dict.fromkeys(args.bearing_id or BEARINGS))
    additional = [BEARINGS[bearing_id] for bearing_id in selected if bearing_id != PRIMARY_BEARING.id]
    features = extract_fleet_features(args.raw_dir, additional) if additional else {}

    for bearing_id in selected:
        bearing = BEARINGS[bearing_id]
        if bearing_id == PRIMARY_BEARING.id:
            with get_connection() as connection:
                exists = connection.execute(
                    "SELECT 1 FROM measurements WHERE bearing_id = %s LIMIT 1", (bearing_id,)
                ).fetchone()
            if exists:
                print(f"{bearing.name}: preserving existing scored history; {sync_alerts(bearing_id)} alerts.")
                continue
            data = pd.read_csv("data/processed/ims_set1_bearing4_x_features.csv", parse_dates=["timestamp"])
            pipeline = load_inference_pipeline()
        else:
            data = features[bearing_id]
            pipeline = fit_isolation_forest(data)
        inserted = store_bearing_measurements(bearing, score_features(data, pipeline))
        print(f"{bearing.name}: {inserted} new rows; threshold {pipeline[2]:.8f}; {sync_alerts(bearing_id)} alerts.")


if __name__ == "__main__":
    main()
