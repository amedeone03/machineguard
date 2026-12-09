CREATE TABLE IF NOT EXISTS alerts (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bearing_id INTEGER NOT NULL REFERENCES bearings (id),
    started_at TIMESTAMP NOT NULL,
    ended_at TIMESTAMP,
    severity TEXT NOT NULL CHECK (severity IN ('WARNING', 'CRITICAL')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (bearing_id, started_at),
    CHECK (ended_at IS NULL OR ended_at > started_at)
);
