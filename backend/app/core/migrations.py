import logging
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


def run_schema_migrations(engine: Engine) -> None:
    """Apply lightweight, idempotent Phase 2 & Phase 3 schema additions."""
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())

    with engine.begin() as conn:
        if "detections" in tables:
            existing_det_cols = {col["name"] for col in inspector.get_columns("detections")}
            if "track_id" not in existing_det_cols:
                logger.info("Running migration: ALTER TABLE detections ADD COLUMN track_id VARCHAR(32)")
                conn.execute(text("ALTER TABLE detections ADD COLUMN track_id VARCHAR(32)"))
            if "keypoints_json" not in existing_det_cols:
                logger.info("Running migration: ALTER TABLE detections ADD COLUMN keypoints_json JSON")
                conn.execute(text("ALTER TABLE detections ADD COLUMN keypoints_json JSON"))
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_detections_video_track "
                    "ON detections (video_id, track_id)"
                )
            )

        if "events" in tables:
            existing_event_cols = {col["name"] for col in inspector.get_columns("events")}
            if "steps_json" not in existing_event_cols:
                logger.info("Running migration: ALTER TABLE events ADD COLUMN steps_json JSON")
                conn.execute(text("ALTER TABLE events ADD COLUMN steps_json JSON"))
            if "vlm_verification_json" not in existing_event_cols:
                logger.info(
                    "Running migration: ALTER TABLE events ADD COLUMN vlm_verification_json JSON"
                )
                conn.execute(text("ALTER TABLE events ADD COLUMN vlm_verification_json JSON"))

        # Phase 4: anomaly detection tables
        if "anomaly_rules" not in tables:
            logger.info("Running migration: CREATE TABLE anomaly_rules")
            conn.execute(
                text(
                    """
                    CREATE TABLE anomaly_rules (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        video_id UUID REFERENCES videos(id) ON DELETE CASCADE,
                        rule_type VARCHAR(64) NOT NULL,
                        enabled BOOLEAN NOT NULL DEFAULT TRUE,
                        config_json JSON,
                        created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
                    )
                    """
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_anomaly_rules_video_type "
                    "ON anomaly_rules (video_id, rule_type)"
                )
            )

        if "anomaly_flags" not in tables:
            logger.info("Running migration: CREATE TABLE anomaly_flags")
            conn.execute(
                text(
                    """
                    CREATE TABLE anomaly_flags (
                        id BIGSERIAL PRIMARY KEY,
                        video_id UUID NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                        rule_id UUID REFERENCES anomaly_rules(id) ON DELETE SET NULL,
                        event_id UUID REFERENCES events(id) ON DELETE SET NULL,
                        track_id VARCHAR(32),
                        zone_id UUID REFERENCES zones(id) ON DELETE SET NULL,
                        start_ms INTEGER NOT NULL,
                        end_ms INTEGER NOT NULL,
                        priority_score REAL NOT NULL,
                        severity VARCHAR(16) NOT NULL,
                        description TEXT NOT NULL,
                        review_status VARCHAR(32) NOT NULL DEFAULT 'unreviewed',
                        created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW()
                    )
                    """
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_anomaly_flags_video_status "
                    "ON anomaly_flags (video_id, review_status)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_anomaly_flags_rule "
                    "ON anomaly_flags (rule_id)"
                )
            )
