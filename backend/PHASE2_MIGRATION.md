# Phase 2 Database Migration Note

VisionFlow automatically runs idempotent Phase 2 schema migrations on FastAPI startup (`app/core/migrations.py`) right after `Base.metadata.create_all(bind=engine)`.

Existing Phase 1 rows in `videos` and `detections` are preserved intact.

If you ever want to apply the migration manually in PostgreSQL (`psql`), run:

```sql
ALTER TABLE detections ADD COLUMN IF NOT EXISTS track_id VARCHAR(32);
ALTER TABLE detections ADD COLUMN IF NOT EXISTS keypoints_json JSON;
CREATE INDEX IF NOT EXISTS ix_detections_video_track ON detections (video_id, track_id);
```

The new tables (`tracked_objects`, `zones`, and `interactions`) are created automatically by SQLAlchemy `create_all`.

To upgrade previously uploaded Phase 1 videos with ByteTrack IDs and YOLO11-Pose keypoints, open the video in the Explorer UI and click **Run Tracking & Pose** (or call `POST /api/videos/{video_id}/reprocess`).
