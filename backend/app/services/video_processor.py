import logging
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
from sqlalchemy import delete, insert

from app.core.config import settings
from app.core.database import SessionLocal
from app.models.db_models import Detection, Interaction, TrackedObject, Video
from app.services.detector import VideoTrackIdMapper, get_detector
from app.services.interaction_analyzer import analyze_interactions

logger = logging.getLogger(__name__)

BULK_INSERT_BATCH_SIZE = 500


def process_video(video_id: uuid.UUID) -> None:
    """Extract metadata, thumbnail, ByteTrack IDs, YOLO11-Pose keypoints, and interaction signals."""
    db = SessionLocal()
    cap: cv2.VideoCapture | None = None
    start_time = time.perf_counter()

    try:
        video = db.get(Video, video_id)
        if video is None:
            logger.error("Video %s not found for background processing.", video_id)
            return

        video_path = Path(video.file_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found on disk: {video_path}")

        video.status = "processing"
        video.error_message = None
        db.commit()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video file: {video_path}")

        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if native_fps <= 0 or native_fps > 240:
            logger.warning(
                "Video %s reported invalid FPS (%.3f); falling back to 30.0 FPS.",
                video_id,
                native_fps,
            )
            native_fps = 30.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = (frame_count / native_fps) if frame_count > 0 else 0.0

        effective_sample_fps = max(0.1, min(float(video.sample_fps), native_fps))
        sample_interval_frames = native_fps / effective_sample_fps

        video.fps = round(native_fps, 3)
        video.width = width
        video.height = height
        video.duration_sec = round(duration_sec, 3) if duration_sec > 0 else None
        video.sample_fps = round(effective_sample_fps, 3)
        db.commit()

        # Clear prior detections, tracks, and interactions on re-processing
        db.execute(delete(Interaction).where(Interaction.video_id == video_id))
        db.execute(delete(TrackedObject).where(TrackedObject.video_id == video_id))
        db.execute(delete(Detection).where(Detection.video_id == video_id))
        db.commit()

        detector = get_detector()
        id_mapper = VideoTrackIdMapper()

        thumbnail_path = settings.THUMBNAILS_DIR / f"{video_id}.jpg"
        thumbnail_saved = False

        frame_index = 0
        sampled_frames = 0
        next_sample_at = 0.0
        total_detections = 0
        pending_rows: list[dict[str, Any]] = []
        track_stats: dict[str, dict[str, Any]] = {}

        with detector.track_lock:
            detector.reset_tracker()

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if not thumbnail_saved:
                    settings.THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
                    if video.width == 0 or video.height == 0:
                        fh, fw = frame.shape[:2]
                        video.width = fw
                        video.height = fh
                    cv2.imwrite(
                        str(thumbnail_path),
                        frame,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 85],
                    )
                    video.thumbnail_path = str(thumbnail_path)
                    thumbnail_saved = True
                    db.commit()

                if frame_index + 1e-6 >= next_sample_at:
                    timestamp_ms = round((frame_index / native_fps) * 1000)
                    frame_detections = detector.track_and_pose_frame(
                        frame,
                        id_mapper=id_mapper,
                        conf_threshold=settings.CONF_THRESHOLD,
                    )
                    sampled_frames += 1

                    for det in frame_detections:
                        track_id = det["track_id"]
                        pending_rows.append(
                            {
                                "video_id": video_id,
                                "track_id": track_id,
                                "frame_index": frame_index,
                                "timestamp_ms": timestamp_ms,
                                "object_class": det["object_class"],
                                "confidence": det["confidence"],
                                "bbox_x1": det["bbox_x1"],
                                "bbox_y1": det["bbox_y1"],
                                "bbox_x2": det["bbox_x2"],
                                "bbox_y2": det["bbox_y2"],
                                "keypoints_json": det["keypoints_json"],
                            }
                        )

                        if track_id is not None:
                            entry = track_stats.get(track_id)
                            if entry is None:
                                track_stats[track_id] = {
                                    "video_id": video_id,
                                    "track_id": track_id,
                                    "object_class": det["object_class"],
                                    "first_seen_ms": timestamp_ms,
                                    "last_seen_ms": timestamp_ms,
                                    "total_frames": 1,
                                }
                            else:
                                entry["last_seen_ms"] = timestamp_ms
                                entry["total_frames"] += 1

                    total_detections += len(frame_detections)

                    if len(pending_rows) >= BULK_INSERT_BATCH_SIZE:
                        db.execute(insert(Detection), pending_rows)
                        db.commit()
                        pending_rows.clear()

                    next_sample_at += sample_interval_frames

                frame_index += 1

            detector.release_cuda_cache()

        # Final batched flush of remaining detections and tracked_objects summary
        if pending_rows:
            db.execute(insert(Detection), pending_rows)
            pending_rows.clear()

        kept_tracks = [
            t for t in track_stats.values() if t["total_frames"] >= settings.MIN_TRACK_FRAMES
        ]
        filtered_ghost_count = len(track_stats) - len(kept_tracks)
        if filtered_ghost_count > 0:
            logger.info(
                "Video %s: filtered out %d ghost track(s) with < %d sampled frames.",
                video_id,
                filtered_ghost_count,
                settings.MIN_TRACK_FRAMES,
            )

        if kept_tracks:
            db.execute(insert(TrackedObject), kept_tracks)

        # Fallback duration from actual decoded frames if container header lacked count
        if frame_index > 0 and (video.duration_sec is None or video.duration_sec <= 0):
            video.duration_sec = round(frame_index / native_fps, 3)

        video.total_detections = total_detections
        video.status = "completed"
        video.error_message = None
        db.commit()

        # Compute deterministic interaction signals immediately if zones already exist
        analyze_interactions(db, video_id)

        elapsed_sec = max(time.perf_counter() - start_time, 1e-6)
        sampled_proc_fps = sampled_frames / elapsed_sec
        video_throughput_fps = frame_index / elapsed_sec

        logger.info(
            "Completed Phase 2 video %s (%s): device=%s | half=%s | decoded=%d | "
            "sampled=%d | tracks=%d (filtered=%d) | detections=%d | elapsed=%.2fs | "
            "inference_fps=%.2f | video_fps=%.2f",
            video_id,
            video.filename,
            detector.device,
            detector.use_half,
            frame_index,
            sampled_frames,
            len(kept_tracks),
            filtered_ghost_count,
            total_detections,
            elapsed_sec,
            sampled_proc_fps,
            video_throughput_fps,
        )

    except Exception as exc:
        logger.exception("Failed processing video %s: %s", video_id, exc)
        db.rollback()
        try:
            video = db.get(Video, video_id)
            if video is not None:
                video.status = "failed"
                video.error_message = str(exc)[:2000]
                db.commit()
        except Exception:
            logger.exception("Failed to record error status for video %s", video_id)
            db.rollback()
    finally:
        if cap is not None:
            cap.release()
        db.close()
