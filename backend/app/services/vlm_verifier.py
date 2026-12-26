import base64
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.models.db_models import (
    Detection,
    Event,
    EventEvidence,
    EventParticipant,
    TrackedObject,
    Video,
)
from app.services.event_reconstructor import _annotate_evidence_frame, _find_closest_detection as _find_ev_det

logger = logging.getLogger(__name__)

GRID_COLS = 3
GRID_ROWS = 2
GRID_FRAME_COUNT = GRID_COLS * GRID_ROWS  # 6 sequential frames
TILE_SIZE = 336
BBOX_PADDING_RATIO = 0.25
JPEG_QUALITY = 88

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = (
    "You are an objective video-analysis assistant verifying physical hand-and-object "
    "motion across a 2x3 sequential contact-sheet grid (Frame 1 through Frame 6, read "
    "left-to-right, top-to-bottom). Describe only directly visible physical motion. "
    "Never accuse anyone of theft, crime, or intent. "
    "Always write a brief frame-by-frame observation BEFORE your final JSON block."
)

SCAN_WINDOW_MS = 6000
SCAN_OVERLAP_MS = 2000
SCAN_STEP_MS = SCAN_WINDOW_MS - SCAN_OVERLAP_MS  # 4000ms

_USER_PROMPT = (
    "Look carefully at Frame 1 through Frame 6. "
    "FIRST, write one short sentence for each frame stating:\n"
    "- Where the person's hands are\n"
    "- Whether they are holding a boxed or retail item\n"
    "- Whether the item is moving toward or disappearing under their hoodie, jacket, waistband, pocket, or bag.\n\n"
    "THEN, on a new line, output one JSON block with:\n"
    '{"item_placed_into_clothing_or_bag": true or false, '
    '"location_on_body": "hoodie" (or waistband, pocket, jacket, bag, or none), '
    '"evidence_frames": [frame numbers where the tuck happens], '
    '"confidence_note": "one factual sentence describing what you saw"}'
)


def _format_ms(ms: int) -> str:
    total_sec = max(0, ms) / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec % 60
    return f"{mins:02d}:{secs:04.1f}"


def _sample_timestamps(
    start_ms: int,
    end_ms: int,
    duration_ms: int | None = None,
    count: int = GRID_FRAME_COUNT,
) -> list[int]:
    s = max(0, int(start_ms))
    e = max(s, int(end_ms))

    # Expand point events slightly so the VLM sees before/during/after motion
    if e - s < 500:
        s = max(0, s - 1000)
        e = e + 1500
        if duration_ms and duration_ms > 0:
            e = min(duration_ms, e)

    if count <= 1:
        return [s]

    if e == s:
        return [s] * count

    step = (e - s) / float(count - 1)
    return [int(round(s + idx * step)) for idx in range(count)]


def _find_closest_detection(
    dets: list[Detection], target_ms: int, max_diff_ms: int = 1500
) -> Detection | None:
    if not dets:
        return None
    best = min(dets, key=lambda d: abs(d.timestamp_ms - target_ms))
    return best if abs(best.timestamp_ms - target_ms) <= max_diff_ms else None


def _crop_and_resize_tile(
    frame: np.ndarray,
    det: Detection | None,
    tile_size: int = TILE_SIZE,
    padding_ratio: float = BBOX_PADDING_RATIO,
) -> np.ndarray:
    """Crop around the participant bbox with padding and letterbox cleanly to tile_size x tile_size."""
    fh, fw = frame.shape[:2]
    crop = frame

    if det is not None:
        bx1 = det.bbox_x1 * fw
        by1 = det.bbox_y1 * fh
        bx2 = det.bbox_x2 * fw
        by2 = det.bbox_y2 * fh
        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)

        pad_x = bw * padding_ratio
        pad_y = bh * padding_ratio
        x1 = max(0, int(round(bx1 - pad_x)))
        y1 = max(0, int(round(by1 - pad_y)))
        x2 = min(fw, int(round(bx2 + pad_x)))
        y2 = min(fh, int(round(by2 + pad_y)))

        if x2 - x1 >= 32 and y2 - y1 >= 32:
            crop = frame[y1:y2, x1:x2]

    ch, cw = crop.shape[:2]
    if ch <= 0 or cw <= 0:
        return np.zeros((tile_size, tile_size, 3), dtype=np.uint8)

    # Preserve aspect ratio inside a square tile so hoodie/waistband proportions stay natural
    scale = min(tile_size / float(cw), tile_size / float(ch))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    tile = np.full((tile_size, tile_size, 3), (42, 23, 15), dtype=np.uint8)
    offset_x = (tile_size - new_w) // 2
    offset_y = (tile_size - new_h) // 2
    tile[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
    return tile


def _annotate_tile(tile: np.ndarray, frame_num: int, timestamp_ms: int) -> np.ndarray:
    label = f"Frame {frame_num} ({_format_ms(timestamp_ms)})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    cv2.rectangle(tile, (6, 6), (tw + 18, th + 18), (42, 23, 15), -1)
    cv2.rectangle(tile, (6, 6), (tw + 18, th + 18), (238, 211, 34), 1)
    cv2.putText(
        tile,
        label,
        (12, th + 11),
        font,
        scale,
        (241, 245, 249),
        thickness,
        cv2.LINE_AA,
    )
    return tile


def build_contact_sheet_base64(
    db: Session,
    video: Video,
    start_ms: int,
    end_ms: int,
    track_id: str | None = None,
) -> tuple[str, list[int]]:
    """Build a 2x3 numbered contact-sheet JPEG (336x336 per tile) as a base64 data URL."""
    video_path = Path(video.file_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file missing on disk: {video_path}")

    duration_ms = int(round(video.duration_sec * 1000)) if video.duration_sec else None
    timestamps = _sample_timestamps(start_ms, end_ms, duration_ms=duration_ms)

    dets: list[Detection] = []
    if track_id:
        dets = list(
            db.scalars(
                select(Detection)
                .where(
                    Detection.video_id == video.id,
                    Detection.track_id == track_id,
                    Detection.object_class == "person",
                )
                .order_by(Detection.timestamp_ms.asc())
            ).all()
        )
    if not dets:
        # Fallback to any person detections in the window if track_id wasn't matched
        dets = list(
            db.scalars(
                select(Detection)
                .where(
                    Detection.video_id == video.id,
                    Detection.object_class == "person",
                )
                .order_by(Detection.timestamp_ms.asc())
            ).all()
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    try:
        native_fps = float(video.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        tiles: list[np.ndarray] = []
        for idx, ts_ms in enumerate(timestamps, start=1):
            frame_idx = int(round((ts_ms / 1000.0) * native_fps))
            if total_frames > 0:
                frame_idx = max(0, min(total_frames - 1, frame_idx))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                tile = np.full((TILE_SIZE, TILE_SIZE, 3), (15, 23, 42), dtype=np.uint8)
                cv2.putText(
                    tile,
                    f"Frame {idx} unavailable",
                    (40, TILE_SIZE // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (148, 163, 184),
                    1,
                    cv2.LINE_AA,
                )
            else:
                closest_det = _find_closest_detection(dets, ts_ms)
                tile = _crop_and_resize_tile(frame, closest_det)
                tile = _annotate_tile(tile, idx, ts_ms)
            tiles.append(tile)
    finally:
        cap.release()

    row_top = np.hstack(tiles[0:GRID_COLS])
    row_bottom = np.hstack(tiles[GRID_COLS:GRID_FRAME_COUNT])
    grid = np.vstack([row_top, row_bottom])

    ok, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode VLM contact-sheet grid.")

    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", timestamps


def _parse_vlm_json(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: extract first {...} JSON object from model output
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("No valid JSON object found in VLM response.")


def _normalize_parsed_result(
    parsed: dict[str, Any],
    timestamps: list[int],
    raw_text: str,
) -> dict[str, Any]:
    raw_bool = parsed.get("item_placed_into_clothing_or_bag")
    if isinstance(raw_bool, bool):
        placed: bool | None = raw_bool
    elif isinstance(raw_bool, str):
        low = raw_bool.strip().lower()
        placed = True if low == "true" else False if low == "false" else None
    else:
        placed = None

    raw_loc = parsed.get("location_on_body")
    location = str(raw_loc).strip() if raw_loc is not None and str(raw_loc).strip() else "unclear"

    raw_frames = parsed.get("evidence_frames")
    evidence_frames: list[int] = []
    if isinstance(raw_frames, list):
        for item in raw_frames:
            try:
                num = int(item)
                if 1 <= num <= GRID_FRAME_COUNT and num not in evidence_frames:
                    evidence_frames.append(num)
            except (TypeError, ValueError):
                continue
        evidence_frames.sort()

    raw_note = parsed.get("confidence_note")
    note = (
        str(raw_note).strip()
        if raw_note is not None and str(raw_note).strip()
        else "Model returned structured output without an explanation note. Human review required."
    )

    return {
        "vlm_status": "verified",
        "model": settings.VLM_MODEL,
        "item_placed_into_clothing_or_bag": placed,
        "location_on_body": location,
        "evidence_frames": evidence_frames,
        "confidence_note": note,
        "grid_timestamps_ms": timestamps,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "raw_response": raw_text[:2000],
        "error": None,
    }


def verify_window_with_vlm(
    db: Session,
    video: Video,
    start_ms: int,
    end_ms: int,
    track_id: str | None = None,
) -> dict[str, Any]:
    """Run Stage 2 VLM verification via LM Studio on a 2x3 contact-sheet grid."""
    now_iso = datetime.now(timezone.utc).isoformat()

    if not settings.VLM_ENABLED:
        return {
            "vlm_status": "disabled",
            "model": settings.VLM_MODEL,
            "item_placed_into_clothing_or_bag": None,
            "location_on_body": None,
            "evidence_frames": [],
            "confidence_note": "VLM verification is disabled (VLM_ENABLED=false).",
            "grid_timestamps_ms": [],
            "verified_at": now_iso,
            "raw_response": None,
            "error": None,
        }

    try:
        image_data_url, timestamps = build_contact_sheet_base64(
            db, video, start_ms=start_ms, end_ms=end_ms, track_id=track_id
        )
    except Exception as exc:
        logger.exception("Failed building VLM contact sheet for video %s: %s", video.id, exc)
        return {
            "vlm_status": "error",
            "model": settings.VLM_MODEL,
            "item_placed_into_clothing_or_bag": None,
            "location_on_body": None,
            "evidence_frames": [],
            "confidence_note": "Could not build 2x3 contact-sheet grid from video frames.",
            "grid_timestamps_ms": [],
            "verified_at": now_iso,
            "raw_response": None,
            "error": str(exc)[:500],
        }

    endpoint = f"{settings.VLM_BASE_URL.rstrip('/')}/chat/completions"
    payload = {
        "model": settings.VLM_MODEL,
        "temperature": 0.1,
        "max_tokens": 300,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ],
    }

    try:
        resp = requests.post(
            endpoint,
            json=payload,
            timeout=settings.VLM_TIMEOUT_SECONDS,
        )
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
        logger.warning("LM Studio unavailable at %s: %s", endpoint, exc)
        return {
            "vlm_status": "unavailable",
            "model": settings.VLM_MODEL,
            "item_placed_into_clothing_or_bag": None,
            "location_on_body": None,
            "evidence_frames": [],
            "confidence_note": (
                f"LM Studio server is unavailable at {settings.VLM_BASE_URL}. "
                "Start LM Studio with Qwen2.5-VL-3B-Instruct loaded and retry."
            ),
            "grid_timestamps_ms": timestamps,
            "verified_at": now_iso,
            "raw_response": None,
            "error": str(exc)[:500],
        }
    except requests.exceptions.RequestException as exc:
        logger.warning("VLM request failed at %s: %s", endpoint, exc)
        return {
            "vlm_status": "error",
            "model": settings.VLM_MODEL,
            "item_placed_into_clothing_or_bag": None,
            "location_on_body": None,
            "evidence_frames": [],
            "confidence_note": "Failed to communicate with LM Studio local server.",
            "grid_timestamps_ms": timestamps,
            "verified_at": now_iso,
            "raw_response": None,
            "error": str(exc)[:500],
        }

    if resp.status_code >= 400:
        logger.warning("LM Studio returned HTTP %s: %s", resp.status_code, resp.text[:400])
        return {
            "vlm_status": "error",
            "model": settings.VLM_MODEL,
            "item_placed_into_clothing_or_bag": None,
            "location_on_body": None,
            "evidence_frames": [],
            "confidence_note": f"LM Studio returned HTTP {resp.status_code}. Check that the model is loaded.",
            "grid_timestamps_ms": timestamps,
            "verified_at": now_iso,
            "raw_response": resp.text[:1000],
            "error": f"HTTP {resp.status_code}",
        }

    try:
        data = resp.json()
        raw_content = str(data["choices"][0]["message"]["content"])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        logger.warning("Unexpected LM Studio response schema: %s", exc)
        return {
            "vlm_status": "parse_error",
            "model": settings.VLM_MODEL,
            "item_placed_into_clothing_or_bag": None,
            "location_on_body": None,
            "evidence_frames": [],
            "confidence_note": "LM Studio response did not contain a chat completion message.",
            "grid_timestamps_ms": timestamps,
            "verified_at": now_iso,
            "raw_response": resp.text[:1000],
            "error": str(exc)[:500],
        }

    try:
        parsed = _parse_vlm_json(raw_content)
        return _normalize_parsed_result(parsed, timestamps, raw_content)
    except Exception as exc:
        logger.warning("Failed parsing VLM JSON output: %s | raw=%s", exc, raw_content[:300])
        return {
            "vlm_status": "parse_error",
            "model": settings.VLM_MODEL,
            "item_placed_into_clothing_or_bag": None,
            "location_on_body": None,
            "evidence_frames": [],
            "confidence_note": "VLM responded, but output could not be parsed as strict JSON.",
            "grid_timestamps_ms": timestamps,
            "verified_at": now_iso,
            "raw_response": raw_content[:2000],
            "error": str(exc)[:500],
        }


def verify_event_with_vlm(db: Session, event_id: uuid.UUID) -> dict[str, Any] | None:
    """Verify a reconstructed event with Stage 2 VLM and persist the JSON result on the event."""
    event = db.scalar(
        select(Event)
        .where(Event.id == event_id)
        .options(selectinload(Event.participants))
    )
    if event is None:
        return None

    video = db.get(Video, event.video_id)
    if video is None:
        return None

    primary_track: str | None = None
    for part in event.participants:
        if part.relationship_type == "INVOLVES_PERSON" and part.track_id:
            primary_track = part.track_id
            break

    result = verify_window_with_vlm(
        db=db,
        video=video,
        start_ms=event.start_ms,
        end_ms=event.end_ms,
        track_id=primary_track,
    )

    event.vlm_verification_json = result
    db.commit()
    db.refresh(event)

    logger.info(
        "VLM verification for %s (%s): status=%s placed=%s location=%s frames=%s",
        event.event_code,
        event.id,
        result["vlm_status"],
        result["item_placed_into_clothing_or_bag"],
        result["location_on_body"],
        result["evidence_frames"],
    )
    return result


def _build_sliding_windows(
    start_ms: int,
    end_ms: int,
    window_ms: int = SCAN_WINDOW_MS,
    step_ms: int = SCAN_STEP_MS,
) -> list[tuple[int, int]]:
    s = max(0, int(start_ms))
    e = max(s, int(end_ms))
    if e - s <= window_ms:
        return [(s, e)]

    windows: list[tuple[int, int]] = []
    cur = s
    while cur + window_ms < e:
        windows.append((cur, cur + window_ms))
        cur += step_ms
    tail_start = max(s, e - window_ms)
    if not windows or windows[-1][1] < e:
        if not windows or tail_start > windows[-1][0]:
            windows.append((tail_start, e))
    return windows


def _next_event_code_number(db: Session, video_id: uuid.UUID) -> int:
    codes = list(
        db.scalars(select(Event.event_code).where(Event.video_id == video_id)).all()
    )
    max_num = 0
    for code in codes:
        m = re.search(r"(\d+)$", code or "")
        if m:
            max_num = max(max_num, int(m.group(1)))
    return max_num + 1


def _save_vlm_evidence_snapshots(
    db: Session,
    video: Video,
    event: Event,
    track_id: str | None,
    result: dict[str, Any],
) -> None:
    """Save up to 3 annotated JPEG evidence snapshots matching the VLM's cited frames."""
    video_path = Path(video.file_path)
    if not video_path.exists():
        return

    timestamps: list[int] = result.get("grid_timestamps_ms") or []
    cited_frames: list[int] = result.get("evidence_frames") or []

    # Map up to 3 representative timestamps to start/peak/end evidence roles
    chosen_ts: list[int] = []
    for fnum in cited_frames:
        if 1 <= fnum <= len(timestamps):
            ts = timestamps[fnum - 1]
            if ts not in chosen_ts:
                chosen_ts.append(ts)
    if not chosen_ts:
        if timestamps:
            chosen_ts = [timestamps[0], timestamps[len(timestamps) // 2], timestamps[-1]]
        else:
            chosen_ts = [event.start_ms, event.end_ms]

    if len(chosen_ts) > 3:
        chosen_ts = [chosen_ts[0], chosen_ts[len(chosen_ts) // 2], chosen_ts[-1]]

    dedup_ts: list[int] = []
    for ts in chosen_ts:
        if all(abs(ts - prev) >= 150 for prev in dedup_ts):
            dedup_ts.append(ts)

    roles = ["start_frame", "peak_frame", "end_frame"]
    targets = list(zip(roles, dedup_ts))
    if len(targets) == 1:
        targets = [("peak_frame", dedup_ts[0])]
    elif len(targets) == 2:
        targets = [("start_frame", dedup_ts[0]), ("end_frame", dedup_ts[1])]

    det_stmt = select(Detection).where(
        Detection.video_id == video.id,
        Detection.object_class == "person",
    )
    if track_id:
        det_stmt = det_stmt.where(Detection.track_id == track_id)
    dets = list(db.scalars(det_stmt.order_by(Detection.timestamp_ms.asc())).all())

    evidence_dir = settings.EVIDENCE_DIR / str(video.id)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    try:
        native_fps = float(video.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for ev_type, ts_ms in targets:
            frame_idx = int(round((ts_ms / 1000.0) * native_fps))
            if total_frames > 0:
                frame_idx = max(0, min(total_frames - 1, frame_idx))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            closest = _find_ev_det(dets, ts_ms)
            annotated = _annotate_evidence_frame(
                frame, closest, event.event_code, ev_type, ts_ms
            )
            filename = f"{event.event_code}_{ev_type}_{ts_ms}ms.jpg"
            out_path = evidence_dir / filename
            cv2.imwrite(str(out_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            db.add(
                EventEvidence(
                    event_id=event.id,
                    timestamp_ms=ts_ms,
                    frame_path=str(out_path),
                    evidence_type=ev_type,
                )
            )
    finally:
        cap.release()


def scan_video_with_vlm(video_id: uuid.UUID, db: Session) -> dict[str, Any] | None:
    """Independently scan a video (by person track or 6s sliding windows) using Qwen2.5-VL.

    Works even when YOLO/pose heuristics produced 0 signals and 0 events.
    Whenever item_placed_into_clothing_or_bag is True, creates a persisted
    Event (event_type='vlm_concealment_candidate') with evidence snapshots and VLM metadata.
    """
    video = db.get(Video, video_id)
    if video is None:
        return None

    # Determine video duration in ms
    duration_ms = int(round(video.duration_sec * 1000)) if video.duration_sec else 0
    if duration_ms <= 0:
        video_path = Path(video.file_path)
        if video_path.exists():
            cap = cv2.VideoCapture(str(video_path))
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if fps > 0 and fc > 0:
                    duration_ms = int(round((fc / fps) * 1000))
            cap.release()
    if duration_ms <= 0:
        duration_ms = SCAN_WINDOW_MS

    # Build scan plan: iterate person tracks if available, else full video sliding windows
    person_tracks = list(
        db.scalars(
            select(TrackedObject)
            .where(
                TrackedObject.video_id == video_id,
                TrackedObject.object_class == "person",
            )
            .order_by(TrackedObject.first_seen_ms.asc(), TrackedObject.track_id.asc())
        ).all()
    )

    plan: list[tuple[str | None, int, int]] = []
    if person_tracks:
        for tr in person_tracks:
            # Expand very short track intervals slightly? Only keep valid bounds
            w_start = max(0, int(tr.first_seen_ms))
            w_end = min(duration_ms, int(tr.last_seen_ms)) if duration_ms > 0 else int(tr.last_seen_ms)
            if w_end < w_start:
                w_end = w_start
            for s_ms, e_ms in _build_sliding_windows(w_start, w_end):
                plan.append((tr.track_id, s_ms, e_ms))
    else:
        for s_ms, e_ms in _build_sliding_windows(0, duration_ms):
            plan.append((None, s_ms, e_ms))

    results: list[dict[str, Any]] = []
    events_created = 0
    cleared_old_vlm_events = False
    next_code_num = _next_event_code_number(db, video_id)
    overall_status = "verified"

    for track_id, start_ms, end_ms in plan:
        verification = verify_window_with_vlm(
            db=db,
            video=video,
            start_ms=start_ms,
            end_ms=end_ms,
            track_id=track_id,
        )
        v_status = verification["vlm_status"]

        # Abort cleanly on offline/disabled LM Studio without deleting existing VLM events
        if v_status in {"unavailable", "disabled"}:
            overall_status = v_status
            results.append(
                {
                    "track_id": track_id,
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "event_code": None,
                    "event_id": None,
                    "verification": verification,
                }
            )
            break

        # Clear prior auto-generated VLM scan events once we confirm LM Studio is responding
        if not cleared_old_vlm_events and v_status in {"verified", "parse_error"}:
            db.execute(
                delete(Event).where(
                    Event.video_id == video_id,
                    Event.event_type == "vlm_concealment_candidate",
                )
            )
            db.commit()
            cleared_old_vlm_events = True
            next_code_num = _next_event_code_number(db, video_id)

        if v_status != "verified" and overall_status == "verified":
            overall_status = v_status

        created_code: str | None = None
        created_id: uuid.UUID | None = None

        if v_status == "verified" and verification.get("item_placed_into_clothing_or_bag") is True:
            created_code = f"E-{next_code_num:03d}"
            next_code_num += 1
            location = verification.get("location_on_body") or "clothing/bag"
            note = verification.get("confidence_note") or ""
            frames = verification.get("evidence_frames") or []
            actor = track_id or "person"
            frames_label = ", ".join(f"Frame {n}" for n in frames) if frames else "sampled frames"

            title = f"{created_code}: VLM-detected clothing/bag placement ({actor} · {location})"
            description = (
                f"Stage 2 VLM scan ({verification['model']}) observed {actor} placing an item "
                f"near/into {location} during {_format_ms(start_ms)}–{_format_ms(end_ms)} "
                f"(cited {frames_label}). {note} "
                "Human review required; this describes physical motion only and does not determine intent."
            )

            event = Event(
                id=uuid.uuid4(),
                video_id=video_id,
                event_code=created_code,
                event_type="vlm_concealment_candidate",
                start_ms=start_ms,
                end_ms=end_ms,
                title=title,
                description=description,
                steps_json=[],
                vlm_verification_json=verification,
                review_status="unreviewed",
            )
            db.add(event)
            db.flush()

            if track_id:
                db.add(
                    EventParticipant(
                        event_id=event.id,
                        track_id=track_id,
                        zone_id=None,
                        relationship_type="INVOLVES_PERSON",
                    )
                )

            _save_vlm_evidence_snapshots(db, video, event, track_id, verification)
            db.commit()
            created_id = event.id
            events_created += 1

        results.append(
            {
                "track_id": track_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "event_code": created_code,
                "event_id": created_id,
                "verification": verification,
            }
        )

    logger.info(
        "VLM video scan for %s: status=%s windows_scanned=%d events_created=%d",
        video_id,
        overall_status,
        len(results),
        events_created,
    )
    return {
        "status": overall_status,
        "windows_scanned": len(results),
        "events_created": events_created,
        "results": results,
    }
