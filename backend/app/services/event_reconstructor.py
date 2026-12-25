import logging
import shutil
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.models.db_models import (
    Detection,
    Event,
    EventEvidence,
    EventParticipant,
    Interaction,
    Video,
    Zone,
)

logger = logging.getLogger(__name__)

# COCO 17 pose skeleton edges for subtle evidence frame annotations
_POSE_EDGES: tuple[tuple[int, int], ...] = (
    (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

_OBSERVED_TYPES = {"zone_entry", "zone_exit", "hand_near_shelf"}


def _format_ms(ms: int) -> str:
    total_sec = max(0, ms) / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec % 60
    return f"{mins:02d}:{secs:04.1f}"


def _build_step_dict(inter: Interaction, zone_name: str | None) -> dict[str, Any]:
    obs_kind = (
        "observed" if inter.interaction_type in _OBSERVED_TYPES else "inferred_candidate"
    )
    return {
        "interaction_id": inter.id,
        "interaction_type": inter.interaction_type,
        "observation_kind": obs_kind,
        "track_id": inter.track_id,
        "zone_id": str(inter.zone_id) if inter.zone_id else None,
        "zone_name": zone_name,
        "start_ms": inter.start_ms,
        "end_ms": inter.end_ms,
        "confidence": round(float(inter.confidence), 3),
        "description": inter.description,
    }


def _classify_sequence(
    seq: list[Interaction],
    zone_map: dict[uuid.UUID, Zone],
    event_code: str,
    track_id: str,
) -> tuple[str, str, str]:
    types = {item.interaction_type for item in seq}
    has_shelf = "hand_near_shelf" in types
    has_concealment = "hand_near_torso_concealment_candidate" in types
    has_restricted_entry = any(
        item.interaction_type == "zone_entry"
        and item.zone_id is not None
        and item.zone_id in zone_map
        and zone_map[item.zone_id].zone_type == "restricted"
        for item in seq
    )

    zone_names: list[str] = []
    for item in seq:
        if item.zone_id and item.zone_id in zone_map:
            name = zone_map[item.zone_id].name
            if name not in zone_names:
                zone_names.append(name)
    zone_phrase = ", ".join(zone_names) if zone_names else "monitored area"

    start_str = _format_ms(seq[0].start_ms)
    end_str = _format_ms(max(i.end_ms for i in seq))

    if has_concealment and has_shelf:
        event_type = "potential_concealment_sequence"
        title = f"{event_code}: Potential merchandise-handling sequence involving {track_id}"
        description = (
            f"Observed sequence for {track_id} near {zone_phrase} ({start_str}-{end_str}): "
            "shelf reach followed by wrist movement toward torso/jacket region. "
            "Distinction: shelf reach is directly observed; torso motion is an inferred candidate "
            "requiring human review. No determination of intent or theft is made."
        )
    elif has_concealment:
        # Torso concealment detected without a shelf zone (user has not drawn one).
        # Still a concealment candidate; classify appropriately.
        event_type = "potential_concealment_sequence"
        title = f"{event_code}: Potential concealment sequence involving {track_id}"
        description = (
            f"Observed sequence for {track_id} ({start_str}-{end_str}): "
            "wrist movement toward torso/jacket region (no shelf zone defined, "
            "so shelf reach could not be confirmed). Torso motion is an inferred "
            "candidate requiring human review. No determination of intent or theft is made."
        )
    elif has_restricted_entry:
        event_type = "restricted_zone_entry"
        title = f"{event_code}: Restricted zone entry involving {track_id}"
        description = (
            f"Directly observed entry by {track_id} into restricted area ({zone_phrase}) "
            f"during {start_str}–{end_str}. Human review recommended."
        )
    elif has_shelf:
        event_type = "shelf_interaction_sequence"
        title = f"{event_code}: Shelf interaction sequence involving {track_id}"
        description = (
            f"Directly observed wrist proximity near {zone_phrase} by {track_id} "
            f"({start_str}–{end_str}) without subsequent torso-linger candidate signal."
        )
    else:
        event_type = "general_activity_sequence"
        title = f"{event_code}: Activity sequence involving {track_id}"
        description = (
            f"Directly observed zone movement by {track_id} involving {zone_phrase} "
            f"({start_str}–{end_str})."
        )

    return event_type, title, description


def _pick_evidence_timestamps(
    seq: list[Interaction],
    event_type: str,
) -> list[tuple[str, int]]:
    seq_start = min(i.start_ms for i in seq)
    seq_end = max(i.end_ms for i in seq)

    # Peak moment prioritizes torso motion candidate if present, else highest-confidence step
    peak_candidates = [
        i for i in seq if i.interaction_type == "hand_near_torso_concealment_candidate"
    ]
    if event_type == "potential_concealment_sequence" and peak_candidates:
        target = max(peak_candidates, key=lambda i: i.confidence)
    else:
        target = max(seq, key=lambda i: (i.confidence, i.end_ms - i.start_ms))
    peak_ms = (target.start_ms + target.end_ms) // 2

    chosen: list[tuple[str, int]] = [("start_frame", seq_start)]
    if abs(peak_ms - seq_start) >= 150:
        chosen.append(("peak_frame", peak_ms))
    if abs(seq_end - seq_start) >= 150 and all(abs(seq_end - ts) >= 150 for _t, ts in chosen):
        chosen.append(("end_frame", seq_end))
    return chosen


def _annotate_evidence_frame(
    frame: Any,
    det: Detection | None,
    event_code: str,
    evidence_type: str,
    timestamp_ms: int,
) -> Any:
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    if det is not None:
        x1 = int(max(0, min(w - 1, det.bbox_x1 * w)))
        y1 = int(max(0, min(h - 1, det.bbox_y1 * h)))
        x2 = int(max(0, min(w - 1, det.bbox_x2 * w)))
        y2 = int(max(0, min(h - 1, det.bbox_y2 * h)))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (238, 211, 34), 2)

        label = f"{det.track_id or 'person'} {det.confidence * 100:.0f}%"
        cv2.rectangle(annotated, (x1, max(0, y1 - 22)), (x1 + len(label) * 9 + 10, y1), (238, 211, 34), -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )

        # Draw subtle pose skeleton reference (highlighting torso & wrists)
        kpts = det.keypoints_json
        if kpts and len(kpts) >= 17:
            for a, b in _POSE_EDGES:
                pa, pb = kpts[a], kpts[b]
                if len(pa) >= 3 and len(pb) >= 3 and pa[2] > 0.25 and pb[2] > 0.25:
                    pt1 = (int(pa[0] * w), int(pa[1] * h))
                    pt2 = (int(pb[0] * w), int(pb[1] * h))
                    cv2.line(annotated, pt1, pt2, (153, 211, 52), 2, cv2.LINE_AA)
            for idx in (9, 10):  # left & right wrists
                pw = kpts[idx]
                if len(pw) >= 3 and pw[2] > 0.25:
                    cv2.circle(
                        annotated,
                        (int(pw[0] * w), int(pw[1] * h)),
                        5,
                        (133, 113, 251),
                        -1,
                        cv2.LINE_AA,
                    )

    # Subtle bottom-left metadata stamp
    stamp = f"{event_code} | {evidence_type} | {_format_ms(timestamp_ms)}"
    cv2.rectangle(annotated, (8, h - 30), (min(w - 8, 16 + len(stamp) * 8), h - 8), (15, 23, 42), -1)
    cv2.putText(
        annotated,
        stamp,
        (14, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )
    return annotated


def _find_closest_detection(
    dets: list[Detection], target_ms: int, max_diff_ms: int = 400
) -> Detection | None:
    if not dets:
        return None
    best = min(dets, key=lambda d: abs(d.timestamp_ms - target_ms))
    return best if abs(best.timestamp_ms - target_ms) <= max_diff_ms else None


def reconstruct_events(
    db: Session,
    video_id: uuid.UUID,
    gap_threshold_ms: int | None = None,
) -> list[Event]:
    """Group interactions into chronological events, link participants, and extract evidence snapshots."""
    video = db.get(Video, video_id)
    if video is None:
        return []

    gap_ms = settings.EVENT_GAP_THRESHOLD_MS if gap_threshold_ms is None else gap_threshold_ms

    # Idempotent reset: remove old events (cascades participants & evidence) and old snapshots
    db.execute(delete(Event).where(Event.video_id == video_id))
    db.commit()

    evidence_video_dir = settings.EVIDENCE_DIR / str(video_id)
    if evidence_video_dir.exists():
        shutil.rmtree(evidence_video_dir, ignore_errors=True)
    evidence_video_dir.mkdir(parents=True, exist_ok=True)

    zones = list(db.scalars(select(Zone).where(Zone.video_id == video_id)).all())
    zone_map: dict[uuid.UUID, Zone] = {z.id: z for z in zones}

    interactions = list(
        db.scalars(
            select(Interaction)
            .where(Interaction.video_id == video_id)
            .order_by(Interaction.track_id.asc(), Interaction.start_ms.asc(), Interaction.id.asc())
        ).all()
    )
    if not interactions:
        logger.info("No interactions found for video %s; 0 events reconstructed.", video_id)
        return []

    # Group consecutive interactions for the same track_id within gap_ms
    by_track: dict[str, list[Interaction]] = defaultdict(list)
    for inter in interactions:
        by_track[inter.track_id].append(inter)

    sequences: list[tuple[str, list[Interaction]]] = []
    for track_id, items in by_track.items():
        current_seq: list[Interaction] = []
        current_end = 0
        for inter in items:
            if not current_seq:
                current_seq = [inter]
                current_end = inter.end_ms
            elif (inter.start_ms - current_end) <= gap_ms:
                current_seq.append(inter)
                current_end = max(current_end, inter.end_ms)
            else:
                sequences.append((track_id, current_seq))
                current_seq = [inter]
                current_end = inter.end_ms
        if current_seq:
            sequences.append((track_id, current_seq))

    # Sort all reconstructed sequences chronologically
    sequences.sort(
        key=lambda entry: (
            min(i.start_ms for i in entry[1]),
            max(i.end_ms for i in entry[1]),
            entry[0],
        )
    )

    # Pre-load person detections by track_id for evidence snapshot annotations
    dets_by_track: dict[str, list[Detection]] = defaultdict(list)
    person_dets = list(
        db.scalars(
            select(Detection)
            .where(
                Detection.video_id == video_id,
                Detection.track_id.is_not(None),
                Detection.object_class == "person",
            )
            .order_by(Detection.timestamp_ms.asc())
        ).all()
    )
    for det in person_dets:
        if det.track_id:
            dets_by_track[det.track_id].append(det)

    # Open raw video once to extract evidence JPEG snapshots
    cap: cv2.VideoCapture | None = None
    video_path = Path(video.file_path)
    native_fps = float(video.fps or 0.0)
    total_video_frames = 0
    if video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            if native_fps <= 0:
                native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        else:
            logger.warning("Could not open video %s for evidence extraction.", video_path)
            cap.release()
            cap = None

    try:
        for idx, (track_id, seq) in enumerate(sequences, start=1):
            event_code = f"E-{idx:03d}"
            event_type, title, description = _classify_sequence(
                seq, zone_map, event_code, track_id
            )
            start_ms = min(i.start_ms for i in seq)
            end_ms = max(i.end_ms for i in seq)

            seq_sorted = sorted(seq, key=lambda i: (i.start_ms, i.id))
            steps_json = [
                _build_step_dict(
                    inter,
                    zone_map[inter.zone_id].name
                    if inter.zone_id and inter.zone_id in zone_map
                    else None,
                )
                for inter in seq_sorted
            ]

            event = Event(
                id=uuid.uuid4(),
                video_id=video_id,
                event_code=event_code,
                event_type=event_type,
                start_ms=start_ms,
                end_ms=end_ms,
                title=title,
                description=description,
                steps_json=steps_json,
                review_status="unreviewed",
            )
            db.add(event)
            db.flush()

            # Participants: person + involved zones/shelves
            db.add(
                EventParticipant(
                    event_id=event.id,
                    track_id=track_id,
                    zone_id=None,
                    relationship_type="INVOLVES_PERSON",
                )
            )
            seen_zone_rels: set[tuple[uuid.UUID, str]] = set()
            for inter in seq_sorted:
                if inter.zone_id and inter.zone_id in zone_map:
                    zone = zone_map[inter.zone_id]
                    rel = (
                        "INTERACTED_WITH_SHELF"
                        if zone.zone_type == "shelf"
                        and inter.interaction_type
                        in {"hand_near_shelf", "hand_near_torso_concealment_candidate"}
                        else "OCCURRED_IN_ZONE"
                    )
                    key = (zone.id, rel)
                    if key not in seen_zone_rels:
                        seen_zone_rels.add(key)
                        db.add(
                            EventParticipant(
                                event_id=event.id,
                                track_id=track_id,
                                zone_id=zone.id,
                                relationship_type=rel,
                            )
                        )

            # Extract 1–3 key evidence frames
            if cap is not None and native_fps > 0:
                evidence_targets = _pick_evidence_timestamps(seq_sorted, event_type)
                track_dets = dets_by_track.get(track_id, [])

                for ev_type, ts_ms in evidence_targets:
                    frame_idx = int(round((ts_ms / 1000.0) * native_fps))
                    if total_video_frames > 0:
                        frame_idx = max(0, min(total_video_frames - 1, frame_idx))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        logger.warning(
                            "Failed reading frame %d (%dms) for %s in video %s",
                            frame_idx,
                            ts_ms,
                            event_code,
                            video_id,
                        )
                        continue

                    closest_det = _find_closest_detection(track_dets, ts_ms)
                    annotated = _annotate_evidence_frame(
                        frame, closest_det, event_code, ev_type, ts_ms
                    )
                    filename = f"{event_code}_{ev_type}_{ts_ms}ms.jpg"
                    out_path = evidence_video_dir / filename
                    cv2.imwrite(
                        str(out_path),
                        annotated,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 88],
                    )

                    db.add(
                        EventEvidence(
                            event_id=event.id,
                            timestamp_ms=ts_ms,
                            frame_path=str(out_path),
                            evidence_type=ev_type,
                        )
                    )

        db.commit()
    finally:
        if cap is not None:
            cap.release()

    saved = list(
        db.scalars(
            select(Event)
            .where(Event.video_id == video_id)
            .options(selectinload(Event.participants), selectinload(Event.evidence))
            .order_by(Event.start_ms.asc(), Event.event_code.asc())
        ).all()
    )
    logger.info("Reconstructed %d event(s) for video %s.", len(saved), video_id)
    return saved
