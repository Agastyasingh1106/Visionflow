import logging
import uuid
from collections import defaultdict
from typing import Any

import cv2
import numpy as np
from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from app.models.db_models import Detection, Interaction, Zone

logger = logging.getLogger(__name__)

# COCO 17 keypoint indices
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12

# Deterministic interaction signal thresholds
WRIST_CONF_THRESHOLD = 0.30
TORSO_KP_CONF_THRESHOLD = 0.25
SHELF_PROXIMITY_MARGIN = 0.04    # normalized distance (~4% of frame)
MIN_SHELF_REACH_MS = 400         # >= 0.4s
MIN_TORSO_LINGER_MS = 300        # >= 0.3s (relaxed from 0.5s to catch brief tuck-ins)
SHELF_TO_TORSO_WINDOW_MS = 3500  # wrist moved from shelf to torso within 3.5s
SEGMENT_GAP_TOLERANCE_MS = 600   # tolerate brief occlusion dropouts (1-3 frames @ 10fps)


def _format_ms(ms: int) -> str:
    total_sec = max(0, ms) / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec % 60
    return f"{mins:02d}:{secs:04.1f}"


def _build_polygon(points: list[list[float]]) -> np.ndarray:
    arr = np.array([[float(p[0]), float(p[1])] for p in points], dtype=np.float32)
    return arr.reshape((-1, 1, 2))


def _point_signed_distance(polygon: np.ndarray, x: float, y: float) -> float:
    return float(cv2.pointPolygonTest(polygon, (float(x), float(y)), measureDist=True))


def _extract_valid_wrists(
    keypoints: list[list[float]] | None,
) -> list[tuple[str, float, float, float]]:
    if not keypoints or len(keypoints) <= RIGHT_WRIST:
        return []
    wrists: list[tuple[str, float, float, float]] = []
    for label, idx in (("left", LEFT_WRIST), ("right", RIGHT_WRIST)):
        kp = keypoints[idx]
        if len(kp) >= 3 and kp[2] > WRIST_CONF_THRESHOLD:
            wrists.append((label, float(kp[0]), float(kp[1]), float(kp[2])))
    return wrists


def _compute_torso_region(
    det: Detection,
) -> tuple[float, float, float, float]:
    """Return normalized (x1, y1, x2, y2) for the person's inner chest/jacket region."""
    bw = det.bbox_x2 - det.bbox_x1
    bh = det.bbox_y2 - det.bbox_y1
    kpts = det.keypoints_json

    if kpts and len(kpts) > RIGHT_HIP:
        shoulders = [
            kpts[i]
            for i in (LEFT_SHOULDER, RIGHT_SHOULDER)
            if len(kpts[i]) >= 3 and kpts[i][2] > TORSO_KP_CONF_THRESHOLD
        ]
        hips = [
            kpts[i]
            for i in (LEFT_HIP, RIGHT_HIP)
            if len(kpts[i]) >= 3 and kpts[i][2] > TORSO_KP_CONF_THRESHOLD
        ]
        if shoulders and hips:
            sh_xs = [p[0] for p in shoulders]
            sh_ys = [p[1] for p in shoulders]
            hp_xs = [p[0] for p in hips]
            hp_ys = [p[1] for p in hips]

            torso_y1 = min(sh_ys)
            torso_y2 = max(hp_ys)
            if torso_y2 > torso_y1 + 0.02:
                center_x = sum(sh_xs + hp_xs) / len(sh_xs + hp_xs)
                sh_span = abs(sh_xs[0] - sh_xs[1]) if len(sh_xs) == 2 else 0.0
                hp_span = abs(hp_xs[0] - hp_xs[1]) if len(hp_xs) == 2 else 0.0
                half_w = max(sh_span, hp_span, bw * 0.42) * 0.58
                return (
                    center_x - half_w,
                    torso_y1,
                    center_x + half_w,
                    torso_y2,
                )

    # Geometric fallback when torso keypoints are partially occluded
    x_pad = bw * 0.16
    return (
        det.bbox_x1 + x_pad,
        det.bbox_y1 + bh * 0.22,
        det.bbox_x2 - x_pad,
        det.bbox_y1 + bh * 0.60,
    )


def _flush_segment(
    active: dict[str, Any] | None,
    min_duration_ms: int,
) -> dict[str, Any] | None:
    if active is None:
        return None
    if (active["end_ms"] - active["start_ms"]) >= min_duration_ms:
        return active
    return None


def analyze_interactions(db: Session, video_id: uuid.UUID) -> list[Interaction]:
    """Compute explainable spatial/temporal interaction signals from saved detections and zones."""
    zones = list(
        db.scalars(select(Zone).where(Zone.video_id == video_id)).all()
    )
    compiled_zones: list[tuple[Zone, np.ndarray]] = [
        (zone, _build_polygon(zone.polygon_json))
        for zone in zones
        if zone.polygon_json and len(zone.polygon_json) >= 3
    ]
    shelf_zones = [(z, poly) for z, poly in compiled_zones if z.zone_type == "shelf"]

    # Delete prior computed interactions before writing fresh results
    db.execute(delete(Interaction).where(Interaction.video_id == video_id))

    if not compiled_zones:
        # No zones drawn: we can still analyze person-object interactions (hand near torso / conceal)
        # without needing a shelf polygon. Return interactions that do not depend on zones.
        logger.warning(
            "No zones defined for video %s. Detecting person-object interactions using "
            "torso/wrist proximity only. Draw a shelf zone for richer shelf-reach detection.",
            video_id,
        )
    elif not shelf_zones:
        logger.warning(
            "No shelf zones defined for video %s. Hand-near-torso concealment candidates "
            "will still be detected, but hand-near-shelf detection is disabled.",
            video_id,
        )

    person_dets = list(
        db.scalars(
            select(Detection)
            .where(
                Detection.video_id == video_id,
                Detection.object_class == "person",
                Detection.track_id.is_not(None),
            )
            .order_by(
                Detection.track_id.asc(),
                Detection.timestamp_ms.asc(),
                Detection.frame_index.asc(),
            )
        ).all()
    )

    tracks: dict[str, list[Detection]] = defaultdict(list)
    for det in person_dets:
        if det.track_id:
            tracks[det.track_id].append(det)

    rows_to_insert: list[dict[str, Any]] = []

    for track_id, dets in tracks.items():
        # 1) Zone entry / exit using bottom-center of person bbox
        zone_inside_state: dict[uuid.UUID, bool] = {z.id: False for z, _ in compiled_zones}

        # 2) Hand near shelf segmentation per shelf zone
        active_shelf_reach: dict[uuid.UUID, dict[str, Any] | None] = {
            z.id: None for z, _ in shelf_zones
        }
        completed_shelf_reaches: list[dict[str, Any]] = []

        # 3) Wrist near torso segmentation
        active_torso_span: dict[str, Any] | None = None
        completed_torso_spans: list[dict[str, Any]] = []

        for det in dets:
            ts = det.timestamp_ms
            foot_x = (det.bbox_x1 + det.bbox_x2) * 0.5
            foot_y = det.bbox_y2

            # Zone entry / exit
            for zone, poly in compiled_zones:
                is_inside = _point_signed_distance(poly, foot_x, foot_y) >= 0.0
                was_inside = zone_inside_state[zone.id]
                if is_inside and not was_inside:
                    rows_to_insert.append(
                        {
                            "video_id": video_id,
                            "track_id": track_id,
                            "interaction_type": "zone_entry",
                            "zone_id": zone.id,
                            "start_ms": ts,
                            "end_ms": ts,
                            "confidence": round(float(det.confidence), 3),
                            "description": (
                                f"{track_id} entered '{zone.name}' ({zone.zone_type}) "
                                f"at {_format_ms(ts)}."
                            ),
                        }
                    )
                elif not is_inside and was_inside:
                    rows_to_insert.append(
                        {
                            "video_id": video_id,
                            "track_id": track_id,
                            "interaction_type": "zone_exit",
                            "zone_id": zone.id,
                            "start_ms": ts,
                            "end_ms": ts,
                            "confidence": round(float(det.confidence), 3),
                            "description": (
                                f"{track_id} exited '{zone.name}' ({zone.zone_type}) "
                                f"at {_format_ms(ts)}."
                            ),
                        }
                    )
                zone_inside_state[zone.id] = is_inside

            # Wrist keypoints (conf > 0.30)
            wrists = _extract_valid_wrists(det.keypoints_json)

            # Hand near shelf / reach
            for zone, poly in shelf_zones:
                best_wrist_conf = 0.0
                near_shelf = False
                for _side, wx, wy, wconf in wrists:
                    dist = _point_signed_distance(poly, wx, wy)
                    if dist >= -SHELF_PROXIMITY_MARGIN:
                        near_shelf = True
                        if wconf > best_wrist_conf:
                            best_wrist_conf = wconf

                cur = active_shelf_reach[zone.id]
                if near_shelf:
                    if cur is not None and (ts - cur["end_ms"]) <= SEGMENT_GAP_TOLERANCE_MS:
                        cur["end_ms"] = ts
                        cur["confs"].append(best_wrist_conf)
                    else:
                        finished = _flush_segment(cur, MIN_SHELF_REACH_MS)
                        if finished is not None:
                            completed_shelf_reaches.append(finished)
                        active_shelf_reach[zone.id] = {
                            "zone": zone,
                            "start_ms": ts,
                            "end_ms": ts,
                            "confs": [best_wrist_conf],
                        }
                elif cur is not None and (ts - cur["end_ms"]) > SEGMENT_GAP_TOLERANCE_MS:
                    finished = _flush_segment(cur, MIN_SHELF_REACH_MS)
                    if finished is not None:
                        completed_shelf_reaches.append(finished)
                    active_shelf_reach[zone.id] = None

            # Hand near torso / jacket region
            tx1, ty1, tx2, ty2 = _compute_torso_region(det)
            torso_wrist_conf = 0.0
            in_torso = False
            for _side, wx, wy, wconf in wrists:
                if tx1 <= wx <= tx2 and ty1 <= wy <= ty2:
                    in_torso = True
                    if wconf > torso_wrist_conf:
                        torso_wrist_conf = wconf

            if in_torso:
                if (
                    active_torso_span is not None
                    and (ts - active_torso_span["end_ms"]) <= SEGMENT_GAP_TOLERANCE_MS
                ):
                    active_torso_span["end_ms"] = ts
                    active_torso_span["confs"].append(torso_wrist_conf)
                else:
                    finished = _flush_segment(active_torso_span, MIN_TORSO_LINGER_MS)
                    if finished is not None:
                        completed_torso_spans.append(finished)
                    active_torso_span = {
                        "start_ms": ts,
                        "end_ms": ts,
                        "confs": [torso_wrist_conf],
                    }
            elif (
                active_torso_span is not None
                and (ts - active_torso_span["end_ms"]) > SEGMENT_GAP_TOLERANCE_MS
            ):
                finished = _flush_segment(active_torso_span, MIN_TORSO_LINGER_MS)
                if finished is not None:
                    completed_torso_spans.append(finished)
                active_torso_span = None

        # Flush trailing open segments at end of track
        for zone_id, seg in active_shelf_reach.items():
            finished = _flush_segment(seg, MIN_SHELF_REACH_MS)
            if finished is not None:
                completed_shelf_reaches.append(finished)
            active_shelf_reach[zone_id] = None

        finished_torso = _flush_segment(active_torso_span, MIN_TORSO_LINGER_MS)
        if finished_torso is not None:
            completed_torso_spans.append(finished_torso)

        # Emit hand_near_shelf events
        completed_shelf_reaches.sort(key=lambda s: s["start_ms"])
        for seg in completed_shelf_reaches:
            zone: Zone = seg["zone"]
            avg_conf = sum(seg["confs"]) / len(seg["confs"])
            rows_to_insert.append(
                {
                    "video_id": video_id,
                    "track_id": track_id,
                    "interaction_type": "hand_near_shelf",
                    "zone_id": zone.id,
                    "start_ms": seg["start_ms"],
                    "end_ms": seg["end_ms"],
                    "confidence": round(min(0.99, max(0.30, avg_conf)), 3),
                    "description": (
                        f"{track_id} wrist remained inside or near shelf zone "
                        f"'{zone.name}' ({_format_ms(seg['start_ms'])}–{_format_ms(seg['end_ms'])})."
                    ),
                }
            )

        # Emit hand_near_torso_concealment_candidate events when preceded by shelf reach.
        # If no shelf zone is defined (e.g. user hasn't drawn one), fall back to
        # using the person track's own first-seen as the "approach" anchor so
        # concealment is still detectable without a shelf polygon.
        used_shelf_indices: set[int] = set()
        for torso_seg in completed_torso_spans:
            t_start = torso_seg["start_ms"]
            t_end = torso_seg["end_ms"]

            matched_idx: int | None = None
            matched_anchor: dict[str, Any] | None = None

            if completed_shelf_reaches:
                for idx, sh_seg in enumerate(completed_shelf_reaches):
                    if idx in used_shelf_indices:
                        continue
                    sh_end = sh_seg["end_ms"]
                    sh_start = sh_seg["start_ms"]
                    if sh_start <= t_start + 300 and (t_start - sh_end) <= SHELF_TO_TORSO_WINDOW_MS:
                        matched_idx = idx
                        matched_anchor = sh_seg
            else:
                # No shelf zone: anchor the concealment window to the start of the
                # person's track so the sequence remains traceable end-to-end.
                matched_idx = -1
                matched_anchor = {
                    "start_ms": min(d.timestamp_ms for d in dets),
                    "end_ms": min(d.timestamp_ms for d in dets),
                    "zone": None,
                    "confs": [0.0],
                }

            if matched_idx is None or matched_anchor is None:
                continue

            used_shelf_indices.add(matched_idx)
            sh_seg = matched_anchor
            zone = sh_seg["zone"]

            avg_shelf_conf = sum(sh_seg["confs"]) / max(1, len(sh_seg["confs"]))
            avg_torso_conf = sum(torso_seg["confs"]) / len(torso_seg["confs"])
            blended_conf = round(
                min(0.95, max(0.35, (avg_shelf_conf + avg_torso_conf) * 0.5)), 3
            )

            event_start = int(sh_seg["start_ms"])
            event_end = max(event_start, t_end)
            rows_to_insert.append(
                {
                    "video_id": video_id,
                    "track_id": track_id,
                    "interaction_type": "hand_near_torso_concealment_candidate",
                    "zone_id": zone.id if zone is not None else None,
                    "start_ms": event_start,
                    "end_ms": event_end,
                    "confidence": blended_conf,
                    "description": (
                        f"{track_id} wrist moved from "
                        f"{zone.name if zone is not None else 'origin'} "
                        f"toward torso/jacket region "
                        f"({_format_ms(event_start)}-{_format_ms(event_end)}). "
                        "Human review required; legitimate action cannot be ruled out."
                    ),
                }
            )

    rows_to_insert.sort(key=lambda r: (r["start_ms"], r["track_id"], r["interaction_type"]))

    if rows_to_insert:
        db.execute(insert(Interaction), rows_to_insert)

    db.commit()

    saved = list(
        db.scalars(
            select(Interaction)
            .where(Interaction.video_id == video_id)
            .order_by(Interaction.start_ms.asc(), Interaction.id.asc())
        ).all()
    )
    logger.info(
        "Analyzed interactions for video %s across %d zones: found %d signals.",
        video_id,
        len(compiled_zones),
        len(saved),
    )
    return saved
