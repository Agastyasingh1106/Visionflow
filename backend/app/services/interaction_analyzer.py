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
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12

# Deterministic interaction & kinematic thresholds (tuned for high precision & recall)
WRIST_CONF_THRESHOLD = 0.30
TORSO_KP_CONF_THRESHOLD = 0.25
SMOOTH_WINDOW = 3                  # frames for confidence-weighted keypoint smoothing
SMOOTH_MAX_DT_MS = 300             # max time delta for smoothing neighbors

SHELF_PROXIMITY_MARGIN = 0.04      # normalized distance (~4% of frame)
MIN_SHELF_REACH_MS = 400           # >= 0.4s
SHELF_TO_TORSO_WINDOW_MS = 3500    # wrist moved from shelf to torso within 3.5s
SEGMENT_GAP_TOLERANCE_MS = 500     # tolerate brief occlusion dropouts

# Kinematic concealment-candidate safeguards (reduce false positives)
MIN_PERSON_HEIGHT_WITH_ZONE = 0.20
MIN_PERSON_HEIGHT_NO_ZONE = 0.25
MIN_FACE_CONF_WITH_ZONE = 0.30     # rejects fully back-facing occluded hands
MIN_FACE_CONF_NO_ZONE = 0.60       # requires clear front / 3/4 view when no zone drawn
OUTWARD_REACH_LAT_RATIO = 1.30     # wrist lateral distance / shoulder half-width
REACH_TO_TUCK_WINDOW_MS = 3000     # outward reach must precede inward tuck within 3.0s
MIN_TORSO_LINGER_WITH_ZONE_MS = 400
MIN_BIMANUAL_LINGER_MS = 500       # >= 0.5s bimanual torso engagement
MIN_BIMANUAL_FRAMES = 6            # sustained across >= 6 sampled frames
CANDIDATE_MERGE_GAP_MS = 2000      # merge consecutive tuck/adjust segments into 1 signal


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


def _smooth_track_keypoints(
    dets: list[Detection], window: int = SMOOTH_WINDOW
) -> list[list[list[float]] | None]:
    """Confidence-weighted temporal moving average per track to suppress pose jitter."""
    n = len(dets)
    radius = window // 2
    smoothed_all: list[list[list[float]] | None] = []

    for i in range(n):
        base = dets[i].keypoints_json
        if not base or len(base) < 17:
            smoothed_all.append(None)
            continue

        cur_ts = dets[i].timestamp_ms
        frame_kpts: list[list[float]] = []
        for k in range(17):
            wx = 0.0
            wy = 0.0
            w_sum = 0.0
            cnt = 0
            for j in range(max(0, i - radius), min(n, i + radius + 1)):
                if abs(dets[j].timestamp_ms - cur_ts) > SMOOTH_MAX_DT_MS:
                    continue
                kj = dets[j].keypoints_json
                if not kj or len(kj) < 17 or len(kj[k]) < 3:
                    continue
                conf = float(kj[k][2])
                if conf >= 0.20:
                    wx += float(kj[k][0]) * conf
                    wy += float(kj[k][1]) * conf
                    w_sum += conf
                    cnt += 1
            if cnt > 0 and w_sum > 0.0:
                frame_kpts.append([wx / w_sum, wy / w_sum, w_sum / cnt])
            else:
                frame_kpts.append(
                    [float(base[k][0]), float(base[k][1]), float(base[k][2])]
                )
        smoothed_all.append(frame_kpts)

    return smoothed_all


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


def _get_face_visibility_conf(keypoints: list[list[float]] | None) -> float:
    """Return max confidence among nose and eyes (proxy for front/3-4 facing orientation)."""
    if not keypoints or len(keypoints) <= RIGHT_EYE:
        return 0.0
    return max(
        float(keypoints[idx][2]) if len(keypoints[idx]) >= 3 else 0.0
        for idx in (NOSE, LEFT_EYE, RIGHT_EYE)
    )


def _compute_torso_geometry(
    det: Detection, kpts: list[list[float]] | None
) -> dict[str, float] | None:
    """Compute inner torso region, expanded jacket-front region, center_x, and half_width."""
    bw = max(1e-4, det.bbox_x2 - det.bbox_x1)
    bh = max(1e-4, det.bbox_y2 - det.bbox_y1)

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
                half_w = max(sh_span, hp_span, bw * 0.38) * 0.56
                return {
                    "tx1": center_x - half_w,
                    "ty1": torso_y1,
                    "tx2": center_x + half_w,
                    "ty2": torso_y2,
                    "ex1": center_x - half_w * 1.25,
                    "ey1": torso_y1 - 0.03 * bh,
                    "ex2": center_x + half_w * 1.25,
                    "ey2": torso_y2 + 0.06 * bh,
                    "cx": center_x,
                    "half_w": max(half_w, 1e-4),
                    "bh": bh,
                    "used_kp": 1.0,
                }

    # Geometric fallback when torso keypoints are occluded (not used for no-zone concealment)
    x_pad = bw * 0.16
    cx = (det.bbox_x1 + det.bbox_x2) * 0.5
    half_w = max(bw * 0.34, 1e-4)
    return {
        "tx1": det.bbox_x1 + x_pad,
        "ty1": det.bbox_y1 + bh * 0.22,
        "tx2": det.bbox_x2 - x_pad,
        "ty2": det.bbox_y1 + bh * 0.60,
        "ex1": cx - half_w * 1.2,
        "ey1": det.bbox_y1 + bh * 0.19,
        "ex2": cx + half_w * 1.2,
        "ey2": det.bbox_y1 + bh * 0.66,
        "cx": cx,
        "half_w": half_w,
        "bh": bh,
        "used_kp": 0.0,
    }


def _flush_segment(
    active: dict[str, Any] | None,
    min_duration_ms: int,
    min_frames: int = 1,
) -> dict[str, Any] | None:
    if active is None:
        return None
    if (active["end_ms"] - active["start_ms"]) >= min_duration_ms and active.get(
        "frame_count", 1
    ) >= min_frames:
        return active
    return None


def _merge_candidate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge adjacent/overlapping concealment candidates for the same track."""
    candidates = [
        r for r in rows if r["interaction_type"] == "hand_near_torso_concealment_candidate"
    ]
    others = [
        r for r in rows if r["interaction_type"] != "hand_near_torso_concealment_candidate"
    ]
    if len(candidates) <= 1:
        return rows

    candidates.sort(key=lambda r: (r["track_id"], r["start_ms"], r["end_ms"]))
    merged: list[dict[str, Any]] = []
    for cand in candidates:
        if (
            merged
            and merged[-1]["track_id"] == cand["track_id"]
            and cand["start_ms"] <= merged[-1]["end_ms"] + CANDIDATE_MERGE_GAP_MS
        ):
            prev = merged[-1]
            prev["start_ms"] = min(prev["start_ms"], cand["start_ms"])
            prev["end_ms"] = max(prev["end_ms"], cand["end_ms"])
            prev["confidence"] = round(max(prev["confidence"], cand["confidence"]), 3)
            if prev["zone_id"] is None and cand["zone_id"] is not None:
                prev["zone_id"] = cand["zone_id"]
            source_label = "shelf reach" if prev["zone_id"] is not None else "outward reach"
            prev["description"] = (
                f"{prev['track_id']} exhibited {source_label} followed by sustained "
                f"hand-to-torso/jacket motion ({_format_ms(prev['start_ms'])}–"
                f"{_format_ms(prev['end_ms'])}). "
                "Human review required; legitimate action cannot be ruled out."
            )
        else:
            merged.append(cand)

    return others + merged


def analyze_interactions(db: Session, video_id: uuid.UUID) -> list[Interaction]:
    """Compute explainable spatial/temporal interaction signals from saved detections and zones.

    Precision/recall improvements over basic point-in-box checks:
    - 3-frame confidence-weighted temporal keypoint smoothing (suppresses pose jitter).
    - Requires a real outward-reach (or shelf-reach) -> inward-torso transition (rejects
      passive texting, standing with folded arms, and resting hands).
    - Checks front/3-4 facing orientation via facial keypoints (rejects back-facing people
      whose hands are merely occluded behind their own torso).
    - Filters tiny distant background people where wrist localization is noisy.
    - Scores candidates using shelf confirmation, bimanual convergence, reach amplitude,
      and keypoint confidence, then merges consecutive tuck/buttoning segments.
    """
    zones = list(db.scalars(select(Zone).where(Zone.video_id == video_id)).all())
    compiled_zones: list[tuple[Zone, np.ndarray]] = [
        (zone, _build_polygon(zone.polygon_json))
        for zone in zones
        if zone.polygon_json and len(zone.polygon_json) >= 3
    ]
    shelf_zones = [(z, poly) for z, poly in compiled_zones if z.zone_type == "shelf"]

    # Delete prior computed interactions before writing fresh results
    db.execute(delete(Interaction).where(Interaction.video_id == video_id))

    if not compiled_zones:
        logger.info(
            "No zones defined for video %s; using kinematic reach->torso mode.",
            video_id,
        )
    elif not shelf_zones:
        logger.info(
            "No shelf zones defined for video %s; shelf-reach disabled, kinematic mode active.",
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
        smoothed_kpts_list = _smooth_track_keypoints(dets)

        # 1) Zone entry / exit using bottom-center of person bbox
        zone_inside_state: dict[uuid.UUID, bool] = {z.id: False for z, _ in compiled_zones}

        # 2) Hand near shelf segmentation per shelf zone
        active_shelf_reach: dict[uuid.UUID, dict[str, Any] | None] = {
            z.id: None for z, _ in shelf_zones
        }
        completed_shelf_reaches: list[dict[str, Any]] = []

        # 3) Kinematic outward reach tracker per wrist
        recent_outward_reach: dict[str, dict[str, Any] | None] = {
            "left": None,
            "right": None,
        }

        # 4) Torso engagement spans (single-wrist inside torso for shelf-confirmed mode;
        #    bimanual inside expanded torso front for kinematic no-zone mode)
        active_torso_span: dict[str, Any] | None = None
        completed_torso_spans: list[dict[str, Any]] = []
        active_bimanual_span: dict[str, Any] | None = None
        completed_bimanual_spans: list[dict[str, Any]] = []

        for det, kpts in zip(dets, smoothed_kpts_list):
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

            # Valid smoothed wrists (conf > 0.30)
            wrists = _extract_valid_wrists(kpts)

            # Hand near shelf / reach (directly observed when shelf zones exist)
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

            # Torso kinematics
            geom = _compute_torso_geometry(det, kpts)
            if geom is None or geom["used_kp"] < 0.5:
                continue

            face_conf = _get_face_visibility_conf(kpts)
            bh = geom["bh"]
            cx = geom["cx"]
            half_w = geom["half_w"]

            # Track outward reach events (wrist extended away from torso center)
            wrist_by_side = {side: (wx, wy, wconf) for side, wx, wy, wconf in wrists}
            for side, (wx, _wy, wconf) in wrist_by_side.items():
                lat_ratio = abs(wx - cx) / half_w
                if lat_ratio >= OUTWARD_REACH_LAT_RATIO and bh >= MIN_PERSON_HEIGHT_WITH_ZONE:
                    recent_outward_reach[side] = {
                        "ts": ts,
                        "lat_ratio": lat_ratio,
                        "conf": wconf,
                    }

            # Single-wrist inside tight torso region (shelf-zone confirmed mode)
            in_torso = False
            best_torso_conf = 0.0
            in_torso_both = False
            lw_near = False
            rw_near = False
            for side, (wx, wy, wconf) in wrist_by_side.items():
                if geom["tx1"] <= wx <= geom["tx2"] and geom["ty1"] <= wy <= geom["ty2"]:
                    in_torso = True
                    best_torso_conf = max(best_torso_conf, wconf)
                if geom["ex1"] <= wx <= geom["ex2"] and geom["ey1"] <= wy <= geom["ey2"]:
                    if side == "left":
                        lw_near = True
                    else:
                        rw_near = True
            in_torso_both = lw_near and rw_near

            if in_torso and bh >= MIN_PERSON_HEIGHT_WITH_ZONE and face_conf >= MIN_FACE_CONF_WITH_ZONE:
                if (
                    active_torso_span is not None
                    and (ts - active_torso_span["end_ms"]) <= SEGMENT_GAP_TOLERANCE_MS
                ):
                    active_torso_span["end_ms"] = ts
                    active_torso_span["frame_count"] += 1
                    active_torso_span["confs"].append(best_torso_conf)
                    active_torso_span["face_confs"].append(face_conf)
                    if in_torso_both:
                        active_torso_span["bimanual_frames"] += 1
                else:
                    finished = _flush_segment(active_torso_span, MIN_TORSO_LINGER_WITH_ZONE_MS)
                    if finished is not None:
                        completed_torso_spans.append(finished)
                    active_torso_span = {
                        "start_ms": ts,
                        "end_ms": ts,
                        "frame_count": 1,
                        "bimanual_frames": 1 if in_torso_both else 0,
                        "confs": [best_torso_conf],
                        "face_confs": [face_conf],
                    }
            elif (
                active_torso_span is not None
                and (ts - active_torso_span["end_ms"]) > SEGMENT_GAP_TOLERANCE_MS
            ):
                finished = _flush_segment(active_torso_span, MIN_TORSO_LINGER_WITH_ZONE_MS)
                if finished is not None:
                    completed_torso_spans.append(finished)
                active_torso_span = None

            # Bimanual torso-front engagement (high-precision kinematic mode without shelf zone)
            if (
                in_torso_both
                and bh >= MIN_PERSON_HEIGHT_NO_ZONE
                and face_conf >= MIN_FACE_CONF_NO_ZONE
            ):
                both_conf = (wrist_by_side["left"][2] + wrist_by_side["right"][2]) * 0.5
                if (
                    active_bimanual_span is not None
                    and (ts - active_bimanual_span["end_ms"]) <= SEGMENT_GAP_TOLERANCE_MS
                ):
                    active_bimanual_span["end_ms"] = ts
                    active_bimanual_span["frame_count"] += 1
                    active_bimanual_span["confs"].append(both_conf)
                    active_bimanual_span["face_confs"].append(face_conf)
                else:
                    finished = _flush_segment(
                        active_bimanual_span, MIN_BIMANUAL_LINGER_MS, MIN_BIMANUAL_FRAMES
                    )
                    if finished is not None:
                        completed_bimanual_spans.append(finished)

                    # Anchor to best preceding outward reach within window
                    best_reach: dict[str, Any] | None = None
                    for side in ("left", "right"):
                        rr = recent_outward_reach[side]
                        if rr is not None and 0 <= (ts - rr["ts"]) <= REACH_TO_TUCK_WINDOW_MS:
                            if best_reach is None or rr["lat_ratio"] > best_reach["lat_ratio"]:
                                best_reach = {**rr, "side": side}

                    active_bimanual_span = {
                        "start_ms": ts,
                        "end_ms": ts,
                        "frame_count": 1,
                        "confs": [both_conf],
                        "face_confs": [face_conf],
                        "reach": best_reach,
                    }
            elif (
                active_bimanual_span is not None
                and (ts - active_bimanual_span["end_ms"]) > SEGMENT_GAP_TOLERANCE_MS
            ):
                finished = _flush_segment(
                    active_bimanual_span, MIN_BIMANUAL_LINGER_MS, MIN_BIMANUAL_FRAMES
                )
                if finished is not None:
                    completed_bimanual_spans.append(finished)
                active_bimanual_span = None

        # Flush trailing open segments
        for zone_id, seg in active_shelf_reach.items():
            finished = _flush_segment(seg, MIN_SHELF_REACH_MS)
            if finished is not None:
                completed_shelf_reaches.append(finished)
            active_shelf_reach[zone_id] = None

        finished_torso = _flush_segment(active_torso_span, MIN_TORSO_LINGER_WITH_ZONE_MS)
        if finished_torso is not None:
            completed_torso_spans.append(finished_torso)

        finished_bimanual = _flush_segment(
            active_bimanual_span, MIN_BIMANUAL_LINGER_MS, MIN_BIMANUAL_FRAMES
        )
        if finished_bimanual is not None:
            completed_bimanual_spans.append(finished_bimanual)

        # Emit directly observed hand_near_shelf events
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

        # Emit concealment candidates:
        # Mode A: Shelf-zone confirmed (hand_near_shelf -> torso engagement)
        emitted_shelf_confirmed = False
        used_shelf_indices: set[int] = set()
        if completed_shelf_reaches:
            for torso_seg in completed_torso_spans:
                t_start = torso_seg["start_ms"]
                t_end = torso_seg["end_ms"]

                matched_idx: int | None = None
                for idx, sh_seg in enumerate(completed_shelf_reaches):
                    if idx in used_shelf_indices:
                        continue
                    if (
                        sh_seg["start_ms"] <= t_start + 300
                        and (t_start - sh_seg["end_ms"]) <= SHELF_TO_TORSO_WINDOW_MS
                    ):
                        matched_idx = idx

                if matched_idx is None:
                    continue

                used_shelf_indices.add(matched_idx)
                sh_seg = completed_shelf_reaches[matched_idx]
                zone = sh_seg["zone"]
                avg_shelf_conf = sum(sh_seg["confs"]) / len(sh_seg["confs"])
                avg_torso_conf = sum(torso_seg["confs"]) / len(torso_seg["confs"])
                bimanual_bonus = 0.08 if torso_seg.get("bimanual_frames", 0) >= 3 else 0.0
                score = min(
                    0.95,
                    max(0.40, (avg_shelf_conf + avg_torso_conf) * 0.45 + bimanual_bonus),
                )

                event_start = int(sh_seg["start_ms"])
                event_end = max(event_start, t_end)
                emitted_shelf_confirmed = True
                rows_to_insert.append(
                    {
                        "video_id": video_id,
                        "track_id": track_id,
                        "interaction_type": "hand_near_torso_concealment_candidate",
                        "zone_id": zone.id,
                        "start_ms": event_start,
                        "end_ms": event_end,
                        "confidence": round(score, 3),
                        "description": (
                            f"{track_id} wrist moved from '{zone.name}' toward torso/jacket region "
                            f"({_format_ms(event_start)}–{_format_ms(event_end)}). "
                            "Human review required; legitimate action cannot be ruled out."
                        ),
                    }
                )

        # Mode B: Kinematic reach -> bimanual torso-front tuck (used when no shelf-confirmed
        # candidate fired, e.g., when the user hasn't drawn a shelf polygon yet)
        if not emitted_shelf_confirmed:
            for bm in completed_bimanual_spans:
                reach = bm.get("reach")
                if reach is None:
                    continue
                avg_wrist_conf = sum(bm["confs"]) / len(bm["confs"])
                avg_face_conf = sum(bm["face_confs"]) / len(bm["face_confs"])
                reach_bonus = min(0.10, max(0.0, (reach["lat_ratio"] - 1.25) * 0.25))
                duration_bonus = min(0.10, (bm["end_ms"] - bm["start_ms"]) / 15000.0)
                score = min(
                    0.92,
                    max(
                        0.45,
                        avg_wrist_conf * 0.45
                        + avg_face_conf * 0.30
                        + reach_bonus
                        + duration_bonus,
                    ),
                )
                event_start = int(reach["ts"])
                event_end = max(event_start, int(bm["end_ms"]))
                rows_to_insert.append(
                    {
                        "video_id": video_id,
                        "track_id": track_id,
                        "interaction_type": "hand_near_torso_concealment_candidate",
                        "zone_id": None,
                        "start_ms": event_start,
                        "end_ms": event_end,
                        "confidence": round(score, 3),
                        "description": (
                            f"{track_id} extended {reach['side']} wrist outward and then "
                            f"engaged both hands at torso/jacket front "
                            f"({_format_ms(event_start)}–{_format_ms(event_end)}). "
                            "No shelf zone confirmed; human review required."
                        ),
                    }
                )

    rows_to_insert = _merge_candidate_rows(rows_to_insert)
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
