import logging
import uuid
from collections import defaultdict
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.models.db_models import (
    AnomalyFlag,
    AnomalyRule,
    Detection,
    Event,
    Interaction,
    TrackedObject,
    Video,
    Zone,
)

logger = logging.getLogger(__name__)

# Object classes treated as portable belongings for unattended-object analysis
_PORTABLE_OBJECT_CLASSES = {"backpack", "handbag", "suitcase"}

# Max gap between consecutive object detections to stay in the same presence window
_PRESENCE_WINDOW_GAP_MS = 2000

# Max distance (normalized bbox-space) between an object and a person bbox to count as nearby
_PERSON_PROXIMITY = 0.25


def _format_ms(ms: int) -> str:
    total_sec = max(0, ms) / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec % 60
    return f"{mins:02d}:{secs:04.1f}"


def _priority_score(
    detection_confidence: float,
    evidence_score: float,
    track_consistency: float,
) -> float:
    """
    Review-priority score in [0, 1].

    This indicates how urgently a human reviewer should look at a flag.
    It is explicitly NOT a probability of guilt or theft.
    Weights come from settings and sum to 1.0.
    """
    w_ev = settings.ANOMALY_PRIORITY_EVIDENCE_WEIGHT
    w_conf = settings.ANOMALY_PRIORITY_CONF_WEIGHT
    w_trk = settings.ANOMALY_PRIORITY_TRACK_WEIGHT

    conf = max(0.0, min(1.0, detection_confidence))
    ev = max(0.0, min(1.0, evidence_score))
    trk = max(0.0, min(1.0, track_consistency))

    score = w_ev * ev + w_conf * conf + w_trk * trk
    return round(max(0.0, min(1.0, score)), 3)


def _classify_severity(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


def get_all_anomaly_rules(db: Session, video_id: uuid.UUID) -> list[AnomalyRule]:
    """Return all rules applying to this video (enabled and disabled)."""
    stmt = (
        select(AnomalyRule)
        .where((AnomalyRule.video_id == video_id) | (AnomalyRule.video_id.is_(None)))
        .order_by(AnomalyRule.created_at.asc())
    )
    return list(db.scalars(stmt).all())


def get_enabled_anomaly_rules(db: Session, video_id: uuid.UUID) -> list[AnomalyRule]:
    """Return enabled rules applying to this video (video-scoped plus store-wide)."""
    stmt = (
        select(AnomalyRule)
        .where(AnomalyRule.enabled)
        .where((AnomalyRule.video_id == video_id) | (AnomalyRule.video_id.is_(None)))
        .order_by(AnomalyRule.created_at.asc())
    )
    return list(db.scalars(stmt).all())


def _find_matching_event(
    events: list[Event], track_id: str, start_ms: int, end_ms: int
) -> Event | None:
    """Find a reconstructed event for the same track overlapping this time window."""
    best: Event | None = None
    best_overlap = 0
    for event in events:
        same_track = any(p.track_id == track_id for p in event.participants)
        if not same_track:
            continue
        overlap = min(event.end_ms, end_ms) - max(event.start_ms, start_ms)
        if overlap > best_overlap:
            best = event
            best_overlap = overlap
    return best


def _track_consistency(track: TrackedObject | None) -> float:
    """
    Estimate tracking quality: longer, consistently-seen tracks score higher.
    A track visible ~30s / 30 sampled frames counts as fully consistent.
    """
    if track is None:
        return 0.0
    duration_ms = max(0, track.last_seen_ms - track.first_seen_ms)
    age_factor = min(1.0, duration_ms / 30_000.0)
    frames_factor = min(1.0, track.total_frames / 30.0)
    return round(0.5 * age_factor + 0.5 * frames_factor, 3)


def _person_nearby(obj_det: Detection, person_dets_at_ts: list[Detection]) -> bool:
    """True if a person bbox center lies within _PERSON_PROXIMITY of the object bbox."""
    obj_cx = (obj_det.bbox_x1 + obj_det.bbox_x2) * 0.5
    obj_cy = (obj_det.bbox_y1 + obj_det.bbox_y2) * 0.5
    for p in person_dets_at_ts:
        pcx = (p.bbox_x1 + p.bbox_x2) * 0.5
        pcy = (p.bbox_y1 + p.bbox_y2) * 0.5
        dist = ((pcx - obj_cx) ** 2 + (pcy - obj_cy) ** 2) ** 0.5
        if dist <= _PERSON_PROXIMITY:
            return True
    return False


def _detect_restricted_area_entries(
    video_id: uuid.UUID,
    rule: AnomalyRule,
    ctx: dict[str, Any],
) -> list[AnomalyFlag]:
    """Flag zone_entry interactions into restricted zones. Directly observed behaviour."""
    zones = ctx["zones"]
    interactions = ctx["interactions"]
    tracks = ctx["tracks"]
    events = ctx["events"]

    config = rule.config_json or {}
    conf_threshold = float(
        config.get("conf_threshold", settings.ANOMALY_RESTRICTED_ENTRY_CONF_THRESHOLD)
    )
    zone_allowlist = {str(z) for z in (config.get("restricted_zone_ids") or [])}

    flags: list[AnomalyFlag] = []

    for inter in interactions:
        if inter.interaction_type != "zone_entry":
            continue
        if inter.zone_id is None or inter.zone_id not in zones:
            continue
        zone = zones[inter.zone_id]
        if zone.zone_type != "restricted":
            continue
        if zone_allowlist and str(zone.id) not in zone_allowlist:
            continue
        if inter.confidence < conf_threshold:
            continue

        track = tracks.get(inter.track_id)
        consistency = _track_consistency(track)
        matching_event = _find_matching_event(events, inter.track_id, inter.start_ms, inter.end_ms)
        evidence_score = 1.0 if matching_event is not None else 0.4

        priority = _priority_score(inter.confidence, evidence_score, consistency)

        flags.append(
            AnomalyFlag(
                video_id=video_id,
                rule_id=rule.id,
                event_id=matching_event.id if matching_event else None,
                track_id=inter.track_id,
                zone_id=inter.zone_id,
                start_ms=inter.start_ms,
                end_ms=max(inter.end_ms, inter.start_ms),
                priority_score=priority,
                severity=_classify_severity(priority),
                description=(
                    f"Directly observed: {inter.track_id} entered restricted zone "
                    f"'{zone.name}' at {_format_ms(inter.start_ms)}. "
                    "Potential anomaly requiring human review; no intent is inferred."
                ),
                review_status="unreviewed",
            )
        )

    return flags


def _detect_unattended_objects(
    video_id: uuid.UUID,
    rule: AnomalyRule,
    ctx: dict[str, Any],
) -> list[AnomalyFlag]:
    """
    Flag portable objects (backpack/handbag/suitcase) whose track shows a contiguous
    stretch of >= unattended_duration_ms with no person bbox nearby.

    The object presence is directly observed; the 'unattended' interpretation is an
    inferred candidate that always requires human review.
    """
    object_dets_by_track = ctx["object_dets_by_track"]
    person_dets_by_ts = ctx["person_dets_by_ts"]
    tracks = ctx["tracks"]
    events = ctx["events"]

    config = rule.config_json or {}
    unattended_duration_ms = int(
        config.get("unattended_duration_ms", settings.ANOMALY_UNATTENDED_DURATION_MS)
    )
    conf_threshold = float(
        config.get("conf_threshold", settings.ANOMALY_UNATTENDED_CONF_THRESHOLD)
    )

    flags: list[AnomalyFlag] = []

    for object_track_id, dets in object_dets_by_track.items():
        dets_sorted = sorted(dets, key=lambda d: d.timestamp_ms)
        if len(dets_sorted) < 2:
            continue

        avg_conf = sum(d.confidence for d in dets_sorted) / len(dets_sorted)
        if avg_conf < conf_threshold:
            continue

        # Split into presence windows separated by > _PRESENCE_WINDOW_GAP_MS gaps
        windows: list[list[Detection]] = []
        current: list[Detection] = [dets_sorted[0]]
        for det in dets_sorted[1:]:
            if det.timestamp_ms - current[-1].timestamp_ms <= _PRESENCE_WINDOW_GAP_MS:
                current.append(det)
            else:
                windows.append(current)
                current = [det]
        windows.append(current)

        for window in windows:
            window_end = window[-1].timestamp_ms

            # Longest contiguous run of samples with no person nearby
            gap_start: int | None = None
            best_start: int | None = None
            best_end: int | None = None
            best_gap = 0

            for det in window:
                nearby = _person_nearby(det, person_dets_by_ts.get(det.timestamp_ms, []))
                if nearby:
                    if gap_start is not None and det.timestamp_ms - gap_start > best_gap:
                        best_gap = det.timestamp_ms - gap_start
                        best_start, best_end = gap_start, det.timestamp_ms
                    gap_start = None
                else:
                    if gap_start is None:
                        gap_start = det.timestamp_ms

            if gap_start is not None and window_end - gap_start > best_gap:
                best_gap = window_end - gap_start
                best_start, best_end = gap_start, window_end

            if best_gap < unattended_duration_ms or best_start is None or best_end is None:
                continue

            track = tracks.get(object_track_id)
            consistency = _track_consistency(track)
            matching_event = _find_matching_event(events, object_track_id, best_start, best_end)
            evidence_score = 1.0 if matching_event is not None else 0.3

            priority = _priority_score(avg_conf, evidence_score, consistency)

            flags.append(
                AnomalyFlag(
                    video_id=video_id,
                    rule_id=rule.id,
                    event_id=matching_event.id if matching_event else None,
                    track_id=object_track_id,
                    zone_id=None,
                    start_ms=best_start,
                    end_ms=best_end,
                    priority_score=priority,
                    severity=_classify_severity(priority),
                    description=(
                        f"Inferred candidate: portable object track {object_track_id} "
                        f"was observed at {_format_ms(best_start)}–{_format_ms(best_end)} "
                        f"for {best_gap / 1000.0:.1f}s with no person bbox nearby "
                        f"(threshold: {unattended_duration_ms / 1000.0:.1f}s). "
                        "Possible unattended object; a person may be present but not detected. "
                        "Human review required."
                    ),
                    review_status="unreviewed",
                )
            )

    return flags


def run_anomaly_detection(db: Session, video_id: uuid.UUID) -> list[AnomalyFlag]:
    """
    Run all enabled anomaly rules for a video, replacing any previous flags.

    Rules evaluate directly observed interactions and detections only. Flags always
    remain candidates for human review and never assert intent or guilt.
    """
    video = db.get(Video, video_id)
    if video is None:
        return []

    rules = get_enabled_anomaly_rules(db, video_id)
    if not rules:
        logger.info("No enabled anomaly rules for video %s; nothing to do.", video_id)
        return []

    # Idempotent reset of previous flags
    db.execute(delete(AnomalyFlag).where(AnomalyFlag.video_id == video_id))
    db.commit()

    zones = {z.id: z for z in db.scalars(select(Zone).where(Zone.video_id == video_id)).all()}
    interactions = list(
        db.scalars(
            select(Interaction)
            .where(Interaction.video_id == video_id)
            .order_by(Interaction.start_ms.asc(), Interaction.id.asc())
        ).all()
    )
    events = list(
        db.scalars(
            select(Event)
            .where(Event.video_id == video_id)
            .options(selectinload(Event.participants))
            .order_by(Event.start_ms.asc())
        ).all()
    )
    tracks = {
        t.track_id: t
        for t in db.scalars(
            select(TrackedObject).where(TrackedObject.video_id == video_id)
        ).all()
    }
    all_dets = list(
        db.scalars(
            select(Detection)
            .where(Detection.video_id == video_id)
            .order_by(Detection.timestamp_ms.asc())
        ).all()
    )

    person_dets_by_ts: dict[int, list[Detection]] = defaultdict(list)
    object_dets_by_track: dict[str, list[Detection]] = defaultdict(list)
    for det in all_dets:
        if det.object_class == "person":
            person_dets_by_ts[det.timestamp_ms].append(det)
        elif det.object_class in _PORTABLE_OBJECT_CLASSES and det.track_id:
            object_dets_by_track[det.track_id].append(det)

    ctx: dict[str, Any] = {
        "video": video,
        "zones": zones,
        "interactions": interactions,
        "events": events,
        "tracks": tracks,
        "person_dets_by_ts": person_dets_by_ts,
        "object_dets_by_track": object_dets_by_track,
    }

    flags: list[AnomalyFlag] = []
    for rule in rules:
        if rule.rule_type == "restricted_area_entry":
            flags.extend(_detect_restricted_area_entries(video_id, rule, ctx))
        elif rule.rule_type == "unattended_object":
            flags.extend(_detect_unattended_objects(video_id, rule, ctx))
        else:
            logger.warning("Unknown rule type '%s' (rule %s); skipping.", rule.rule_type, rule.id)

    flags.sort(key=lambda f: (f.start_ms, f.track_id or ""))

    if flags:
        db.add_all(flags)
        db.commit()

    logger.info(
        "Anomaly detection for video %s: %d rule(s) evaluated, %d flag(s) generated.",
        video_id,
        len(rules),
        len(flags),
    )
    return flags
