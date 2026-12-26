import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import settings
from app.core.database import get_db
from app.models.db_models import Event, Video
from app.schemas.api_schemas import (
    EventEvidenceResponse,
    EventParticipantResponse,
    EventResponse,
    EventStepResponse,
    GraphResponse,
    VLMVerificationResponse,
)
from app.services.event_reconstructor import reconstruct_events
from app.services.graph_builder import build_event_graph

router = APIRouter(tags=["events"])


def _serialize_event(event: Event) -> EventResponse:
    evidence_items = [
        EventEvidenceResponse(
            id=ev.id,
            event_id=ev.event_id,
            timestamp_ms=ev.timestamp_ms,
            frame_path=ev.frame_path,
            evidence_type=ev.evidence_type,  # type: ignore[arg-type]
            image_url=f"/api/evidence/{event.video_id}/{Path(ev.frame_path).name}",
        )
        for ev in sorted(event.evidence, key=lambda item: (item.timestamp_ms, item.id))
    ]
    participants = [
        EventParticipantResponse.model_validate(part)
        for part in event.participants
    ]
    steps = [EventStepResponse.model_validate(step) for step in (event.steps_json or [])]
    vlm_verification = (
        VLMVerificationResponse.model_validate(event.vlm_verification_json)
        if event.vlm_verification_json
        else None
    )

    return EventResponse(
        id=event.id,
        video_id=event.video_id,
        event_code=event.event_code,
        event_type=event.event_type,  # type: ignore[arg-type]
        start_ms=event.start_ms,
        end_ms=event.end_ms,
        title=event.title,
        description=event.description,
        review_status=event.review_status,  # type: ignore[arg-type]
        created_at=event.created_at,
        participants=participants,
        steps=steps,
        evidence=evidence_items,
        vlm_verification=vlm_verification,
    )


@router.post(
    "/videos/{video_id}/reconstruct-events",
    response_model=list[EventResponse],
)
def run_event_reconstruction(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> list[EventResponse]:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    events = reconstruct_events(db, video_id)
    return [_serialize_event(event) for event in events]


@router.get(
    "/videos/{video_id}/events",
    response_model=list[EventResponse],
)
def list_video_events(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> list[EventResponse]:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    events = list(
        db.scalars(
            select(Event)
            .where(Event.video_id == video_id)
            .options(selectinload(Event.participants), selectinload(Event.evidence))
            .order_by(Event.start_ms.asc(), Event.event_code.asc())
        ).all()
    )
    return [_serialize_event(event) for event in events]


@router.get(
    "/videos/{video_id}/graph",
    response_model=GraphResponse,
)
def get_video_graph(
    video_id: uuid.UUID,
    event_id: str | None = Query(
        default=None,
        description="Optional filter by event UUID or event code (e.g., E-001).",
    ),
    track_id: str | None = Query(
        default=None,
        description="Optional filter by person track ID (e.g., P-001).",
    ),
    db: Session = Depends(get_db),
) -> GraphResponse:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    graph_data = build_event_graph(db, video_id, event_id=event_id, track_id=track_id)
    return GraphResponse.model_validate(graph_data)


@router.get("/evidence/{video_id}/{filename}")
def get_evidence_snapshot(video_id: uuid.UUID, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = (settings.EVIDENCE_DIR / str(video_id) / safe_name).resolve()
    base = settings.EVIDENCE_DIR.resolve()
    if not str(target).startswith(str(base)) or not target.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence snapshot not found.",
        )
    return FileResponse(path=target, media_type="image/jpeg")


@router.get("/evidence/{filename}")
def get_evidence_snapshot_by_name(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    base = settings.EVIDENCE_DIR.resolve()
    direct = (base / safe_name).resolve()
    if str(direct).startswith(str(base)) and direct.is_file():
        return FileResponse(path=direct, media_type="image/jpeg")

    matches = list(base.glob(f"*/{safe_name}"))
    if matches:
        match = matches[0].resolve()
        if str(match).startswith(str(base)) and match.is_file():
            return FileResponse(path=match, media_type="image/jpeg")

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Evidence snapshot not found.",
    )
