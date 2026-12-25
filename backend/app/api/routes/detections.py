import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import Detection, Video
from app.schemas.api_schemas import DetectionResponse

router = APIRouter(tags=["detections"])


@router.get(
    "/videos/{video_id}/detections",
    response_model=list[DetectionResponse],
)
def get_video_detections(
    video_id: uuid.UUID,
    class_name: str | None = Query(
        default=None,
        description="Filter detections by object class name (e.g., person, backpack).",
    ),
    track_id: str | None = Query(
        default=None,
        description="Filter detections by video-scoped track ID (e.g., P-001).",
    ),
    min_conf: float | None = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold between 0.0 and 1.0.",
    ),
    db: Session = Depends(get_db),
) -> list[Detection]:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    stmt = select(Detection).where(Detection.video_id == video_id)

    if class_name is not None and class_name.strip():
        stmt = stmt.where(Detection.object_class == class_name.strip())

    if track_id is not None and track_id.strip():
        stmt = stmt.where(Detection.track_id == track_id.strip())

    if min_conf is not None:
        stmt = stmt.where(Detection.confidence >= min_conf)

    stmt = stmt.order_by(
        Detection.timestamp_ms.asc(),
        Detection.frame_index.asc(),
        Detection.id.asc(),
    )
    return list(db.scalars(stmt).all())
