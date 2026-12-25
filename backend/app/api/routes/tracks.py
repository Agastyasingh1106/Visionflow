import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import TrackedObject, Video
from app.schemas.api_schemas import TrackedObjectResponse

router = APIRouter(tags=["tracks"])


@router.get(
    "/videos/{video_id}/tracks",
    response_model=list[TrackedObjectResponse],
)
def get_video_tracks(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> list[TrackedObject]:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    stmt = (
        select(TrackedObject)
        .where(TrackedObject.video_id == video_id)
        .order_by(TrackedObject.first_seen_ms.asc(), TrackedObject.track_id.asc())
    )
    return list(db.scalars(stmt).all())
