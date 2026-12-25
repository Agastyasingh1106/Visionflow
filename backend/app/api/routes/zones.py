import uuid

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import Video, Zone
from app.schemas.api_schemas import ZoneCreateRequest, ZoneResponse

router = APIRouter(tags=["zones"])


@router.get(
    "/videos/{video_id}/zones",
    response_model=list[ZoneResponse],
)
def list_video_zones(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> list[Zone]:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    stmt = (
        select(Zone)
        .where(Zone.video_id == video_id)
        .order_by(Zone.created_at.asc(), Zone.name.asc())
    )
    return list(db.scalars(stmt).all())


@router.post(
    "/videos/{video_id}/zones",
    response_model=ZoneResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_video_zone(
    video_id: uuid.UUID,
    payload: ZoneCreateRequest,
    db: Session = Depends(get_db),
) -> Zone:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    zone = Zone(
        id=uuid.uuid4(),
        video_id=video_id,
        name=payload.name,
        zone_type=payload.zone_type,
        polygon_json=payload.polygon_json,
    )
    db.add(zone)
    db.commit()
    db.refresh(zone)
    return zone


@router.delete(
    "/zones/{zone_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_zone(
    zone_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> Response:
    zone = db.get(Zone, zone_id)
    if zone is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Zone not found.",
        )

    db.delete(zone)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
