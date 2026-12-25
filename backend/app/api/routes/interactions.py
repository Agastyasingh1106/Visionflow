import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import Interaction, Video
from app.schemas.api_schemas import InteractionResponse
from app.services.interaction_analyzer import analyze_interactions

router = APIRouter(tags=["interactions"])


@router.post(
    "/videos/{video_id}/analyze-interactions",
    response_model=list[InteractionResponse],
)
def run_interaction_analysis(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> list[Interaction]:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    return analyze_interactions(db, video_id)


@router.get(
    "/videos/{video_id}/interactions",
    response_model=list[InteractionResponse],
)
def list_video_interactions(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> list[Interaction]:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )

    stmt = (
        select(Interaction)
        .where(Interaction.video_id == video_id)
        .order_by(Interaction.start_ms.asc(), Interaction.id.asc())
    )
    return list(db.scalars(stmt).all())
