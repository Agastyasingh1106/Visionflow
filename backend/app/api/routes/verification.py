import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.api_schemas import VLMScanResponse, VLMVerificationResponse
from app.services.vlm_verifier import scan_video_with_vlm, verify_event_with_vlm

router = APIRouter(tags=["verification"])


@router.post(
    "/events/{event_id}/verify-vlm",
    response_model=VLMVerificationResponse,
)
def verify_event_vlm_endpoint(
    event_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> VLMVerificationResponse:
    result = verify_event_with_vlm(db, event_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Event not found.",
        )
    return VLMVerificationResponse.model_validate(result)


@router.post(
    "/videos/{video_id}/scan-vlm",
    response_model=VLMScanResponse,
)
def scan_video_vlm_endpoint(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> VLMScanResponse:
    result = scan_video_with_vlm(video_id=video_id, db=db)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video not found.",
        )
    return VLMScanResponse.model_validate(result)
