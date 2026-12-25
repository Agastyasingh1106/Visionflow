import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import AnomalyFlag, AnomalyRule, Video
from app.schemas.api_schemas import (
    AnomalyFlagResponse,
    AnomalyFlagReviewUpdateRequest,
    AnomalyRuleCreateRequest,
    AnomalyRuleResponse,
    AnomalyRuleUpdateRequest,
    AnomalyRunResponse,
)
from app.services.anomaly_engine import (
    get_all_anomaly_rules,
    get_enabled_anomaly_rules,
    run_anomaly_detection,
)

router = APIRouter(tags=["anomaly"])


@router.get("/videos/{video_id}/anomaly-rules", response_model=list[AnomalyRuleResponse])
def list_video_anomaly_rules(video_id: uuid.UUID, db: Session = Depends(get_db)):
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
    rules = get_all_anomaly_rules(db, video_id)
    return [_rule_response(rule) for rule in rules]


@router.post(
    "/videos/{video_id}/anomaly-rules",
    response_model=AnomalyRuleResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_anomaly_rule(
    video_id: uuid.UUID,
    payload: AnomalyRuleCreateRequest,
    db: Session = Depends(get_db),
) -> AnomalyRuleResponse:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")

    rule = AnomalyRule(
        video_id=video_id,
        rule_type=payload.rule_type,
        enabled=payload.enabled,
        config_json=payload.config_json,
    )
    db.add(rule)
    db.commit()
    db.refresh(rule)
    return _rule_response(rule)


@router.put("/anomaly-rules/{rule_id}", response_model=AnomalyRuleResponse)
def update_anomaly_rule(
    rule_id: uuid.UUID,
    payload: AnomalyRuleUpdateRequest,
    db: Session = Depends(get_db),
) -> AnomalyRuleResponse:
    rule = db.get(AnomalyRule, rule_id)
    if rule is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rule not found")

    if payload.rule_type is not None:
        rule.rule_type = payload.rule_type
    if payload.enabled is not None:
        rule.enabled = payload.enabled
    if payload.config_json is not None:
        rule.config_json = payload.config_json

    db.commit()
    db.refresh(rule)
    return _rule_response(rule)


@router.delete("/anomaly-rules/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_anomaly_rule(rule_id: uuid.UUID, db: Session = Depends(get_db)):
    rule = db.get(AnomalyRule, rule_id)
    if rule is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rule not found")
    db.delete(rule)
    db.commit()


@router.get("/videos/{video_id}/anomaly-flags", response_model=list[AnomalyFlagResponse])
def list_video_anomaly_flags(video_id: uuid.UUID, db: Session = Depends(get_db)):
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
    flags = (
        db.scalars(
            select(AnomalyFlag)
            .where(AnomalyFlag.video_id == video_id)
            .order_by(AnomalyFlag.priority_score.desc(), AnomalyFlag.start_ms.asc(), AnomalyFlag.id.asc())
        )
        .all()
    )
    return [_flag_response(flag) for flag in flags]


@router.post(
    "/videos/{video_id}/run-anomaly-detection",
    response_model=AnomalyRunResponse,
    status_code=status.HTTP_200_OK,
)
def run_anomaly_detection_route(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> AnomalyRunResponse:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")

    flags = run_anomaly_detection(db, video_id)
    enabled_rules = get_enabled_anomaly_rules(db, video_id)
    rule_type_by_id = {rule.id: rule.rule_type for rule in enabled_rules}
    rule_counts: dict[str, int] = {rule.rule_type: 0 for rule in enabled_rules}

    for flag in flags:
        if flag.rule_id is not None and flag.rule_id in rule_type_by_id:
            rt = rule_type_by_id[flag.rule_id]
            rule_counts[rt] = rule_counts.get(rt, 0) + 1

    return AnomalyRunResponse(
        flags=[_flag_response(flag) for flag in flags],
        rule_counts=rule_counts,
    )


@router.get("/anomaly-flags/{flag_id}", response_model=AnomalyFlagResponse)
def get_anomaly_flag(flag_id: int, db: Session = Depends(get_db)):
    flag = db.get(AnomalyFlag, flag_id)
    if flag is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Flag not found")
    return _flag_response(flag)


@router.patch("/anomaly-flags/{flag_id}", response_model=AnomalyFlagResponse)
def update_anomaly_flag_review(
    flag_id: int,
    payload: AnomalyFlagReviewUpdateRequest,
    db: Session = Depends(get_db),
) -> AnomalyFlagResponse:
    flag = db.get(AnomalyFlag, flag_id)
    if flag is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Flag not found")
    flag.review_status = payload.review_status
    db.commit()
    db.refresh(flag)
    return _flag_response(flag)


def _rule_response(rule: AnomalyRule) -> AnomalyRuleResponse:
    return AnomalyRuleResponse(
        id=rule.id,
        video_id=rule.video_id,
        rule_type=rule.rule_type,  # type: ignore[arg-type]
        enabled=rule.enabled,
        config_json=rule.config_json,
        created_at=rule.created_at,
    )


def _flag_response(flag: AnomalyFlag) -> AnomalyFlagResponse:
    return AnomalyFlagResponse(
        id=flag.id,
        video_id=flag.video_id,
        rule_id=flag.rule_id,
        event_id=flag.event_id,
        track_id=flag.track_id,
        zone_id=flag.zone_id,
        start_ms=flag.start_ms,
        end_ms=flag.end_ms,
        priority_score=flag.priority_score,
        severity=flag.severity,  # type: ignore[arg-type]
        description=flag.description,
        review_status=flag.review_status,  # type: ignore[arg-type]
        created_at=flag.created_at,
    )
