from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AIRequest
from app.db.session import get_db
from app.schemas.ai_request import AIRequestCreate, AIRequestRead

router = APIRouter(
    prefix="/ai-requests",
    tags=["AI Requests"],
)


@router.post(
    "",
    response_model=AIRequestRead,
    status_code=status.HTTP_201_CREATED,
)
def create_ai_request(
    request: AIRequestCreate,
    db: Session = Depends(get_db),
) -> AIRequest:
    db_request = AIRequest(**request.model_dump())

    db.add(db_request)
    db.commit()
    db.refresh(db_request)

    return db_request


@router.get(
    "",
    response_model=list[AIRequestRead],
)
def list_ai_requests(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[AIRequest]:
    statement = (
        select(AIRequest)
        .order_by(
            AIRequest.created_at.desc(),
            AIRequest.id.desc(),
        )
        .offset(offset)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


@router.get(
    "/{request_id}",
    response_model=AIRequestRead,
)
def get_ai_request(
    request_id: int,
    db: Session = Depends(get_db),
) -> AIRequest:
    db_request = db.get(AIRequest, request_id)

    if db_request is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="AI request not found",
        )

    return db_request
