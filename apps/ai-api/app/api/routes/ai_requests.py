import math

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AIRequest
from app.db.session import get_db
from app.schemas.ai_request import (
    AIRequestCreate,
    AIRequestRead,
    AIRequestRun,
    AIRequestRunResult,
)
from app.services.openrouter import (
    OpenRouterConfigError,
    OpenRouterProviderError,
    OpenRouterTimeoutError,
    create_completion,
)
from app.services.rate_limit import completion_limiter

router = APIRouter(
    prefix="/ai-requests",
    tags=["AI Requests"],
)


@router.post(
    "/run",
    response_model=AIRequestRunResult,
    status_code=status.HTTP_201_CREATED,
)
async def run_ai_request(
    request: AIRequestRun,
    db: Session = Depends(get_db),
) -> AIRequest:
    wait = completion_limiter.check("api")
    if wait > 0:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(math.ceil(wait))},
        )

    try:
        result = await create_completion(
            prompt=request.prompt,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except OpenRouterConfigError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except OpenRouterTimeoutError as exc:
        raise HTTPException(status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
    except OpenRouterProviderError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    db_request = AIRequest(
        prompt=request.prompt,
        answer=result.answer,
        model=result.model,
        cost=result.cost,
        total_tokens=result.total_tokens,
    )

    db.add(db_request)
    db.commit()
    db.refresh(db_request)

    return db_request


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
