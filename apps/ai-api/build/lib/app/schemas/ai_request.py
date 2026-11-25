from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class AIRequestCreate(BaseModel):
    prompt: str = Field(min_length=1)
    model: str = Field(min_length=1, max_length=100)
    answer: str | None = None
    cost: Decimal | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class AIRequestRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prompt: str
    answer: str | None
    model: str
    cost: Decimal | None
    total_tokens: int | None
    created_at: datetime


class AIRequestRun(BaseModel):
    prompt: str = Field(min_length=1)
    model: str | None = Field(default=None, min_length=1, max_length=100)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1)


class AIRequestRunResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    answer: str | None
    model: str
    cost: Decimal | None
    total_tokens: int | None
