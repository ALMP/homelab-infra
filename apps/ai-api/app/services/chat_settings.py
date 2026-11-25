from sqlalchemy import select

from app.db.models import ChatSetting
from app.db.session import SessionLocal


def get_model(chat_id: int, thread_id: int | None) -> str | None:
    with SessionLocal() as db:
        return db.scalar(
            select(ChatSetting.model).where(
                ChatSetting.chat_id == chat_id, ChatSetting.thread_id == (thread_id or 0)
            )
        )


def set_model(chat_id: int, thread_id: int | None, model: str | None) -> None:
    with SessionLocal() as db:
        row = db.scalar(
            select(ChatSetting).where(
                ChatSetting.chat_id == chat_id, ChatSetting.thread_id == (thread_id or 0)
            )
        )
        if row is None:
            row = ChatSetting(chat_id=chat_id, thread_id=thread_id or 0)
            db.add(row)
        row.model = model
        db.commit()
