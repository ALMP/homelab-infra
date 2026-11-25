from sqlalchemy import delete, select

from app.core.config import settings
from app.db.models import ConversationMessage
from app.db.session import SessionLocal


def get_history(chat_id: int, thread_id: int | None) -> list[dict[str, str]]:
    """Returns the latest messages of a topic in chronological order."""
    limit = settings.conversation_history_messages
    if limit <= 0:
        return []

    with SessionLocal() as db:
        rows = db.scalars(
            select(ConversationMessage)
            .where(
                ConversationMessage.chat_id == chat_id,
                ConversationMessage.thread_id == (thread_id or 0),
            )
            .order_by(ConversationMessage.id.desc())
            .limit(limit)
        ).all()

    return [{"role": row.role, "content": row.content} for row in reversed(rows)]


def add_turn(chat_id: int, thread_id: int | None, prompt: str, answer: str) -> None:
    if settings.conversation_history_messages <= 0:
        return

    with SessionLocal() as db:
        for role, content in (("user", prompt), ("assistant", answer)):
            db.add(
                ConversationMessage(
                    chat_id=chat_id, thread_id=thread_id or 0, role=role, content=content
                )
            )
        db.commit()


def clear_history(chat_id: int, thread_id: int | None) -> int:
    with SessionLocal() as db:
        result = db.execute(
            delete(ConversationMessage).where(
                ConversationMessage.chat_id == chat_id,
                ConversationMessage.thread_id == (thread_id or 0),
            )
        )
        db.commit()
        return result.rowcount or 0
