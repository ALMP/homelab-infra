from sqlalchemy import BigInteger, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ChatSetting(Base):
    __tablename__ = "chat_settings"
    __table_args__ = (Index("ux_chat_settings_conversation", "chat_id", "thread_id", unique=True),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    chat_id: Mapped[int] = mapped_column(BigInteger, nullable=False)

    # 0 means a chat without topics
    thread_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
