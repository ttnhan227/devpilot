"""Lightweight in-memory conversation store for multi-turn investigations."""

from datetime import datetime, timezone
from typing import Literal
import uuid

from pydantic import BaseModel, Field

from app.services.llm_client import AgentMessage


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class ConversationTurn(BaseModel):
    """Persisted user or assistant turn stored inside a session."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: str = Field(default_factory=_utc_now_iso)


class ConversationSession(BaseModel):
    """Ordered conversation history bounded by max_messages."""

    conversation_id: str
    messages: list[ConversationTurn] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class ConversationStore:
    """In-memory session store remembering prior investigation turns."""

    def __init__(self, max_messages: int = 20) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be >= 2")
        self.max_messages = max_messages
        self._sessions: dict[str, ConversationSession] = {}

    def get(self, conversation_id: str) -> ConversationSession | None:
        """Return a stored session by ID, or None if it does not exist."""
        return self._sessions.get(conversation_id)

    def get_or_create_history(
        self,
        conversation_id: str | None = None,
    ) -> tuple[str, list[AgentMessage]]:
        """Resolve a conversation ID and return prior turns formatted as AgentMessages."""
        cid = conversation_id.strip() if conversation_id and conversation_id.strip() else uuid.uuid4().hex[:12]
        session = self._sessions.get(cid)
        if session is None:
            return cid, []

        history = [
            AgentMessage(role=turn.role, content=turn.content)
            for turn in session.messages
        ]
        return cid, history

    def append_exchange(
        self,
        conversation_id: str,
        user_question: str,
        assistant_answer: str,
    ) -> ConversationSession:
        """Record a completed user/assistant exchange and enforce max_messages."""
        now = _utc_now_iso()
        session = self._sessions.get(conversation_id)
        if session is None:
            session = ConversationSession(
                conversation_id=conversation_id,
                created_at=now,
                updated_at=now,
            )
            self._sessions[conversation_id] = session

        session.messages.append(
            ConversationTurn(role="user", content=user_question, timestamp=now)
        )
        session.messages.append(
            ConversationTurn(role="assistant", content=assistant_answer, timestamp=now)
        )
        if len(session.messages) > self.max_messages:
            session.messages = session.messages[-self.max_messages :]
        session.updated_at = now
        return session
