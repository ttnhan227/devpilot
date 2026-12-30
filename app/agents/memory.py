"""Lightweight in-memory conversation store for multi-turn investigations."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal
import uuid

from pydantic import BaseModel, Field, ValidationError

from app.services.llm_client import AgentMessage

_MAX_PERSISTED_SESSIONS = 30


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
    """Session store remembering prior investigation turns, with optional JSON persistence."""

    def __init__(
        self,
        max_messages: int = 20,
        persist_path: Path | None = None,
    ) -> None:
        if max_messages < 2:
            raise ValueError("max_messages must be >= 2")
        self.max_messages = max_messages
        self._persist_path = persist_path
        self._sessions: dict[str, ConversationSession] = {}
        self._load()

    def _load(self) -> None:
        if self._persist_path is None or not self._persist_path.is_file():
            return
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, list):
            return
        for item in raw:
            try:
                session = ConversationSession.model_validate(item)
            except ValidationError:
                continue
            self._sessions[session.conversation_id] = session

    def _save(self) -> None:
        if self._persist_path is None:
            return
        try:
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            ordered = sorted(
                self._sessions.values(),
                key=lambda s: s.updated_at,
                reverse=True,
            )[:_MAX_PERSISTED_SESSIONS]
            self._persist_path.write_text(
                json.dumps([s.model_dump() for s in ordered], indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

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
        self._save()
        return session
