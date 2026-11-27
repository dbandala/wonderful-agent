import hashlib
import secrets
import time
from dataclasses import dataclass, field
from typing import Callable
from uuid import UUID

from pydantic import BaseModel

from ..agent.service import Answer


class APIError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        self.status = status
        self.code = code
        self.message = message


class SafeError(BaseModel):
    code: str
    message: str
    retryable: bool


@dataclass
class Turn:
    digest: str
    status: str = "running"
    answer: Answer | None = None
    error: SafeError | None = None


@dataclass
class Conversation:
    touched: float
    history: list[tuple[str, str]] = field(default_factory=list)
    turns: dict[UUID, Turn] = field(default_factory=dict)
    active: UUID | None = None


class SessionStore:
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        max_sessions: int = 100,
        idle_seconds: int = 1800,
    ) -> None:
        self._clock = clock
        self._max_sessions = max_sessions
        self._idle_seconds = idle_seconds
        self._sessions: dict[str, Conversation] = {}

    def _expire(self) -> None:
        now = self._clock()
        expired = [
            key for key, session in self._sessions.items()
            if session.active is None and now - session.touched >= self._idle_seconds
        ]
        for key in expired:
            del self._sessions[key]

    def create(self) -> str:
        self._expire()
        if len(self._sessions) >= self._max_sessions:
            raise APIError(503, "capacity", "Conversation capacity reached.")
        identifier = secrets.token_urlsafe(32)
        self._sessions[identifier] = Conversation(touched=self._clock())
        return identifier

    def get(self, identifier: str) -> Conversation:
        self._expire()
        session = self._sessions.get(identifier)
        if session is None:
            raise APIError(404, "not_found", "Conversation not found or expired.")
        session.touched = self._clock()
        return session

    def delete(self, identifier: str) -> None:
        session = self.get(identifier)
        if session.active is not None:
            raise APIError(409, "turn_running", "A turn is already running.")
        del self._sessions[identifier]

    def start(self, identifier: str, turn_id: UUID, message: str) -> list[tuple[str, str]]:
        session = self.get(identifier)
        digest = hashlib.sha256(message.encode("utf-8")).hexdigest()
        existing = session.turns.get(turn_id)
        if existing:
            if existing.digest != digest:
                raise APIError(409, "turn_id_reused", "Turn ID was used with a different message.")
            raise APIError(409, "duplicate_turn", "Turn already submitted; check its status.")
        if session.active is not None:
            raise APIError(409, "turn_running", "A turn is already running.")
        if len(session.turns) >= 100:
            raise APIError(429, "turn_limit", "Conversation turn limit reached.")
        session.turns[turn_id] = Turn(digest=digest)
        session.active = turn_id
        return list(session.history)

    def complete(self, identifier: str, turn_id: UUID, message: str, answer: Answer) -> None:
        session = self.get(identifier)
        turn = session.turns[turn_id]
        history_answer = answer.model_dump_json()
        turn.status = "completed"
        turn.answer = answer
        session.history.append((message, history_answer))
        session.history = session.history[-20:]
        session.active = None

    def fail(self, identifier: str, turn_id: UUID, error: SafeError) -> None:
        session = self.get(identifier)
        turn = session.turns[turn_id]
        if turn.status == "running":
            turn.status = "failed"
            turn.error = error
            session.active = None

    def turn(self, identifier: str, turn_id: UUID) -> Turn:
        turn = self.get(identifier).turns.get(turn_id)
        if turn is None:
            raise APIError(404, "not_found", "Turn not found.")
        return turn
