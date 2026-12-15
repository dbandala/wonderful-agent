import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from collections.abc import Callable, Sequence
from typing import Literal, Protocol
from urllib.parse import urlparse
from uuid import UUID
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langsmith import tracing_context
from pydantic import BaseModel, Field, field_validator

from ..agent.service import (
    Answer, DirectoryAgent, DirectoryFailure, InvalidAgentResult, ToolActivity, make_model,
)
from ..config import Settings
from ..kb.directory import CityPage, DirectorySnapshot
from ..kb.generation import load_active
from ..retrieval.search import DoctorSearch
from .sessions import APIError, SafeError, SessionStore

logger = logging.getLogger(__name__)


class Agent(Protocol):
    async def run(
        self, history: Sequence[tuple[str, str]], message: str,
        progress: Callable[[str | ToolActivity], None],
    ) -> Answer: ...


class TurnRequest(BaseModel):
    turn_id: UUID
    message: str = Field(min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message must not be blank.")
        return value


class ConversationCreated(BaseModel):
    conversation_id: str


class TurnStatus(BaseModel):
    status: Literal["running", "completed", "failed"]
    answer: Answer | None
    error: SafeError | None


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    settings: Settings | None = None,
    agent: Agent | None = None,
    store: SessionStore | None = None,
    city_directory: DirectorySnapshot | None = None,
) -> FastAPI:
    settings = settings or Settings()
    parsed = urlparse(settings.frontend_origin)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in {"localhost", "127.0.0.1"}
        or parsed.path not in {"", "/"}
        or parsed.query or parsed.fragment or parsed.username or parsed.password
    ):
        raise ValueError("FRONTEND_ORIGIN must be an explicit localhost origin.")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if agent is None:
            if not settings.openai_api_key or not settings.pinecone_api_key:
                raise ValueError("OPENAI_API_KEY and PINECONE_API_KEY are required for the API.")
            if not settings.openai_chat_model.strip():
                raise ValueError("OPENAI_CHAT_MODEL must not be empty.")
            generation, snapshot = load_active(
                Path(settings.generation_root), settings.pinecone_index_name,
                settings.openai_embedding_model, settings.pinecone_namespace,
            )
            app.state.agent = DirectoryAgent(
                make_model(settings), DoctorSearch(settings, timeout=30, namespace=generation.namespace),
                snapshot,
            )
            app.state.city_directory = snapshot
        else:
            app.state.agent = agent
            app.state.city_directory = city_directory
        app.state.store = store if store is not None else SessionStore()
        yield

    app = FastAPI(title="Wonderful Agent API", version="1", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.frontend_origin.rstrip("/")],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )

    @app.exception_handler(APIError)
    async def api_error_handler(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"code": exc.code, "message": exc.message})

    @app.post("/api/v1/conversations", status_code=201, response_model=ConversationCreated)
    async def create_conversation(request: Request) -> dict[str, str]:
        return {"conversation_id": request.app.state.store.create()}

    @app.get("/api/v1/cities", response_model=CityPage)
    async def list_cities(
        request: Request, speciality: str = Query(min_length=1, max_length=100),
        after: str | None = Query(default=None, max_length=200),
        limit: int = Query(default=100, ge=1, le=100),
        generation: UUID | None = None,
    ) -> CityPage:
        directory = request.app.state.city_directory
        if directory is None:
            raise HTTPException(status_code=503, detail="City directory is unavailable.")
        if generation is not None and generation != directory.generation:
            raise HTTPException(status_code=409, detail="Directory generation changed; start a new query.")
        try:
            return await asyncio.to_thread(directory.cities, speciality, after, limit)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid city query.") from exc

    @app.delete("/api/v1/conversations/{conversation_id}", status_code=204)
    async def delete_conversation(conversation_id: str, request: Request) -> Response:
        request.app.state.store.delete(conversation_id)
        return Response(status_code=204)

    @app.get(
        "/api/v1/conversations/{conversation_id}/turns/{turn_id}",
        response_model=TurnStatus,
    )
    async def get_turn(conversation_id: str, turn_id: UUID, request: Request) -> dict:
        turn = request.app.state.store.turn(conversation_id, turn_id)
        return {
            "status": turn.status,
            "answer": turn.answer.model_dump(mode="json") if turn.answer else None,
            "error": turn.error.model_dump(mode="json") if turn.error else None,
        }

    @app.post(
        "/api/v1/conversations/{conversation_id}/turns",
        response_class=StreamingResponse,
        responses={
            200: {
                "description": "SSE events: started, status, activity, answer, and done or error.",
                "content": {"text/event-stream": {"schema": {"type": "string"}}},
            },
            404: {"description": "Conversation not found or expired."},
            409: {"description": "A turn is running or the turn ID was already submitted."},
            429: {"description": "Conversation turn limit reached."},
        },
    )
    async def submit_turn(
        conversation_id: str, body: TurnRequest, request: Request
    ) -> StreamingResponse:
        sessions: SessionStore = request.app.state.store
        history = sessions.start(conversation_id, body.turn_id, body.message)
        runner: Agent = request.app.state.agent

        async def stream() -> AsyncIterator[str]:
            task: asyncio.Task[Answer] | None = None
            settled = False
            turn_id = str(body.turn_id)
            queue: asyncio.Queue[str | ToolActivity] = asyncio.Queue()
            try:
                yield _event("started", {"turn_id": turn_id})

                async def run() -> Answer:
                    with tracing_context(enabled=False):
                        return await asyncio.wait_for(
                            runner.run(history, body.message, queue.put_nowait), timeout=120
                        )

                task = asyncio.create_task(run())
                while not task.done():
                    try:
                        progress = await asyncio.wait_for(queue.get(), timeout=1)
                        if isinstance(progress, ToolActivity):
                            yield _event("activity", progress.model_dump(exclude_none=True))
                        else:
                            yield _event("status", {"phase": progress})
                    except TimeoutError:
                        if not task.done():
                            yield ": heartbeat\n\n"
                while not queue.empty():
                    progress = queue.get_nowait()
                    if isinstance(progress, ToolActivity):
                        yield _event("activity", progress.model_dump(exclude_none=True))
                    else:
                        yield _event("status", {"phase": progress})
                answer = await task
                sessions.complete(conversation_id, body.turn_id, body.message, answer)
                settled = True
                yield _event("answer", answer.model_dump(mode="json"))
                yield _event("done", {"turn_id": turn_id})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if isinstance(exc, DirectoryFailure):
                    code, message = "directory_unavailable", "Directory search is unavailable."
                elif isinstance(exc, (ModelCallLimitExceededError, ToolCallLimitExceededError)):
                    code, message = "loop_limit", "The agent could not complete within its limits."
                elif isinstance(exc, InvalidAgentResult):
                    code, message = "invalid_tool_call", "The agent made an invalid request."
                elif isinstance(exc, TimeoutError):
                    code, message = "timeout", "The request timed out."
                else:
                    code, message = "agent_unavailable", "The agent could not complete the request."
                logger.warning("Agent turn failed: %s", code)
                error = SafeError(code=code, message=message, retryable=True)
                sessions.fail(conversation_id, body.turn_id, error)
                settled = True
                yield _event("error", {"turn_id": turn_id, **error.model_dump()})
            finally:
                if task is not None and not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                if not settled:
                    sessions.fail(
                        conversation_id,
                        body.turn_id,
                        SafeError(code="cancelled", message="The turn was interrupted.", retryable=True),
                    )

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def main() -> None:
    uvicorn.run(create_app(), host="127.0.0.1", port=8000, workers=1, access_log=False)
