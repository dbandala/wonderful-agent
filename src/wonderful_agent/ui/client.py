import codecs
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

import httpx
from pydantic import ValidationError

from ..agent.service import Answer, ToolActivity
from ..api.sessions import SafeError
from ..kb.directory import CityPage


class ClientError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class StreamError(Exception):
    pass


@dataclass(frozen=True)
class Event:
    name: str
    data: dict[str, Any]


def parse_sse(chunks: Iterator[bytes]) -> Iterator[Event]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    line = ""
    fields: list[str] = []
    name = "message"
    size = 0
    after_cr = False

    def process(value: str) -> Event | None:
        nonlocal fields, name, size
        if not value:
            if not fields:
                name = "message"
                size = 0
                return None
            try:
                data = json.loads("\n".join(fields))
            except json.JSONDecodeError as exc:
                raise StreamError("Invalid event data.") from exc
            if not isinstance(data, dict):
                raise StreamError("Invalid event data.")
            result = Event(name, data)
            fields = []
            name = "message"
            size = 0
            return result
        if value.startswith(":"):
            return None
        key, separator, value = value.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if key == "event":
            name = value
        elif key == "data":
            fields.append(value)
        return None

    try:
        for chunk in chunks:
            for char in decoder.decode(chunk):
                if after_cr:
                    after_cr = False
                    if char == "\n":
                        continue
                if char in "\r\n":
                    event = process(line)
                    line = ""
                    if char == "\r":
                        after_cr = True
                    if event is not None:
                        yield event
                else:
                    line += char
                    size += 1
                    if size > 1_000_000:
                        raise StreamError("Event exceeds the size limit.")
        decoder.decode(b"", final=True)
    except UnicodeDecodeError as exc:
        raise StreamError("Invalid stream encoding.") from exc


class APIClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000") -> None:
        parsed = urlparse(base_url)
        if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
                or parsed.username or parsed.password or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment):
            raise ValueError("The API URL must be an HTTP loopback origin.")
        self.base_url = base_url.rstrip("/")

    def _client(self) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, timeout=httpx.Timeout(135, connect=5),
                            trust_env=False, follow_redirects=False)

    @staticmethod
    def _check(response: httpx.Response) -> None:
        if response.is_success:
            return
        messages = {
            404: "Conversation or turn not found or expired. Start a new conversation.",
            409: "A turn is already running or this turn was already submitted.",
            422: "The message is invalid.",
            429: "Conversation turn limit reached. Start a new conversation.",
            503: "The API is at capacity. Try again later.",
        }
        raise ClientError(messages.get(response.status_code, "The API request failed."),
                          response.status_code)

    def create(self) -> str:
        try:
            with self._client() as client:
                response = client.post("/api/v1/conversations")
                self._check(response)
                identifier = response.json()["conversation_id"]
                if not isinstance(identifier, str) or not identifier:
                    raise ValueError("Invalid conversation ID")
                return identifier
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise ClientError("Unable to create a conversation. Check that the API is running.") from exc

    def delete(self, conversation: str) -> None:
        try:
            with self._client() as client:
                response = client.delete(f"/api/v1/conversations/{conversation}")
                if response.status_code == 404:
                    return
                self._check(response)
        except httpx.HTTPError as exc:
            raise ClientError("Unable to delete the conversation. Check that the API is running.") from exc

    def cities(self, page: CityPage) -> CityPage:
        if page.next_after is None:
            raise ClientError("There are no more cities.")
        try:
            with self._client() as client:
                response = client.get("/api/v1/cities", params={
                    "speciality": page.speciality, "after": page.next_after,
                    "generation": str(page.generation),
                })
                if response.status_code == 409:
                    raise ClientError("The directory changed. Start a new city query.", 409)
                self._check(response)
                return CityPage.model_validate(response.json())
        except (httpx.HTTPError, ValueError, ValidationError) as exc:
            raise ClientError("Unable to retrieve more cities.") from exc

    def status(self, conversation: str, turn: UUID) -> Event:
        try:
            with self._client() as client:
                response = client.get(f"/api/v1/conversations/{conversation}/turns/{turn}")
                self._check(response)
                body = response.json()
                state = body["status"]
                if state == "completed":
                    answer = Answer.model_validate(body["answer"])
                    return Event("completed", answer.model_dump(mode="json"))
                if state == "failed":
                    error = SafeError.model_validate(body["error"])
                    return Event("failed", error.model_dump())
                if state == "running":
                    return Event("running", {})
                raise ValueError("Invalid turn status")
        except (httpx.HTTPError, ValueError, KeyError, TypeError, ValidationError) as exc:
            raise ClientError("Unable to determine the turn status.") from exc

    def recover(self, conversation: str, turn: UUID) -> Event:
        for attempt in range(3):
            try:
                result = self.status(conversation, turn)
            except ClientError:
                return Event("unknown", {})
            if result.name != "running":
                return result
            if attempt < 2:
                time.sleep(1)
        return Event("running", {})

    def submit(self, conversation: str, turn: UUID, message: str) -> Iterator[Event]:
        pending_answer: Answer | None = None
        try:
            with self._client() as client:
                with client.stream(
                    "POST", f"/api/v1/conversations/{conversation}/turns",
                    json={"turn_id": str(turn), "message": message},
                ) as response:
                    self._check(response)
                    if not response.headers.get("content-type", "").lower().startswith("text/event-stream"):
                        raise StreamError("Invalid stream content type.")
                    for event in parse_sse(response.iter_bytes()):
                        if event.name == "started":
                            if event.data.get("turn_id") != str(turn):
                                raise StreamError("Unexpected turn ID.")
                        elif event.name == "status":
                            if event.data.get("phase") not in {"responding", "searching"}:
                                raise StreamError("Invalid status.")
                            yield event
                        elif event.name == "activity":
                            activity = ToolActivity.model_validate(event.data)
                            if ((activity.state == "completed") !=
                                    (activity.candidate_count is not None)):
                                raise StreamError("Invalid activity.")
                            yield Event("activity", activity.model_dump(exclude_none=True))
                        elif event.name == "answer":
                            pending_answer = Answer.model_validate(event.data)
                        elif event.name == "done":
                            if event.data.get("turn_id") != str(turn) or pending_answer is None:
                                raise StreamError("Invalid completion.")
                            yield Event("completed", pending_answer.model_dump(mode="json"))
                            return
                        elif event.name == "error":
                            if event.data.get("turn_id") != str(turn):
                                raise StreamError("Unexpected turn ID.")
                            error = SafeError.model_validate(event.data)
                            yield Event("failed", error.model_dump())
                            return
            yield self.recover(conversation, turn)
        except ClientError as exc:
            if exc.status == 409 or (exc.status is not None and exc.status >= 500):
                yield self.recover(conversation, turn)
            else:
                yield Event("rejected", {"message": str(exc)})
        except (httpx.HTTPError, StreamError, ValidationError, ValueError):
            yield self.recover(conversation, turn)
