import json
from uuid import uuid4

import httpx
import pytest

from wonderful_agent.ui.client import APIClient, Event, StreamError, parse_sse


def client_with(handler):
    class TestClient(APIClient):
        def _client(self):
            return httpx.Client(base_url=self.base_url, transport=httpx.MockTransport(handler))

    return TestClient()


def test_sse_parses_split_utf8_crlf_comments_and_multiline_data():
    payload = ': heartbeat\r\nevent: status\r\ndata: {"phase":\r\ndata: "réponding"}\r\n\r\n'.encode()
    events = list(parse_sse(iter(bytes([byte]) for byte in payload)))
    assert events == [Event("status", {"phase": "réponding"})]


def test_sse_rejects_bad_or_oversized_data():
    with pytest.raises(StreamError):
        list(parse_sse(iter([b"data: invalid\n\n"])))
    with pytest.raises(StreamError):
        list(parse_sse(iter([b"x" * 1_000_001])))


def test_submit_streams_activity_and_only_commits_on_done():
    turn = uuid4()
    frames = [
        ("started", {"turn_id": str(turn)}),
        ("status", {"phase": "searching"}),
        ("activity", {"tool": "search_doctors", "state": "completed", "candidate_count": 0}),
        ("answer", {"text": "No matches", "records": []}),
        ("done", {"turn_id": str(turn)}),
    ]
    body = "".join(f"event: {kind}\ndata: {json.dumps(data)}\n\n" for kind, data in frames)
    client = client_with(lambda request: httpx.Response(
        200, text=body, headers={"content-type": "text/event-stream"}
    ))
    result = list(client.submit("conversation", turn, "hello"))
    assert [event.name for event in result] == ["status", "activity", "completed"]
    assert result[-1].data["text"] == "No matches"


@pytest.mark.parametrize(
    ("status_response", "expected"),
    [
        ({"status": "completed", "answer": {"text": "Recovered", "records": []}, "error": None}, "completed"),
        ({"status": "failed", "answer": None, "error": {"code": "cancelled", "message": "Interrupted", "retryable": True}}, "failed"),
        ({"status": "running", "answer": None, "error": None}, "running"),
    ],
)
def test_truncated_stream_recovers_without_resubmission(monkeypatch, status_response, expected):
    monkeypatch.setattr("wonderful_agent.ui.client.time.sleep", lambda _: None)
    calls = []

    def handler(request):
        calls.append(request.method)
        if request.method == "POST":
            return httpx.Response(200, text="event: answer\ndata: {\"text\":\"unconfirmed\",\"records\":[]}\n\n",
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=status_response)

    result = list(client_with(handler).submit("conversation", uuid4(), "hello"))
    assert result[-1].name == expected
    assert calls.count("POST") == 1
    if expected == "completed":
        assert result[-1].data["text"] == "Recovered"


def test_unknown_outcome_and_explicit_rejection():
    def handler(request):
        if request.method == "GET":
            raise httpx.ConnectError("private")
        raise httpx.ReadError("private")

    client = client_with(handler)
    assert list(client.submit("conversation", uuid4(), "hello"))[-1].name == "unknown"
    client = client_with(lambda request: httpx.Response(429))
    result = list(client.submit("conversation", uuid4(), "hello"))[-1]
    assert result.name == "rejected"
    assert "turn limit" in result.data["message"]


def test_only_loopback_api_is_accepted():
    with pytest.raises(ValueError):
        APIClient("http://example.com:8000")


def test_city_tool_activity_is_accepted():
    turn = uuid4()
    body = (
        'event: activity\ndata: {"tool":"list_cities","state":"started"}\n\n'
        'event: error\ndata: ' + json.dumps({
            "turn_id": str(turn), "code": "directory_unavailable", "message": "Unavailable",
            "retryable": True,
        }) + '\n\n'
    )
    client = client_with(lambda request: httpx.Response(
        200, text=body, headers={"content-type": "text/event-stream"}
    ))
    result = list(client.submit("conversation", turn, "cities"))
    assert [event.name for event in result] == ["activity", "failed"]
