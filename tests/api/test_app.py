import asyncio
import json
import threading
from uuid import uuid4

from fastapi.testclient import TestClient

from wonderful_agent.agent.service import Answer, DirectoryFailure, ToolActivity
from wonderful_agent.api.app import create_app
from wonderful_agent.api.sessions import APIError, SessionStore
from wonderful_agent.config import Settings
from wonderful_agent.kb.directory import DirectorySnapshot, build_snapshot
from wonderful_agent.schema import SourceDoctorRecord


class FakeAgent:
    def __init__(self):
        self.histories = []
        self.fail = False

    async def run(self, history, message, progress):
        self.histories.append(history)
        progress("searching")
        if self.fail:
            raise DirectoryFailure("private provider data")
        return Answer(text=f"Answer to {message}")


def events(response):
    result = []
    for block in response.text.split("\n\n"):
        if block.startswith("event:"):
            lines = block.splitlines()
            result.append((lines[0][7:], json.loads(lines[1][6:])))
    return result


def test_sse_success_history_isolation_and_duplicate_status():
    agent = FakeAgent()
    with TestClient(create_app(Settings(), agent=agent)) as client:
        one = client.post("/api/v1/conversations").json()["conversation_id"]
        two = client.post("/api/v1/conversations").json()["conversation_id"]
        url = f"/api/v1/conversations/{one}/turns"
        turn = str(uuid4())
        response = client.post(url, json={"turn_id": turn, "message": "first"})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        received = events(response)
        assert [event for event, _ in received] == ["started", "status", "answer", "done"]
        assert client.get(f"{url}/{turn}").json()["status"] == "completed"
        assert client.post(url, json={"turn_id": turn, "message": "first"}).status_code == 409
        assert client.post(url, json={"turn_id": turn, "message": "different"}).json()["code"] == "turn_id_reused"
        client.post(url, json={"turn_id": str(uuid4()), "message": "follow-up"})
        client.post(f"/api/v1/conversations/{two}/turns", json={"turn_id": str(uuid4()), "message": "other"})
        assert len(agent.histories[1]) == 1
        assert agent.histories[2] == []
        assert client.delete(f"/api/v1/conversations/{one}").status_code == 204
        assert client.get(f"{url}/{turn}").status_code == 404


def test_sse_failure_is_safe_and_does_not_commit_history():
    agent = FakeAgent()
    agent.fail = True
    with TestClient(create_app(Settings(), agent=agent)) as client:
        identifier = client.post("/api/v1/conversations").json()["conversation_id"]
        url = f"/api/v1/conversations/{identifier}/turns"
        turn = str(uuid4())
        response = client.post(url, json={"turn_id": turn, "message": "first"})
        assert [kind for kind, _ in events(response)] == ["started", "status", "error"]
        assert "private provider data" not in response.text
        assert client.get(f"{url}/{turn}").json()["status"] == "failed"
        agent.fail = False
        client.post(url, json={"turn_id": str(uuid4()), "message": "second"})
        assert agent.histories[-1] == []
        assert client.post(url, json={"turn_id": str(uuid4()), "message": "   "}).status_code == 422


def test_activity_events_are_additive_and_ordered():
    class ActivityAgent:
        async def run(self, history, message, progress):
            progress("searching")
            progress(ToolActivity(state="started"))
            progress(ToolActivity(state="completed", candidate_count=0))
            return Answer(text="No matches")

    with TestClient(create_app(Settings(), agent=ActivityAgent())) as client:
        identifier = client.post("/api/v1/conversations").json()["conversation_id"]
        response = client.post(
            f"/api/v1/conversations/{identifier}/turns",
            json={"turn_id": str(uuid4()), "message": "private query"},
        )
        received = events(response)
        assert [kind for kind, _ in received] == [
            "started", "status", "activity", "activity", "answer", "done",
        ]
        assert received[2][1] == {"tool": "search_doctors", "state": "started"}
        assert received[3][1]["candidate_count"] == 0
        assert "private query" not in response.text


def test_city_endpoint_pages_and_rejects_other_generation(tmp_path):
    generation = uuid4()
    records = [
        SourceDoctorRecord(
            record_id=uuid4(), first_name="Ana", last_name="Example", clinic_name="Clinic",
            location=city, speciality="Cardiology", address="Street", phone="123",
            email="ana@example.com", postal_code="123", county="Cluj", years_experience=1,
            education="School", languages=["English"], availability="Monday", rating=4,
        )
        for city in ("Cluj", "Iasi")
    ]
    path = tmp_path / "directory.sqlite"
    build_snapshot(path, generation, records)
    snapshot = DirectorySnapshot(path, generation, len(records))
    with TestClient(create_app(Settings(), agent=FakeAgent(), city_directory=snapshot)) as client:
        first = client.get("/api/v1/cities", params={"speciality": "cardiologist", "limit": 1})
        assert first.status_code == 200
        assert first.json()["cities"] == ["Cluj"]
        second = client.get("/api/v1/cities", params={
            "speciality": "cardiology", "after": first.json()["next_after"],
            "generation": str(generation), "limit": 1,
        })
        assert second.json()["cities"] == ["Iasi"]
        assert second.json()["next_after"] is None
        assert client.get("/api/v1/cities", params={
            "speciality": "cardiology", "generation": str(uuid4()),
        }).status_code == 409


def test_session_limits_expiry_and_concurrent_turn_conflicts():
    now = [0.0]
    store = SessionStore(clock=lambda: now[0], max_sessions=1, idle_seconds=10)
    identifier = store.create()
    turn = uuid4()
    store.start(identifier, turn, "hello")
    now[0] = 20
    assert store.get(identifier).active == turn
    for operation in (lambda: store.start(identifier, uuid4(), "other"), lambda: store.delete(identifier)):
        try:
            operation()
            assert False, "expected conflict"
        except APIError as exc:
            assert exc.status == 409
    store.complete(identifier, turn, "hello", Answer(text="ok"))
    now[0] = 31
    assert store.create() != identifier


def test_server_remains_responsive_while_turn_is_running():
    started = threading.Event()
    release = threading.Event()

    class WaitingAgent:
        async def run(self, history, message, progress):
            started.set()
            await asyncio.to_thread(release.wait, 5)
            return Answer(text="done")

    with TestClient(create_app(Settings(), agent=WaitingAgent())) as client:
        identifier = client.post("/api/v1/conversations").json()["conversation_id"]
        url = f"/api/v1/conversations/{identifier}/turns"
        turn = str(uuid4())
        thread = threading.Thread(target=lambda: client.post(url, json={"turn_id": turn, "message": "wait"}))
        thread.start()
        try:
            assert started.wait(3)
            assert client.get(f"{url}/{turn}").json()["status"] == "running"
            assert client.post(url, json={"turn_id": str(uuid4()), "message": "other"}).status_code == 409
        finally:
            release.set()
            thread.join(5)
        assert not thread.is_alive()


def test_disconnect_aborts_turn_without_committing_history():
    async def scenario():
        class WaitingAgent:
            async def run(self, history, message, progress):
                progress("searching")
                await asyncio.Event().wait()
                return Answer(text="unreachable")

        store = SessionStore()
        identifier = store.create()
        turn = uuid4()
        app = create_app(Settings(), agent=WaitingAgent(), store=store)
        incoming = asyncio.Queue()
        await incoming.put({
            "type": "http.request",
            "body": json.dumps({"turn_id": str(turn), "message": "hello"}).encode(),
            "more_body": False,
        })

        async def send(message):
            if message["type"] == "http.response.body" and b"event: status" in message.get("body", b""):
                await incoming.put({"type": "http.disconnect"})

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": f"/api/v1/conversations/{identifier}/turns",
            "raw_path": f"/api/v1/conversations/{identifier}/turns".encode(),
            "query_string": b"", "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000), "root_path": "",
        }
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, incoming.get, send), timeout=3)
        assert store.turn(identifier, turn).status == "failed"
        assert store.get(identifier).history == []

    asyncio.run(scenario())
