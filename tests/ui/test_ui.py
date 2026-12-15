from copy import deepcopy
from uuid import uuid4

from wonderful_agent.ui.app import create_ui, new_state
from wonderful_agent.ui.client import ClientError, Event
from wonderful_agent.kb.directory import CityPage


class FakeAPI:
    def __init__(self):
        self.created = 0
        self.deleted = []
        self.fail_delete = False
        self.outcome = Event("completed", {"text": "Safe notice", "records": [
            {
                "first_name": "Ana", "last_name": "Matei",
                "speciality": "Pediatrics", "clinic_name": "<img src=https://example.com/tracker>",
                "location": "Cluj", "availability": "Mon 9-5",
            },
            {
                "first_name": "Bob", "last_name": "Smith", "speciality": "Cardiology",
                "clinic_name": "Example Clinic", "location": "Iasi", "availability": "Tue 10-4",
            },
        ]})

    def create(self):
        self.created += 1
        return f"conversation-{self.created}"

    def submit(self, conversation, turn, message):
        yield Event("activity", {"state": "started", "tool": "search_doctors"})
        yield self.outcome

    def delete(self, conversation):
        if self.fail_delete:
            raise ClientError("A turn is already running.", 409)
        self.deleted.append(conversation)

    def recover(self, conversation, turn):
        return self.outcome


def callbacks(api):
    ui = create_ui(api)
    return {fn.api_name: fn.fn for fn in ui.fns.values() if fn.fn is not None}


def test_chat_isolates_sessions_and_shows_records_as_text():
    api = FakeAPI()
    submit = callbacks(api)["submit"]
    first = list(submit("hello", new_state()))[-1]
    second = list(submit("hello", new_state()))[-1]
    assert first[1]["conversation"] != second[1]["conversation"]
    assert first[0][-1]["content"] == (
        "Possible directory matches (up to five; other matches may exist):\n\n"
        "1. Dr. Ana Matei — Pediatrics, <img src=https://example.com/tracker>, Cluj\n"
        "Directory hours: Mon 9-5\n\n"
        "2. Dr. Bob Smith — Cardiology, Example Clinic, Iasi\n"
        "Directory hours: Tue 10-4\n\n"
        "Safe notice"
    )
    assert "<img src=https://example.com/tracker>" in first[3]
    assert "search_doctors: started" in first[2]


def test_chat_renders_record_fields_as_plain_text():
    ui = create_ui(FakeAPI())
    chat = next(component for component in ui.config["components"]
                if component["type"] == "chatbot")
    assert chat["props"]["render_markdown"] is False
    assert chat["props"]["allow_tags"] is False


def test_recovered_records_are_formatted_like_streamed_records():
    api = FakeAPI()
    functions = callbacks(api)
    state = new_state()
    state["conversation"] = "conversation-1"
    state["pending"] = str(uuid4())
    recovered = functions["check"](state)
    streamed = list(functions["submit"]("hello", new_state()))[-1]
    assert recovered[0][-1]["content"] == streamed[0][-1]["content"]
    assert recovered[3] == streamed[3]


def test_unresolved_turn_blocks_submission_and_can_be_recovered():
    api = FakeAPI()
    api.outcome = Event("unknown", {})
    functions = callbacks(api)
    state = list(functions["submit"]("hello", new_state()))[-1][1]
    assert state["pending"]
    blocked = list(functions["submit"]("second", state))[-1]
    assert "Resolve" in blocked[4]
    api.outcome = Event("completed", {"text": "Recovered", "records": []})
    recovered = functions["check"](state)
    assert recovered[1]["pending"] is None
    assert recovered[0][-1]["content"] == "Recovered"


def test_reset_preserves_state_if_backend_delete_fails():
    api = FakeAPI()
    functions = callbacks(api)
    state = list(functions["submit"]("hello", new_state()))[-1][1]
    original = deepcopy(state)

    api.fail_delete = True
    result = functions["reset"](state)
    assert result[1] == original
    assert "already running" in result[4]
    api.fail_delete = False
    assert functions["reset"](state)[1] == new_state()


def test_city_results_are_plain_text_and_next_page_is_available():
    api = FakeAPI()
    generation = uuid4()
    api.outcome = Event("completed", {
        "text": "Directory cities:\n<img src=example>", "records": [],
        "city_page": {"generation": str(generation), "speciality": "cardiology",
                      "cities": ["<img src=example>"], "next_after": "cluj"},
    })
    api.cities = lambda page: CityPage(
        generation=generation, speciality=page.speciality, cities=["Iasi"],
    )
    functions = callbacks(api)
    first = list(functions["submit"]("cities", new_state()))[-1]
    assert "<img src=example>" in first[0][-1]["content"]
    assert first[-1]["interactive"]
    second = functions["more_cities"](first[1])
    assert "Iasi" in second[0][-1]["content"]
    assert not second[-1]["interactive"]
