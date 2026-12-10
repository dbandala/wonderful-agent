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
            {"clinic_name": "<img src=https://example.com/tracker>"}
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
    assert first[0][-1]["content"] == "Safe notice"
    assert "<img src=https://example.com/tracker>" in first[3]
    assert "search_doctors: started" in first[2]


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
