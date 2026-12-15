import json
import logging
import os
from collections.abc import Iterator
from typing import Any
from uuid import UUID, uuid4

import gradio as gr

from ..kb.directory import CityPage
from .client import APIClient, ClientError, Event


def new_state() -> dict[str, Any]:
    return {"conversation": None, "pending": None, "history": [], "activity": [], "records": "",
            "city_page": None}


def format_answer(text: str, records: list[dict[str, Any]]) -> str:
    if not records:
        return text

    lines = ["Possible directory matches (up to five; other matches may exist):"]
    for index, record in enumerate(records, start=1):
        lines.append(
            f"{index}. Dr. {record['first_name']} {record['last_name']} — "
            f"{record['speciality']}, {record['clinic_name']}, {record['location']}\n"
            f"Directory hours: {record['availability']}"
        )
    return "\n\n".join([*lines, text])


def create_ui(client: APIClient | None = None) -> gr.Blocks:
    api = client or APIClient()

    def outputs(state: dict[str, Any], status: str, busy: bool = False) -> tuple:
        unresolved = state["pending"] is not None
        return (
            state["history"], state, "\n".join(state["activity"]), state["records"], status,
            gr.update(interactive=not busy and not unresolved),
            gr.update(interactive=not busy and not unresolved),
            gr.update(interactive=not busy),
            gr.update(interactive=not busy and unresolved),
            gr.update(interactive=not busy and not unresolved and bool(
                state["city_page"] and state["city_page"]["next_after"])),
        )

    def apply_result(state: dict[str, Any], event: Event) -> str:
        if event.name == "completed":
            state["city_page"] = event.data.get("city_page")
            text = format_answer(event.data["text"], event.data["records"])
            state["history"].append({"role": "assistant", "content": text})
            state["records"] = json.dumps(event.data["records"], ensure_ascii=False, indent=2)
            state["pending"] = None
            return "Completed. Directory entries are possible matches, not live availability."
        if event.name == "failed":
            message = event.data["message"]
            state["history"].append({"role": "assistant", "content": f"Turn failed: {message}"})
            state["pending"] = None
            return "Turn failed. You may submit a new message."
        if event.name == "rejected":
            state["history"].append({"role": "assistant", "content": event.data["message"]})
            state["pending"] = None
            return event.data["message"]
        if event.name == "running":
            return "Turn is still running. Check status before continuing or reset when idle."
        return "Turn outcome is unknown. Check status before continuing or reset when idle."

    def submit(message: str, state: dict[str, Any]) -> Iterator[tuple]:
        if state["pending"] is not None:
            yield outputs(state, "Resolve the previous turn before sending another.")
            return
        if not message.strip() or len(message) > 4000:
            yield outputs(state, "Enter a nonblank message of at most 4,000 characters.")
            return
        yield outputs(state, "Starting...", busy=True)
        if state["conversation"] is None:
            try:
                state["conversation"] = api.create()
            except ClientError as exc:
                yield outputs(state, str(exc))
                return
        turn = uuid4()
        state["pending"] = str(turn)
        state["activity"] = []
        state["records"] = ""
        state["city_page"] = None
        state["history"].append({"role": "user", "content": message})
        yield outputs(state, "Waiting for the agent...", busy=True)
        for event in api.submit(state["conversation"], turn, message):
            if event.name == "status":
                yield outputs(state, f"Agent: {event.data['phase']}.", busy=True)
            elif event.name == "activity":
                state_name = event.data["state"]
                description = f"{event.data['tool']}: {state_name}"
                if state_name == "completed":
                    description += f" ({event.data['candidate_count']} results)"
                state["activity"].append(description)
                yield outputs(state, "Agent is working...", busy=True)
            else:
                yield outputs(state, apply_result(state, event))
                return

    def check(state: dict[str, Any]) -> tuple:
        if not state["pending"] or not state["conversation"]:
            return outputs(state, "No unresolved turn.")
        event = api.recover(state["conversation"], UUID(state["pending"]))
        return outputs(state, apply_result(state, event))

    def reset(state: dict[str, Any]) -> tuple:
        if state["conversation"]:
            try:
                api.delete(state["conversation"])
            except ClientError as exc:
                return outputs(state, str(exc))
        return outputs(new_state(), "New conversation.")

    def more_cities(state: dict[str, Any]) -> tuple:
        if state["pending"] or not state["city_page"]:
            return outputs(state, "No city continuation is available.")
        try:
            page = api.cities(CityPage.model_validate(state["city_page"]))
        except ClientError as exc:
            return outputs(state, str(exc))
        state["city_page"] = page.model_dump(mode="json")
        text = "More directory cities:\n" + "\n".join(page.cities)
        if page.next_after is not None:
            text += "\nMore cities are available."
        state["history"].append({"role": "assistant", "content": text})
        return outputs(state, "City page loaded.")

    with gr.Blocks(title="Wonderful Agent", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Wonderful Agent\n"
            "Local testing only. Use synthetic data; do not enter patient information. "
            "This directory assistant cannot provide medical advice or book appointments."
        )
        state = gr.State(new_state())
        chat = gr.Chatbot(label="Conversation", render_markdown=False, allow_tags=False)
        message = gr.Textbox(
            label="Message", placeholder="Find a doctor or clinic", max_lines=5, max_length=4000
        )
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            reset_button = gr.Button("New conversation")
            check_button = gr.Button("Check turn status", interactive=False)
            more_button = gr.Button("More cities", interactive=False)
        status = gr.Textbox(label="Status", interactive=False)
        activity = gr.Textbox(label="Tool activity", interactive=False, lines=4)
        records = gr.Textbox(
            label="Returned directory records (possible matches, not live availability)",
            interactive=False, lines=12,
        )
        result = [chat, state, activity, records, status, message, send, reset_button, check_button,
                  more_button]
        gr.on([send.click, message.submit], submit, [message, state], result, trigger_mode="once")
        reset_button.click(reset, state, result)
        check_button.click(check, state, result)
        more_button.click(more_cities, state, result)
    return demo


def main() -> None:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    api = APIClient(os.environ.get("AGENT_API_URL", "http://127.0.0.1:8000"))
    create_ui(api).queue().launch(
        server_name="127.0.0.1", server_port=7860, share=False,
        show_error=False, enable_monitoring=False, run_history=False,
    )
