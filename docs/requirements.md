# Agent requirements

The current prototype is a local, text-based healthcare directory assistant.
It can search for doctors and clinics and return directory details, including
recorded hours. It must not represent those hours as live appointment slots or
claim to book an appointment. Availability and other directory data may be stale.

An OpenAI-backed LangChain agent chooses a typed directory search tool within a
bounded model/tool loop. Named doctors are matched against retrieved candidates
when the model supplies a name; broad results are possible matches. Structured
directory fields come from records, not generated prose. The system must handle
missing information, ambiguous names, failed searches and provider errors
without inventing facts. Model routing and name extraction can still fail, so
this is not a guarantee of correct or complete results.

The assistant is not a clinician and does not diagnose or recommend treatment.
Emergency situations require local emergency services. The API uses in-memory
sessions and SSE progress with a buffered final answer. A local Gradio UI
displays progress, privacy-limited tool lifecycle events, returned directory
records and paginated distinct city results from a matching SQLite snapshot.
Source records have persistent unique IDs and normalized search metadata.
Each API process pins one published snapshot/vector generation at startup.
Voice, live scheduling, authentication and production deployment are future
work.

The prototype has no privacy or regulatory compliance claim. Use synthetic
data only and never expose the local service to an untrusted network.
