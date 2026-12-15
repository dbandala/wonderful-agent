# Wonderful Agent

A local, text-based healthcare directory assistant. Doctor records are ingested
into Pinecone and searched using OpenAI embeddings. The API uses an OpenAI
model and LangChain's bounded tool loop to search the directory.

This is a prototype, not a medical or appointment service. The dataset's
availability is directory hours, not live slots, and may be stale. There is no
booking, diagnosis, treatment advice, or voice. A local Gradio frontend is
available for testing. The `wonderful-agent` command remains a placeholder;
use `agent-api` for the HTTP service.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key and a Pinecone API key for ingestion and search

## Setup

From the project directory, install the project and development dependencies:

```bash
uv sync --dev
```

Create a local environment file from the example:

```bash
cp .env.example .env
```

Add your `OPENAI_API_KEY` and `PINECONE_API_KEY` to `.env`. The remaining
settings have defaults shown in `.env.example`; adjust them if needed. If
reusing an older `.env`, change `DATA_SOURCE_PATH` to
`data/healthcare_data_v2.json`. Keep `.env` and any real health-related records
private.

## Use

### Validate the source data

The dry run reads and validates the configured JSON file without calling OpenAI
or Pinecone. API keys are not required:

```bash
uv run ingest-kb --dry-run
```

### Stage and publish a directory generation

The included `data/healthcare_data_v2.json` is a copy of the original example
data with a persistent UUID for each record. For another legacy JSON file,
assign IDs **once**, writing to a new file without changing the original:

```bash
uv run migrate-source-ids data/old.json data/with-ids.json
```

Persist those IDs in the source system: retain them when a record is edited or
reordered and assign new IDs only to new records. Re-running the migration on a
fresh copy would generate different IDs. Duplicate emails do not imply that
records describe the same person. Invalid, missing or duplicate record IDs
abort ingestion before provider writes.

Stage a new generation (this makes OpenAI/Pinecone calls and may incur costs):

```bash
uv run ingest-kb
```

The command prints the generation UUID. It creates a new, UUID-suffixed
Pinecone namespace and an immutable SQLite snapshot under `GENERATION_ROOT`,
then verifies the namespace IDs and sample metadata. It does **not** change
the active generation or delete old vectors. If staging fails, it can leave an
unpublished directory or namespace; inspect them before any manual cleanup.

Publish a verified generation:

```bash
uv run ingest-kb --promote GENERATION_UUID
```

Alternatively, `uv run ingest-kb --publish` stages and promotes in one command.
Promotion rechecks the namespace and atomically updates the local active
manifest. Restart the API after promotion: each process pins the generation at
startup. The CLI search also requires an active generation. To roll back, run
`--promote` with the previous generation UUID and restart the API. Do not remove
old snapshots or namespaces until rollback is no longer needed. Promotion
requires the original index, namespace prefix and embedding model configuration.

### Search the knowledge base

Search with a free-text query:

```bash
uv run search-kb --query "looking for a cardiologist in Cluj"
```

You can optionally add exact-match filters and set the number of results:

```bash
uv run search-kb \
  --query "heart care" \
  --speciality Cardiology \
  --location Cluj-Napoca \
  --county Cluj \
  --language Romanian \
  --top-k 5
```

Available filters are `--speciality`, `--location`, `--county`, and
`--language`. Omit them for semantic search without metadata filters.

### Run the local agent API

After publishing a generation, start the single-worker server:

```bash
uv run agent-api
```

It listens only on `127.0.0.1:8000`. Interactive API documentation is at
`http://127.0.0.1:8000/docs`. Set `FRONTEND_ORIGIN` to the exact localhost
origin of your frontend; the default is `http://localhost:3000`. CORS does not
provide authentication. Anyone with local access or an allowed origin can use
the API. Do not expose it on a network or use real patient information.

Create a conversation, then send a message using a new UUID for each turn:

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/conversations
curl -N -X POST http://127.0.0.1:8000/api/v1/conversations/CONVERSATION_ID/turns \
  -H 'Content-Type: application/json' \
  -d '{"turn_id":"29e29f5a-8988-4fd0-bda1-8c37d47f160a","message":"Find a pediatrician"}'
```

The second response is `text/event-stream`: `started`, zero or more `status`
and `activity` events, `answer`, then `done`; failures produce a terminal
`error` instead. An `activity` event reports the `search_doctors` tool's
`started`, `completed`, or `failed` state. Completion includes
`candidate_count`, the number retrieved before name filtering; it is not the
final match count. The `list_cities` tool also emits activity; its count is
the number of cities in the returned page. Activity does not include search
text or filters.
Each event has JSON `data`. Heartbeat comments may appear. Progress is streamed,
but the answer is buffered until the agent completes; it is not token streaming.
The `answer` contains `text`, `records`, and an optional `city_page`: render
record fields and city names as text, not HTML. City pages include a generation
ID and `next_after` when more results exist. Fetch subsequent pages via
`GET /api/v1/cities` with `speciality`, `after` and `generation`; a changed
generation returns `409` rather than mixing snapshots. The prose is a fixed
safety/availability notice; directory details are returned separately from
source records, not generated by the model.

A browser should use `fetch` with POST and incrementally parse SSE frames;
native `EventSource` cannot send the JSON body. Check the HTTP status first.
For example:

```javascript
const response = await fetch(`${api}/api/v1/conversations/${conversationId}/turns`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ turn_id: crypto.randomUUID(), message }),
});
if (!response.ok) throw new Error(`Request failed: ${response.status}`);
// Parse response.body as a UTF-8 SSE stream; wait for done or error.
```

If a stream ends without `done` or `error`, query
`GET /api/v1/conversations/{conversation_id}/turns/{turn_id}`. It returns
`running`, `completed` with the answer, or `failed` with a safe error. A
submitted ID cannot be replayed or reused, even after failure; use a new ID to
retry. Concurrent turns in one conversation and duplicate IDs return `409`.
Delete an idle conversation with `DELETE /api/v1/conversations/{conversation_id}`.
Invalid input returns `422`, expired/unknown IDs `404`, exhausted session
turns `429`, and full session capacity `503`. Once streaming starts, errors
arrive as SSE events rather than HTTP error statuses.

Sessions are in memory only, expire after 30 minutes idle, hold the last 20
completed turns, and disappear on restart. At most 100 sessions and 100 turn
IDs per session are accepted. Failed or cancelled turns do not enter history;
an answer committed just before a disconnect can be recovered via the status
endpoint. Cancellation of external requests is best effort.

### Test with the local Gradio UI

Install the optional frontend dependencies:

```bash
uv sync --dev --extra ui
```

Ingest the example data and start `uv run agent-api` as described above. In a
second terminal run:

```bash
uv run --extra ui agent-ui
```

Open `http://127.0.0.1:7860`. The UI connects server-to-server to the local
API (default `http://127.0.0.1:8000`); set `AGENT_API_URL` to another HTTP
localhost origin if needed. No browser CORS change is required. Each page has
its own in-memory conversation. The new-conversation button deletes the idle
API session; refreshing or closing the page loses UI state and abandoned API
sessions expire after their idle timeout.

The interface streams status and tool activity, then formats possible doctor
matches and the safety notice as plain text in the chat. The full returned
directory records remain available in a separate box. Searches return at most
five matches and may not include every matching doctor. City questions use the structured
directory, with a **More cities** button when needed. Records are possible matches, not
citations or confirmed availability. If a stream is interrupted, the UI checks
the turn's status without resubmitting it. Use **Check turn status** if the
outcome remains unknown or running; reset is possible once the session is idle.
Failed or expired sessions are reported rather than silently replaced.

Both servers are unauthenticated and bound to loopback; other local processes
may access them. Sharing and Gradio analytics are disabled. Use only synthetic
data, never expose either service to an untrusted network, and remember that
live queries use OpenAI and Pinecone and may incur charges.

The model decides when to call the search tool and extract filters or a
doctor's name; it can make mistakes. Named matches are checked against returned
candidates when a name is supplied to the tool, but semantic search and this
check cannot establish global uniqueness or data freshness. Confirm details
with the clinic. Model instructions and tests do not guarantee safety. For an
emergency, contact local emergency services.

Each turn sends recent completed conversation history to the model. The model
can request the validated doctor-search or city-listing tool; the server executes
it and feeds the result count back until the model ends. Each turn allows at most four model
calls and three tool calls. The final directory fields are rendered directly
from the latest search results, while model-generated prose is not displayed.
Search errors are reported separately from empty results.

## Data format

`DATA_SOURCE_PATH` defaults to `data/healthcare_data_v2.json`, which must contain
a JSON array of doctor records. Each record requires:

| Field | Type |
| --- | --- |
| `record_id` | persistent, unique UUID |
| `first_name`, `last_name`, `clinic_name`, `location`, `speciality`, `address`, `phone`, `email`, `postal_code`, `county`, `education`, `availability` | string |
| `years_experience` | non-negative integer |
| `languages` | array of strings |
| `rating` | number from 0 to 5 |

The `record_id` is the vector ID and remains stable across updates. Structured
search fields are normalized for matching; original values are retained for
display. Record fields are stored as vector metadata so search results can return
the source values.

## Configuration

Settings are loaded from environment variables or `.env`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | - | OpenAI API key for embeddings |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_CHAT_MODEL` | `gpt-4.1-mini` | Tool-capable OpenAI Responses API model |
| `FRONTEND_ORIGIN` | `http://localhost:3000` | Single permitted local browser origin |
| `PINECONE_API_KEY` | - | Pinecone API key |
| `PINECONE_INDEX_NAME` | `healthcare-kb` | Pinecone index |
| `PINECONE_NAMESPACE` | `doctors` | Prefix for versioned Pinecone namespaces |
| `PINECONE_CLOUD` | `aws` | Cloud provider for a newly created serverless index |
| `PINECONE_REGION` | `us-east-1` | Region for a newly created serverless index |
| `DATA_SOURCE_PATH` | `data/healthcare_data_v2.json` | JSON input file |
| `GENERATION_ROOT` | `data/generations` | Local generation snapshots and active manifest |
| `EMBEDDING_BATCH_SIZE` | `100` | Records per embedding request |
| `UPSERT_BATCH_SIZE` | `100` | Vectors per Pinecone upsert batch |
| `LOG_LEVEL` | `INFO` | Application log level |
| `AGENT_API_URL` | `http://127.0.0.1:8000` | Loopback HTTP API origin used by the UI |

## Tests

Run the test suite with:

```bash
uv run pytest
```

## Project layout

- `src/wonderful_agent/kb/` - JSON input, validation, transformation, and
  Pinecone ingestion
- `src/wonderful_agent/retrieval/` - semantic search and CLI
- `src/wonderful_agent/agent/` - bounded agent and directory tool
- `src/wonderful_agent/api/` - local SSE API and in-memory sessions
- `src/wonderful_agent/ui/` - local Gradio interface and API client
- `src/wonderful_agent/config.py` - environment-backed settings
- `data/` - example doctor/clinic dataset
- `docs/` - requirements and testing strategy
- `tests/` - ingestion and retrieval tests