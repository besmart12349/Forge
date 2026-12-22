# Recursive + Continuum: model-independent runtime

**Persistent** is the company. **Recursive** is its model family. **Continuum** is
the always-on agent and continuity architecture powering Recursive. **Forge** is
Persistent's internal model-training and development engine.

This package implements the first model-independent Continuum runtime. It is not a
Gemma-only product and does not assume that every model was trained by Persistent.

## 1. Model support

Continuum has provider adapters for:

| Provider type | What it connects to | Model selection |
| --- | --- | --- |
| Ollama | Local or hosted Ollama API | Any model tag listed by that Ollama server |
| OpenAI-compatible | Any server exposing /v1/chat/completions and /v1/models | Any model ID exposed by that server |

The OpenAI-compatible adapter can connect to cloud APIs and local model servers. This
includes Forge-served models when they are exposed through an OpenAI-compatible
endpoint, such as a compatible MLX-LM, Transformers, vLLM, or LM Studio server.
Continuum does not load arbitrary raw model weights itself; a model needs a supported
provider/serving layer.

## Multimodal input

Continuum accepts multimodal content through both \`POST /api/chat\` and the
OpenAI-compatible \`POST /v1/chat/completions\` endpoint. A message's \`content\`
may be a plain string or an ordered array of content blocks.

Supported blocks:

- \`text\`: ordinary text.
- \`image_url\`: an image data URL, for example
  \`data:image/jpeg;base64,...\`. HTTPS image URLs are accepted for one-shot
  requests. Durable Perseverance tasks require uploaded data URLs so the image
  remains available after a process restart.
- \`input_audio\`: base64 audio data plus a format (\`wav\`, \`mp3\`, \`m4a\`,
  \`flac\`, \`ogg\`, or \`webm\`). Audio input is available only when both the
  selected model and serving backend support it.
- \`video_frame\`: an image data URL paired with a numeric timestamp in seconds
  or \`HH:MM:SS.mmm\`. Continuum sends ordered timestamp labels and image blocks
  to the provider. Inputs are limited to 60 frames across at most 60 seconds,
  at approximately one frame per second.

Example image message:

~~~~json
{
  "role": "user",
  "content": [
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
    {"type": "text", "text": "Read the chart and summarize its key trend."}
  ]
}
~~~~

Example audio message:

~~~~json
{
  "role": "user",
  "content": [
    {"type": "text", "text": "Transcribe this recording."},
    {"type": "input_audio", "input_audio": {"data": "<base64 audio>", "format": "wav"}}
  ]
}
~~~~

Example video-frame message:

~~~~json
{
  "role": "user",
  "content": [
    {"type": "video_frame", "timestamp": 0.0, "image_url": {"url": "data:image/jpeg;base64,..."}},
    {"type": "video_frame", "timestamp": 1.0, "image_url": {"url": "data:image/jpeg;base64,..."}},
    {"type": "text", "text": "Summarize what changes in this clip."}
  ]
}
~~~~

For Perseverance tasks, Continuum stores attachments under \`~/.persistent/media\`
with private file permissions and places opaque IDs—not base64 payloads—in the
durable task record. Each model instance reloads those files before making its
provider request. Missing or invalid attachments fail the task call; Continuum
does not silently drop media.

### Gemma 4 modality and provider compatibility

Gemma 4 E2B supports text, images, video frames, and audio. Gemma 4 E4B and
12B Unified also support audio. The larger 26B A4B and 31B variants support
image/video but do not provide the E2B/E4B audio capability.

The provider adapter and the model are separate compatibility layers:

| Provider adapter | Text | Images | Video frames | Audio |
| --- | --- | --- | --- | --- |
| Ollama | Yes | Yes | Sent as ordered images with timestamps | Yes, via Ollama's OpenAI-compatible `/v1/chat/completions` endpoint and `input_audio` |
| OpenAI-compatible | Yes | Yes | Sent as ordered image blocks with timestamps | Forwarded as \`input_audio\`; the serving backend must implement Gemma 4 audio input |

The default Ollama profile is suitable for image and timestamped-frame interaction,
but it is not a full audio path. For audio with Gemma 4 E2B, select an
OpenAI-compatible serving endpoint that explicitly supports Gemma 4 audio input.
Continuum exposes \`GET /api/modalities\` to report adapter-level capabilities and
the remaining backend requirement. That endpoint does not claim to have tested
an upstream model's real audio or vision execution.

### Tool-call modes

Each provider profile sets one mode:

- **auto** — send native function schemas. If the endpoint rejects native tools,
  retry through the structured-action protocol.
- **native** — require native function calling.
- **prompted** — do not send native tool schemas; ask the model to emit a
  persistent_action envelope for a registered tool.

The structured-action path improves compatibility with models that do not expose
native function calling. It is still model-dependent: the model must follow the
protocol. Continuum validates every action against its allow-list and user-intent
checks. No arbitrary model-generated shell or Python is executed.

## 2. Organization and runtime architecture

~~~~text
Persistent (company)
  |
  +-- Forge
  |     Internal model training, fine-tuning, evaluation and export
  |
  +-- Recursive (model family)
        |
        +-- Any compatible base/model provider
        |
        +-- Continuum
              Provider registry and model selection
              Unified system contract and model context
              Timezone-aware clock
              SQLite memory store
              Registered tools and action validation
              Always-on workflow scheduler
~~~~

The language model proposes text and tool actions. Continuum is the host process
that supplies memory, time, validation, storage, and execution. These capabilities
are not executable Python hidden inside model weights.

## 3. Provider profiles

Provider profiles are stored at ~/.persistent/providers.json. A default local
Ollama profile is created automatically when the file does not yet exist.

A profile contains:

- id, name, and type
- base_url
- default_model
- api_key_env — the name of an environment variable, never the API key itself
- tool_mode
- enabled
- model generation options

Example OpenAI-compatible provider:

~~~~json
{
  "id": "compatible-server",
  "name": "My model server",
  "type": "openai_compatible",
  "base_url": "https://provider.example/v1",
  "default_model": "model-id-from-provider",
  "api_key_env": "MY_MODEL_API_KEY",
  "tool_mode": "auto",
  "enabled": true,
  "options": {
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 2048,
    "context_length": 32768
  }
}
~~~~

Use persistent/providers.example.json as a complete example. Provider profile
endpoints are validated: remote endpoints must use HTTPS; plain HTTP is accepted
only for loopback addresses. API keys should be set as environment variables before
launching Continuum. Their values are not written to provider profiles or settings.

### Provider management API

The Continuum API binds to loopback at 127.0.0.1:8766.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/providers | List provider profiles, with only key-configured status |
| PUT | /api/providers/{id} | Add or update a provider profile |
| POST | /api/providers/{id}/default | Make a provider the active default |
| DELETE | /api/providers/{id} | Delete an inactive provider profile |
| GET | /api/providers/{id}/models | Discover models exposed by the provider |
| GET / PUT | /api/settings | Read/update active provider, model, timezone and settings |

Add a provider profile:

~~~~bash
curl -X PUT http://127.0.0.1:8766/api/providers/compatible-server?make_default=true \
  -H 'Content-Type: application/json' \
  -d '{
    "name":"My model server",
    "type":"openai_compatible",
    "base_url":"https://provider.example/v1",
    "default_model":"model-id-from-provider",
    "api_key_env":"MY_MODEL_API_KEY",
    "tool_mode":"auto",
    "enabled":true,
    "options":{"temperature":0.7,"top_p":0.9,"max_tokens":2048,"context_length":32768}
  }'
~~~~

Set MY_MODEL_API_KEY in the environment used to start Continuum. The profile
stores only the environment variable name. Do not put an API key in a URL, JSON
profile, settings file, or chat request.

Discover models:

~~~~bash
curl http://127.0.0.1:8766/api/providers/compatible-server/models
~~~~

Select a provider and model for a chat request:

~~~~bash
curl -X POST http://127.0.0.1:8766/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Hello","provider_id":"compatible-server","model":"model-id-from-provider"}'
~~~~

Or make the provider default with POST /api/providers/{id}/default. A blank
model in settings means use the provider profile's default_model.

## 4. Default Gemma 4 E2B profile

Gemma 4 E2B is the first example model, not a hard dependency.

Install it through the Ollama adapter:

~~~~bash
npm run persistent:install-model
~~~~

This pulls gemma4:e2b, then creates the Ollama tag
recursive-gemma4-e2b using persistent/Modelfile. The default provider profile is
updated to that tag. You can install a different Ollama base model and output tag:

~~~~bash
.venv/bin/python -m persistent install-model --base your-ollama-model:tag --tag recursive-your-model
~~~~

This adds Continuum's common system contract and inference defaults to the Ollama
model definition. It does not fine-tune or alter the base weights.

## 5. Local settings and durable memory

Settings live at ~/.persistent/settings.json; provider profiles live in
~/.persistent/providers.json; SQLite data lives in
~/.persistent/persistent.sqlite3.

Settings include:

| Setting | Purpose |
| --- | --- |
| provider_id | Active provider profile |
| model | Active model override; blank means profile default |
| timezone | IANA timezone for clock and scheduling |
| memory_enabled | Enable memory retrieval and model-initiated writes |
| notifications_enabled | Enable local reminder notifications |
| max_tool_rounds | Tool-call cycles per turn |
| request_timeout | Provider request timeout |
| user_system_prompt | User-configured system instructions layered beneath Continuum's host-enforced autonomy and safety contract |

Continuum injects authoritative local time, UTC time, weekday, and the configured
IANA timezone on every model turn. Memories are stored locally and retrieved for
relevant requests. Memory writes require an explicit save/remember request.
Conversation transcripts are not persisted by default.

## 6. Durable task continuity

Continuum now provides a durable task ledger for work that spans multiple model
turns or process restarts. Task state is owned by the runtime, not by the model
context window.

Each task records its prompt, perseverance policy, lifecycle status, checkpoint,
result/error, revision, attempt count, and timestamps. Checkpoints are JSON objects
limited to 64 KiB. Writes require a running task and can use optimistic revision
checks to prevent stale workers from overwriting newer state.

Perseverance policies are execution intent, not guarantees that a process or model
will run without interruption. The current executor implements these concrete
policies:

- **off** — one model call only. If the model asks to continue, the task is paused
  and cannot be resumed under this policy.
- **balanced** — up to four model calls per slice and five slices total (20 model
  calls maximum). A background worker may continue across slice boundaries until
  the five-slice allowance is reached; then the task pauses with a durable reason.
- **unlimited** — up to twelve model calls per execution slice, with no lifetime
  slice count in the task policy. A background worker automatically starts the
  next bounded slice while the task remains active. A genuine model pause, provider
  failure, cancellation, deadline, or exhausted safety guard stops execution. It
  does not mean infinite work inside one HTTP request or unlimited provider spend.
  Hard wall-clock limits are 120 seconds for
  off, 180 seconds for balanced, and 300 seconds for unlimited per slice; individual
  provider calls are capped at 120 seconds.

The executor claims tasks using expiring SQLite leases and unique fencing tokens.
Every checkpoint and lifecycle write is conditional on the current lease token and
task revision. A crashed worker can be reclaimed after lease expiry; an old worker
cannot overwrite the newer worker's state. Each model call receives the current
checkpoint and a strict control-envelope contract. The host, not the model, decides
whether another model call is allowed.

Current control actions are continue, checkpoint, done, pause, and dream.
continue and checkpoint must provide a changed checkpoint; repeated no-progress
cycles fail closed. done commits the final result. pause yields durably. dream
completes the task and requests one separate bounded Dream reflection. The executor
currently exposes no tools to task models and never executes model-generated code
or shell commands.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | /v1/chat/completions | OpenAI-compatible chat request; optional top-level perseverance extension |
| GET | /api/tasks | List tasks; optional status filter |
| POST | /api/tasks | Create a queued task |
| POST | /api/tasks/{id}/run | Execute one bounded Perseverance slice or resume a paused task |
| POST | /api/tasks/{id}/start | Start/resume host-managed background execution |
| GET | /api/tasks/{id} | Read task state, result, and latest checkpoint |
| GET | /api/tasks/{id}/events | Replayable SSE lifecycle/progress feed; supports Last-Event-ID |
| PUT | /api/tasks/{id}/checkpoint | Persist a checkpoint for a running task |
| POST | /api/tasks/{id}/transition | Pause, requeue, complete, fail, or cancel a task. `running` is rejected here; use `/start` or `/run`, which hold a worker lease |

Use the expected_revision returned by the latest task response when writing a
checkpoint or changing state. A stale revision returns HTTP 409 instead of silently
overwriting another worker's progress. Completed and cancelled tasks are terminal.
Failed tasks may be explicitly requeued for another attempt.

## 7. Always-on workflows

The scheduler runs while the Continuum service is active. Reminders are stored in
SQLite and survive process restarts. The first notification handler uses native
macOS notifications; other platforms record due events until a native notification
adapter is added.

On macOS, opt into login startup:

~~~~bash
npm run persistent:install-service
~~~~

Remove it:

~~~~bash
npm run persistent:uninstall-service
~~~~

The LaunchAgent starts the Continuum runtime, not arbitrary model code. It uses
the Python environment and working directory of this checkout. Keep the repository
in its installed location or reinstall the LaunchAgent after moving it.

## 8. Install and run

Requirements: Python 3.11+, Node.js 18+, Forge's Python dependencies, and at least
one supported provider/model server.

~~~~bash
npm run setup:python
npm run persistent:install-model
npm run persistent:serve
~~~~

Health:

~~~~bash
curl http://127.0.0.1:8766/health
~~~~

The service remains loopback-only by default and does not enable CORS. Do not expose
it to a LAN or the Internet without authentication, authorization, and transport
security.

## 9. Current limits

- Model coverage is limited to Ollama and OpenAI-compatible chat-completions servers.
  Raw Hugging Face model folders are not loaded directly by Continuum.
- Local MLX and Transformers models need a compatible server adapter/endpoint.
- Tool reliability depends on the base model. Native function calling is preferred;
  structured-action prompting is a compatibility fallback, not a guarantee.
- The current chat API is text-only. Multimodal image/audio routing is not yet
  implemented in the Continuum harness.
- The first automation handler is a reminder notification, not a general workflow
  scripting engine.
- Provider credentials are referenced through environment variables. The runtime
  does not yet provide OS keychain integration or a provider credential UI.
- No arbitrary shell or Python execution is exposed to the model.

## 10. Tests

Run all offline tests:

~~~~bash
.venv/bin/python -m unittest discover -s tests -v
~~~~

CI also compiles and lints the Persistent package and runs Forge's existing
regression suite.


## 11. Continuum-aware model exports

Forge can add an optional `continuum/` bundle to a standard model-directory
export. GGUF exports receive a sibling `.gguf.continuum/` sidecar because GGUF
is a single-file format. Hugging Face publishing includes the bundle in the
repository. The bundle contains the versioned control protocol, a model contract,
a small opt-in Python bridge, and a manifest.

This is intentionally additive and engine-neutral:

- Model weights, tokenizer files, chat templates, and inference configuration
  are not rewritten by Continuum integration.
- Ollama, llama.cpp, MLX, Transformers, and generic OpenAI-compatible engines can
  load the model as usual and ignore the sidecar/directory.
- Only an application that explicitly imports the bridge interprets Continuum
  control envelopes. No export-time script auto-runs and no inference engine is
  patched or modified.
- The bridge parses only the explicit Continuum envelope. Ordinary model text
  remains ordinary text. Unknown actions are ignored.
- The model may request continue/checkpoint/done/pause/dream; the host validates
  every request and retains authority over persistence, tools, permissions,
  scheduling, retries, and execution.

Forge verifies the bundle before marking the export complete and records the
result in the export job. The status is **Continuum-compatible**, not
Continuum-native: exporting a harness does not train protocol behavior into the
weights. Native status requires a separate protocol-training/fine-tuning process
and model-level evaluation. Continuum integration is unavailable for the
Forge-only Ternary artifact; choose Ternary + MLX to attach it to the standard
MLX model in that bundle.

To verify an exported package independently:

~~~~bash
python -c "from continuum_export import verify_continuum_bundle; print(verify_continuum_bundle('path/to/model/continuum'))"
~~~~


## 12. Standard request activation contract

Continuum integration ships with the exported model, but does not activate by
itself. Ordinary requests omit the host-level perseverance field and are handled
as ordinary model inference. A Continuum-aware application opts in per request:

~~~~json
{
  "model": "model-id-from-the-configured-provider",
  "messages": [
    {"role": "user", "content": "Research this topic and prepare a report."}
  ],
  "stream": true,
  "perseverance": {
    "mode": "balanced"
  }
}
~~~~

The supported modes are `balanced` and `unlimited`. Omission means Continuum
is not requested. The local Persistent Runtime exposes this exact request extension
at `POST /v1/chat/completions`. It validates the mode, creates a durable task,
selects the configured or request-specified model, and removes the host-level
`perseverance` field before forwarding model messages to the provider. The provider
sees ordinary chat messages and the Continuum system contract—not the host-only
control field. This is a host API extension; unmodified generic inference engines
do not execute it automatically.

Set `stream: true` to receive standard OpenAI-compatible chat-completion SSE data
frames as the final result is generated. The response includes
`X-Continuum-Task-ID` and `X-Continuum-Events-URL` headers. The OpenAI token stream
contains only standard chat-completion chunks and `[DONE]`; it does not mix in
custom JSON lifecycle frames that would break ordinary OpenAI clients.

For live progress, recovery, and exact completion state, consume the companion
`GET /api/tasks/{task_id}/events` SSE feed. Every event has a monotonically
increasing sequence ID. Reconnect with `Last-Event-ID` (or the `after` query
parameter). The event feed includes `progress.delta`, `message.delta`,
`message.commit`, `checkpoint.saved`, `task.paused`, `task.completed`,
`task.failed`, and `stream.reset`. Text deltas are provisional until
`task.completed`; clients must discard provisional text after `stream.reset`
or `task.failed`. If old events have been pruned, the feed emits
`continuum.gap`; fetch the task snapshot before continuing from the available
cursor.

With `stream: false` (the default), the API returns HTTP 202 with a durable task
ID, task URL, and events URL. The task continues in the background. A genuine
pause is a durable state, not a successful final answer; inspect the task status
and resume it explicitly when appropriate.

The exported `request.schema.json` defines the request contract. The reference
bridge validates model control envelopes, rejects duplicate JSON keys, unknown
envelope fields, unsupported actions, non-object payloads, and payloads larger
than 16 KiB. The manifest SHA-256 values detect accidental corruption but are
not digital signatures or proof of publisher identity.

The request path is therefore:

1. Application receives a request and validates the optional perseverance mode.
2. Application invokes the Continuum runtime only when the mode is present.
3. Runtime stores the task, supplies the Continuum model contract, and invokes the selected model.
4. The runtime parses and validates the complete control envelope; streamed text remains provisional.
5. Runtime alone performs checkpointing, scheduling, retries, permissions, and lifecycle transitions.

A parsed model message never performs an action by itself. The runtime must
authorize and carry out each requested transition. Do not automatically execute
or import `bridge.py` from an untrusted model repository: implement the protocol
in the trusted host or verify package provenance with a signing policy. The bundle
is still Continuum-compatible, not Continuum-native; protocol behavior in the
weights requires separate training and model-level evaluation. Version 1.1 adds
the streaming/request contract; the verifier also accepts valid version 1.0
bundles for backward compatibility.


## 13. Dream: bounded post-task reflection

Dream is a separate, analysis-only pass over a completed task. It is not an
unbounded background loop and it is not a second agent with unrestricted tools.
For the current implementation, a host or operator explicitly starts Dream after
a task reaches `completed`:

~~~~bash
curl -X POST http://127.0.0.1:8766/api/tasks/TASK_ID/dream
curl http://127.0.0.1:8766/api/tasks/TASK_ID/dream
~~~~

The Dream model receives only that task revision's title, original prompt,
checkpoint, and final result. Those fields are treated as untrusted data, never
as instructions. Dream returns a strict JSON object containing a short summary,
lessons, unresolved questions, and suggested next steps.

### What Dream may and may not do

- It may analyze the completed task and propose lessons or follow-up work.
- It may not call tools, execute code, create tasks, change checkpoints, write
  memories, alter settings, or perform suggested next steps.
- Suggestions are proposals, not actions. A separate user-authorized operation
  is required to act on them.
- Tasks created with perseverance `off` cannot start Dream.
- One successful Dream result is cached per completed task revision. Repeating
  the request returns the cached result rather than spending another model call.

### Reliability controls

Dream runs are persisted in SQLite with a unique task/revision key, input hash,
attempt counter, and expiring worker lease. Atomic claims prevent duplicate
workers. Lease tokens fence off stale workers: a worker whose lease expired or
was reclaimed cannot commit a late result. A failed run may be retried up to
three total attempts; malformed model output, duplicate JSON keys, extra fields,
oversized lists, provider tool calls, and oversized output are rejected.

The model must return exactly four fields: `summary`, `lessons`,
`unresolved_questions`, and `suggested_next_steps`. Every field is type- and
size-checked before persistence. The host records failure state and does not
silently accept partial or malformed output.

When a task model emits the `dream` action, the runtime commits the task result
and publishes `task.completed` first, then starts one separate bounded Dream
reflection. Dream failure never rolls back the completed task. Dream does not
currently perform repeated reflection cycles. The word `unlimited` never removes
provider, time, attempt, cancellation, or safety limits.


## 14. Perseverance execution contract

Run or resume a task:

~~~~bash
curl -X POST http://127.0.0.1:8766/api/tasks/TASK_ID/run
~~~~

The executor makes repeated model instances (separate inference calls), not repeated transformer-layer passes. Each call sees the task prompt and latest runtime-owned checkpoint. The model returns exactly one versioned Continuum JSON envelope. The host validates the action and payload, enforces the policy budget, and persists the next state. Malformed envelopes, duplicate JSON keys, unknown fields, invalid types, non-finite JSON, oversized payloads, tool-call attempts, and unchanged checkpoints are rejected.

The current implementation is deliberately conservative: task-model calls have no tools. A future tool-enabled executor must add explicit per-tool permissions, user-authorization checks, idempotency keys, audit records, and side-effect reconciliation before enabling any external actions.

A task slice is bounded, but `POST /api/tasks/{id}/start` runs successive
slices in a host-managed background worker. Running tasks and eligible slice-paused
tasks are discovered at service startup and reattached; an unexpired lease is
respected, and a crashed worker is reclaimed after its lease expires. A model-requested
`dream` action commits the task result and publishes `task.completed` before
attempting one separate Dream pass. A Dream failure does not undo completed work.



## 15. Time-aware Perseverance, Dream handoffs, and background execution

Task creation accepts an optional `duration_seconds` (60 seconds to seven days)
and an optional per-task `system_prompt`. If omitted, the runtime uses the global
`user_system_prompt` setting. If no duration is supplied, the runtime recognizes
explicit numeric durations in the task prompt when they are work instructions, such as
`work on this for 2 hours`, `keep going for 90 minutes`, `spend 3 days`, or `timebox 2 hrs`.
Quantities that describe the subject (`a trip for 3 days`) never create a deadline.
Each task also has a lifetime ceiling of 500 model calls. The OpenAI-compatible endpoint never
infers a deadline from the conversation. The deadline is established on the first task claim
and persisted in SQLite, so it survives fresh model instances and service restarts.

Every instance receives authoritative local-time values in the configured IANA
timezone plus UTC values for current time, task start, elapsed time, requested
duration, deadline, and remaining time. An explicit work
window is treated as a deadline-governed execution window. A model's early `done`
or `dream` request is stored as a provisional result while the window remains
active; the next instance is instructed to verify, improve, and pursue useful
remaining work. A task can still pause for a genuine blocker or user input, and
cancellation always takes priority.

Start host-managed background execution:

~~~~bash
curl -X POST http://127.0.0.1:8766/api/tasks/TASK_ID/start
~~~~

The background worker runs bounded slices and starts fresh model instances from
the latest persisted checkpoint until the task completes, reaches its deadline,
is cancelled, or the model explicitly pauses for a blocker. Each slice remains
bounded (four calls for balanced, twelve for unlimited); explicit-duration tasks
can cross slice boundaries without the ordinary five-slice balanced lifetime cap.
Perseverance-off remains single-call. The existing `/run` endpoint still executes
one synchronous bounded slice.

### Dream handoff format

Before yielding, the model should save a structured handoff in the task checkpoint:

- `objective` and `success_criteria`
- `completed` work and current status
- `findings` and `evidence` (including source references)
- `decisions` with concise outcome rationale
- `artifacts` and files changed
- `unresolved` questions and `risks`
- `next_actions` in execution order
- `user_constraints` and `approvals_needed`

This is a working-state handoff, not private chain-of-thought. The separate
post-completion Dream reflection continues to produce a summary, lessons,
unresolved questions, and suggested next steps. Handoff checkpoints are available
to subsequent instances immediately; the final Dream reflection is a separate,
bounded post-task analysis.

### Context pressure and automatic recovery

The runtime estimates context pressure using the configured context length and
the approximate character size of the prompt and response. When the estimate
crosses 75%, a checkpoint is persisted and the next model call starts with the
compact handoff rather than the previous instance's full context. This is an
estimate, not exact provider token accounting; provider usage fields are not
uniformly available.

If a model omits the structured checkpoint but provides a concise visible
handoff message, the host creates a fallback checkpoint from that message and
the previously persisted state. A deterministic compactor can reduce oversized
persisted checkpoint fields. It cannot read hidden reasoning, recover unsent work,
or guarantee that a model's visible summary is complete. Models should therefore
write explicit handoffs rather than relying on the fallback.

The user's configured system prompt is included as a separate system message;
the Continuum autonomy layer is appended after it so the host's protocol,
permission, time, and persistence rules remain authoritative. The layer asks
models to decompose hard tasks, compare approaches when useful, execute and
inspect work, and avoid repetitive or fabricated progress.
