# 🎙️ VoiceVault: AI-Native Note Taker

An event-driven backend that turns voice into structured knowledge, built around message
delivery reliability, multi-store consistency, and semantic retrieval.

---

## 🛠 Tech Stack

* **Backend:** Python 3.12, aiogram 3.x, FastAPI, Pydantic v2
* **Database:** PostgreSQL 16 (Async SQLAlchemy 2.0 + psycopg 3, Alembic)
* **Vector Search:** Qdrant
* **Caching & Idempotency:** Redis 8
* **Message Broker:** RabbitMQ 4 (quorum queues, Dead Letter Queue)
* **Background Jobs:** Taskiq (taskiq-aio-pika)
* **Data Analysis:** pandas
* **Review Site:** Django, Django REST Framework
* **Infra & DevOps:** Docker Compose, GitHub Actions (CI), Terraform (Azure Container
  Apps)
* **Observability:** Prometheus, Grafana, Langfuse (optional tracing of agent runs)
* **AI / ML:** whisper.cpp (Local STT), Qwen 3.5 (Local LLM), qwen3-embedding (Local
  Embeddings), LangGraph + LangChain (agent; runs on the local model, on Claude or on
  Azure OpenAI), FastMCP (MCP server)

### Services

```mermaid
graph LR;
    telegram([Telegram]) <--> bot;
    http([HTTP client]) -- "X-API-Key" --> api;
    bot -- tasks --> rabbitmq[(RabbitMQ)];
    scheduler -- "tasks on schedule" --> rabbitmq;
    rabbitmq --> worker;
    worker -- "UI events" --> redis[(Redis)];
    redis <--> bot;
    worker -. "AGENT_TOOLS_SOURCE=mcp" .-> mcp;
    api -. "AGENT_TOOLS_SOURCE=mcp" .-> mcp;
    bot & worker & api & mcp --> stores[("Postgres, Qdrant, vault")];
    bot & worker & api & mcp --> ollama["Ollama on the host"];
    worker --> whisper["whisper.cpp on the host"];
    prometheus -- metrics --> bot & worker & api & rabbitmq;
    worker & api -. "LANGFUSE_ENABLED=true" .-> langfuse(["Langfuse, off by default"]);
    grafana --> prometheus;
```

---

## 🧠 Deep Dive

### 1. RabbitMQ Delivery Reliability (At-Least-Once)

* **Problem**: RabbitMQ guarantees at-least-once delivery, meaning a worker crash
  mid-processing causes message redelivery - risking duplicate note creation on retry.
* **Solution**: Heavy work runs in a separate Taskiq worker, and a message is
  acknowledged only after the task function finishes (explicit `--ack-type when_saved`),
  so a crash before completion makes RabbitMQ redeliver it. Redis idempotency keys
  (`SET NX`, keyed by the Telegram `file_id` for STT and by a hash of the combined
  transcript for LLM) skip duplicate deliveries. The worker has a 180 s stop grace
  period, so a redeploy lets in-flight tasks finish.
* **Known gap**: The idempotency key is set before the work starts and is released only
  on handled errors. If the worker process dies mid-task, the redelivered message is
  treated as a duplicate and dropped, so crash recovery is currently at-most-once.
  Tracked in [#22](https://github.com/VladyslavSeliukov/VoiceVault/issues/22).

### 2. Multi-Store Consistency (Obsidian ↔ Postgres ↔ Qdrant)

* **Problem**: Notes live as Markdown files in the Obsidian vault and their embeddings
  live in Qdrant, with no shared transaction - a crash between writes leaves a note
  visible in Obsidian but invisible to RAG.
* **Solution**: The vault is the source of truth. A scheduled reconciliation task scans
  `Processed/` and compares each file's modification time with a `notes_index` ledger in
  Postgres; new or changed files are embedded and upserted into Qdrant before the ledger
  is updated. Point IDs are a deterministic UUID5 of the file path, so re-indexing
  overwrites instead of duplicating, and a crash between the two writes only causes a
  re-index on the next run. Indexing is also triggered right after a note is saved.
  If Qdrant comes back empty, the ledger is cleared and every note is indexed again.
* **Known gap**: Deleting a note from the vault does not remove its vector from Qdrant.
  Tracked in [#35](https://github.com/VladyslavSeliukov/VoiceVault/issues/35).

### 3. Debounce Buffering (Fragmented Thought Capture)

* **Problem**: Users send multiple short voice messages in quick succession; processing
  each
  in isolation fragments a single train of thought into disconnected notes.
* **Solution**: Incoming voice messages are buffered in Redis under a rolling
  silence-timer.
  New messages within the window extend the same session; the full batch is dispatched
  as one unit on timeout (checked every minute) or on manual flush.

### 4. Failure Isolation (Dead Letter Queue)

* **Problem**: Transient failures (LLM timeout, Whisper server errors) must not silently
  lose a note, and a failing task must neither retry forever nor vanish without a trace.
* **Solution**: STT and LLM tasks are retried up to 3 times by `SimpleRetryMiddleware`.
  Taskiq acknowledges a failed task just like a successful one, so RabbitMQ would never
  dead-letter it on its own; a custom `DeadLetterMiddleware` publishes the final failed
  attempt to a quorum dead-letter queue (`taskiq.dead_letter`) with the exception type
  and message in headers and counts it in `worker_tasks_dead_lettered_total`. Repeated
  worker crashes are capped by `x-delivery-limit: 3`, after which RabbitMQ dead-letters
  the message itself.
* **Known gap**: All exceptions are retried the same way. Splitting them into retryable
  and permanent failures is tracked in [#26](https://github.com/VladyslavSeliukov/VoiceVault/issues/26).

### 5. Non-Blocking UI Under Load

* **Problem**: Transcription and note structuring can take minutes; running them inside
  a Telegram handler ties every request to the bot process, with no retries and no
  recovery if the bot restarts.
* **Solution**: The voice handler only downloads the audio and enqueues a task. Workers
  publish status updates to Redis pub/sub, and a listener in the bot process relays them
  to Telegram. aiogram processes each update in its own asyncio task, so one slow
  request does not block other users.
* **Known gap**: `/rag` still runs the embedding, vector search, and LLM call inline in
  the handler.

### 6. Observability Across the AI Pipeline

* **Problem**: Failures in an AI pipeline are often silent - a slow LLM call or a
  degrading
  embedding step doesn't crash anything, it just quietly erodes UX.
* **Solution**: Instrumented every stage - voice processing, LLM duration/errors, vector
  indexing, worker task duration/status, dead-lettered tasks, DB connection pool, agent
  runs - with Prometheus metrics, visualized via provisioned Grafana dashboards.
* **What metrics cannot show**: why the agent gave a wrong answer. A run can be sent to
  [Langfuse](https://langfuse.com) as one trace with every prompt, tool call, token count
  and price. Traces are grouped by dialog and marked with the source of the question and
  the version of the prompts. Prompts are chosen by
  [experiments on the eval dataset](eval/README.md#prompts), not by feeling. The eval has
  [two mistakes found this way](eval/README.md#two-wrong-answers-followed-through-their-traces).
* **Who judges the judge**: The answers of the eval are graded by a model. On a small
  [Django site](review/README.md) a person reviews the same answers without seeing the
  verdict, and the site counts how often the two agree.
* **Privacy**: A trace holds the text of the notes, so tracing is off by default, and the
  process writes a warning to the log when it is on. `/rag` and voice processing are
  never traced.

### 7. Small-to-Big Retrieval (Search Summaries, Answer from Transcripts)

* **Problem**: Short, dense summaries are easy to search, but a name or a price said in
  passing is often only in the raw transcript. `/rag` never saw the transcripts, so on
  the eval questions about such details it stated none of the facts.
* **Solution**: The search still runs on the summaries. For each note it finds, `/rag`
  follows the `source` link to the raw transcript and gives the model both texts. The
  transcripts share a token budget sized to the context window, and a note without a
  transcript is used alone.
* **Result**: On these 8 questions the share of stated facts rose from 0% to 100% in both
  runs. Nothing was lost on the other questions of the 40-question
  [eval set](eval/README.md#small-to-big), and the median answer time grew from 23 to 33
  seconds. On 10 such questions written later it is 90%.
* **Trade-off**: `/rag` attaches transcripts itself, while the agent has to ask for them
  and did so in only 10 of 36 runs, so for such details `/rag` is the better choice.

### 8. Note Statistics (pandas in an Async Bot)

* **What it shows**: `/stats` counts the notes of the last eight weeks and the most
  frequent tags, averages the length of the notes by month and finds the longest row of
  days with notes.
* **Problem**: Dates and tags live in the frontmatter of the files, while Postgres knows
  which notes are indexed and when a file was changed. pandas is synchronous: reading the
  files and calculating in the handler would stop every other message to the bot.
* **Solution**: Files and numbers are handled in a thread, and the table is read through
  `run_sync`, which waits for Postgres without blocking the event loop. Both sides are
  merged by the path of the note. The calculations take a DataFrame and return plain
  models, so they are tested without files or a database.
* **Time zones**: Everything is stored in UTC, but a note made at half past midnight
  belongs to the new day. Days are counted in `TIMEZONE`, as dates without a zone: with
  one, the 23-hour day of the spring clock change would break a streak.
* **Trade-off**: Every `/stats` reads the whole vault again. For a personal vault this is
  simpler than keeping the numbers in the database.

---

## 🤖 Agent Mode

`/rag` always does the same thing: one search, one answer. `/ask` hands the question to a
LangGraph agent, where the model decides at every step whether to search the notes, open
one of them, look up the tags, or answer. That makes follow-up questions, date and tag
filters, and a second search after a miss possible, at the cost of several model calls
instead of one. `/new` starts a new dialog.

It is measured against `/rag` on 115 questions and 25 dialogs, on the local model and on
Claude Haiku ([results](eval/README.md#models)). The approach needs a model that decides
well: on single questions the agent states 80% of the facts on Qwen 9B and 98% on Haiku,
while `/rag` stays at 92-93% on both. The agent pays off most when an answer is spread over
several notes, 96% against 79% on Haiku.

```mermaid
graph TD;
    __start__([start]) --> agent;
    agent -. tool call .-> tools("tools: search_notes, get_note, list_tags");
    agent -. answer .-> __end__([end]);
    tools -. search_notes succeeded .-> grade_documents;
    tools -. otherwise .-> agent;
    grade_documents -. relevant, or no rewrites left .-> agent;
    grade_documents -. not relevant .-> rewrite_query;
    rewrite_query --> agent;
```

<sub>Nodes and edges come from `graph.get_graph().draw_mermaid()`; the edge labels are
added by hand.</sub>

### 1. Corrective Retrieval

* **Problem**: Vector search ranks notes by similarity, and a similar note is not always
  about the question. A plain RAG chain then answers from the wrong notes or gives up
  after one badly worded query.
* **Solution**: After each search the model grades the results through structured output
  (`relevant` and `reason`). If they do not help, it rephrases the query and the agent
  searches again, at most twice per question; then it is told to stop searching and say
  that nothing was found. A grader reply that does not match the schema is asked again,
  and if it never does, the results are kept, so a broken grader cannot block an answer.
* **Trade-off**: Grading costs an extra model call per search. On a local 9B model an
  answer takes one to three minutes.

### 2. Conversation Memory (Postgres Checkpointer)

* **Problem**: A follow-up like "and when was that?" means nothing without the previous
  turns, and a worker that restarts mid-run would lose both the dialog and the steps
  already done.
* **Solution**: LangGraph saves the state to Postgres after every step under a
  `thread_id` made of the user and the dialog number. A retried task finds its own
  question in the checkpoint and continues from the last finished step. If another
  question's run was left broken, the new question starts from the last finished one, so
  a tool call without a result never reaches the model. The full history stays in
  Postgres, but only its newest part that fits a token budget is sent to the model.

### 3. Read-Only Tools

* **Problem**: The model chooses which tools to call, and notes are untrusted text: a
  sentence inside one can read like an instruction. With write access, a wrong call could
  change the vault.
* **Solution**: The agent only gets tools that read. Notes are created solely by the voice
  pipeline, where the code, not the model, decides when to save. A misled agent can still
  give a wrong answer, but it cannot change or delete anything, and an answer based on
  notes lists them, so it can be checked.

### 4. Duplicate Deliveries, Loops and Outages

* **Problem**: RabbitMQ may deliver a question twice, a model may call tools forever, and
  a local model may be slow or not running at all.
* **Solution**: Questions of one dialog run one at a time under a Redis lock, and a
  question marked as answered is skipped. A run is limited to 20 graph steps. Loops, model
  timeouts and an unavailable model become separate domain errors, each with its own
  Telegram message and its own label in `agent_errors_total`. Timeouts and outages are
  retried; a loop is not, because a retry would resume the same loop with a fresh limit.
  Tool calls, query rewrites and run duration are measured as well.
* **Known gaps**: Only single model requests have a timeout, not the whole run. After a
  hard worker crash the dialog stays locked until the lock expires, tracked in
  [#79](https://github.com/VladyslavSeliukov/VoiceVault/issues/79).

---

## 🔌 MCP Server

The note tools of the agent are also an [MCP](https://modelcontextprotocol.io) server, so
any MCP client can search and read the notes. One server file runs in two ways: Claude
Desktop starts it as a local process, and other services reach it over HTTP inside the
Docker network. The agent itself can take its tools from there too.

```mermaid
graph LR;
    desktop["Claude Desktop"] -- "stdio, no token" --> local["MCP server<br/>process of the client"];
    agent["Agent in the worker<br/>AGENT_TOOLS_SOURCE=mcp"] -- "HTTP, bearer token" --> remote["MCP server<br/>container mcp"];
    local --> tools["search_notes, get_note, list_tags<br/>modules/ai/tools/core.py"];
    remote --> tools;
    tools --> stores["Vault, Qdrant, Postgres"];
```

All tools only read. Besides them there is one resource, `note://{filename}`, with the text
of a note.

### Connect Claude Desktop

Start the stack with the development override: it opens Postgres and Qdrant on
`127.0.0.1`. Then add the server to `claude_desktop_config.json` (Settings → Developer →
Edit Config) and restart Claude Desktop:

```json
{
  "mcpServers": {
    "voicevault": {
      "command": "/absolute/path/to/uv",
      "args": [
        "run", "--no-sync", "--directory", "/path/to/VoiceVault",
        "python", "-m", "mcp_server.server"
      ],
      "env": {
        "UV_ENV_FILE": "/path/to/VoiceVault/.env",
        "PYTHONPATH": "src",
        "OBSIDIAN_DIR": "/path/to/your/obsidian/folder",
        "POSTGRES_HOST": "localhost",
        "POSTGRES_PORT": "5434",
        "QDRANT_HOST": "localhost",
        "OLLAMA_API_BASE": "http://localhost:11434/api"
      }
    }
  }
}
```

The settings come from `.env`. The ones listed here replace addresses that only work
inside Docker. Claude Desktop sends the notes it reads to Anthropic.

### HTTP mode

The compose service `mcp` listens on `http://mcp:8000/mcp`. It needs a token in `.env` and
does not start without one:

```bash
echo "MCP_AUTH_TOKEN=$(openssl rand -hex 32)" >> .env
```

* **Access**: FastMCP answers 401 to a request without the right `Authorization: Bearer`
  header. The port is not published, so only containers of the `voicevault` network reach
  it. The vault is mounted read-only. `/health` is open and says only `ok`.
* **The agent as a client**: with `AGENT_TOOLS_SOURCE=mcp` the worker loads the tools from
  the server once, at startup, and builds the same graph with them. The default is
  `local`: the tools run in the worker itself.
* **If the server is down**: at startup the worker process fails and is started again until
  the server answers. It does not fall back to the local tools, since that would hide the
  outage. Later a failed call is an error message to the model, and the tools work again
  once the server is back. The same goes for Qdrant or Ollama behind the server: with
  `local` tools such an error stops the run and the question is retried, with `mcp` the
  model is told that the search is unavailable.
* **Trade-off**: every tool call becomes a network call, and the agent depends on one more
  service. Here both ways run the same code, so `local` stays the default. The server pays
  off when services that cannot import this code need the same tools.

---

## 🌐 HTTP API

A FastAPI service that asks the same agent as the Telegram bot and streams the answer
while it is being written, over Server-Sent Events (SSE). On a local model an answer takes
a minute, and the stream shows from the start what the agent is doing.

```bash
curl -N http://127.0.0.1:8000/api/ask \
  -H "X-API-Key: $API_KEY" -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "question": "How much were the new brakes for the 911?"}'
```

```
event: tool
data: {"tool":"search_notes","args":{"query":"new brakes 911 cost"}}

event: token
data: {"text":"The"}

event: token
data: {"text":" new"}

event: done
data: {"answer":"The new brakes cost $4,200.","sources":["Brake replacement on the 911.md"]}
```

| Event | Meaning |
|---|---|
| `tool` | the agent is about to run a tool, with the arguments it chose |
| `token` | the next piece of text; a remark before a tool call is sent too |
| `done` | the whole answer without such remarks, and the notes it is based on; the end |
| `error` | no answer: `loop`, `timeout`, `model_unavailable`, `internal` or `critical`; the end |

* **Dialogs**: questions with the same `session_id` continue one dialog. They are kept
  apart from the Telegram dialogs. A second question to a busy session gets 409.
* **Access**: `X-API-Key` is required, and the API does not start until `API_KEY` is set.
  The port is published only on `127.0.0.1`. The interactive documentation is open at
  `http://localhost:8000/docs`.
* **`GET /health`**: open without a key. It answers 200, or 503 with the name of what is
  down: `{"postgres": "down", "qdrant": "ok", "redis": "ok"}`. It does not check the chat
  model.

### 1. Only the Answer Is Streamed

* **Problem**: One model answers, grades the search results and rephrases queries, and
  the graph streams the tokens of all three. The client would read the grader's JSON in
  the middle of the answer.
* **Solution**: Tokens are taken only from the `agent` node, and tool calls from the
  updates of the graph, where their arguments are already complete. After the first
  event the status code can no longer change, so a failure becomes an `error` event.

### 2. Clients That Leave

* **Problem**: When a client disconnects, FastAPI cancels the route so that every further
  `await` in it fails. The clean-up of the graph was cut off, and the model went on
  writing for nobody. The dialog was left with a tool call without a result, which
  providers reject.
* **Solution**: The agent runs in a task of its own, and the end of a dependency stops it
  first and releases the lock of the dialog after that. The next question starts from the
  last finished run. A server that is stopped in the middle of an answer waits for the
  same clean-up.
* **Trade-off**: An answer nobody waited for is lost, unlike in Telegram, where the
  worker finishes it. A browser needs `fetch` for this API: its `EventSource` can only
  send GET requests without headers.

---

## ☁️ Deploy to Azure

`terraform/azure` describes the HTTP API with its agent on Azure Container Apps. It uses
the 50 invented notes of the eval, never a real vault. The bot and the voice pipeline stay
at home: they need Whisper and Ollama on the host.

```mermaid
graph LR;
    client([HTTP client]) -- "HTTPS, X-API-Key" --> api;
    subgraph env ["Container Apps environment"]
        api["api, 0-2 copies"] --> redis;
        api --> qdrant;
        index["job: index, every 15 min"] --> qdrant;
        migrate["job: migrate, by hand"];
    end
    api & index -- "identity, no key" --> openai["Azure OpenAI: chat, embeddings"];
    api & index & migrate -- "SSL" --> postgres[("PostgreSQL Flexible Server")];
    api & index -. "read-only" .-> share[("Azure Files: notes")];
    vault["Key Vault"] -. "secrets by reference" .-> env;
    acr["Container Registry"] -. "image by commit" .-> env;
```

```bash
brew install azure-cli && az login
cd terraform/azure
cp example.tfvars terraform.tfvars   # subscription and models, see the comments
terraform init

# 1. The infrastructure. PostgreSQL alone takes 5 to 15 minutes.
terraform apply

# 2. The image, under the commit it was built from. Azure runs amd64, a Mac builds arm64.
TAG=$(git rev-parse --short HEAD)
REGISTRY=$(terraform output -raw registry)
az acr login --name "${REGISTRY%%.*}"
docker buildx build --platform linux/amd64 -t "$REGISTRY/voicevault:$TAG" --push ../..

# 3. The apps, then the tables and the first index. The tag goes into a file, because an
# apply without it removes the apps again.
echo "image_tag = \"$TAG\"" > image.auto.tfvars
terraform apply
az containerapp job start --name migrate --resource-group rg-voicevault-dev
az containerapp job start --name index --resource-group rg-voicevault-dev

# 4. Ask it.
KEY=$(az keyvault secret show --vault-name "$(terraform output -raw key_vault)" \
  --name api-key --query value -o tsv)
curl -N "$(terraform output -raw api_url)/api/ask" -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "question": "How much were the new brakes for the 911?"}'
```

* **No passwords in the code or in the state**: Terraform makes the database password and
  the API key as ephemeral values and writes them only to Key Vault. The containers get
  them by reference. The models and the registry accept no keys at all, only the managed
  identity of the containers. The state still holds the key of the storage account, so it
  is not in git.
* **Qdrant may lose its data**: Container Apps can mount only network shares, and Qdrant
  needs a real disk. It runs without one, and the index job fills it again within 15
  minutes. Until then the agent answers with an error.
* **Migrations are a job of their own**: with two copies of the API, both would change the
  tables at the same start.
* **What costs money**: the API scales to zero, so the first question after a pause waits
  for its start. Redis and Qdrant always run and use more than the free monthly grant of
  Container Apps. The registry, the database and the tokens are paid as well. Set a budget
  before the first `apply`.
* **To remove everything**: `terraform destroy`, then check that `az resource list
  --resource-group rg-voicevault-dev` finds nothing.
* **If `apply` fails with 403 on a secret**: a new role needs a few minutes to work in Key
  Vault. Run it again; the database is created only after the secrets.
* **Without an account**: `terraform validate` checks the arguments and `terraform test`
  what the containers get, both against the real provider schema. CI runs them.

---

### 🏗 Implementation Roadmap

<div align="center">

`VoiceVault v0.0.0`

</div>

- [x] **Phase 1: Skeleton.** Receive voice messages via `aiogram` and save them locally
  to disk. No ML or message brokers involved.
- [x] **Phase 2: STT Integration.** Forward audio to local `whisper.cpp` via HTTP and
  print the raw transcript to the console.
- [x] **Phase 3: LLM Structuring.** Send the transcript to Qwen, generate JSON, and
  enforce strict schema validation using `Pydantic v2`.
- [x] **Phase 3.1: Dual-Storage Routing.** Update the Obsidian service to save the
  raw transcript to a `RAW` directory and the LLM-generated summary to a
  `Processed` directory. Inject a bidirectional Obsidian link (`[[raw_filename]]`)
  into the summary note for traceability.
- [x] **Phase 4: Synchronous MVP.** Construct a `.md` file with YAML frontmatter and
  write it directly to the Obsidian Volume.
- [x] **Phase 5: Long-Tail Debounce & Manual Flush.** Introduce Redis for batching.
  Implement a 1-hour silence timer to merge spaced-out thoughts into a single context,
  plus a reply-keyboard button for immediate manual flush when switching topics.
- [x] **Phase 6: RabbitMQ & Taskiq.** Isolate heavy ML processing into asynchronous
  workers. A message is acknowledged only after the task finishes
  (`--ack-type when_saved`).
- [x] **Phase 7: Idempotency Layer.** Redis `SET NX` keys (Telegram `file_id` for STT, a
  transcript hash for LLM) skip duplicate deliveries of the same message. Crash-safe
  redelivery is tracked in [#22](https://github.com/VladyslavSeliukov/VoiceVault/issues/22).
- [x] **Phase 8: Dead Letter Queue.** Retry failing STT/LLM tasks up to 3 times, then
  route the final failure to a quorum DLQ with error metadata via a custom Taskiq
  middleware instead of dropping it. Cap crash redeliveries with `x-delivery-limit`.
- [x] **Phase 9: Vectorization.** Add an independent downstream task to generate
  embeddings for completed notes and store them in Qdrant (point IDs derived from the
  file path, sync state tracked in a PostgreSQL ledger).
    - [x] **Phase 9.1: Dynamic Taxonomy & Tag Management.** Introduce PostgreSQL tables
      to store custom predefined tags. Add Telegram commands to manage this list
      dynamically. Update the LLM system prompt to fetch and enforce these allowed
      topics during classification.
- [x] **Phase 10: RAG Mode.** Implement `/rag` command handling: embed the user's
  question, execute vector search in Qdrant, read the matching notes from the Obsidian
  vault, and generate context-aware answers via Qwen.
- [x] **Phase 11: Technical Debt Resolution.** Fast-paced development naturally leaves
  behind technical debt. This phase is dedicated to stabilizing the core architecture
  and preparing the system for production.
    - [x] **Phase 11.1: Comprehensive Review & Refactoring.** Conduct a full project
      audit. Eliminate dead code, unify code conventions, optimize imports, and ensure
      strict type hinting and modular isolation across all services.
        - [x] **11.1.1: Docstring Standardization.**
        - [x] **11.1.2: AI Service Request Timeouts.**
        - [x] **11.1.3: Propper Logging.**
        - [x] **11.1.4: Global Error Handling.**
        - [x] **11.1.5: Docker Configuration & Environment Separation** (Production
          vs. Override profiles, port binding review, `depends_on` strictness).
        - [x] **11.1.6: CI/CD Pipeline Enhancements.**
    - [x] Phase 11.2: Telegram UI & Architecture Refactoring. This phase focuses on
      decoupling the presentation layer from the core business logic. It
      establishes strict domain boundaries by centralizing Telegram routing and
      standardizing
      UI rendering to ensure a stable, maintainable interface.
        - [x] **11.2.1: UI Formatting & Template Extraction.** Configured a global HTML
          ParseMode and implemented Markdown-to-HTML converters for LLM outputs.
          Extracted
          hardcoded UI strings into a centralized template layer to prevent raw markup
          leaks.
        - [x] **11.2.2: Architectural Consolidation (Handlers).** Migrate the legacy
          `basic/handlers.py` into the unified `telegram/handlers` directory. This
          establishes a single source of truth for all Telegram routing and
          interactions.
    - [x] **Phase 12: Prometheus and Grafana**
    - [x] **Phase 13: Automated Testing.** Unit tests for handlers, clients, and
      pipelines, plus integration tests against real Postgres, Redis, and Qdrant via
      testcontainers. Coverage of at least 80% is enforced in CI.
        - [x] **Phase 13.1:** Registered Taskiq `SimpleRetryMiddleware` and release the
          idempotency lock on handled errors so a retry can re-run the task.
        - [x] **Phase 13.2:** TODO Resolution & Codebase Cleanup
        - [x] **Phase 13.3: Broker Reliability Fixes.** Queue arguments were silently
          ignored by the broker and failed tasks were acknowledged and lost. Fixed the
          queue configuration, enabled retries on STT/LLM tasks, and added the
          dead-letter middleware, verified against a live RabbitMQ 4 broker.

<div align="center">

`VoiceVault v1.0.0`

</div>

- [ ] **Phase 14: Backlog.** Open work, review findings and future ideas are tracked
  in [GitHub Issues](https://github.com/VladyslavSeliukov/VoiceVault/issues) and labeled
  by type, area and priority.
- [x] **Phase 15: Agent Mode.** Answer `/ask` questions with a LangGraph agent: read-only
  tools over the vault, corrective retrieval, dialog memory in Postgres, and metrics for
  runs, tool calls and errors.
- [x] **Phase 16: MCP Server.** Offer the note tools to MCP clients: over stdio to Claude
  Desktop, over HTTP with a token to services in the Docker network, the agent included.
- [x] **Phase 17: HTTP API.** Ask the agent over HTTP with an API key and stream tokens and
  tool calls as Server-Sent Events.
- [x] **Phase 18: LLM Tracing.** Send agent runs to Langfuse and compare versions of the
  prompt on the eval dataset; the bot runs on the one that won.
- [x] **Phase 19: Note Statistics.** Show weekly activity, top tags, note length and the
  longest streak with `/stats`, calculated with pandas.
- [ ] **Phase 20: Azure.** Run the agent on Azure OpenAI and its HTTP API on Azure Container
  Apps, described in Terraform. The code is ready, the first real deployment is not.
- [x] **Phase 21: Review Site.** Check the verdicts of the eval judge by hand on a Django site
  with an admin and a REST API.

---

## 💻 Getting Started

**Run Locally**

```bash
git clone https://github.com/VladyslavSeliukov/VoiceVault.git
cd VoiceVault

# Start the local Whisper server for STT processing
bash scripts/run_whisper.sh

# Create the secrets of the MCP server and of the HTTP API
echo "MCP_AUTH_TOKEN=$(openssl rand -hex 32)" >> .env
echo "API_KEY=$(openssl rand -hex 32)" >> .env

# Start infrastructure (Postgres, RabbitMQ, Redis, Qdrant), bot, worker, scheduler, the
# MCP server and the HTTP API
docker compose up --build -d

# Run DB Migrations
docker compose exec bot alembic upgrade head

```

* **Interface**: the Telegram bot, the [MCP server](#-mcp-server) and the
  [HTTP API](#-http-api) with Swagger at `http://localhost:8000/docs`.
* **Monitoring** (dev override): Grafana at `http://localhost:3000`, Prometheus at
  `http://localhost:9090`.
* **Run Tests**: `uv run pytest` (integration tests need a running Docker daemon for
  testcontainers).

---

## 📬 Contact

**Vladyslav Seliukov** - Python Backend & AI Infrastructure Engineer

* [LinkedIn Profile](https://www.linkedin.com/in/vladyslav-seliukov/)
* seliukovvladyslav@gmail.com
