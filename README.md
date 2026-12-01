# 🎙️ VoiceVault: AI-Native Note Taker

An event-driven backend that turns voice into structured knowledge, built around message
delivery reliability, multi-store consistency, and semantic retrieval.

---

## 🛠 Tech Stack

* **Backend:** Python 3.12, aiogram 3.x, Pydantic v2
* **Database:** PostgreSQL 16 (Async SQLAlchemy 2.0 + psycopg 3, Alembic)
* **Vector Search:** Qdrant
* **Caching & Idempotency:** Redis 8
* **Message Broker:** RabbitMQ 4 (quorum queues, Dead Letter Queue)
* **Background Jobs:** Taskiq (taskiq-aio-pika)
* **Infra & DevOps:** Docker Compose, GitHub Actions (CI)
* **Observability:** Prometheus, Grafana
* **AI / ML:** whisper.cpp (Local STT), Qwen 3.5 (Local LLM), qwen3-embedding (Local
  Embeddings)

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
  Tracked in Phase 14.14.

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
* **Known gap**: Deleting a note from the vault does not remove its vector from Qdrant.
  Tracked in Phase 14.25.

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
  and permanent failures is tracked in Phase 14.10.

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
  indexing, worker task duration/status, dead-lettered tasks, DB connection pool - with
  Prometheus metrics, visualized via provisioned Grafana dashboards.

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
  redelivery is tracked in Phase 14.14.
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

- [ ] **Phase 14: Backlog & Future Enhancements.** Additional features and architectural
  improvements conceptualized during the core development phases. These were
  deliberately postponed to maintain initial delivery timelines and prevent scope creep.
    - [ ] **Phase 14.1: Adaptive Index Synchronization (Exponential Backoff).**
      Dynamically adjust the interval for scanning and indexing the Obsidian vault based
      on user activity. Functionally, if no notes are modified, the system increases the
      delay between checks (e.g., from 15m to 30m, then 1h) to conserve resources.
      Technically, this requires storing the "last modified state" in Redis/PostgreSQL
      and implementing stateful evaluation logic within the Taskiq worker to gracefully
      bypass the fixed cron schedule, effectively simulating dynamic jitter without
      maintaining a heavy real-time watchdog daemon.
    - [ ] **Phase 14.2: Scale-to-Zero Local Model Management.** Implement a
      resource-aware middleware to manage memory-intensive local AI models (STT,
      Embeddings). The system will dynamically load models into RAM upon receiving a
      request and automatically unload them after a configured idle timeout. This
      prevents background memory monopolization on the host working machine, effectively
      mimicking the auto-unload behavior of tools like LM Studio/Ollama for isolated
      processes like Whisper.
    - [ ] **Phase 14.3: AI Provider Routing Middleware.** Implement a routing layer to
      dynamically switch between local AI providers based on model architecture.
      Functionally, route MLX model requests to LM Studio and GGUF/Embedding requests
      to Ollama. Technically, this involves abstracting the LLM client interface and
      configuring environment-based routing rules.
    - [ ] **Phase 14.4: Telegram UI: Strict Message Replacement.** Refactor the
      inline keyboard handling. Replace `edit_message` operations with a strict
      "delete and send new" (maybe, implement dedicated function for this) pattern
      to prevent Telegram API state mismatches and UI inconsistencies during rapid user
      interactions.
    - [ ] **Phase 14.5: Telegram UI: Clean Queue Notifications.** Remove redundant
      reply keyboards from the initial "added to queue" notification messages. This
      keeps the chat history visually clean and prevents accidental duplicate task
      submissions while the user waits for processing.
    - [x] **Phase 14.6: Architectural Isolation: AI Module.** Extract all LLM
      generation, prompting, and vector embedding logic into a dedicated, isolated
      `ai` directory to strictly separate ML infrastructure from business logic.
    - [ ] **Phase 14.8: Scheduled Task Jitter.** Introduce randomized delay intervals
      (jitter) to cron jobs and retry mechanisms. This prevents thundering herd
      problems, smoothing out CPU spikes when multiple scheduled tasks attempt to
      hit the local AI services simultaneously.
    - [ ] **Phase 14.9: Text Message Processing Pipeline.** Expand the bot's input
      capabilities by adding a dedicated pipeline for standard text messages. This
      routes text directly to the AI formatting and vectorization queues, bypassing
      the Whisper STT middleware entirely.
    - [ ] **Phase 14.10: Retryable vs Permanent Errors.** Split the domain exception
      hierarchy in `core/exceptions.py` into retryable failures (timeouts, network
      errors, 5xx) and permanent ones (4xx, invalid input, code bugs). Retry only
      retryable errors, with backoff via `SmartRetryMiddleware`, and send permanent
      failures to the dead-letter queue on the first attempt.
    - [ ] **Phase 14.11: Nightly Vault Analysis Mode.** Implement a scheduled batch
      processing job for off-peak hours. This agentic routine will thoroughly analyze
      the Obsidian vault, map connections between notes, and generate daily insights
      without impacting active daytime hardware resources.
    - [ ] **Phase 14.12: Small-to-Big RAG Retrieval.** Upgrade the vector search
      architecture to implement the "Small-to-Big" retrieval pattern. The system will
      perform semantic searches exclusively against the highly structured, semantically
      dense `Processed` notes to maximize retrieval precision. Once the most relevant
      summaries are identified, the pipeline will dynamically resolve their `source`
      YAML frontmatter links to fetch the corresponding `RAW` transcripts, feeding the
      LLM the complete, uncompressed context for highly detailed answer generation.
    - [ ] **Phase 14.13: Global Fallback Handler.** Implement a catch-all routing
      mechanism at the base of the dispatcher hierarchy (`unhandled_message_fallback`).
      Previously, the bot silently ignored unrecognized inputs — such as arbitrary text,
      typos in commands — leaving the user without clear feedback. This handler ensures
      the system gracefully catches all unhandled updates and explicitly guides the user
      back to supported interaction formats.
    - [ ] **Phase 14.14: Crash-Safe Idempotency.** Make a redelivery after a worker
      crash re-run the task instead of dropping it as a duplicate: idempotent writes
      (deterministic note names, buffer entries keyed by `file_id`) instead of a
      "started" lock, and atomic note writes (temp file + `os.replace`). Cover it with
      an integration test that kills the consumer mid-task on a real RabbitMQ.
    - [ ] **Phase 14.15: Explicit ACK After Commit.** Acknowledge the RabbitMQ message
      from application code only after the note is written to disk and its metadata is
      committed to Postgres, instead of relying on Taskiq's `when_saved` default.
    - [ ] **Phase 14.16: Postgres as Note Metadata Store.** Persist every processed note
      (title, tags, summary, file path, full text) in Postgres. Link Qdrant points to
      Postgres IDs and let `/rag` read note text from Postgres instead of the vault.
    - [ ] **Phase 14.17: Metadata-Driven Reconciliation.** Enqueue vectorization only
      after the Postgres write is committed. Replace the file-mtime scan with a
      reconciliation job that finds note rows without a matching vector and re-enqueues
      them.
    - [ ] **Phase 14.18: Content-Hash Idempotency.** Key STT idempotency on a hash of
      the audio payload (per batch) instead of the Telegram `file_id`, so the same audio
      is never processed twice.
    - [ ] **Phase 14.19: Asynchronous RAG.** Move the `/rag` pipeline (embedding, vector
      search, LLM answer) into a Taskiq task and deliver the answer through Redis
      pub/sub, so Telegram handlers only enqueue work.
    - [ ] **Phase 14.20: HTTP API with Swagger.** Add a FastAPI service exposing notes
      and semantic search, with OpenAPI docs at `http://localhost:8000/docs`.
    - [ ] **Phase 14.21: asyncpg Driver.** Switch the SQLAlchemy engine from psycopg 3 to
      asyncpg (already declared as a dependency) or drop the unused dependency.
    - [ ] **Phase 14.22: Continuous Deployment.** Extend the GitHub Actions pipeline
      with a CD stage that builds and deploys the Docker images.
    - [ ] **Phase 14.23: Reliability & Load Testing.** Integration tests against a real
      RabbitMQ (retries, dead-lettering, crash redelivery), database transaction tests,
      LLM fallback tests, and load tests for Telegram UI consistency.
    - [ ] **Phase 14.24: Inline Flush Button.** Replace the reply-keyboard flush button
      with an inline keyboard and a callback-query handler.
    - [ ] **Phase 14.25: Vector Deletion Sync.** Detect notes removed from the vault
      during reconciliation and delete their points from Qdrant and their rows from
      `notes_index`, so `/rag` never cites a note that no longer exists.
    - [ ] **Phase 14.26: Dedicated Embedding Error.** Add an `EmbeddingError` to
      `core/exceptions.py` and raise it from `ai/embeddings.py` instead of
      `VectorStorageError`, so a failed model call is not reported as a Qdrant failure.
    - [ ] **Phase 14.27: Regular Python Packages.** Add `__init__.py` to every package
      under `src` and `tests`, then drop `explicit_package_bases` from the mypy config.
    - [ ] **Phase 14.28: Standalone Unit Test Run.** Add the `POSTGRES_*` variables to
      `.env.test` so `pytest tests/unit` runs without starting the integration
      containers.
    - [ ] **Phase 14.29: Unused Session Dependency.** Decide whether `core.db.get_session`
      is still needed: nothing calls it, while every caller opens `AsyncSessionLocal()`
      directly. Either adopt it consistently or remove it.
    - [ ] **Phase 14.30: Fail-Fast Settings Validation.** Reject empty required secrets
      such as `BOT_TOKEN` at settings load time (`Field(min_length=1)` or `SecretStr`),
      so a misconfigured `.env` fails with a clear message instead of deep inside aiogram.

<div align="center">

`VoiceVault v2.0.0`

</div>

---

## 💻 Getting Started

**Run Locally**

```bash
git clone https://github.com/VladyslavSeliukov/VoiceVault.git
cd VoiceVault

# Start the local Whisper server for STT processing
bash scripts/run_whisper.sh

# Start infrastructure (Postgres, RabbitMQ, Redis, Qdrant), bot, worker and scheduler
docker compose up --build -d

# Run DB Migrations
docker compose exec bot alembic upgrade head

```

* **Interface**: the Telegram bot (there is no HTTP API).
* **Monitoring** (dev override): Grafana at `http://localhost:3000`, Prometheus at
  `http://localhost:9090`.
* **Run Tests**: `uv run pytest` (integration tests need a running Docker daemon for
  testcontainers).

---

## 📬 Contact

**Vladyslav Seliukov** - Python Backend & AI Infrastructure Engineer

* [LinkedIn Profile](https://www.linkedin.com/in/vladyslav-seliukov/)
* seliukovvladyslav@gmail.com
