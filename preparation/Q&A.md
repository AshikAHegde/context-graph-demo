# Context Graph — Senior Engineer Technical Interview Q&A

## 1. Question
What exact business problem does Context Graph solve beyond an ordinary PostgreSQL audit log, and how did you scope what belongs inside this prototype versus outside it?

### What the Interviewer Is Testing
Product-engineering judgment: whether the candidate understands the domain problem deeply, can articulate why existing systems fail, and drew pragmatic MVP boundaries rather than overbuilding.

### Strong Answer
The direct problem is capturing the financial "Event Clock" rather than just the "State Clock." In core banking or underwriting systems, relational tables store current state—a borrower's balance, CIBIL/credit score, or current loan status—while standard append-only logs record isolated rows without preserving the interconnected context an AI model or analyst saw at judgment time. Context Graph solves that by persisting causal links in Neo4j (`ABOUT`, `APPLIED_POLICY`, `PRECEDENT_FOR`, `CAUSED`) alongside human overrides, real-world outcomes like loan repayment or confirmed fraud, counterfactual What-If simulation, PDF dossier export, and a prototype cryptographic/ZK layer.

We scoped it deliberately as a single-tenant investigative prototype focused on Indian INR banking workflows (`backend/scripts/generate_indian_data.py`), exposed through a unified `/workspace` interface (`WorkspaceView.tsx`) and 45 FastAPI routes (`backend/app/main.py`). What was intentionally left out of scope for now are multi-tenant identity/RBAC, live core-banking Kafka ingestion, and production KMS/audited zk-SNARK circuits.

The trade-off of that broad vertical slice is clear: it proves end-to-end feasibility across AI reasoning, closed-loop feedback, simulation, and tamper-evident audits, at the cost of prototype-level security and single-process operational assumptions. A narrower alternative would have been building only an explainability dashboard over static logs without the simulator or cryptographic seals. I would narrow or harden the scope immediately if a compliance team wanted to move past demo validation into live PII workloads—starting with auth, transaction isolation, and an audited crypto backend.

### Likely Follow-Up
Why bundle counterfactual simulation and zero-knowledge proofs into the same repository instead of shipping just the agent and graph explorer?
When does an "Event Clock" graph actually add value over appending JSON snapshots into a relational `decision_audits` table?

### Strong Follow-Up Direction
Explain that `simulator.py` reuses the exact same `:Policy` and `:Person` graph schema to test whether policy changes would flip past decisions, while the Merkle/ZK module (`crypto_merkle.py`, `zk_prover.py`) directly addresses retroactive log tampering and cross-institution PII privacy. Contrast multi-hop precedent/fraud-ring traversal (where relational JSON blobs degrade into recursive self-joins) with simple single-row lookups.

### Red Flags to Avoid
- Claiming PostgreSQL cannot store audit logs at all.
- Pretending the prototype is already Basel IV / EU AI Act certified for production banking.
- Inventing compliance adoption rates or cost-savings numbers not observed in the repo.

---

## 2. Question
Why is Context Graph structured as a single FastAPI monolith hosting the agent, simulator, PDF renderer, and ZK prover instead of splitting them into separate microservices?

### What the Interviewer Is Testing
Architectural judgment: ability to choose deployment complexity proportional to team size, latency requirements, and prototype maturity.

### Strong Answer
FastAPI (`backend/app/main.py`) runs a modular monolith where `ContextGraphAgent`, `TopologicalInformationBottleneck`, `ContextGraphClient`, `VectorClient`, `GDSClient`, `simulator`, `audit_pdf`, `crypto_merkle`, and `zk_prover` execute as in-process Python modules behind 45 routes. That choice was right for this stage because those engines share Neo4j schemas, Pydantic models, and synchronous Python data structures—for example, `agent.py` invokes `simulator.simulate_case_what_if` and `context_graph_client.record_decision` directly inside the tool loop, and `record_decision` seals snapshots and Pedersen commitments immediately during persistence.

The benefit is zero inter-service serialization overhead, simple local startup (`uvicorn app.main:app` or `restart-backend.bat`), and atomic refactorability across schemas. The cost is shared failure and resource domains: CPU-heavy ReportLab rendering (`audit_pdf.py`), Python backtest loops (`simulator.py`), and `libsecp256k1` proofs share one Python process, and local `.keys/` files prevent effortless multi-replica scaling. An alternative would be isolating `audit_pdf` and `zk_prover` into separate worker services behind a queue. I would extract services only when latency profiling shows PDF generation or portfolio backtests starving SSE chat responsiveness, or when compliance mandates isolating signing keys in an isolated security enclave.

### Likely Follow-Up
If you had to extract just one component out of the FastAPI process first, which one would it be and why?
How do you prevent module coupling from turning that monolith into spaghetti?

### Strong Follow-Up Direction
Identify the cryptographic key custody/ZK prover (`crypto_merkle.py` / `zk_prover.py`) for security isolation first, or heavy async PDF/backtest jobs for CPU isolation. Point out existing module boundaries (`simulator.py` strictly read-only, `llm_fallback.py` provider-agnostic, `context_compressor.py` pure NumPy without DB side effects).

### Red Flags to Avoid
- Saying microservices are always better or that a monolith cannot scale.
- Ignoring the CPU/GIL and key-isolation downside of keeping everything in one Python process.

---

## 3. Question
Why did you choose Neo4j (with Cypher, Vector Indexes, and GDS) over PostgreSQL with `pgvector`, and what headaches did that introduce?

### What the Interviewer Is Testing
Database and technology selection trade-offs grounded in real project constraints (including AuraDB limitations observed in the codebase).

### Strong Answer
We chose Neo4j (`cypher/schema.cypher`, `context_graph_client.py`) because Context Graph's core queries are multi-hop causal traversals—following `Person -> Account -> Transaction`, connecting `Decision -[:CAUSED|INFLUENCED|PRECEDENT_FOR]-> Decision`, detecting circular fraud patterns, and blending `768d` Gemini reasoning vectors with `128d` FastRP structural embeddings in one engine. Expressing variable-depth path expansion, graph projections (`cypher/gds_projections.cypher`), and interactive 2D NVL (`@neo4j-nvl/react`) neighborhoods in Neo4j keeps the graph model first-class without maintaining an ETL sync between Postgres and a graph engine.

However, the repo shows clear operational friction from that choice. First, Neo4j AuraDB tiers without Enterprise GDS throw plugin/versionless errors on `GraphDataScience`, which forced us to build pure-Cypher fallbacks in `backend/app/gds_client.py`. Second, using three separate synchronous `GraphDatabase.driver` instances across `context_graph_client.py`, `vector_client.py`, and `gds_client.py` without schema migration tooling creates driver duplication and schema drift (e.g., `models/decisions.py` lagging behind properties returned dynamically by Cypher).

A realistic alternative is PostgreSQL with `pgvector` and recursive CTEs for causal chains, which dramatically simplifies migrations, transactions, and ops tooling. I would reconsider Neo4j if query telemetry showed 90% of production traffic is 1-hop entity lookups or strict relational accounting rather than multi-hop fraud/precedent discovery.

### Likely Follow-Up
Since AuraDB doesn't guarantee GDS availability, how accurate are the Cypher fallbacks in `gds_client.py` compared to FastRP or Louvain?
How would you eliminate schema drift between Cypher queries and Pydantic models?

### Strong Follow-Up Direction
Acknowledge honestly that Cypher degree/shared-neighbor/triangle heuristics are structural approximations rather than true spectral/Louvain embeddings or FastRP random projections, and should be surfaced as degraded-mode metadata. For drift, propose typed repository return mappers tested against a Neo4j container in CI.

### Red Flags to Avoid
- Claiming Cypher fallbacks give identical analytical quality to GDS FastRP/Louvain.
- Overlooking that three separate Neo4j drivers exist in `backend/app/`.

---

## 4. Question
Walk me through how the data model separates immutable cryptographic provenance from mutable financial entities and human reviews.

### What the Interviewer Is Testing
Data modeling rigor: avoiding naive hashing anti-patterns in temporal audit graphs.

### Strong Answer
A classic mistake when adding Merkle hashes to a decision graph is hashing live properties on `:Decision`, `:Person`, and `:Policy`. In real banking workflows, a customer's `credit_score` or `risk_score` changes later, a policy description gets revised, and a human analyst adds a `review_rationale` or `real_outcome`. Recomputing `H_node` against live graph nodes would immediately raise false tamper alerts on completely valid historical decisions.

To solve this, `ContextGraphClient.record_decision` (`backend/app/context_graph_client.py`) freezes an immutable `:DecisionSnapshot` node linked via `[:HAS_SNAPSHOT]`, storing integer-only canonical JSON (`leaves_json`, `leaf_hashes_json`, `state_snapshot_json`, `sealed_commitments_json`) computed strictly at AI-recommendation time (excluding mutable fields like `status`, `human_decision`, `reviewed_by`, and `is_human_override`). All later lifecycle events—human reviews (`POST /api/decisions/review`), real outcomes (`PATCH /api/decisions/{id}/outcome`), or backfills—append hash-chained, Ed25519-signed `:AuditAttestation` nodes via `[:HAS_ATTESTATION]` and `[:PREV_ATTESTATION]`. Meanwhile, `get_graph_data` explicitly filters out `:DecisionSnapshot`, `:ZkWitness`, and `:AuditAttestation` so the visual UI stays uncluttered.

The trade-off is storing duplicated snapshot JSON per decision inside Neo4j, plus maintaining a `legacy-sealed` migration state for older decisions. An alternative is full bitemporal versioning across every node in the database, which complicates every query. I would move to content-addressed deduplicated `:SnapshotLeaf` nodes (especially for shared `:Policy` snapshots) if snapshot storage starts dominating Neo4j memory at scale.

### Likely Follow-Up
What happens if a decision was created *before* Merkle sealing existed and someone runs `backfill-seals`—can you claim the same non-repudiation guarantee?
Why enforce integers-only (basis points) inside canonical JSON?

### Strong Follow-Up Direction
State clearly that `backfill-seals` marks records as `"legacy-sealed"` (`seal_status`) specifically so auditors know sealing occurred retroactively from stored state rather than at original AI inference time. Explain that floating-point serialization (`0.7` vs `0.7000000000000001`) breaks deterministic SHA-256 hashing and Pedersen integer arithmetic, so basis points (`risk_score_bps`, `confidence_bps`) guarantee cross-runtime determinism.

### Red Flags to Avoid
- Saying `backfill-seals` gives identical historical proof to real-time sealing.
- Forgetting that human reviews go into `:AuditAttestation` rather than the sealed snapshot core.

---

## 5. Question
Why does `/api/chat/stream` use Server-Sent Events (SSE) with an `asyncio.Queue`, and why are there three Audit PDF endpoints (`GET`, `POST` per decision, and `/api/audit-pdf/export`)?

### What the Interviewer Is Testing
API and streaming interface design: understanding HTTP streaming trade-offs, client ergonomics, and endpoint evolution/duplication.

### Strong Answer
In `backend/app/main.py`, `POST /api/chat/stream` uses SSE (`StreamingResponse` with `text/event-stream`) rather than WebSockets because client-to-server interaction is a turn-based prompt with conversation history, while server-to-client output streams structured multi-stage events: `agent_context`, `provider_fallback`, `tool_use`, `tib_telemetry`, `tool_result`, `text`, `review_context`, `simulation_context`, and `done`. Wrapping `agent.query_stream` behind an `asyncio.Queue` with a `15.0s` `asyncio.wait_for` timeout lets FastAPI emit `: ping` keepalive comments so proxies and browsers don't time out during multi-second Neo4j or LLM tool calls.

For PDF exports, `GET /api/decisions/{id}/audit-pdf` enables direct link downloads of persisted Neo4j decisions, `POST /api/decisions/{id}/audit-pdf` allows the frontend (`auditExport.ts`) to upload a `graph_image_base64` PNG snapshot from the user's current 2D graph canvas into the PDF, and `POST /api/audit-pdf/export` handles *live evaluations* in chat before or independently of persisted decision records—while returning `X-Audit-SHA256` and `X-Audit-Report-Id` response headers.

The limitation is duplicated endpoint surface area and trusting client-rendered PNG images in a regulator-styled PDF without verifying the PNG matches the Neo4j subgraph. An alternative is consolidating into one parameterized `POST /api/audit-pdf/export` endpoint (and dropping raw client canvas upload in favor of server-rendered SVG/vector graphs), plus switching chat to WebSockets only if we later add bidirectional cancellation or collaborative multi-user streams.

### Likely Follow-Up
If the client sends the entire `conversation_history` on every `/api/chat/stream` call, what breaks as conversations grow?
How do you handle a user submitting a second chat query before the first SSE stream finishes updating the graph?

### Strong Follow-Up Direction
Point out payload bloat, token-window exhaustion, and unverified client-tampered history since `AgentSession` / `Message` nodes in `cypher/schema.cypher` aren't persisted yet. On the UI side, cite `activeQueryIdRef` in `WorkspaceView.tsx` / `ChatInterface.tsx`, which guards against stale async updates overwriting newer query state, and note adding `AbortController` cancellation for cleaner server resource release.

### Red Flags to Avoid
- Claiming SSE supports bidirectional binary frames or that `AgentSession` is already persisted across refreshes.
- Ignoring the risk of accepting client-supplied `graph_image_base64` inside an audit PDF.

---

## 6. Question
Right now, `POST /api/decisions/review` accepts `reviewed_by` as a plain request string and none of the 45 FastAPI routes check auth. How would you design authentication and authorization before any multi-user deployment?

### What the Interviewer Is Testing
Security architecture and ownership boundaries in an enterprise financial review system.

### Strong Answer
Currently, there is zero authentication, session management, or RBAC in `backend/app/main.py` or `frontend/`. Any network caller can read customer PII, overwrite outcomes, trigger expensive LLM/backtest workloads, or pass an arbitrary `reviewed_by` string that gets cryptographically signed by the server's Ed25519 key into `:AuditAttestation`. In an audit system, signing an unverified user string creates a false sense of non-repudiation: the server attests *someone* hit the endpoint, not *which* authorized officer approved the override.

To make this production-safe, I would put OIDC/JWT bearer authentication in front of FastAPI via a dependency-injected auth guard, enforce explicit RBAC scopes (`analyst:read`, `reviewer:approve` with dual-control/separation-of-duties so the requester cannot self-approve, `policy:simulate`, `admin:crypto_backfill`, and `verifier:zk_read`), and derive `:AuditAttestation.actor` exclusively from verified JWT `sub`/`email` + role claims rather than request body strings. Additionally, `POST /api/decisions/{id}/zk-proof` (which decrypts `:ZkWitness` secrets) would be restricted to authorized verifiers or explicit customer-consent tokens.

The trade-off is setup friction during local demos, so keeping a clearly gated local-dev bypass flag (disabled whenever `ENV != development`) is pragmatic. I would require auth *before* deploying behind any non-localhost URL—including staging demos containing real or partner data.

### Likely Follow-Up
Even after adding JWT auth, what prevents an insider admin with access to the FastAPI container from forging a human review signature?
How should external bank verifiers interact with `GET /verify` and `POST /zk-proof` compared to internal analysts?

### Strong Follow-Up Direction
Explain that server-side Ed25519 keys in `backend/.keys/` provide *institutional* attestation, not individual non-repudiation; hardware security modules (KMS) plus optional per-reviewer WebAuthn/user-key signatures on `:AuditAttestation` address rogue-admin risk. External verifiers should authenticate via scoped mTLS or API keys and only access `public-key`, redacted Merkle verification, and non-PII ZK proofs—never `/api/customers/*`.

### Red Flags to Avoid
- Saying "the Ed25519 signature already proves which user approved it."
- Ignoring CORS vs authentication (CORS in `main.py` is browser-enforced and is not access control).

---

## 7. Question
How does Context Graph handle failures when Google Gemini, Neo4j GDS, or Gemini embeddings stop working, and where does that fault tolerance still break down?

### What the Interviewer Is Testing
Reliability engineering: distinguishing graceful degradation from unhandled failure modes and partial writes.

### Strong Answer
The system handles read/inference external outages fairly gracefully across three layers. First, `GeminiKeyPool` (`gemini_pool.py`) rotates across comma-separated/numbered Gemini keys on quota, timeout (`30s`), or SSL errors, and `LLMFallbackClient` (`llm_fallback.py`) transparently falls back to `GrokKeyPool` (Groq `openai/gpt-oss-120b` or xAI `grok-3-mini`) by converting Gemini `FunctionDeclaration` schemas and message histories into OpenAI tool-calling payloads while emitting a `provider_fallback` SSE event. Second, `VectorClient` (`vector_client.py`) catches Gemini embedding failures and degrades to Cypher substring matching (`_keyword_fallback_decisions`). Third, `GDSClient` (`gds_client.py`) catches missing GDS plugin errors (observed on AuraDB) and falls back to native Cypher topology queries, while `simulator.py` falls back to deterministic rule summaries if AI explanation fails.

Where fault tolerance still breaks down is **write consistency and embeddings symmetry**. `ContextGraphClient.record_decision` executes multiple separate `session.run` statements across `:Decision`, relationships, `:DecisionSnapshot`, `:ZkWitness`, and `:AuditAttestation` rather than one ACID `session.execute_write` unit, so a mid-call Neo4j failure leaves partial unsealed nodes. Also, there is no fallback embedding provider when Gemini embeddings fail (Groq only backs chat), no circuit breaker preventing repeated slow timeouts per request, and `POST /api/decisions` lacks idempotency keys.

Fixing transactions with `execute_write` and adding circuit-breaker state per key pool would be my first reliability improvements before load scaling.

### Likely Follow-Up
When `LLMFallbackClient` translates a multi-turn conversation from Gemini to Groq mid-session, what subtle bugs can happen in tool calling?
How do you debug whether a customer search missed results because Gemini embeddings failed silently?

### Strong Follow-Up Direction
Note differences in strict JSON schema enforcement, parallel vs sequential tool calls, and reasoning trace formats between `gemini-2.5-flash` and `openai/gpt-oss-120b` / `grok-3-mini`. Recommend surfacing an explicit `search_mode: "vector" | "keyword_fallback"` flag in tool results and logging structured health/fallback counters instead of relying solely on console warnings.

### Red Flags to Avoid
- Claiming Groq also serves as a backup for `768d` vector embeddings.
- Assuming `session.run(...)` calls in sequence are automatically atomic across errors.

---

## 8. Question
Looking at `backend/app/main.py`, `context_graph_client.py`, and `audit_pdf.py`, what are the biggest performance bottlenecks today, and what would you measure before optimizing?

### What the Interviewer Is Testing
Performance engineering discipline: spotting event-loop blocking, algorithmic scaling, and measurement-first profiling.

### Strong Answer
Looking closely at `backend/app/main.py`, the biggest concurrency-latency bottleneck is **synchronous I/O on FastAPI's async event loop**. While `agent.py` properly wraps blocking tool calls in `asyncio.to_thread` and Audit PDF rendering uses `asyncio.to_thread(_build_and_render_audit_pdf, ...)`, several `async def` route handlers call synchronous `context_graph_client`, `vector_client`, and `simulator` methods directly on the main event loop. Under concurrent traffic, a slow AuraDB Cypher query or a full `POST /api/simulate/policy-backtest` loop stalls SSE heartbeats and health checks for everyone.

Beyond event-loop blocking, four workflows look expensive as data grows: `POST /api/simulate/policy-backtest` loops over historical decisions and triggers repeated entity lookups; `GET /api/graph` loads broad graph subsets upfront (`ContextGraphView` / `Graph3DView` physics & sphere positioning choke on the browser thread once graphs reach thousands of nodes); ReportLab PDF construction + PNG decoding (`audit_pdf.py`) is CPU/memory bound; and multi-round agent loops multiply `30s` LLM round trips.

Before rewriting anything, I would measure: (1) Uvicorn event-loop lag (`anyio`/loop latency probe); (2) P50/P95 breakdown of `/api/chat/stream` across LLM inference vs Neo4j Cypher vs TIB (`compression_latency_ms`); (3) Neo4j `PROFILE` DB hits on `get_graph_data`, `policy_backtest`, and precedent vector searches; and (4) browser frame timing on NVL and R3F 3D overlays. Only after profiling would I convert blocking routes to `def` or `AsyncGraphDatabase`, batch backtest Cypher queries, paginate graph queries, and cache read-mostly policies/schemas.

### Likely Follow-Up
Why does changing an `async def` FastAPI endpoint to a regular `def` immediately help here, and when is that still not enough?
Does TIB compression (`context_compressor.py`) add noticeable latency to the chat loop?

### Strong Follow-Up Direction
Explain that FastAPI dispatches synchronous `def` handlers to AnyIO's worker thread pool (default 40 threads), unblocking the event loop immediately—though under high concurrency, thread-pool exhaustion still favors native `neo4j.AsyncGraphDatabase`. For TIB, cite `benchmark_tib.py` / `tib_telemetry` (`compression_latency_ms`) and note that NumPy matrix ops over dozens/hundreds of nodes are typically tiny compared to multi-second LLM and network Neo4j RTTs, though exact numbers should be read from `benchmark_tib.py` on target hardware rather than guessed.

### Red Flags to Avoid
- Inventing exact millisecond latency numbers or throughput QPS not observed in code/runs.
- Assuming FastAPI runs `async def` endpoints in separate threads automatically.

---

## 9. Question
What breaks first if traffic and database size increase by 10x—say, multiple concurrent analysts querying a Neo4j database with hundreds of thousands of decisions?

### What the Interviewer Is Testing
Scalability systems thinking across statefulness, database queries, API quotas, and UI rendering.

### Strong Answer
Four bottlenecks break rapidly at 10x scale. First, **multi-replica key split-brain**: `crypto_merkle.py` stores `institution.key` and `witness.fernet` on local filesystem `backend/.keys/`, and `GeminiKeyPool`/`GrokKeyPool` hold rotation indices in memory. Scaling FastAPI horizontally across multiple containers causes different replicas to sign with different Ed25519 keys unless keys move to shared KMS/secrets, breaking cross-replica signature and `:ZkWitness` decryption.

Second, **synchronous Neo4j event-loop blocking & duplicate driver pools** across 3 client singletons will exhaust Uvicorn/AnyIO capacity under concurrent streams. Third, **`GET /api/graph`, `backtest`, and snapshot storage**: `DecisionSnapshot` stores full canonical `leaves_json` per decision in Neo4j, `policy-backtest` scans decisions linearly, and browser 2D NVL + 3D R3F views bog down if unpaginated subgraphs exceed browser canvas/WebGL limits. Fourth, **Gemini API rate/token limits**: even with key rotation, 10x concurrent multi-turn tool calls plus `768d` embeddings will saturate developer/free-tier quotas without centralized queuing, token caching, and aggressive TIB `beta` defaults.

To scale cleanly, I would move signing keys to Cloud KMS, adopt `AsyncGraphDatabase` with unified pooling, enforce strict Cypher `LIMIT`/pagination in `get_graph_data`, deduplicate shared `:Policy` snapshot leaves, cache policy/schema reads in Redis, and push heavy portfolio backtests to background job workers.

### Likely Follow-Up
Could Neo4j AuraDB memory become a bottleneck solely because of `:DecisionSnapshot` JSON strings?
How would you handle rate-limiting LLM spend per user or tenant at 10x traffic?

### Strong Follow-Up Direction
Yes—Neo4j stores node properties in page cache/heap; storing redundant multi-kilobyte `leaves_json` on every `:DecisionSnapshot` inflates store size, whereas content-addressed snapshot hashes (storing shared policies once or offloading cold immutable snapshot blobs to S3/GCS keyed by SHA-256) keeps Neo4j lean. For LLM spend, enforce token-bucket rate limits in Redis per authenticated tenant and record per-turn prompt/completion tokens.

### Red Flags to Avoid
- Saying "just put FastAPI behind a load balancer" without catching `.keys/` split-brain.
- Ignoring browser rendering limits in `ContextGraphView.tsx` and `Graph3DView.tsx`.

---

## 10. Question
Where can concurrency bugs or race conditions occur between Neo4j state updates, cryptographic attestations, and the React workspace UI?

### What the Interviewer Is Testing
Concurrency and consistency mastery across both distributed backend state and asynchronous streaming frontend UI.

### Strong Answer
There are three real consistency hazards in the current codebase. On the backend, **attestation chain forks**: `POST /api/decisions/review` and `PATCH /api/decisions/{id}/outcome` read the latest `:AuditAttestation` (`prev_hash`) and write a new linked `:AuditAttestation` (`[:PREV_ATTESTATION]`). If two analysts simultaneously review and record an outcome on the same `decision_id` without a Neo4j write lock or optimistic `version` / `CAS` check on the head attestation, both threads read the same `prev_hash` and fork the hash chain instead of forming a strict linear chain.

Second, **non-atomic decision sealing**: `record_decision` performs separate Cypher runs for `:Decision`, `:DecisionSnapshot`, and `:ZkWitness`, risking orphaned unsealed decisions on transient errors. Third, **LLM key pool index races**: `RotatingKeyPool` uses a thread lock for pointer advancement (`gemini_pool.py`), which is safe per key selection, though `LLMFallbackClient` mutates shared client/fallback state inside one process.

On the frontend, **stale async stream overwrites** are already partially mitigated: `ChatInterface.tsx` / `WorkspaceView.tsx` track `activeQueryIdRef` so late graph updates from an earlier prompt don't clobber a newer query's canvas—though the backend SSE stream itself still runs to completion unless disconnected via `AbortController`.

To harden backend consistency, I would wrap `record_decision` and attestation appends in explicit `session.execute_write` transactions using a monotonic `attestation_seq` / head-pointer property (`SET d.head_attestation_hash = $new WHERE d.head_attestation_hash = $expected`) to reject or retry concurrent forks.

### Likely Follow-Up
What happens if `record_decision` fails *after* generating a Gemini `768d` embedding and spending API quota, or if `backfill-seals` runs concurrently from two admin calls?
How does `activeQueryIdRef` behave if the user switches between `In Graph` and `All Decisions` tabs mid-stream?

### Strong Follow-Up Direction
Embedding calls are idempotent reads, so failing before Neo4j commit only wastes one API call; running `backfill-seals` concurrently could double-seal unless filtered/locked via `WHERE d.seal_status IS NULL` inside a write transaction that checks before creating `:DecisionSnapshot`. In the UI, coupling `AbortController` to `onNewQuery` ensures server-side SSE generation also terminates promptly.

### Red Flags to Avoid
- Assuming `[:PREV_ATTESTATION]` ordering is automatically race-free in Neo4j without a head lock or CAS constraint.
- Missing the distinction between UI `activeQueryIdRef` guards and canceling the backend stream.

---

## 11. Question
What are the top security and privacy vulnerabilities in the current codebase—specifically around the LLM agent, raw Cypher execution, and the prototype ZK system?

### What the Interviewer Is Testing
Practical AppSec + AI security + cryptographic threat modeling without hand-waving.

### Strong Answer
Looking strictly at the repository, four security issues stand out before production use. First is **`execute_cypher` in `backend/app/agent.py`**: giving an LLM a raw Cypher execution tool opens a prompt-injection vector. Even if prompts instruct the model to investigate read-only, untrusted text stored in Neo4j (transaction notes, support tickets, or review rationales) can inject instructions tricking the LLM into running `CREATE`/`SET`/`DELETE` Cypher or exfiltrating unrelated `:Person` PII.

Second is **zero authentication/authorization** across all 45 endpoints, combined with returning raw customer PII (`name`, `credit_score`, balances) and detailed `str(e)` stack strings on `500` errors. Third is **plaintext server key custody (`backend/.keys/`)**: the Ed25519 signing key and Fernet key decrypting `:ZkWitness` secrets sit on local disk unless overridden via env vars, so server disk compromise breaks both historical forgery protection and witness zero-knowledge confidentiality. Fourth is the **custom `secp256k1` ZK layer (`zk_prover.py`)**: while `test_merkle_zkp.py` catches forged fresh commitments and our code honestly warns `"prototype, unaudited crypto"`, custom 16-bit CDS bit-decomposition range proofs in Python can harbor subtle soundness or timing/serialization bugs until audited or replaced by standard schemes like Bulletproofs or `noir`/`arkworks`.

Immediate fixes: enforce `session.execute_read` (or remove `execute_cypher` entirely in favor of fixed parameterized templates), add OIDC + RBAC, sanitize PII/errors, and migrate keys to KMS.

### Likely Follow-Up
Why did `zk_prover.py` enforce reusing Pedersen commitments stored in `:DecisionSnapshot` instead of generating them at proof-request time, and what attack does that stop?
If an attacker compromises `witness.fernet` on the server, can they forge a false ZK proof against an existing sealed decision?

### Strong Follow-Up Direction
Generating commitments on the fly would let a corrupt prover commit to a fake clean score (`risk_score_bps=100`) and pass the range proof; binding commitments inside `G_context` covered by `H_node` + Ed25519 signature prevents that (`test_merkle_zkp.py` verifies it). If `witness.fernet` alone is stolen, the attacker learns the customer's private score/blinding factors (breaking privacy), *not* how to forge a false proof against an already-binding Pedersen commitment unless `secp256k1` discrete log or `institution.key` (to re-seal `H_node`) is also compromised.

### Red Flags to Avoid
- Claiming `zk_prover.py` is "military-grade" or mathematically audited.
- Treating system prompts ("do not write Cypher") as a security boundary against prompt injection.

---

## 12. Question
The backend currently has 19 unit tests in `backend/tests/` and zero frontend or live integration tests. How do you evaluate the current test coverage, and how would you test non-deterministic AI and ZK workflows reliably?

### What the Interviewer Is Testing
Pragmatic QA engineering: distinguishing meaningful unit tests from coverage gaps across stateful DB, streaming AI, and UI layers.

### Strong Answer
The existing test suite (`test_llm_fallback.py`, `test_tib_compressor.py`, `test_merkle_zkp.py`) covers the three hardest algorithmic invariants with mocked dependencies: Gemini-to-Groq tool translation/key rotation, TIB connectivity/token reduction, and Merkle/ZK tamper detection (including verifying that live `:Person`/`:Policy` edits don't trigger tamper alerts while sealed edits and forged commitments do). However, there are **zero** tests covering the 45 FastAPI endpoints (`main.py`), SSE streaming (`agent.py`), counterfactual rules (`simulator.py`), ReportLab PDF export (`audit_pdf.py`), live Neo4j Cypher syntax (`context_graph_client.py`), or any Next.js component (`frontend/`). Even `Makefile` runs `.venv/bin/pytest`, whereas `pytest` sits in optional `[dev]` dependencies on a Windows-developed repo.

To build a reliable pyramid without flaky/expensive LLM tests:
1. **Deterministic Unit Layer:** Keep fast `pytest` suites for crypto/ZK boundaries, TIB math, and `simulator.py` rule evaluation across INR thresholds.
2. **Contract & Streaming API Layer:** Use FastAPI `TestClient` with deterministic fake LLM/Neo4j responses to assert SSE event ordering (`agent_context -> tool_use -> tib_telemetry -> text -> done`), HTTP status codes, and valid PDF headers (`X-Audit-SHA256`).
3. **Database Integration Layer:** Spin up ephemeral `neo4j:5.26.0` (Testcontainers) in CI to execute `ensure_indexes()`, `record_decision`, `record_outcome`, concurrent attestation checks, and GDS-absent Cypher fallbacks.
4. **LLM Eval + UI Smoke Layer:** Run offline golden-case behavioral evals (validating tool selection & decision alignment with `beta=0` vs `0.5`) separately from PR gating, plus 2–3 Playwright tests on `/workspace`.

### Likely Follow-Up
How would you test `POST /api/chat/stream` deterministically when Gemini or Groq can change phrasing on every run?
What edge case in `test_merkle_zkp.py` gave you the highest confidence in the ZK protocol?

### Strong Follow-Up Direction
Stub `LLMFallbackClient` at the provider boundary with recorded tool-call/text fixtures to test `ContextGraphAgent`'s loop, TIB hook, `_extract_review_context`, and SSE framing deterministically; reserve live LLM calls for scheduled non-blocking eval suites measuring tool precision and verdict agreement. Cite the adversarial negative tests in `test_merkle_zkp.py`: mutating a live `:Person`/`:Policy` passes, mutating a sealed snapshot fails, and submitting a ZK proof from a fresh commitment fails.

### Red Flags to Avoid
- Claiming "the whole app is well tested because unit tests pass."
- Trying to assert exact LLM prose substrings in unit tests.

---

## 13. Question
What does the repository tell us about how Context Graph is deployed today, and what discrepancies or missing pieces would block repeatable CI/CD?

### What the Interviewer Is Testing
DevOps & operational awareness: spotting repo environment mismatches and deployment gaps accurately.

### Strong Answer
The repository is clearly set up for **local developer execution** rather than automated production deployment. `docker-compose.yml` provisions `neo4j:5.26.0-enterprise` with GDS on ports `7474`/`7687`, `.env.example` documents Neo4j/Gemini/Groq/xAI variables, `RUN_PROJECT.md` describes Windows `.venv` setup (noting `truststore` for TLS certs), and `restart-backend.bat` automates restarting Uvicorn locally on Windows. Meanwhile, `frontend/package.json` includes `@vercel/analytics` and `main.py` CORS includes `https://context-graph.vercel.app`, indicating Vercel frontend hosting intent, though no `vercel.json` or backend hosting manifests exist.

The concrete blockers to repeatable CI/CD are: (1) **Zero CI workflows** (no `.github/workflows` directory) and **no Dockerfiles** for FastAPI or Next.js; (2) **Cross-platform tooling mismatch**—`Makefile` hardcodes `.venv/bin/pytest` / `.venv/bin/uvicorn` which fails on Windows PowerShell, while `pytest` isn't in core `pyproject.toml` dependencies; (3) **Manual DB bootstrap/migrations**—`ensure_indexes()` creates constraints at startup, but seeding and `backfill-seals` are manual scripts/calls; and (4) **No immutable secrets/key management** (`backend/.keys/` lives locally).

To make deployments repeatable, I would add multi-stage Dockerfiles for backend and frontend, GitHub Actions workflows running `ruff` + `unittest`/`pytest` + `npm run lint && npm run build`, a versioned Cypher migration runner, and externalized KMS/env secrets injection.

### Likely Follow-Up
Why did `RUN_PROJECT.md` recommend installing `truststore` on Windows, and how would that differ inside a Linux Docker container?
How would you handle database schema/seal migrations cleanly during zero-downtime backend rollouts?

### Strong Follow-Up Direction
Explain that Windows Python installations often fail corporate/local CA verification against AuraDB (`neo4j+s://`) or Google APIs (`SSL: CERTIFICATE_VERIFY_FAILED`), whereas `truststore` hooks OS certificate stores; inside Alpine/Debian Docker images, installing standard `ca-certificates` resolves it cleanly. For migrations, separate backward-compatible `CREATE INDEX IF NOT EXISTS` steps into pre-deploy jobs and keep read code tolerant of both `sealed` and `legacy-sealed` / unsealed records.

### Red Flags to Avoid
- Claiming CI/CD or production Kubernetes/Docker pipelines exist when only `docker-compose.yml` for Neo4j exists.
- Ignoring the Windows `Makefile` mismatch.

---

## 14. Question
What observability exists in Context Graph today, and if an analyst says "the AI suddenly started giving worse answers or taking 20 seconds," how would you diagnose it?

### What the Interviewer Is Testing
Production debugging and observability design—especially around multi-provider LLMs, graph compression, and database fallbacks.

### Strong Answer
Right now observability is split between **rich frontend/SSE telemetry for one user turn** and **minimal operational telemetry on the server**. On the bright side, `POST /api/chat/stream` streams `agent_context` (model, fallback provider, TIB `beta`, active tools), `provider_fallback` warnings, `tool_use` / `tool_result` cards, and `tib_telemetry` (`raw_tokens`, `compressed_tokens`, `token_reduction_pct`, `kept_node_count`, `pruned_node_count`, `compression_latency_ms`), plus `GET /health` checks Neo4j, Gemini, and Grok status and `@vercel/analytics` sits in the Next.js layout. On the weak side, backend logs are unstructured Python `logging.INFO` messages with no correlation/request IDs, no OpenTelemetry spans, no per-provider token/error counters, and no fallback counters when `VectorClient` drops to keyword search or `GDSClient` drops to Cypher.

To diagnose "worse answers or 20-second latency" today, I would inspect the turn's `agent_context`, `provider_fallback`, and `tib_telemetry` events plus server logs to isolate four suspects: (1) Gemini failed or timed out after `30s` and fell back to Groq; (2) Gemini embeddings failed so `VectorClient` fell back silently to weak keyword matching; (3) aggressive TIB `beta` (`0.5`/`1.0`) pruned a critical edge or policy context; or (4) Neo4j AuraDB cold start/unindexed Cypher slowed tool execution. Going forward, I would add structured JSON logging with `request_id`/`session_id`, OpenTelemetry timing spans per stage (LLM, embedding, Neo4j, TIB), and explicit fallback telemetry flags.

### Likely Follow-Up
How would you distinguish a TIB over-pruning bug from an LLM model fallback regression in production?
What sensitive data must be scrubbed before adding structured request logging?

### Strong Follow-Up Direction
Emit the exact `kept_node_ids`, `pruned_node_ids`, `provider_used`, and `vector_fallback_used` metadata on every recorded `:Decision` (or trace log), then run A/B or replay comparisons of `beta=0` vs `beta=0.25/0.5` on real cases. Scrub customer names, emails, account numbers, transaction memos, and API keys/tokens before shipping logs to any observability sink.

### Red Flags to Avoid
- Saying "we can inspect Datadog/Grafana dashboards" when none exist in the repo.
- Debugging LLM degradation without checking whether silent fallbacks (`provider_fallback`, keyword search, or TIB pruning) occurred.

---

## 15. Question
Walk through the boundary with external AI services (`Gemini` and `Groq`/`xAI`). What subtle failure modes arise from translating tool schemas and relying on Gemini-only `768d` embeddings?

### What the Interviewer Is Testing
Third-party API integration engineering: schema translation mismatches, vector space lock-in, and asymmetric failover.

### Strong Answer
In `backend/app/llm_fallback.py` and `agent.py`, tools are declared once in Gemini's `FunctionDeclaration` shape (`TOOL_DECLARATIONS` with 13 tools). When `GeminiKeyPool` exhausts retries or keys, `LLMFallbackClient` converts those declarations via `gemini_declarations_to_openai_tools` and normalizes internal conversation history into OpenAI `/chat/completions` messages for `GrokKeyPool` (auto-detecting Groq vs xAI Grok in `config.py`). That lets failover work without duplicating 13 tool schemas.

However, two subtle external-dependency edge cases exist. First, **behavioral drift across tool-calling models**: Gemini `gemini-2.5-flash` and Groq's `openai/gpt-oss-120b` (or xAI `grok-3-mini`) interpret parameter descriptions, optional fields, and multi-step tool chaining differently—a tool argument that Gemini leaves null might be omitted or stringified differently by Groq, causing downstream Cypher or simulator validation errors unless tool input coercion is defensive. Second, **embedding provider asymmetry**: `schema.cypher` creates `768d` vector indexes (`decision_reasoning_idx`, `policy_description_idx`), and `vector_client.py` calls `gemini_pool.embed_content(..., output_dimensionality=768)`. Groq doesn't expose matching `768d` embeddings, and swapping embedding models breaks cosine similarity against all existing stored vectors unless every `:Decision` and `:Policy` is re-embedded via `POST /api/embeddings/batch-update`.

For resilience, I would wrap tool execution with strict Pydantic argument coercion/error feedback back to the LLM and consider adding a local `768d`-compatible or fallback model strategy if semantic search availability is critical during Gemini outages.

### Likely Follow-Up
Why did `models/decisions.py` have a comment mentioning `1536` dimensions while `schema.cypher` and `config.py` use `768`? What happens if those ever mismatch?
How does `RotatingKeyPool` avoid poisoning healthy keys vs permanently dead keys?

### Strong Follow-Up Direction
That `1536` comment is stale technical debt from an earlier OpenAI-sized embedding assumption before standardizing on `gemini-embedding-001` at `768` dims; if a mismatch happens, Neo4j vector index insertion/query throws a dimension mismatch error immediately. Currently `RotatingKeyPool` rotates round-robin with cooldown/error logging (`gemini_pool.py`), so distinguishing permanent `401/403` invalid-key errors (quarantine until restart) from transient `429/503` quota/timeout errors (exponential backoff) would make pool rotation much smarter.

### Red Flags to Avoid
- Assuming two LLMs execute identical tool-calling JSON cleanly just because the OpenAI REST wrapper succeeded.
- Forgetting that mixing embeddings from two different models in one Neo4j vector index corrupts cosine similarity rankings.

---

## 16. Question
What do you consider the single most consequential engineering trade-off in the codebase right now, and how would you know when that trade-off stops paying off?

### What the Interviewer Is Testing
Senior technical judgment: articulating deliberate simplicity vs long-term capability in concrete, falsifiable terms.

### Strong Answer
The clearest architectural trade-off is choosing **lightweight, zero-external-infra mathematical approximations**—specifically our pure NumPy heuristic TIB compressor (`context_compressor.py`) and custom `coincurve` `secp256k1` Pedersen/Schnorr ZK protocol (`zk_prover.py`)—instead of deploying heavy ML cross-encoder/GNN services and audited Rust/WASM zk-SNARK circuits (`arkworks`/`noir`).

At prototype stage, that trade-off paid off hugely: `benchmark_tib.py` and `test_tib_compressor.py` demonstrate fast connectivity-preserving subgraph compression with zero GPU/model-serving infrastructure, and `zk_prover.py` demonstrates end-to-end commitment binding and range verification inside pure Python + `libsecp256k1` without a polyglot build pipeline.

The cost is accuracy and assurance risk. TIB relies on lexical overlap + label/edge priors, so a semantic synonym not present in query tokens could get pruned at high `beta`, and custom 16-bit CDS range proofs are explicitly labeled `"prototype, unaudited crypto"`.

We would know the trade-off stopped paying off at two concrete triggers: (1) on TIB, if an offline golden-set evaluation shows `beta=0.25/0.5` drops precedent recall or flips loan/fraud verdicts compared to `beta=0`; and (2) on ZK, the moment any external auditor, partner bank, or regulator asks to rely on proofs across institutional boundaries—at which point we must swap `zk_prover.py` for an audited Bulletproofs/SNARK verifier.

### Likely Follow-Up
Why does TIB protect anchor nodes and stitch shortest-path bridges instead of just taking top-K highest-scoring nodes?
If TIB drops a `Policy` node at `beta=1.0`, how could the agent still comply?

### Strong Follow-Up Direction
Top-K node scoring fragments graphs into disconnected islands (e.g., showing a `:Transaction` without the `:Person` or `:Account` connecting it to a `:Decision`), causing LLM hallucinations over relationships; bridge stitching preserves valid multi-hop paths. Anchor/policy priors protect `:Policy` nodes at moderate `beta`, though aggressive `beta=1.0` Minimal mode deliberately trades completeness for minimum tokens—so policy constraints should either be exempted from pruning in regulated categories or surfaced alongside `pruned_node_count` warnings.

### Red Flags to Avoid
- Treating heuristic TIB or custom ZK math as universally optimal.
- Giving vague triggers like "when we get big" instead of concrete evaluation or audit milestones.

---

## 17. Question
If you handed this repository to a new senior engineer tomorrow, what three pieces of technical debt would slow them down or trip them up first, and which one would you fix first?

### What the Interviewer Is Testing
Codebase hygiene, prioritization, and honest assessment of repo rough edges.

### Strong Answer
Three pieces of technical debt jump out directly from the repo. First is **Pydantic/schema drift and stale documentation**: `backend/app/models/decisions.py` still reflects earlier fields (commenting `1536 dims` instead of `768d`) and omits the Merkle-DAG/ZK seal properties returned dynamically from Neo4j via Cypher dicts (`d {.*}`), while `FEATURES_GUIDE.md` contains hardcoded author machine file paths and `Makefile` assumes Unix `.venv/bin/pytest` on a project developed on Windows.

Second is **driver duplication and mixed async/sync execution**: `context_graph_client.py`, `vector_client.py`, and `gds_client.py` each open their own synchronous `neo4j.GraphDatabase.driver`, and several `async def` routes in `main.py` invoke blocking DB/simulator calls without `asyncio.to_thread`.

Third is **brittle policy rule extraction in `simulator.py`**: `parse_policy_parameters` blends structured `threshold_rules` JSON with regex heuristics over English policy descriptions, meaning wording edits on a `:Policy` node can silently change counterfactual simulation outcomes.

I would fix **the async/sync blocking and unified Neo4j driver lifecycle** first—paired quickly with enforcing read-only `execute_cypher`—because runtime concurrency hangs and DB pool fragmentation cause production-impacting failures before documentation or regex edge cases do.

### Likely Follow-Up
How would you refactor `simulator.py` so policy wording edits never silently alter simulation thresholds?
What's the cleanest way to unify the three Neo4j drivers without breaking `backend/scripts/`?

### Strong Follow-Up Direction
Require explicit versioned structured JSON rule predicates (`threshold_rules` validated by Pydantic) on every `:Policy` node, treating `description` strictly as human display text and flagging any policy missing structured rules explicitly in simulation caveats. Keep a shared `Neo4jConnectionManager` providing a sync driver for CLI scripts and an `AsyncGraphDatabase` driver (or shared `def`/threadpool wrapper) for FastAPI lifecycle management.

### Red Flags to Avoid
- Picking cosmetic UI tweaks over concurrency/transaction/security debt.
- Ignoring the `1536` vs `768` dim drift or duplicate driver instantiation.

---

## 18. Question
With two clean weeks to redesign the backend and data flow from scratch knowing everything you know now, what would you design differently?

### What the Interviewer Is Testing
Architectural learning and retrospective engineering maturity.

### Strong Answer
Knowing every pitfall we encountered, I would keep the core conceptual model—Neo4j Event Clock, TIB connectivity preservation, read-only shadow simulation, and frozen `:DecisionSnapshot` + `:AuditAttestation` separation—but redesign four structural foundations cleanly:

1. **Single Repository Layer with `AsyncGraphDatabase` and Explicit UoW Transactions:** Instead of three independent sync drivers and multi-query `record_decision` writes, I would build a unified async Neo4j repository where decision creation, snapshot freezing, witness storage, and attestation chaining happen inside single ACID `execute_write` transactions with optimistic head-pointer checks.
2. **Structured Policy DSL + Persistent `AgentSession`:** Make structured JSON policy rules mandatory for `simulator.py` and actually persist `AgentSession`/`Message` nodes (already indexed in `cypher/schema.cypher`) instead of shipping full client chat histories on every request.
3. **Scoped Parameterized Agent Tools Instead of Raw `execute_cypher`:** Replace free-form LLM Cypher generation with composable read-only graph query templates, removing prompt-injection mutation risk completely.
4. **Auth + Externalized Signer Interface:** Inject verified actor claims via OIDC middleware and abstract `InstitutionKeyManager` behind a signer interface (local dev provider vs Cloud KMS), avoiding local `.keys/` coupling from day one.

This wouldn't change the user experience, but it would eliminate concurrency races, transaction gaps, and security blockers simultaneously.

### Likely Follow-Up
Would you still keep Next.js and FastAPI separate, or switch to a single Next.js full-stack TypeScript backend?
If you remove `execute_cypher`, don't you lose ad-hoc investigative flexibility in chat?

### Strong Follow-Up Direction
Keeping FastAPI is strongly justified here because Python gives native `numpy` for TIB, `coincurve` for `secp256k1`, `reportlab` for PDFs, and `google-genai` / `graphdatascience` libraries that Node lacks cleanly. For `execute_cypher`, either restrict it strictly inside `session.execute_read` with a query-time timeout and PII projection rules, or offer rich parameterized read tools (aggregation, path-between-entities, filtered transaction windows) covering 95% of ad-hoc questions safely.

### Red Flags to Avoid
- Redesigning by throwing away Neo4j or TIB without justifying why the Event Clock graph needs would change.
- Proposing an overly complex microservices architecture that solves problems the system doesn't have yet.

---

## 19. Question
How should Context Graph evolve over the next six months to become an enterprise-ready Financial Decision Intelligence platform?

### What the Interviewer Is Testing
Strategic product-engineering roadmap sequencing: ordering foundational prerequisites ahead of flashy capabilities.

### Strong Answer
A realistic six-month evolution requires sequencing **trust & operability before scale & federation**:

- **Month 1 (Hardening & Correctness):** Fix the immediate blockers—add OIDC/JWT + RBAC (binding verified reviewer identities into `:AuditAttestation`), lock down `execute_cypher` to read-only transactions (or remove it), unify Neo4j writes inside ACID `execute_write` units, convert blocking FastAPI routes off the event loop, and stand up GitHub Actions running unit + FastAPI `TestClient` + Neo4j container tests.
- **Months 2–3 (Observability, Caching & Ingestion):** Persist `AgentSession` / `Message` history in Neo4j, add Redis caching for policies/schemas and per-tenant rate limits, instrument OpenTelemetry traces (LLM vs Neo4j vs TIB timings + fallback rates), move `.keys/` to Cloud KMS, and replace static data-seeding scripts with an idempotent webhook/Kafka ingestion pipeline for live transactions and alerts.
- **Months 4–6 (AI Eval Gate & Audited Cross-Bank Verification):** Build an offline golden dataset evaluating tool accuracy, Groq failover parity, and TIB `beta` recall before releases; migrate `zk_prover.py` from prototype Python range proofs to an audited ZK circuit (`Bulletproofs`/`Noir`) so external auditors or partner institutions can verify precedents independently without viewing customer PII.

Success at each stage is gated by automated tests, latency/fallback SLOs, and third-party security/crypto review rather than feature count.

### Likely Follow-Up
Why wait until Months 4–6 for real-time Kafka ingestion and audited ZK circuits instead of building them in Month 1?
Which current features might you deprecate or simplify along that path?

### Strong Follow-Up Direction
Streaming real-time banking events into an unauthenticated backend with non-atomic Neo4j writes and local key files would amplify security and consistency incidents; auth, ACID writes, and observability must come first. Along the way, I would consider simplifying dual 2D NVL + 3D R3F visualization (keeping 3D as an optional lazy-loaded diagnostic view only if users genuinely need it over 2D) and consolidating the overlapping audit PDF endpoints.

### Red Flags to Avoid
- Pitching "multi-chain blockchain tokenization" or speculative hype features not grounded in the repo.
- Putting audited crypto or real-time ingestion ahead of basic authentication and transaction boundaries.

---

## 20. Question
How would you measure whether Context Graph is actually delivering better financial decisions rather than just sounding plausible in chat?

### What the Interviewer Is Testing
Product + AI evaluation rigor: tying system behavior to real-world ground-truth outcomes rather than vanity metrics.

### Strong Answer
Because Context Graph already models closed-loop real-world outcomes (`real_outcome` in `PATCH /api/decisions/{id}/outcome`) and human overrides (`is_human_override` in `POST /api/decisions/review`), we can measure genuine decision quality directly from the graph rather than relying on vibes or chat ratings alone.

I would track four primary metrics:
1. **Outcome-Stratified Override Quality:** Compare adverse outcome rates (`loan_defaulted`, `fraud_confirmed`) when humans *agreed* with AI vs when humans *overrode* AI (`human_override_rate` + `override_win_rate`). If overrides consistently avoid defaults/fraud, the AI prompt/policy weights need tuning; if overrides increase defaults, reviewer guidance needs tightening.
2. **TIB Compression Fidelity (`token_reduction_pct` vs Decision Agreement):** On a labeled golden set, measure how often `beta=0.25` and `beta=0.5` produce the same tool sequence and final risk verdict as `beta=0.0` uncompressed context, verifying that token savings don't erase compliance recall.
3. **Provider & Fallback Parity:** Track `provider_fallback` rate (Gemini -> Groq), `vector_to_keyword` fallback rate, and decision consistency between primary Gemini and fallback Groq models.
4. **Operational & Audit Health:** Track P95 `/api/chat/stream` completion time, Audit PDF usage per escalated case, `tampered` integrity check rate (which should be zero outside fault-injection tests), and ZK generate/verify latency.

Because no telemetry store or baseline numbers exist in the repo yet, implementing an append-only event/metrics log plus a 50–100 case golden evaluation harness is the concrete prerequisite before claiming quality gains.

### Likely Follow-Up
Isn't `real_outcome` delayed by months for loans (`loan_repaid` vs `loan_defaulted`)—how do you measure AI quality before outcomes arrive?
How would you detect if Groq fallback silently produces lower-quality compliance explanations than Gemini?

### Strong Follow-Up Direction
For long-latency credit outcomes, pair leading proxy metrics—human reviewer override rate, senior underwriter disagreement during blind QA sampling, policy citation accuracy against `APPLIED_POLICY`, and false-positive alert rate (which resolves much faster for fraud/UPI holds)—with lagging default cohorts. To compare Gemini vs Groq, replay the golden dataset through both providers on every prompt or schema change and score structured verdict accuracy (`APPROVED`/`ESCALATED`/`REJECTED`), tool-call validity, and cited policy IDs automatically.

### Red Flags to Avoid
- Measuring success solely by "chat engagement" or number of tokens generated.
- Claiming specific baseline accuracy, default-reduction %, or TIB latency improvements that weren't measured in this repo.
