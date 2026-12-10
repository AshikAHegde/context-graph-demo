# Context Graph — Technical and Product Overview

## Project Overview

- **What the project is:** **Context Graph** is a full-stack financial Decision Intelligence prototype combining a **Next.js 14** visual workspace with a **FastAPI** backend, a **Neo4j** graph + vector database, a multi-provider LLM agent (**Google Gemini** primary with **Groq / xAI Grok** fallback), an in-memory **Topological Information Bottleneck (TIB)** subgraph compressor, a read-only **What-If & Policy Backtest Simulator**, **ReportLab** audit PDF export, and a prototype cryptographic provenance/Zero-Knowledge proof layer (`Ed25519` + SHA-256 Merkle-DAG + `coincurve` `secp256k1` Pedersen/Schnorr proofs).
- **What problem it solves:** Operational financial databases track current state (*what* a customer's balance, credit score, or risk tier is right now), but lose the causal reasoning trail explaining *why* a loan, fraud escalation, or compliance decision happened, *which* policies and historical precedents shaped it, *when* humans overrode AI recommendations, and *what happened afterward in reality*. In addition, post-hoc tampering of decision logs and cross-institution PII leakage during audit verification pose governance challenges.
- **Who it is for:** Financial risk analysts, loan/credit underwriters, fraud investigators, compliance officers, and risk engineering teams evaluating explainable AI decision pipelines.
- **Primary value proposition:** Captures an interconnected Neo4j "Event Clock" linking entities, policies, AI reasoning, human overrides, and real-world outcomes; compresses retrieved subgraphs for LLM reasoning via TIB; supports counterfactual policy/case simulation; generates regulator-style Audit Dossier PDFs; and seals decision provenance with verifiable integrity and privacy-preserving ZK range/opening proofs (`prototype, unaudited crypto`).
- **Apparent current stage:** **Early-stage functional prototype / research & academic-or-portfolio MVP** (explicitly labeled `"prototype, unaudited crypto"` in `backend/app/crypto_merkle.py` and `frontend/components/ZkProofModal.tsx`, zero user authentication/RBAC, unit-tested with mocked dependencies, no production CI/CD or hardened KMS).

---

## 1. Executive Summary

Context Graph models financial decision-making as a connected graph rather than isolated log rows. In `backend/app/context_graph_client.py` and `cypher/schema.cypher`, decisions (`:Decision`) are linked to people (`:Person`), bank accounts (`:Account`), transactions (`:Transaction`), organizations (`:Organization`), policies (`:Policy`), alerts (`:Alert`), human reviewers, and historical precedents (`:PRECEDENT_FOR`, `:CAUSED`, `:INFLUENCED`, `:APPLIED_POLICY`). When an analyst asks a natural-language question in the Next.js workspace (`/workspace`), FastAPI streams an agent loop (`POST /api/chat/stream`) that executes read/write graph tools, compresses large subgraphs using an in-memory NumPy TIB optimizer (`backend/app/context_compressor.py`), and updates both the conversational trace and an interactive 2D/3D graph canvas.

The architecture is a two-tier monolith: a **Next.js 14 / React 18 / Chakra UI v3** client communicating over HTTP JSON and Server-Sent Events (SSE) with a **FastAPI** backend, backed by **Neo4j** (AuraDB or Neo4j 5 Enterprise Docker with GDS) and external **Gemini** and **Groq/xAI** inference APIs. Supporting workflows—counterfactual What-If and policy-threshold backtesting (`backend/app/simulator.py`), A4 Audit Dossier PDF generation (`backend/app/audit_pdf.py`), and cryptographic Merkle-DAG sealing plus `secp256k1` ZK proving (`backend/app/crypto_merkle.py`, `backend/app/zk_prover.py`)—run inside the same FastAPI process.

Several consequential engineering decisions stand out in the codebase. First, cryptographic integrity is separated from mutable business state via an immutable `:DecisionSnapshot` node storing canonical integer-only JSON leaves at AI-recommendation time, while human reviews and real-world outcomes append hash-chained, Ed25519-signed `:AuditAttestation` nodes rather than altering the sealed AI core. Second, `LLMFallbackClient` normalizes tool declarations and conversation turns across Gemini's native SDK and OpenAI-compatible Groq/xAI endpoints, backed by round-robin key pools. Third, both GDS analytics (`backend/app/gds_client.py`) and vector similarity search (`backend/app/vector_client.py`) include pure-Cypher fallbacks when Neo4j GDS or Gemini embeddings are unavailable.

The project's strongest assets are its domain-coherent graph data model, rich end-to-end interactive UI, graceful LLM/database fallbacks, and unusually careful cryptographic separation between immutable snapshots, mutable entity updates, and bound ZK commitments. Its largest production gaps are the complete absence of authentication and authorization, single-process synchronous Neo4j usage inside some async handlers, local filesystem private-key storage (`backend/.keys/`), zero integration/end-to-end or frontend tests, and the unaudited status of its custom `secp256k1` ZK protocol.

---

## 2. Problem Statement

- **Underlying business problem:** Automated and AI-assisted financial workflows (credit underwriting, fraud holds, AML/FEMA compliance escalations) create an auditability gap. Core banking ledgers and OLTP tables record the *State Clock* (current status = `approved`, current balance, current CIBIL/credit score), whereas auditors, risk committees, and regulators ask *Event Clock* questions: What risk score did the model see *at decision time*? Which policy version applied? Which prior defaults or successful repayments were cited as precedents? Did a human analyst override the recommendation, and did the borrower subsequently default? Furthermore, proving across institutions that a precedent satisfied a risk threshold (`risk_score <= 0.40`) without exposing customer PII—and proving the decision log was not altered retroactively—is difficult with standard mutable database logs.
- **Why it matters:** Without frozen decision snapshots and causal lineage, post-hoc model audits become unreliable because underlying customer profiles and policy descriptions mutate over time. Meanwhile, sending entire unfiltered multi-hop neighborhood graphs to an LLM bloats prompt tokens and risks exceeding context limits or distracting reasoning.
- **How users solve this without Context Graph:** Teams typically stitch together relational audit tables, JSON application logs, BI dashboards, separate policy wikis/PDFs, manual spreadsheet backtests, and ad-hoc SQL queries, accepting that historical context reconstructions are approximate and unsealed.
- **Friction removed by this project:** Unifies entity lookup, causal/precedent traversal, token-budgeted graph compression, human override capture, real-world outcome feedback, counterfactual threshold simulation, PDF audit packaging, and cryptographic/ZK verification in one workspace.
- **User assumptions (from code/scripts):** Assumes users operate over an Indian INR banking/compliance schema (`Person`, `Account`, `Transaction`, `Policy`, `Decision`, `Alert` seeded by `backend/scripts/generate_indian_data.py`), inspect single-tenant demo/internal data without per-user login, and supply valid Neo4j and Gemini (and optionally Groq/xAI) credentials via `.env`.

---

## 3. Target Users and Use Cases

### Primary Users (Verified from UI & API workflows)
- **Risk Analysts / Credit Underwriters:** Investigate customer creditworthiness, transaction anomalies, and historical precedents in `/workspace`, inspect `Decision Trace`, submit human approvals/rejections/overrides (`POST /api/decisions/review`), and test borrower parameter changes in the `What-If Explorer`.
- **Fraud & AML Compliance Officers:** Query late-night UPI bursts, structuring patterns, or FEMA alerts via chat or `GET /api/analytics/fraud-patterns`, escalate cases, record confirmed fraud vs false-positive outcomes (`PATCH /api/decisions/{decision_id}/outcome`), and export regulator-style Audit Dossier PDFs.

### Secondary Users (Strongly Inferred from Cryptographic & Policy Features)
- **External / Cross-Institution Auditors & Verifiers:** Verify decision seal integrity (`GET /api/decisions/{decision_id}/verify`), fetch the institution's public key (`GET /api/crypto/public-key`), request zero-knowledge threshold/opening proofs with a verifier nonce (`POST /api/decisions/{decision_id}/zk-proof`), and validate proofs offline (`POST /api/zk/verify`) without viewing raw PII.
- **Risk Policy Managers:** Run system-wide counterfactual policy threshold simulations (`POST /api/simulate/policy-backtest`) to measure how tighter/looser rules would flip historical `APPROVED`, `ESCALATED`, or `REJECTED` cases.

### Admin / Operational Users (Verified from CLI Scripts & Endpoints)
- **Platform Engineers / Demo Operators:** Seed INR or USD sample datasets (`backend/scripts/generate_indian_data.py`, `generate_sample_data.py`, `seed_ashik_data.py`), backfill legacy cryptographic seals (`POST /api/decisions/backfill-seals`), batch-generate embeddings (`POST /api/embeddings/batch-update`), and run TIB benchmarks (`backend/scripts/benchmark_tib.py`).

### Less Obvious Use Cases Visible in Code
- **TIB Prompt-Budget Ablation & Benchmarking:** `POST /api/tib/compress-preview` and `backend/scripts/benchmark_tib.py` expose the graph compression solver independently of chat for comparing `beta` compression trade-offs (`[0.0, 0.25, 0.50, 1.00]`).
- **Live Chat Audit Export Without Pre-Persisted Decision:** `POST /api/audit-pdf/export` accepts a `live_evaluation` payload so analysts can generate an Audit Dossier PDF directly from an in-flight chat case analysis before or alongside graph persistence.

---

## 4. Core User Journey

The primary verified end-to-end journey moves from the landing page (`/`) into the interactive workspace (`/workspace`), runs a natural-language investigation with live graph visualization, records a human decision/outcome, and verifies cryptographic/PDF audit artifacts.

1. **Entry & Workspace Boot:** The user opens `/` (`LandingPage.tsx`), clicks into `/workspace` (`WorkspaceView.tsx` loads `GET /health`, `GET /api/decisions`, `GET /api/graph`), and sees a two-column layout: **AI Assistant** on the left and **Decision Trace** on the right, with a header control to open the glassmorphic **Context Graph Overlay** (`ContextGraphOverlay.tsx`).
2. **Natural-Language Query & Streaming Agent Execution:** The user selects a TIB preset (`Full` `beta=0`, `Balanced` `beta=0.25`, `Compact` `beta=0.5`, or `Minimal` `beta=1.0`) in `ChatInterface.tsx` and submits a prompt (e.g., evaluating a loan or UPI transfer). `frontend/lib/api.ts` opens a `fetch` SSE stream to `POST /api/chat/stream`.
3. **LLM Tool Calling, Fallback & TIB Compression:** `ContextGraphAgent.query_stream` (`backend/app/agent.py`) emits `agent_context`, calls `LLMFallbackClient` (Gemini `gemini-2.5-flash` primary across rotating keys, falling back to Groq/xAI on failure with a `provider_fallback` event), executes requested tools from the 13 declared tools via `asyncio.to_thread` against Neo4j, runs `TopologicalInformationBottleneck` when graph nodes are returned (`tib_telemetry`), and streams markdown `text`, `review_context`, `simulation_context`, and `done` events.
4. **Graph & Decision Trace Synchronization:** `WorkspaceView.tsx` updates the graph canvas (`ContextGraphView.tsx` 2D `@neo4j-nvl/react` or `Graph3DView.tsx` 3D React Three Fiber) using entities extracted from tool results, highlighting pruned vs kept TIB nodes if enabled.
5. **Decision Recording & Cryptographic Sealing:** When `record_decision` (or `POST /api/decisions`) executes, `ContextGraphClient.record_decision` (`backend/app/context_graph_client.py`) embeds the reasoning (`VectorClient`), gathers `G_context` leaves, generates `secp256k1` Pedersen commitments for `risk_score_bps`, `confidence_bps`, and `credit_score` (`zk_prover.py`), computes `H_node` + Ed25519 signature (`crypto_merkle.py`), and persists `:Decision`, `:DecisionSnapshot`, and `:ZkWitness` (plus an initial `:AuditAttestation` if already reviewed).
6. **Human Review, Outcome Update & Audit Verification:** From the inline review card or `DecisionTracePanel.tsx`, the analyst submits a review (`POST /api/decisions/review`) or real-world outcome (`PATCH /api/decisions/{id}/outcome`), appending a hash-chained signed `:AuditAttestation`. The user can then verify integrity (`GET /api/decisions/{id}/verify`), generate/verify a ZK proof (`ZkProofModal.tsx`), launch `SimulatorDrawer.tsx`, or export a ReportLab PDF (`POST /api/decisions/{id}/audit-pdf`).

```mermaid
sequenceDiagram
    participant User
    participant NextUI as "Next.js Workspace (Chat & Trace)"
    participant API as "FastAPI (/api/chat/stream & REST)"
    participant Agent as "ContextGraphAgent + LLMFallbackClient"
    participant TIB as "TIB Compressor (NumPy)"
    participant Crypto as "crypto_merkle + zk_prover"
    participant Neo4j as "Neo4j AuraDB / Local"

    User->>NextUI: "Submit query + choose TIB beta"
    NextUI->>API: "POST /api/chat/stream (SSE)"
    API->>Agent: "query_stream(message, history, tib_beta)"
    Agent-->>NextUI: "SSE: agent_context"
    Agent->>Agent: "Call Gemini pool (or fallback to Groq/xAI)"
    Agent->>Neo4j: "Execute tools via asyncio.to_thread (Cypher / Vector)"
    Neo4j-->>Agent: "Subgraph nodes, edges, precedents, policies"
    Agent->>TIB: "compress_subgraph(nodes, rels, query, beta)"
    TIB-->>Agent: "Pruned prompt context + tib_telemetry"
    Agent-->>NextUI: "SSE: tib_telemetry, tool_result, text, review_context, done"
    User->>NextUI: "Submit Human Review / Approve"
    NextUI->>API: "POST /api/decisions/review"
    API->>Crypto: "Create hash-chained Ed25519 :AuditAttestation"
    API->>Neo4j: "Update :Decision & append :AuditAttestation"
    User->>NextUI: "Verify Integrity / Generate ZK Proof"
    NextUI->>API: "GET /verify or POST /zk-proof"
    API->>Crypto: "Recompute H_node from :DecisionSnapshot & prove from :ZkWitness"
    Crypto-->>NextUI: "Tamper status + secp256k1 proof verification"
```

---

## 5. Feature Breakdown

| Feature | Status | Description & Implementation | Constraints & Limitations |
|---|---|---|---|
| **AI Decision Assistant & SSE Streaming** | **Fully Implemented** | Multi-turn Gemini tool-calling agent with 13 Neo4j/simulator tools, SSE keepalive pings, markdown rendering, and inline Human Review / Simulation cards (`agent.py`, `ChatInterface.tsx`). | In-memory history passed from client on every request; `AgentSession` / `Message` schema exists in `cypher/schema.cypher` but `agent.py` does not persist chat sessions to Neo4j. |
| **Multi-Key Gemini + Groq/xAI Failover** | **Fully Implemented** | Thread-safe `GeminiKeyPool` round-robin rotation plus automatic conversion of Gemini tool schemas/histories to OpenAI-compatible `GrokKeyPool` (`llm_fallback.py`, `gemini_pool.py`). | Embeddings (`vector_client.py`) depend strictly on Gemini; if Gemini is down, vector similarity degrades to Cypher keyword fallback rather than Groq embeddings. |
| **Topological Information Bottleneck (TIB)** | **Fully Implemented** | In-memory NumPy greedy/connectivity-preserving subgraph compressor maximizing query mutual information proxy minus `beta * token_cost` (`context_compressor.py`, `benchmark_tib.py`). | Heuristic embeddings (label priors + query-token/character TF-IDF overlap) rather than learned GNN/cross-encoder weights; benchmark results are only reproducible locally, not stored as CI artifacts. |
| **2D NVL & 3D WebGL Context Graph Overlay** | **Fully Implemented** | Glassmorphic modal/overlay rendering Neo4j subgraphs in 2D (`@neo4j-nvl/react`) and 3D (`Graph3DView.tsx`), supporting node click expansion, TIB pruned-node dimming, and What-If ghost simulation overlays. | Filters out internal crypto nodes (`DecisionSnapshot`, `ZkWitness`, `AuditAttestation`) from visualization; large graphs render synchronously on the browser main thread. |
| **Closed-Loop Human Review & Outcomes** | **Fully Implemented** | Captures human approvals/overrides/rationales and post-hoc outcomes (`loan_repaid`, `loan_defaulted`, `fraud_confirmed`, `false_positive`) and boosts/penalizes future precedent matching (`DecisionTracePanel.tsx`, `vector_client.py`). | Reviewer name/role is free-text without authenticated user identity. |
| **Shadow What-If & Policy Backtest Simulator** | **Fully Implemented** | Strict read-only counterfactual engine recomputing rules across INR thresholds, credit score, DTI, risk score, and alerts, plus tipping-point search and optional AI narrative (`simulator.py`, `SimulatorDrawer.tsx`). | Policy rules rely on JSON parsing (`threshold_rules`) plus regex extraction from English policy descriptions; `PolicyBacktest` loops synchronously over stored decisions in Python. |
| **Regulator-Ready Audit Dossier PDF** | **Fully Implemented** | Builds structured A4 PDFs with ReportLab embedding entity summaries, policy citations, causal links, crypto seal metadata, SHA-256 report checksum, and optional captured 2D graph PNG (`audit_pdf.py`). | Runs CPU-bound ReportLab PDF generation on `asyncio.to_thread`; relies on client canvas capture (`html2canvas` fallback or canvas snapshot) for embedded graph PNGs, falling back to a vector diagram. |
| **Graph Data Science (GDS) & Hybrid Vector Search** | **Partially Implemented (Fallback-Dependent)** | Calls Neo4j GDS FastRP, Louvain communities, PageRank, and Node Similarity (`gds_client.py`) and Neo4j vector indexes (`vector_client.py`). | Observed AuraDB limitation (`GraphDataScience` versionless/missing plugin error) forces automatic fallback to pure Cypher topology queries; `GDS` projections only run when GDS Enterprise plugin is present. |
| **Merkle-DAG Sealing & `secp256k1` ZK Proofs** | **Prototype / Experimental (`unaudited crypto`)** | Seals immutable `:DecisionSnapshot` + `zk_commitments` leaf via SHA-256 Merkle tree + Ed25519; proves thresholds/openings in ZK over `coincurve` `secp256k1` (`crypto_merkle.py`, `zk_prover.py`, `ZkProofModal.tsx`). | Explicitly marked `"prototype, unaudited crypto"`; custom Schnorr/16-bit CDS bit-decomposition range proof not audited by cryptographers; Ed25519 & Fernet keys stored as local files in `backend/.keys/`; pre-seal records rely on `backfill-seals` (`legacy-sealed`). |
| **Authentication, RBAC & Persistent Chat Sessions** | **Planned / Absent (Schema Partial)** | `cypher/schema.cypher` defines `AgentSession` and `Message` indexes, and UI accepts `reviewed_by`, but no auth middleware, login, token validation, or session persistence endpoints exist. | All 45 HTTP endpoints are unauthenticated. |

---

## 6. Technology Stack

| Layer | Technology | Where It Is Used | Why It Fits | Trade-Offs |
|---|---|---|---|---|
| **Frontend** | Next.js 14 (`^14.2.0`), React 18, TypeScript 5 | `frontend/app/`, `frontend/components/`, `frontend/lib/api.ts` | App Router cleanly separates landing page (`/`) from `/workspace`, and supports dynamic non-SSR loading of WebGL/canvas libraries. | Purely client-side API fetching after page hydration; no SSR data preloading or frontend automated tests. |
| **UI System** | Chakra UI `^3.0.0`, `next-themes`, `react-icons` | `frontend/components/*`, `frontend/app/layout.tsx` | Provides accessible drawers, tabs, accordions, badges, and dark/light theming primitives quickly. | Chakra v3 adoption brings breaking API differences vs v2 and mixes custom glassmorphic CSS classes (`globals.css`) with Chakra tokens. |
| **Graph Visualization** | `@neo4j-nvl/react`, `@react-three/fiber`, `drei`, `three` | `ContextGraphView.tsx`, `Graph3DView.tsx` | NVL handles Neo4j property-graph styling/interactions; R3F provides interactive 3D graph inspection without a separate engine. | Shipping two visualization engines increases bundle weight and requires custom dynamic `ssr: false` guards. |
| **Backend API** | Python `>=3.10`, FastAPI, Uvicorn, Pydantic v2 | `backend/app/main.py`, `backend/app/models/*` | Fast Pydantic schema validation, async SSE streaming, and OpenAPI docs out of the box. | Several `async def` endpoints invoke synchronous Neo4j/simulator methods directly on the event loop instead of `asyncio.to_thread`. |
| **Graph & Vector Database** | Neo4j (`neo4j` driver `>=5.15.0`, `graphdatascience`, `neo4j:5.26.0-enterprise` Docker / AuraDB) | `context_graph_client.py`, `vector_client.py`, `gds_client.py`, `cypher/` | Stores multi-hop causal links, vector indexes (`768d` + `128d` FastRP), and cryptographic nodes in one unified store. | Three separate Neo4j drivers are instantiated across client singletons; Cypher queries are hand-maintained strings; AuraDB tier may lack GDS plugins. |
| **AI / LLM & Embeddings** | `google-genai` (`gemini-2.5-flash`, `gemini-embedding-001` at `768d`), Groq/xAI via `httpx` | `gemini_pool.py`, `llm_fallback.py`, `agent.py`, `vector_client.py` | Native tool calling + `768d` embeddings from Gemini with OpenAI-compatible HTTP failover (`openai/gpt-oss-120b` on Groq or `grok-3-mini` on xAI). | Tool schema translation between Gemini `FunctionDeclaration` and OpenAI JSON schemas can introduce subtle provider behavior differences; embeddings do not fail over to Groq. |
| **TIB Optimization** | `numpy` | `backend/app/context_compressor.py` | Fast vectorized cosine/Jaccard heuristics and greedy submodular graph pruning with sub-millisecond/few-millisecond overhead. | Heuristic approximation (no learned neural scorer); quality depends on tuned priors and `beta`. |
| **Cryptography & ZK** | `cryptography` (Ed25519, Fernet), `coincurve` (`secp256k1`) | `crypto_merkle.py`, `zk_prover.py` | `coincurve` exposes fast `libsecp256k1` EC point addition and scalar multiplication lacking in `cryptography`. | Custom bit-decomposition ZK protocol is explicitly unaudited prototype crypto; local `.keys/` files break multi-replica deployments. |
| **PDF Generation** | `reportlab`, `pillow` | `backend/app/audit_pdf.py` | Programmatic deterministic A4 dossier formatting with tables, headers, and PNG canvas embedding without headless browser dependencies. | Imperative layout code (~1,587 lines) is harder to maintain than HTML/CSS templates and blocks a worker thread during rendering. |
| **Testing & Tooling** | Python `unittest` (runnable via `pytest` or `python -m unittest`), `ruff`, `black`, `Makefile` | `backend/tests/`, `backend/pyproject.toml`, `Makefile` | Lightweight mocked unit tests validate failover, TIB, and Merkle/ZK math without live Neo4j/LLM calls. | Zero live Neo4j integration tests, zero SSE API contract tests, zero frontend Jest/Playwright tests; `Makefile` assumes Unix/WSL paths on a Windows codebase. |

---

## 7. High-Level Architecture

The system follows a **modular monolith** architecture split between a single-page Next.js frontend and a single FastAPI backend service that hosts all domain engines as Python module singletons (`context_graph_client`, `vector_client`, `gds_client`, `llm_client`, `context_compressor`, `simulator`, `audit_pdf`).

- **Client / Frontend (`frontend/`):** Renders `/` landing experience (`LandingPage.tsx`) and `/workspace` (`WorkspaceView.tsx`, with `/dashboard` redirecting to `/workspace`). Holds ephemeral chat history, TIB preset state, selected decision, simulation overlay state, and modal/drawer state in React hooks, calling FastAPI via `axios` and `fetch` (`frontend/lib/api.ts`).
- **Backend / API (`backend/app/main.py`):** Exposes 45 REST/SSE endpoints, validates payloads via Pydantic, orchestrates FastAPI `lifespan` startup/shutdown (calls `ensure_indexes()` on startup and closes the 3 Neo4j drivers on shutdown), and enables CORS for `localhost:3000`, `localhost:3001`, and `https://context-graph.vercel.app`.
- **AI & Agent Layer (`agent.py`, `llm_fallback.py`, `gemini_pool.py`, `context_compressor.py`):** Runs a stateless per-request tool-use loop (up to multi-turn tool rounds), compresses graph tool outputs using `TopologicalInformationBottleneck` before feeding context back to the model, and routes calls across `GeminiKeyPool` -> `GrokKeyPool`.
- **Business Logic & Governance (`context_graph_client.py`, `simulator.py`, `audit_pdf.py`, `crypto_merkle.py`, `zk_prover.py`):** Manages Neo4j reads/writes, counterfactual policy/case rules (`simulator.py`), deterministic SHA-256 + Ed25519 + Merkle-DAG sealing, encrypted witness storage, `secp256k1` ZK proving/verification, and PDF dossier rendering.
- **Database & Storage:** **Neo4j** stores all entities, relationships, vector embeddings, `:DecisionSnapshot`, `:ZkWitness`, and `:AuditAttestation` nodes. **Local filesystem** (`backend/.keys/institution.key`, `institution.pub`, `witness.fernet`) stores persistent institution signing and witness-encryption keys (auto-generated on first use if env overrides are not set).
- **Background Processing & Queues:** **None.** There are no Celery/RQ/Redis workers or message brokers; streaming requests use an in-process `asyncio.Queue` with `asyncio.to_thread` offloading for blocking tool calls inside `agent.py` and PDF rendering in `main.py`.
- **Monitoring & Deployment:** Console logging (`logging.INFO`), `GET /health` checking Neo4j/Gemini/Grok connectivity, `@vercel/analytics` in `frontend/app/layout.tsx`, and `docker-compose.yml` for local Neo4j Enterprise + GDS. No CI/CD pipeline or APM instrumentation is present.

```mermaid
flowchart LR
    User(["Risk Analyst / Auditor"]) --> Next["Next.js 14 Frontend (/ & /workspace)"]
    Next -->|"HTTP JSON & SSE (/api/*)"| FastAPI["FastAPI Application (main.py)"]

    subgraph Backend["FastAPI Modular Monolith (backend/app)"]
        Agent["ContextGraphAgent (agent.py)"]
        LLM["LLMFallbackClient + Key Pools"]
        TIB["TIB Compressor (NumPy)"]
        GraphClient["ContextGraphClient"]
        VectorGDS["VectorClient & GDSClient"]
        Sim["Read-Only Simulator"]
        PDF["ReportLab Audit PDF"]
        Crypto["crypto_merkle & zk_prover (coincurve)"]
    end

    FastAPI --> Agent
    FastAPI --> GraphClient
    FastAPI --> VectorGDS
    FastAPI --> Sim
    FastAPI --> PDF
    Agent --> LLM
    Agent --> TIB
    Agent --> GraphClient
    Agent --> VectorGDS
    Agent --> Sim
    GraphClient --> Crypto

    LLM -->|"Primary HTTPS"| Gemini["Google Gemini API"]
    LLM -->|"Fallback HTTPS"| Groq["Groq / xAI Grok API"]
    VectorGDS -->|"768d Embeddings"| Gemini
    GraphClient -->|"Bolt TLS"| Neo4j[("Neo4j AuraDB / 5.26 Enterprise")]
    VectorGDS -->|"Vector & GDS Cypher"| Neo4j
    Crypto -->|"Ed25519 & Fernet Keys"| LocalKeys[("backend/.keys/")]
```

---

## 8. Module and Folder Map

A new engineer should start by reading `backend/app/main.py` (all routes), `backend/app/context_graph_client.py` (graph persistence & sealing), `backend/app/agent.py` (LLM tool loop & TIB hook), and `frontend/lib/api.ts` + `frontend/components/WorkspaceView.tsx` (client API contract and workspace state).

| Path | Responsibility | Important Notes |
|---|---|---|
| `backend/app/main.py` | FastAPI entrypoint, `lifespan`, CORS, all 45 REST + SSE endpoints | No auth middleware; mixes `asyncio.to_thread` with some direct sync client calls. |
| `backend/app/config.py` | Loads `.env` config (`Neo4jConfig`, `GeminiConfig`, `GrokConfig`, `AppConfig`) | Auto-detects Groq vs xAI Grok via `GROQ_API_KEY` or `gsk_` prefix. |
| `backend/app/agent.py` | 13 tool declarations, `ContextGraphAgent` (`query` & `query_stream`), SSE event orchestration | Captures `LLMVersion`, `PromptHash`, and `G_context` provenance during `record_decision`. |
| `backend/app/gemini_pool.py` | Round-robin multi-key pool for Gemini chat & `embed_content` | Handles comma-separated/numbered env keys (`GOOGLE_API_KEY*`). |
| `backend/app/llm_fallback.py` | `GrokKeyPool` + `LLMFallbackClient` cross-provider failover & message/tool translation | Bridges Gemini SDK format and OpenAI `/chat/completions` JSON schema. |
| `backend/app/context_compressor.py` | Topological Information Bottleneck (`TopologicalInformationBottleneck`) subgraph pruning | Pure in-memory NumPy optimization with bridge-edge connectivity restoration. |
| `backend/app/context_graph_client.py` | Core Neo4j CRUD, causal/precedent queries, sealing, attestations, ZK proof retrieval | Instantiates sync `GraphDatabase.driver`; hides crypto nodes from visual graph queries. |
| `backend/app/crypto_merkle.py` | Integer canonical JSON, domain-separated SHA-256 Merkle-DAG, Ed25519 signing, Fernet witness crypto | Auto-generates local keys in `backend/.keys/`; explicitly warns `prototype, unaudited crypto`. |
| `backend/app/zk_prover.py` | `coincurve` `secp256k1` Pedersen commitments, hash-to-curve `H`, Schnorr & 16-bit range proofs | Verifies commitment points match sealed `zk_commitments` leaf and verifier nonce. |
| `backend/app/vector_client.py` | Gemini `768d` embedding + Neo4j vector search + outcome-weighted scoring + keyword fallback | Falls back to Cypher `CONTAINS` matching if Gemini embeddings error out. |
| `backend/app/gds_client.py` | Neo4j GDS algorithms (FastRP, Louvain, PageRank, Node Similarity, fraud patterns) | Degrades cleanly to native Cypher approximations when GDS plugin is unavailable. |
| `backend/app/simulator.py` | Read-only counterfactual What-If, tipping-point search, and policy backtesting | Guaranteed read-only; parses policy rules from JSON + English text heuristics. |
| `backend/app/audit_pdf.py` | Builds audit dossiers and renders A4 ReportLab PDFs with SHA-256 & optional graph PNG | Handles both persisted Neo4j decisions and transient `live_evaluation` chat results. |
| `backend/app/models/` | Pydantic schemas (`api.py`, `decisions.py`, `entities.py`) | `decisions.py` predates newer Merkle/ZK properties returned dynamically by Cypher. |
| `backend/scripts/` | INR & USD data seeders (`generate_indian_data.py`, `generate_sample_data.py`, `seed_ashik_data.py`) and `benchmark_tib.py` | Used for local setup, reproducible evaluation, and demo seeding. |
| `backend/tests/` | Mocked unit tests (`test_llm_fallback.py`, `test_merkle_zkp.py`, `test_tib_compressor.py`) | 19 unit tests observed; runnable with `python -m unittest`. |
| `cypher/` | Neo4j constraints, vector indexes (`schema.cypher`), and GDS scripts (`gds_projections.cypher`) | Executed manually or mirrored by `ContextGraphClient.ensure_indexes()`. |
| `frontend/app/` | Next.js App Router pages (`/`, `/workspace`, `/dashboard` redirect) and global layout/CSS | `/` renders `LandingPage`; `/workspace` renders full workspace. |
| `frontend/components/` | UI modules (`WorkspaceView`, `ChatInterface`, `DecisionTracePanel`, `ContextGraphOverlay`, `ContextGraphView`, `Graph3DView`, `SimulatorDrawer`, `ZkProofModal`, `SchemaDrawer`, `LandingPage`) | Separates glassmorphic overlay graphs, trace inspection, simulation drawer, and ZK verification UX. |
| `frontend/lib/` | Typed API client + SSE parser (`api.ts`) and canvas-to-PDF capture helpers (`auditExport.ts`) | Maps backend responses directly; includes static TypeScript interfaces. |
| `docker-compose.yml` & `Makefile` | Neo4j 5.26 Enterprise container config & Unix dev shortcuts; `restart-backend.bat` for Windows | `Makefile` commands fail on native Windows PowerShell; `.bat` fills that gap locally. |

---

## 9. Data Model

The domain model is a labeled property graph in Neo4j spanning financial entities, operational decision traces, vector/structural embeddings, and cryptographic audit structures (`cypher/schema.cypher`, `backend/app/context_graph_client.py`, `backend/app/models/decisions.py`).

### Important Entities & Ownership Rules
- **Core Business Entities:** `Person` (`id`, `name`, `credit_score`, `risk_score`, `city`, `occupation`), `Account` (`id`, `account_number`, `account_type`, `bank_name`, `balance`), `Transaction` (`id`, `amount`, `transaction_type`, `timestamp`), `Organization`, `Employee`, `Alert`, `SupportTicket`. Relationships connect people to accounts (`OWNS`), transactions (`FROM_ACCOUNT`, `TO_ACCOUNT`), and alerts/tickets.
- **Policy & Governance Entities:** `Policy` (`id`, `name`, `category`, `description`, `threshold_rules`), `Exception`, `Escalation`. Policies are referenced by decisions via `APPLIED_POLICY`.
- **Decision Event-Clock Entities:** `Decision` captures each AI or human judgment (`id`, `decision_type`, `category`, `reasoning`, `reasoning_summary`, `plain_summary`, `confidence_score`, `risk_factors`, `status`, `human_decision`, `is_human_override`, `reviewed_by`, `review_rationale`, `real_outcome`, `outcome_recorded_at`, `reasoning_embedding` [`768d`], `fastrp_embedding` [`128d`], plus seal fields `root_hash`, `merkle_root`, `state_hash`, `policy_hash`, `prompt_hash`, `llm_version`, `seal_nonce`, `signature`, `seal_status`). Links connect decisions to subjects (`ABOUT`), policies (`APPLIED_POLICY`), causal links (`CAUSED`, `INFLUENCED`), and precedents (`PRECEDENT_FOR`).
- **Cryptographic Provenance Entities (Internal — filtered out of standard graph UI):**
  - `:DecisionSnapshot`: Linked via `(:Decision)-[:HAS_SNAPSHOT]->(:DecisionSnapshot)`. Stores the frozen canonical JSON array of `G_context` leaves (`leaves_json`, `leaf_hashes_json`, `state_snapshot_json`, `sealed_commitments_json`, `created_at`) computed at AI decision time so subsequent legitimate updates to live `:Person` or `:Policy` nodes do not invalidate old seals.
  - `:ZkWitness`: Linked via `(:Decision)-[:HAS_WITNESS]->(:ZkWitness)`. Stores Fernet-encrypted `secp256k1` blinding factors (`encrypted_witness`) and original integer secrets (`risk_score_bps`, `confidence_bps`, `credit_score`) bound to the Pedersen commitments sealed inside `:DecisionSnapshot`.
  - `:AuditAttestation`: Linked via `(:Decision)-[:HAS_ATTESTATION]->(:AuditAttestation)` and chained via `[:PREV_ATTESTATION]`. Captures mutable post-decision lifecycle events (`HUMAN_REVIEW`, `OUTCOME_RECORDED`, `LEGACY_BACKFILL`) with `attestation_hash`, `prev_hash`, `signature`, and `actor`.

### State Transitions & Data Lifecycle
- **Decision Status (`status`):** Starts as `pending` (or `executed` when recorded/auto-applied), moves to `approved` or `rejected` (or escalated) via `POST /api/decisions/review`, which updates `human_decision`, `is_human_override`, `reviewed_by`, and appends a `:AuditAttestation`.
- **Real-World Outcome (`real_outcome`):** Set via `PATCH /api/decisions/{id}/outcome` (e.g., `loan_repaid`, `loan_defaulted`, `fraud_confirmed`, `compliant`, `false_positive`), appending another signed `:AuditAttestation` and influencing future `VectorClient` precedent scoring.
- **Seal Status (`seal_status`):** New decisions receive `sealed` immediately upon creation; historical decisions created before Merkle/ZK deployment receive `legacy-sealed` via `POST /api/decisions/backfill-seals`.
- **Deletion / Archival Behavior:** No soft-delete, retention policy, or HTTP `DELETE` endpoints exist in `main.py` or `context_graph_client.py`; historical records accumulate monotonically (`DETACH DELETE` is only present in seeding scripts when resetting test data).

```mermaid
erDiagram
    PERSON ||--o{ ACCOUNT : "OWNS"
    ACCOUNT ||--o{ TRANSACTION : "FROM_ACCOUNT / TO_ACCOUNT"
    PERSON ||--o{ ALERT : "HAS_ALERT / TRIGGERED"
    DECISION }o--|| PERSON : "ABOUT"
    DECISION }o--o{ POLICY : "APPLIED_POLICY"
    DECISION ||--o{ DECISION : "CAUSED / INFLUENCED / PRECEDENT_FOR"
    DECISION ||--|| DECISION_SNAPSHOT : "HAS_SNAPSHOT (Frozen G_context)"
    DECISION ||--|| ZK_WITNESS : "HAS_WITNESS (Encrypted Blinding)"
    DECISION ||--o{ AUDIT_ATTESTATION : "HAS_ATTESTATION"
    AUDIT_ATTESTATION ||--o| AUDIT_ATTESTATION : "PREV_ATTESTATION (Hash Chain)"
```

---

## 10. API and Interface Design

FastAPI exposes **45 endpoints** in `backend/app/main.py` grouped across 8 functional areas (plus SSE streaming):

- **Health & Agent Chat:** `GET /health`, `POST /api/chat`, `POST /api/chat/stream` (SSE emitting `agent_context`, `provider_fallback`, `tool_use`, `tib_telemetry`, `tool_result`, `text`, `review_context`, `simulation_context`, `done`, `ping`, `error`).
- **Customers & Policies:** `GET /api/customers/search`, `GET /api/customers/{customer_id}`, `GET /api/customers/{customer_id}/decisions`, `GET /api/policies`, `GET /api/policies/{policy_id}`.
- **Decisions & Closed-Loop Governance:** `GET /api/decisions`, `POST /api/decisions`, `GET /api/decisions/{decision_id}`, `POST /api/decisions/review`, `PATCH /api/decisions/{decision_id}/outcome`, `GET /api/decisions/{decision_id}/similar`, `GET /api/decisions/{decision_id}/causal-chain`, `GET /api/decisions/search/precedents`.
- **Cryptographic Verification & ZK:** `GET /api/decisions/{decision_id}/verify`, `POST /api/decisions/{decision_id}/zk-proof`, `POST /api/zk/verify`, `GET /api/crypto/public-key`, `POST /api/decisions/backfill-seals`.
- **Graph Navigation & Schema:** `GET /api/graph`, `GET /api/graph/statistics`, `GET /api/graph/expand/{node_id}`, `POST /api/graph/relationships`, `GET /api/graph/schema`.
- **GDS Analytics & Hybrid Search:** `POST /api/analytics/fastrp`, `GET /api/analytics/communities`, `GET /api/analytics/influence`, `GET /api/analytics/fraud-patterns`, `GET /api/analytics/entity-resolution`, `GET /api/analytics/projections`, `GET /api/search/decisions`, `GET /api/search/policies`, `POST /api/embeddings/batch-update`.
- **Simulator, Audit PDF & TIB:** `GET /api/simulate/case/{decision_id}/context`, `POST /api/simulate/what-if`, `POST /api/simulate/tipping-point`, `GET /api/simulate/policies`, `POST /api/simulate/policy-backtest`, `POST /api/simulate/policy-backtest/explain`, `GET /api/decisions/{decision_id}/audit-pdf`, `POST /api/decisions/{decision_id}/audit-pdf`, `POST /api/audit-pdf/export`, `POST /api/tib/compress-preview`.

**Contract Characteristics:**
- **Authentication:** None on any endpoint.
- **Validation & Response Shape:** Request payloads use Pydantic v2 models (`backend/app/models/api.py`, `decisions.py`, plus inline request models in `main.py`), returning JSON dicts/models, `StreamingResponse` (`text/event-stream`) for `/api/chat/stream`, and binary `application/pdf` with `X-Audit-SHA256` / `X-Audit-Report-Id` headers for PDF downloads.
- **Error Handling:** Uses `HTTPException` (`400`, `404`, `500`), often surfacing raw `str(e)` details while logging full stack traces server-side.
- **Versioning, Idempotency & Rate Limiting:** No URL/header API versioning (`/api/v1/...`), no idempotency keys (`POST /api/decisions` generates a fresh UUID per call, while `backfill-seals` skips already sealed nodes), and no rate limiting middleware.

---

## 11. Authentication and Authorization

- **Identity & Sessions:** **Not implemented.** Neither the FastAPI backend (`backend/app/main.py`) nor the Next.js frontend implements login, JWT/OAuth tokens, cookies, API-key gates, or server-side user sessions (`session_id` in `ChatRequest` is only a client-generated or random UUID correlation string).
- **Permissions & Roles:** **Not implemented.** The `reviewed_by` and role metadata accepted by `POST /api/decisions/review` are arbitrary strings supplied in the HTTP body and recorded into Neo4j and `:AuditAttestation`.
- **Protected Resources & Cryptographic Signing Boundary:** All endpoints—including `POST /api/decisions/backfill-seals`, `POST /api/decisions/review`, `PATCH /api/decisions/{id}/outcome`, and `POST /api/decisions/{id}/zk-proof` (which decrypts witness secrets to prove threshold satisfaction)—are publicly callable by anyone who can reach the backend port. Machine-level trust rests solely on the server's Ed25519 private key in `backend/.keys/institution.key`.
- **Missing Production Safeguards:** Requires SSO/OIDC or JWT authentication, RBAC separating read analysts, review approvers, admins, and external ZK verifiers, verified actor attribution from signed claims into `:AuditAttestation`, and authorization checks before exposing PII or decrypting `:ZkWitness`.

---

## 12. Important Engineering Decisions

### 1. Neo4j Property Graph + Direct Parameterized Cypher Instead of Relational SQL + ORM
- **Decision:** Store entities, decisions, vector embeddings, and cryptographic provenance directly in Neo4j via parameterized Cypher strings rather than PostgreSQL + SQLAlchemy.
- **Evidence:** `backend/app/context_graph_client.py`, `backend/app/vector_client.py`, `cypher/schema.cypher`.
- **Likely Reason:** Multi-hop causal chains (`CAUSED`, `PRECEDENT_FOR`, fraud rings) and vector + graph traversals map naturally to Cypher without expensive recursive SQL `JOIN`s.
- **Benefit:** Expressive multi-hop precedent queries and native vector/GDS integration in one database.
- **Cost:** Three hand-written Cypher client modules without schema migrations or query-level static type checking; `neo4j` enterprise GDS features require specific Aura/Enterprise tiers.
- **Alternative:** PostgreSQL with `pgvector` and recursive CTEs for lineage, or SQLite/Postgres + an explicit event log.
- **When to Reconsider:** If strict ACID multi-service financial accounting tables dominate over >3-hop graph traversals, or if enterprise ops teams standardize solely on managed Postgres.

### 2. Frozen `:DecisionSnapshot` + Append-Only `:AuditAttestation` Separation
- **Decision:** Compute `H_node` exclusively from an immutable AI-time `:DecisionSnapshot` (containing canonical JSON leaves of `G_context`) and store later human reviews/outcomes in hash-chained `:AuditAttestation` nodes instead of re-hashing live `:Decision`, `:Person`, or `:Policy` nodes.
- **Evidence:** `backend/app/context_graph_client.py` (`record_decision`, `record_outcome`, `verify_decision_integrity`), `backend/app/crypto_merkle.py`.
- **Likely Reason:** A borrower's current credit score or a policy's description updates legitimately after a past decision; hashing live graph nodes would trigger false-positive tamper alerts.
- **Benefit:** Separates immutable AI provenance verification from mutable entity state and auditable post-decision governance.
- **Cost:** Duplicates snapshot JSON inside Neo4j per decision (`leaves_json`, `state_snapshot_json`), increasing storage per record, and introduces `legacy-sealed` migration edge cases for historical records.
- **Alternative:** Event-sourced versioned `:Person`/`:Policy` bitemporal nodes across the whole graph.
- **When to Reconsider:** At high decision volume where storing full subgraph snapshots per decision inflates Neo4j memory/storage costs beyond budget, requiring shared content-addressed leaf nodes.

### 3. Binding `secp256k1` ZK Commitments Inside Sealed `G_context` + Server-Side Encrypted Witness
- **Decision:** Generate Pedersen commitments at decision sealing time using `coincurve` (`secp256k1`), embed the commitment points as a leaf in `G_context`, encrypt blinding factors in `:ZkWitness` using Fernet, and force ZK proof generation to reuse those sealed commitments rather than allowing fresh commitments.
- **Evidence:** `backend/app/zk_prover.py`, `backend/app/context_graph_client.py`, `backend/tests/test_merkle_zkp.py`.
- **Likely Reason:** Allowing a prover to create fresh commitments at proof time would let a malicious prover prove `credit_score >= 700` over a fabricated number unrelated to the sealed decision.
- **Benefit:** Binds zero-knowledge threshold/opening proofs cryptographically to `H_node` and the institution's Ed25519 signature, verified in `test_merkle_zkp.py`.
- **Cost:** Custom 16-bit CDS bit-decomposition range proof in Python (`prototype, unaudited crypto`) and requires trusted institution server custody of encrypted witness secrets.
- **Alternative:** Audited zk-SNARK / Bulletproofs circuits (e.g., `arkworks` or `noir`/`circom`) executed via a Rust/WASM prover service.
- **When to Reconsider:** Before any regulatory or cross-bank production rollout; custom crypto must be replaced with audited standard ZK libraries and hardware-backed KMS.

### 4. Dual-Provider LLM Failover (`LLMFallbackClient`) + Round-Robin Key Pools
- **Decision:** Wrap `google-genai` inside `GeminiKeyPool` and fall back automatically to OpenAI-compatible `GrokKeyPool` (auto-configuring Groq or xAI Grok) via schema/history translation (`llm_fallback.py`).
- **Evidence:** `backend/app/gemini_pool.py`, `backend/app/llm_fallback.py`, `backend/app/config.py`.
- **Likely Reason:** Free/developer Gemini quotas, timeouts, and Windows SSL issues observed during setup block single-key workflows.
- **Benefit:** Preserves chat and tool-calling availability during Gemini rate limits or outages without UI changes.
- **Cost:** Maintains two disparate SDK/HTTP adapters (`google-genai` vs raw `httpx`) and risks subtle tool-call argument differences between Gemini and Groq models; embeddings (`768d`) still depend on Gemini.
- **Alternative:** Route all models through a single abstraction layer like LiteLLM or OpenRouter.
- **When to Reconsider:** Once an enterprise API gateway or multi-model router manages rate limits, fallback, and unified embeddings centrally.

### 5. In-Memory NumPy TIB Subgraph Compressor Instead of Dumping Raw Cypher Results
- **Decision:** Compress returned subgraphs in Python using an empirical information-bottleneck formulation (`maximize I_hat(G_sub ; Q) - beta * TokenCost(G_sub)`) with bridge-edge restoration before feeding prompts back to the LLM.
- **Evidence:** `backend/app/context_compressor.py`, `backend/app/agent.py` (`_TurnTibState`), `backend/scripts/benchmark_tib.py`.
- **Likely Reason:** Multi-hop Neo4j neighborhoods can easily overwhelm LLM context windows or inflate latency/cost with peripheral transactions and alerts.
- **Benefit:** Cuts token payloads dynamically via user-selectable `beta`, exposes telemetry/pruned-node overlays in the UI, and preserves graph connectivity across kept anchors.
- **Cost:** Relies on heuristic lexical/structural relevance rather than learned neural attention; aggressive `beta` risks pruning an edge a rare edge-case query actually needed.
- **Alternative:** Fixed Cypher `LIMIT` clauses or LLM-based second-pass summarization.
- **When to Reconsider:** If an evaluation benchmark shows false-negative omissions on complex compliance cases or if model context costs become negligible compared to Python heuristic tuning.

### 6. Synchronous `neo4j` Driver Wrapped selectively in `asyncio.to_thread`
- **Decision:** Instantiate synchronous `neo4j.GraphDatabase.driver` singletons across three client modules (`context_graph_client.py`, `vector_client.py`, `gds_client.py`) and offload blocking tool calls inside `agent.py` via `asyncio.to_thread`.
- **Evidence:** `backend/app/agent.py` (`execute_tool`), `backend/app/context_graph_client.py`, `backend/app/main.py`.
- **Likely Reason:** Simpler incremental integration with synchronous `GraphDataScience`, `ReportLab`, and prototype scripts.
- **Benefit:** Avoids mixing async/sync Neo4j session lifecycles inside scripts (`generate_indian_data.py`, `benchmark_tib.py`).
- **Cost:** Several `async def` FastAPI routes in `main.py` call synchronous Neo4j or `simulator` methods directly, blocking the Uvicorn event loop under concurrent requests.
- **Alternative:** Use `neo4j.AsyncGraphDatabase` for API endpoints (or declare non-streaming endpoints as `def` so FastAPI dispatches them to AnyIO worker threads automatically).
- **When to Reconsider:** Immediately when moving beyond single-user demos into concurrent multi-user load.

### 7. Single-Page Split Workspace + Glassmorphic Graph Overlay + Dual 2D/3D Renderers
- **Decision:** Replace a fixed-height three-pane dashboard with a viewport-locked Chat + Decision Trace workspace (`/workspace`) paired with a modal glassmorphic Context Graph Overlay (`2D` NVL + `3D` React Three Fiber), plus a separate landing page (`/`).
- **Evidence:** `frontend/components/WorkspaceView.tsx`, `ContextGraphOverlay.tsx`, `ContextGraphView.tsx`, `Graph3DView.tsx`, `LandingPage.tsx`.
- **Likely Reason:** Stacking all panels simultaneously forced full-page scrolling and cramped decision cards alongside large graphs.
- **Benefit:** Keeps chat reasoning and structured decision inspection readable side-by-side while preserving full-canvas graph exploration on demand.
- **Cost:** Frontend bundles both `@neo4j-nvl/react` and `three`/`@react-three/fiber` and maintains parallel state (`activeQueryIdRef`, graph selections, simulation overlays) in client React state.
- **Alternative:** Standardize exclusively on 2D NVL or use multi-route URL state (`/decisions/[id]`).
- **When to Reconsider:** If mobile/low-end hardware performance suffers from WebGL bundle size or if deep-linking individual decisions/graphs via URLs becomes essential.

---

## 13. Reliability and Failure Handling

- **External Dependency Failures & Fallbacks:**
  - **Gemini Chat Failure:** `GeminiKeyPool` rotates across configured keys on errors (`backend/app/gemini_pool.py`); if all Gemini keys fail or hit timeouts, `LLMFallbackClient` switches cleanly to `GrokKeyPool` (`llm_fallback.py`) and emits a `provider_fallback` SSE event.
  - **Gemini Embedding Failure:** `VectorClient` (`backend/app/vector_client.py`) catches embedding exceptions and automatically degrades to `_keyword_fallback_decisions` / Cypher substring filters.
  - **Neo4j GDS Plugin Unavailable:** `GDSClient` (`backend/app/gds_client.py`) catches driver/plugin errors (such as AuraDB versionless errors) and falls back to native Cypher degree/community/triangle queries.
  - **Simulator AI Explanation Failure:** `simulator.py` wraps `llm_client.generate_text` in `try/except` and returns deterministic template narratives when LLMs are unreachable.
- **Timeouts & SSE Keepalive:** `GeminiConfig.timeout` defaults to `30.0s` (converted to `HttpOptions(timeout=ms)`), `GrokKeyPool` uses `httpx.Client(timeout=timeout)`, and `/api/chat/stream` uses `asyncio.wait_for(event_queue.get(), timeout=15.0)` to send `: ping` keepalive frames.
- **Validation & Partial Failures:** FastAPI + Pydantic reject malformed inputs with HTTP `422`. However, multi-step Neo4j mutations in `ContextGraphClient.record_decision` execute separate `session.run(...)` calls rather than a single explicit ACID `session.execute_write` transaction spanning `:Decision`, relationships, `:DecisionSnapshot`, `:ZkWitness`, and `:AuditAttestation` — meaning a mid-method crash could leave a `:Decision` node without its snapshot or witness.
- **User-Visible Failure States & Missing Safeguards:** Chat streaming errors emit `{type: "error", error: ...}` displayed in `ChatInterface.tsx`. Missing safeguards include circuit breakers on failing external providers, idempotency keys on `POST /api/decisions`, dead-letter retry for failed embeddings, and structured exception sanitization (several endpoints return `detail=str(e)`).

---

## 14. Performance and Scalability

- **Expensive Workflows & Blocking Operations:**
  - **Event-Loop Blocking:** Several `async def` FastAPI routes in `backend/app/main.py` call blocking Neo4j (`context_graph_client.*`) and CPU/DB `simulator.*` calls directly without `asyncio.to_thread` or changing handlers to `def`. Only `agent.execute_tool` and `_build_and_render_audit_pdf` explicitly offload blocking work.
  - **Policy Backtesting (`POST /api/simulate/policy-backtest`):** Fetches decisions and evaluates counterfactual checks in Python loops per decision; grows linearly with total decision history and causes repeated Neo4j lookups if neighbor context isn't batched.
  - **Full Graph Fetch (`GET /api/graph`):** Queries broad node/edge subsets upfront when loading `/workspace` or resetting the graph; as graph size scales beyond demo hundreds of nodes, client layout in NVL and Fibonacci sphere layout in `Graph3DView.tsx` will degrade browser FPS.
  - **Audit PDF Generation (`audit_pdf.py`):** Renders ReportLab PDFs and decodes/embeds base64 PNG graph snapshots in memory per request.
- **N+1 Query Risks:** Seen when iterating over decisions to hydrate entities/policies/precedents individually in simulation/graph helper loops unless batched in a single Cypher `UNWIND`/optional-match query.
- **LLM Inference Latency:** Multi-round agent tool execution incurs sequential network round trips (`LLM -> tool(s) -> TIB -> LLM`), potentially multiplying `GeminiConfig.timeout` across turns.
- **Caching Opportunities:** Policies (`GET /api/policies`), graph schema (`GET /api/graph/schema`), institution public key (`GET /api/crypto/public-key`), and immutable decision audit dossiers could be cached in memory or Redis with invalidation on policy edits. Currently, there is no cache layer (`Redis` or TTL LRU).
- **Horizontal Scaling Constraints & Statefulness:** `GeminiKeyPool` and `GrokKeyPool` maintain round-robin indices in process memory; `backend/.keys/` stores `institution.key` and `witness.fernet` on local disk, so spinning up multiple container replicas without shared KMS/volumes would create split-brain institution keys that fail cross-replica verification.
- **What to Measure First (Before Optimizing):** P50/P95 response times of `POST /api/chat/stream` split by LLM inference vs Neo4j Cypher vs TIB execution (`compression_latency_ms`), event-loop lag on FastAPI under concurrent requests, Neo4j `PROFILE` db-hit counts on `/api/decisions`, `/api/graph`, and `/api/simulate/policy-backtest`, and browser frame render timings in NVL/Three.js above 500+ nodes.

---

## 15. Security and Privacy Review

### Directly Observed Repository Issues
- **Authentication & Authorization Absent:** All 45 FastAPI routes lack authentication and RBAC. Unauthenticated clients can list customer records, inspect risk scores, submit human reviews (`reviewed_by` spoofable), trigger `backfill-seals`, and run ZK proof generation.
- **Unrestricted `execute_cypher` Agent Tool:** `agent.py` declares an `execute_cypher` tool letting the LLM execute generated Cypher queries against Neo4j. Although prompted for investigation, if `execute_cypher` lacks strict read-only transaction enforcement (`session.execute_read`), prompt injection via poisoned graph text (e.g., crafted transaction notes or review rationales) could coerce arbitrary Cypher execution or exfiltration.
- **Local Key Material Storage (`backend/.keys/`):** `InstitutionKeyManager` (`crypto_merkle.py`) stores the Ed25519 private signing key and Fernet witness-encryption key as plaintext local files unless overridden by env vars (`INSTITUTION_ED25519_PRIVKEY_B64`, `WITNESS_FERNET_KEY_B64`), which is explicitly unsafe for multi-node production.
- **Prototype Cryptography Warning:** `zk_prover.py` uses a custom `secp256k1` Schnorr + 16-bit CDS bit-decomposition range proof implementation, honestly tagged `"prototype, unaudited crypto"`.
- **PII & Secret Exposure Risks:** Customer PII (`name`, `email`, `credit_score`, balances, transaction history) is returned unfiltered by `/api/customers/*` and `/api/decisions/*`, and full exception details (`str(e)`) are returned in HTTP `500` responses in several handlers. `.env` holds real credentials locally (correctly gitignored via `.gitignore`, though `.env` loading helpers like `restart-backend.bat` inject them into the local shell).
- **Rate Limiting & Abuse Prevention Absent:** No per-IP or per-user throttling protects LLM/embedding calls (`/api/chat/stream`), PDF exports, or backtest loops from cost exhaustion.

### General Production Recommendations
- Add OIDC/JWT auth + RBAC middleware; enforce `session.execute_read` on `execute_cypher` or disable arbitrary LLM Cypher entirely in favor of fixed parameterized templates; move Ed25519/Fernet keys to Cloud KMS / HSM; mask PII in logs and HTTP `500` errors; replace prototype ZK math with audited libraries; add Redis-backed rate limiting.

---

## 16. Testing and Quality Strategy

- **Existing Test Types (Verified in `backend/tests/`):** Three Python `unittest` suites exist, runnable via `python -m unittest discover -s tests -v`:
  1. `backend/tests/test_llm_fallback.py`: Tests key parsing, round-robin `GeminiKeyPool`, Gemini-to-OpenAI tool schema conversion, and Gemini -> Groq/xAI failover using mocked HTTP/SDK responses.
  2. `backend/tests/test_tib_compressor.py`: Tests TIB relevance scoring, `beta=0` vs higher-`beta` compression ratios, anchor/policy preservation, and bridge stitching over synthetic subgraphs.
  3. `backend/tests/test_merkle_zkp.py`: Tests integer canonical JSON, Merkle root stability under live `:Person`/`:Policy` updates, tamper detection on sealed snapshot/attestation fields, Ed25519 signature verification, and `secp256k1` ZK proofs (including rejecting forged fresh commitments).
- **Well Covered vs Untested:**
  - *Covered (Mocked):* Core math/protocol invariants for TIB, LLM fallback pools, and Merkle/ZK crypto (19 unit tests observed passing prior to batch-script/env tweaks; not re-run in this documentation-only pass).
  - *Untested:* All 45 FastAPI routes (`main.py`), real Neo4j queries and transactions (`context_graph_client.py`, `vector_client.py`, `gds_client.py`), SSE streaming behavior (`agent.py`), counterfactual rules (`simulator.py`), ReportLab output (`audit_pdf.py`), and the entire Next.js frontend (`frontend/` has zero test scripts or test files in `package.json`).
- **Tooling Mismatch Observed:** `Makefile` runs `.venv/bin/pytest`, while `backend/pyproject.toml` places `pytest` inside optional `[dev]` dependencies rather than base runtime dependencies (and Windows uses `.venv\Scripts\python.exe`).
- **Recommended Testing Pyramid:**
  1. Keep fast mocked unit tests (`unittest`/`pytest`) for crypto, TIB, and simulator rule math.
  2. Add FastAPI `TestClient` API contract tests covering SSE streaming, PDF bytes/headers, error status codes, and mocked Neo4j failures.
  3. Add Neo4j Testcontainers / ephemeral Docker Neo4j 5.26 integration tests verifying `ensure_indexes()`, `record_decision`, `record_outcome`, `verify_decision_integrity`, and Cypher fallbacks.
  4. Add Playwright/Vitest frontend smoke tests covering `/workspace` streaming, review submission, overlay toggle, and ZK modal verification.

---

## 17. Deployment and Operations

- **Local Development:** Run backend natively via `backend/.venv/Scripts/python.exe -m uvicorn app.main:app --reload --port 8000` (or the Windows helper `restart-backend.bat`, or Unix `Makefile` targets) and frontend via `npm run dev` in `frontend/`. Python `truststore` is recommended in `RUN_PROJECT.md` on Windows for Neo4j/Gemini TLS cert stores.
- **Containers & Infrastructure:** `docker-compose.yml` defines a single `neo4j:5.26.0-enterprise` container (`7474`, `7687`) with the `graph-data-science` plugin and APOC/GDS allowlists (`NEO4J_ACCEPT_LICENSE_AGREEMENT=yes`). There is **no** application `Dockerfile` for FastAPI or Next.js, and no Terraform/Kubernetes manifests.
- **Environment Configuration:** Documented cleanly in `.env.example` (Neo4j URI/credentials, Gemini key(s), optional Groq/xAI fallback keys, `NEXT_PUBLIC_API_URL`, optional crypto base64 keys).
- **CI/CD, Build & Deployment:** No `.github/workflows` or other CI/CD configs exist in the repository. `frontend/package.json` includes `@vercel/analytics` and `main.py` allows `https://context-graph.vercel.app` via CORS, strongly suggesting frontend preview/hosting on Vercel is intended or used out-of-band, while backend deployment specs are absent.
- **Migrations, Logging, Monitoring, Backups:** No migration framework (only idempotent `CREATE CONSTRAINT/INDEX IF NOT EXISTS` in `ContextGraphClient.ensure_indexes()` and manual `POST /api/decisions/backfill-seals`). Observability consists only of Python standard `logging`, `GET /health`, and `@vercel/analytics`. Alerting, automated rollback, and Neo4j backup/restore runbooks are absent.

---

## 18. Current Strengths

1. **Coherent Domain Data Model (`cypher/schema.cypher`, `context_graph_client.py`):** Connects financial state (`Person`, `Account`, `Transaction`, `Alert`) cleanly with Event-Clock reasoning (`Decision`, `Policy`, `PRECEDENT_FOR`, `CAUSED`) and outcome feedback.
2. **Rigorous Cryptographic Boundary Design (`crypto_merkle.py`, `zk_prover.py`):** Freezing `:DecisionSnapshot` at AI time, separating mutable human reviews into hash-chained `:AuditAttestation` nodes, binding `secp256k1` commitments inside `G_context`, and enforcing `test_merkle_zkp.py` tamper checks avoids classic design pitfalls in AI audit trails.
3. **Graceful Multi-Layer Degradation (`llm_fallback.py`, `vector_client.py`, `gds_client.py`):** Automatically falls back across Gemini keys -> Groq/xAI chat, across Gemini embeddings -> Cypher keyword matching, and across Neo4j GDS -> pure Cypher topology metrics.
4. **Honest Engineering Boundaries (`simulator.py`, `zk_prover.py`):** Explicitly enforces read-only What-If simulation without Neo4j writes and labels custom ZK cryptography `"prototype, unaudited crypto"` in code and UI.
5. **Reproducible Context-Compression Tooling (`context_compressor.py`, `benchmark_tib.py`):** Provides quantitative `tib_telemetry`, a standalone benchmark script with `--mock` support, and visual node-pruning feedback in the graph UI.

---

## 19. Current Limitations and Technical Debt

| Priority | Limitation | Impact | Urgency | Practical Improvement | Acceptable Now? |
|---|---|---|---|---|---|
| **Critical** | **Zero authentication & RBAC** across all 45 endpoints | Anyone with network reach can read PII, forge `reviewed_by`, mutate outcomes, or invoke paid LLM calls | Immediate before any shared/public hosting | Add JWT/OIDC verification + role checks + server-verified reviewer identity | Acceptable only for local single-user demo |
| **Critical** | **Unaudited custom `secp256k1` ZK & local `.keys/` files** | Cryptographic soundness isn't externally audited; multi-instance deploys break key continuity | Before external compliance or multi-replica use | Keep warning prominent; migrate keys to KMS/HSM and replace ZK proof layer with audited library (`noir`/`arkworks`) | Acceptable as research/patent prototype |
| **High** | **Arbitrary `execute_cypher` LLM tool & missing transaction boundaries** | Prompt injection risk against write-capable Cypher; partial failures during multi-statement decision writes | High | Force `session.execute_read` on `execute_cypher` (or remove it) and wrap `record_decision` writes in `execute_write` | Acceptable only on isolated seeded demo DB |
| **High** | **Sync Neo4j drivers called directly in several `async def` FastAPI routes** | Blocks Uvicorn event loop under concurrent users; duplicates 3 separate Neo4j driver pools | High | Convert blocking routes to `def` or wrap in `asyncio.to_thread`; unify Neo4j driver lifecycle | Acceptable for single-user demo |
| **Medium** | **Zero API, Neo4j integration, or frontend automated tests** | Refactors to routes, SSE parsing, simulator rules, or UI drawers can regress silently | Medium | Add FastAPI `TestClient` + Neo4j container integration tests + Playwright smoke test | Common in fast prototypes, needs fixing next |
| **Medium** | **Schema/doc drift (`models/decisions.py` missing crypto fields; `decisions.py` comment says `1536` dims vs `768d`; `Makefile` Unix-only)** | Confuses onboarding engineers; TypeScript/Pydantic contracts drift from live Cypher dicts | Medium | Align Pydantic models with returned Neo4j fields and add cross-platform `pytest` / PowerShell targets | Acceptable short term |
| **Low** | **No frontend URL routing for individual decisions & heavy dual 2D/3D graph bundle** | Cannot deep-link directly to `/decisions/{id}`; large initial JS bundle on `/workspace` | Low | Add query-param state (`?decision=...`) and lazy-load 2D/3D viewers strictly on overlay open | Acceptable |

---

## 20. Production Readiness Gap

Moving Context Graph from prototype to regulated financial production requires closing gaps across twelve areas:
- **Security & Compliance:** OIDC/JWT auth, fine-grained RBAC, KMS/HSM key custody (replacing `backend/.keys/`), PII redaction/encryption at rest, independent third-party audit of Merkle/ZK protocols, and strict read-only query isolation for agent tools.
- **Reliability & Data Integrity:** Single ACID `execute_write` transactions across `:Decision` + `:DecisionSnapshot` + `:ZkWitness` + `:AuditAttestation`, circuit breakers around Gemini/Groq, idempotency keys on `POST /api/decisions`, and persistent chat history (`AgentSession`/`Message`).
- **Testing & CI/CD:** Automated GitHub Actions running `ruff`, `mypy`, `pytest` (unit + mocked API + Neo4j integration), `npm run build`/`lint`, and Playwright smoke tests.
- **Observability & Cost Controls:** Structured JSON logs with trace/request IDs (scrubbing PII), OpenTelemetry metrics (LLM latency, fallback rate, Neo4j query duration, event-loop block time), per-tenant LLM token quotas, and Redis response/policy caching + rate limiting.
- **Deployment, Migrations & Backups:** Containerized FastAPI + Next.js builds, versioned Cypher migration runner (e.g., Liquibase/custom version table), automated AuraDB snapshots/PITR backups, runbooks, and an internal support/admin UI for seal audits and embedding backfills.

---

## 21. Improvement Roadmap

### Immediate: Next 1–2 Weeks
1. **Enforce Read-Only Cypher Tooling & Transactional Decision Writes**
   - *Why it matters:* Prevents LLM prompt-injected mutations and split snapshot/witness writes.
   - *Expected impact:* Eliminates partial cryptographic states and reduces Cypher injection blast radius.
   - *Complexity:* Low | *Dependencies:* `agent.py`, `context_graph_client.py` | *Success measure:* Integration test confirming write queries in `execute_cypher` fail and failed witness writes roll back `:Decision`.
2. **Fix Async Event-Loop Blocking & Align `models/decisions.py` + Test Runner**
   - *Why it matters:* Prevents FastAPI stalls and removes onboarding/doc drift (`768d` comment, `unittest` vs `pytest`).
   - *Expected impact:* Better concurrency under simultaneous chat/graph calls and clean CI readiness.
   - *Complexity:* Low | *Dependencies:* `main.py`, `pyproject.toml` | *Success measure:* Zero blocking Neo4j calls on async loop; single command runs full backend lint + unit suite on Windows & Linux.
3. **Add FastAPI `TestClient` + SSE Contract Tests**
   - *Why it matters:* Currently 0/45 HTTP routes are tested automatically.
   - *Expected impact:* Catches Pydantic, SSE, and ReportLab regressions before manual testing.
   - *Complexity:* Low–Medium | *Dependencies:* Mocked Neo4j/LLM fixtures | *Success measure:* >=80% route coverage across health, stream, review, simulator, crypto, and PDF export.

### Near Term: Next 1–2 Months
1. **Authentication, RBAC & Verified Reviewer Identity**
   - *Why it matters:* Required prerequisite for multi-user environments and legitimate audit attribution.
   - *Expected impact:* Binds `:AuditAttestation.actor` to authenticated JWT claims instead of spoofable text.
   - *Complexity:* Medium | *Dependencies:* IdP/Auth provider (Auth0/Clerk/Keycloak) | *Success measure:* Unauthorized calls return `401/403`; 100% of human attestations store verified `sub`/role claims.
2. **Unified Async Neo4j Driver + Policy/Schema Caching + Persistent `AgentSession`**
   - *Why it matters:* Eliminates duplicate driver pools, accelerates repeated policy/schema lookups, and persists audit chat history.
   - *Expected impact:* Lower P95 API latency and reproducible analyst investigation trails.
   - *Complexity:* Medium | *Dependencies:* Neo4j `AsyncGraphDatabase`, optional Redis | *Success measure:* P95 read latency drop and durable session reload across browser refreshes.
3. **CI/CD Pipeline + Containerized App Deployment + OpenTelemetry**
   - *Why it matters:* Replaces ad-hoc `.bat`/manual runs with repeatable builds and latency/fallback visibility.
   - *Expected impact:* Immediate detection of Gemini fallback spikes, Neo4j bottlenecks, or build breaks.
   - *Complexity:* Medium | *Dependencies:* GitHub Actions, Dockerfiles | *Success measure:* Automated PR checks + structured metrics dashboard live in staging.

### Medium Term: Next 3–6 Months
1. **External Crypto Audit / Audited ZK Backend + Cloud KMS**
   - *Why it matters:* Graduates Merkle-DAG + ZK verification from `"prototype, unaudited crypto"` to bank-grade assurance and multi-replica key safety.
   - *Expected impact:* Cross-institution verification without key-custody or mathematical soundness risks.
   - *Complexity:* High | *Dependencies:* KMS/HSM, Rust/WASM prover (e.g., Bulletproofs/Halo2/Noir) | *Success measure:* Zero critical findings in external cryptographic review and deterministic cross-node verification.
2. **Offline Evaluation Harness & Real-Time Event Ingestion**
   - *Why it matters:* Measures whether TIB compression or Groq fallback degrades credit/fraud accuracy and replaces static seeder scripts with streaming events.
   - *Expected impact:* Data-driven `beta` selection and continuous Event-Clock updates from transaction streams.
   - *Complexity:* High | *Dependencies:* Golden evaluation dataset, Kafka/webhook ingestion | *Success measure:* Automated regression gate measuring precedent recall, decision accuracy, and token savings per release.

---

## 22. Metrics That Should Be Tracked

- **Product Metrics:** Decisions created vs human-reviewed ratio; **human override rate** (tracks AI trust vs misalignment); What-If & policy backtest usage; Audit PDF exports per investigation.
- **AI Quality Metrics:** Real-world adverse outcome rate (`loan_defaulted`, `fraud_confirmed`) stratified by AI agreement vs human override; precedent retrieval precision; TIB accuracy retention vs compression `beta` (`token_reduction_pct` vs judgment match); tool-call JSON validity rate across Gemini vs Groq.
- **Reliability Metrics:** Gemini primary success vs `provider_fallback` trigger rate; vector-to-keyword and GDS-to-Cypher fallback frequency; SSE stream drop/error rate; cryptographic integrity `tampered` count (expected `0` unless testing).
- **Performance Metrics:** P50/P95 time-to-first-token (TTFT) and full `/api/chat/stream` completion; TIB `compression_latency_ms`; Neo4j Cypher query latency (`policy-backtest`, `/api/graph`); Audit PDF render duration; ZK proof generate/verify latency.
- **Cost Metrics:** Daily Gemini/Groq input/output tokens and token savings attributable to TIB compression; Gemini embedding API calls; Neo4j AuraDB storage growth from `:DecisionSnapshot` payloads.
- **Security & Operational Metrics:** Unauthorized/unauthenticated endpoint rejection rate (post-auth rollout); `execute_cypher` read-only violation attempts; `.keys/` or KMS access audit counts; `legacy-sealed` backfill completion percentage.

---

## 23. Key Project Stories for Interviews

### Story 1: Immutable `:DecisionSnapshot` vs Mutable Live Graph State
- **Context:** While sealing financial AI decisions with a Merkle-DAG root hash (`H_node`), every decision links to `:Person` and `:Policy` nodes that legitimately change later (credit scores change, policies update).
- **Challenge:** Recomputing `H_node` directly against live Neo4j entity properties causes valid historical decisions to falsely alert as `tampered`.
- **Decision:** Separated an immutable AI-time `:DecisionSnapshot` (storing integer canonical JSON leaves) and moved human overrides/outcomes into append-only, hash-chained `:AuditAttestation` nodes (`context_graph_client.py`, `crypto_merkle.py`).
- **Result (Verified by `test_merkle_zkp.py`):** Post-seal edits to `:Person` or `:Policy` pass integrity checks, while editing any sealed snapshot or attestation field triggers `tampered`.
- **Learning:** Cryptographic non-repudiation in OLTP/graph systems requires cleanly separating point-in-time evidence from evolving entity state.
- **Follow-up Improvement:** Content-address recurring identical `:Policy` snapshots so storage doesn't grow linearly with duplicate policy JSON across thousands of decisions.

### Story 2: Binding Zero-Knowledge Proofs to Sealed Decisions
- **Context:** Cross-bank verification requires proving thresholds like `risk_score_bps <= 4000` without revealing exact customer scores or PII.
- **Challenge:** A naive ZK prover that generates fresh Pedersen commitments at query time can lie by committing to a clean dummy number unrelated to the sealed decision.
- **Decision:** Computed Pedersen commitments (`coincurve` `secp256k1` with hash-to-curve `H`) during initial decision sealing, stored commitment points inside a `G_context` Merkle leaf covered by `H_node` + Ed25519 signature, encrypted blinding factors in `:ZkWitness`, and enforced commitment reuse + verifier nonces during proof generation/verification (`zk_prover.py`).
- **Result (Verified by `test_merkle_zkp.py`):** Proofs built from fresh/forged commitments fail verification deterministically.
- **Learning:** Zero-knowledge proofs only guarantee audit truth when the public commitment itself is anchored in an immutable signed record.
- **Follow-up Improvement:** Move witness decryption/key custody into KMS and replace the prototype bit-decomposition protocol with an audited ZK circuit.

### Story 3: Cross-Provider Gemini -> Groq/xAI Tool-Calling Failover
- **Context:** Relying solely on a single Gemini API key exposed the assistant to quota limits and Windows SSL certificate errors.
- **Challenge:** `google-genai` and OpenAI-compatible APIs (Groq, xAI Grok) differ in tool declaration formats, message structures, and client constructors.
- **Decision:** Implemented `RotatingKeyPool` / `GeminiKeyPool` plus `LLMFallbackClient` (`gemini_pool.py`, `llm_fallback.py`) with automatic tool/history translation and transparent `provider_fallback` SSE notifications.
- **Result:** Seamless failover during multi-turn tool-calling streams when all Gemini keys fail, unit-tested in `test_llm_fallback.py`.
- **Learning:** Multi-provider resilience works cleanly when tool definitions live in one canonical representation translated cleanly at the provider boundary.
- **Follow-up Improvement:** Add an embedding failover or provider-neutral local embedding option so semantic vector search also survives Gemini outages.

### Story 4: Topological Information Bottleneck (TIB) Compression Without Breaking Graph Paths
- **Context:** Multi-hop Neo4j traversals frequently return oversized neighborhoods containing noisy peripheral transactions alongside critical policies and precedents.
- **Challenge:** Naive token truncation or top-K node filtering disconnects multi-hop causal paths (`Person -> Account -> Transaction -> Decision`), confusing LLM reasoning.
- **Decision:** Built `TopologicalInformationBottleneck` (`context_compressor.py`) maximizing query-relevance minus `beta * token_cost` while protecting anchor/policy nodes and stitching shortest-path bridge edges, exposed via live `tib_telemetry` and `benchmark_tib.py`.
- **Result:** Tunable prompt reduction (`beta` presets) verified by `test_tib_compressor.py` and visual pruned-node overlays in the UI.
- **Learning:** Graph prompt compression must preserve topological connectivity, not just node similarity scores.
- **Follow-up Improvement:** Run an offline golden-set evaluation measuring downstream AI decision accuracy across `beta` values.

### Story 5: Graceful Degradation Across AuraDB GDS and Vector Search
- **Context:** Neo4j AuraDB tiers without Enterprise GDS plugins fail when invoking `gds.*` procedures, and embedding endpoints can fail offline or under quota exhaustion.
- **Challenge:** Hard dependencies on GDS projections or vector APIs would crash graph analytics and precedent retrieval.
- **Decision:** Built automatic Cypher topological fallbacks inside `GDSClient` and Cypher substring keyword fallbacks inside `VectorClient`.
- **Result:** Community detection, influence scoring, fraud pattern checks, and precedent matching continue functioning cleanly even without GDS or live embeddings.
- **Learning:** Designing explicit fallback paths early makes demo and staging environments dramatically more resilient to managed-cloud tier differences.
- **Follow-up Improvement:** Surface explicit degraded-mode badges in UI responses whenever fallback heuristics substitute for GDS/vector scoring.

### Story 6: Strict Read-Only Counterfactual What-If & Policy Simulator
- **Context:** Risk analysts wanted to test parameter edits (higher credit score, cleared alerts, tighter monetary caps) on real historical cases.
- **Challenge:** Running counterfactual edits through live database mutations risks corrupting production audit trails or triggering sealed integrity alerts.
- **Decision:** Built `backend/app/simulator.py` as an isolated, read-only rule evaluator hydrated from Neo4j reads, generating ghost graph overlays (`SimulationOverlay`) without any Cypher `CREATE`/`SET`/`MERGE`.
- **Result:** Analysts can safely run case tipping-point searches and full portfolio policy backtests in real time alongside immutable sealed records.
- **Learning:** Separating counterfactual simulation logic into pure read-only evaluators protects ledger integrity and simplifies rule determinism.
- **Follow-up Improvement:** Store structured rule schemas natively on `:Policy` nodes rather than relying partly on regex extraction from text descriptions.

---

## 24. Facts, Inferences, and Assumptions

### Verified from the Repository
- Backend is FastAPI (`backend/app/main.py`) with 45 routes, CORS for `localhost:3000`/`3001` and `https://context-graph.vercel.app`, and **zero authentication or authorization middleware**.
- Frontend is Next.js 14 + React 18 + Chakra UI v3 (`frontend/package.json`), using `@neo4j-nvl/react` (`ContextGraphView.tsx`) and `@react-three/fiber` (`Graph3DView.tsx`), with no frontend automated tests.
- Neo4j clients (`context_graph_client.py`, `vector_client.py`, `gds_client.py`) instantiate synchronous `neo4j.GraphDatabase.driver` instances; `agent.py` uses `asyncio.to_thread` for tool execution.
- `LLMFallbackClient` supports multi-key Gemini (`gemini-2.5-flash` primary, `gemini-embedding-001` at `768d`) with automatic OpenAI-compatible failover to Groq (`openai/gpt-oss-120b` default) or xAI Grok (`grok-3-mini`).
- Merkle-DAG sealing stores frozen `:DecisionSnapshot` nodes, encrypted `secp256k1` witness factors in `:ZkWitness`, and hash-chained Ed25519 `:AuditAttestation` nodes, explicitly tagged `"prototype, unaudited crypto"`.
- Three mocked Python `unittest` suites exist (`test_llm_fallback.py`, `test_merkle_zkp.py`, `test_tib_compressor.py`); `Makefile` references `.venv/bin/pytest` while `pytest` is listed only under `[project.optional-dependencies] dev`.
- `docker-compose.yml` configures `neo4j:5.26.0-enterprise` with GDS; no CI/CD workflows or app containers exist in the repo.

### Strongly Inferred
- The project began as an English/USD context-graph demo (`generate_sample_data.py`, older Pydantic fields in `models/decisions.py` citing `1536` dims) and was heavily extended into an Indian INR financial decision intelligence showcase featuring TIB compression, What-If simulation, Audit PDF export, UI redesign (`/workspace` + glassmorphic overlay), Groq failover, and patent-oriented Merkle-DAG/ZK provenance.
- Vercel hosting (`@vercel/analytics`, `https://context-graph.vercel.app` CORS) and Neo4j AuraDB cloud usage (`truststore`, `RUN_PROJECT.md`, GDS fallback comments) reflect how the developer runs or showcases the app outside the local container config.
- `execute_cypher` was retained in `agent.py` for investigative flexibility on exploratory analyst queries, creating an intentional convenience-vs-security trade-off in prototype mode.

### Assumptions Requiring Confirmation
- **Target deployment environment:** Confirm whether the live demo backend runs locally via `uvicorn` / tunnel or on an external host not checked into this repo, and whether `https://context-graph.vercel.app` is currently active.
- **Seeded Neo4j volume & actual dataset counts:** Docs mention specific counts (e.g., `283` INR nodes / `599` relationships in `FEATURES_GUIDE.md`); actual database node counts depend on which seeder script ran in the target Neo4j instance.
- **Current live test & benchmark metrics:** Confirm current passing status of the 19 unit tests after recent script/environment updates, and run `benchmark_tib.py` locally if specific latency/token-reduction figures are needed in an interview (never extrapolate unmeasured numbers).
- **Audit / Patent / Product Intent:** Confirm whether the Merkle-DAG + ZK layer is intended purely as a patent/research proof-of-concept or targeted for external production compliance workflows.
