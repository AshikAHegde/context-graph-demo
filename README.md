# Context Graph

An enterprise financial Decision Intelligence platform powered by Neo4j, multi-provider LLMs (**Google Gemini** with automatic **Groq / xAI Grok** failover), **Topological Information Bottleneck (TIB)** graph context compression, closed-loop human governance, read-only "What-If" simulation, and regulator-ready A4 Audit PDF reporting — localized for Indian banking workflows in **INR (`₹`)**.

![Architecture Diagram](img/arch_diagram.png)

## What is a Context Graph?

Context Graphs provide the memory and explainability layer for enterprise AI agents. Rather than storing only current database state (*State Clock*), they capture complete **decision traces** (*Event Clock*): which policies were checked, which historical precedents and human overrides influenced the outcome, what actually happened afterward in reality, and the minimal sufficient subgraph needed to reason without context bloat.

Key pillars:
- **Topological Information Bottleneck (TIB):** Inference-time submodular graph compression (`I_hat(G_sub ; Q) - beta * TokenCost(G_sub)`) with **Low / Balanced / Tight** presets that prunes redundant hops and near-duplicate precedents in milliseconds while preserving causal bridge connectivity.
- **Multi-Provider LLM Failover:** Multi-key Google Gemini (`gemini-pool`) with automatic OpenAI-compatible failover to Groq Cloud (`openai/gpt-oss-120b`) or xAI Grok (`grok-3-mini`), plus Cypher keyword fallback when embeddings are unavailable.
- **Closed-Loop Learning:** Human reviews (**Approve / Reject / Escalate**), automatic **Human Override** detection, and verified **Real-World Outcomes** (*Loan Repaid*, *Loan Defaulted*, *Fraud Confirmed*, etc.) written back into Neo4j and vector memory.
- **Counterfactual & Policy Simulation:** Read-only **"What-If" Explorer** for testing single customer decisions, discovering tipping points, and backtesting modified `:Policy` rules across historical cases.
- **Regulator-Ready Audit PDFs:** One-click A4 compliance dossiers (`reportlab`) with embedded graph snapshots and tamper-evident SHA-256 checksums.

---

## Core Platform Capabilities

![Graph Data Model](img/graph_data_model.png)

### 1. AI Assistant (Multi-Provider + TIB Context Compression)
- Located in the dedicated `/workspace` decision view (alongside an editorial `/` overview page; `/dashboard` redirects to `/workspace`).
- **TIB Compression Bar:** Toggle **TIB Compression: ON / OFF** directly above the chat input and select **Low**, **Balanced** (default), or **Tight** compression presets to compare uncompressed vs. compressed context live.
- Streams real-time Server-Sent Events (`agent_context`, `tool_use`, `tool_result`, `tib_telemetry`, `review_context`, `simulation_context`, `done`), automatically resets graph/trace per query, renders GitHub-flavored Markdown tables (`remark-gfm`), provides an **"In Simple Words"** summary, and renders inline **Human Review** cards.

### 2. Topological Information Bottleneck (TIB) Engine & 2D/3D Pruned Overlay
- **Read-Only Subgraph Solver (`backend/app/context_compressor.py`):** Operates strictly in memory using vectorized NumPy operations (zero database mutations, zero extra LLM calls inside the pruning loop):
  - Fuses query semantic similarity (`768d` embeddings + hashed lexical projection), BFS anchor hop distance, `128d` FastRP structural affinity, centrality, and domain salience (`Policy`, high-severity `Alert`, overrides, and adverse outcomes).
  - Applies pairwise redundancy penalties over similar peer nodes (`K(u, v)`) so repetitive transactions and duplicate precedents drop dynamically, then stitches minimal intermediate hops (`_preserve_bridges`) to keep multi-hop chains connected.
- **Telemetry & Preview (`DecisionTracePanel` & `/api/tib/compress-preview`):** Shows raw vs. compressed tokens, `% Tokens Saved`, kept/bridge/pruned counts, solver latency (`ms`), objective score, expandable Kept vs. Pruned node reasons, and 1-click **Run / Re-score TIB Preview** without invoking an LLM.
- **Visual Ghosted Overlay (`ContextGraphOverlay`, `ContextGraphView`, `Graph3DView`):** Distinguishes **Kept** & **Bridge** nodes at full brightness from semi-transparent **Ghosted Pruned** candidates in both **2D (`@neo4j-nvl/react`)** and **3D (`@react-three/fiber`)**, with a header toggle (`Ghosted / Show Pruned`) and per-node TIB metrics on click.

### 3. Closed-Loop Learning (Human Review + Real-World Outcomes)
- **Human Override Detection:** Flags when a reviewer chooses differently from the AI recommendation and persists the rationale, reviewer metadata, entity/policy links, and updated semantic embedding to Neo4j.
- **Real-World Outcome Tracking:** Analysts record real-world outcomes (*Loan Repaid*, *Loan Defaulted*, *Fraud Confirmed*, *False Positive*, *Compliant / No Issue*) on any decision via **Decision Trace → All Decisions**, immediately refreshing vector memory so future AI recommendations warn on past adverse outcomes and weight verified successes.

### 4. What-If Explorer (Read-Only Sandbox in INR `₹`)
- **Test One Decision:** Adjust INR (`₹`) amounts, customer risk scores, alerts, CIBIL credit scores, DTI ratios, flags, and manager exception toggles with instant side-by-side diffs and 1-click **"Show Me How This Gets Approved"** tipping-point recipes.
- **Test a Company Rule (Backtesting):** Edit any `:Policy` limit or risk threshold in memory and replay across historical Neo4j cases with real-outcome tradeoff analysis and 2D/3D pulsing overlays.

### 5. One-Click Regulator-Ready Audit PDF Export
- Exports `Audit_Dossier_<DecisionID>_<YYYY-MM-DD>.pdf` for persisted decisions or live unsaved chat evaluations.
- Uses `INR ` formatting cleanly across ReportLab tables and includes a live 2D/3D canvas PNG snapshot (or vector Neo4j proof graph fallback), compliance rule table, historical precedents, chronological AI reasoning trace, and a **SHA-256** integrity footer.

### 6. Clean Indian INR (`₹`) Sample Dataset
- Seeded via `backend/scripts/generate_indian_data.py` (**283 nodes**, **599 relationships**): `25` People (e.g., *Ashik Hegde*, *Aarav Sharma*, *Priya Nair*, *Vikram Patel*), `10` Organizations, `6` Employees, `45` INR Accounts (`HDFC`, `SBI`, `ICICI`, `Zerodha`), `105` INR Transactions, `14` Alerts, `10` Support Tickets, `8` Indian Policies (*RBI Overseas Remittance & Student Fee Rule*, *KYC & Aadhaar/PAN Update Rule*, *Credit Card Limit Upgrade Rule*, etc.), and `60` plain-English decisions with causal chains and outcomes.

### 7. Tamper-Evident Merkle-DAG & Zero-Knowledge Precedent Protocol *(prototype, unaudited crypto)*
> **Security Notice:** The Merkle-DAG, Ed25519 signing, and secp256k1 Zero-Knowledge Proof modules (`backend/app/crypto_merkle.py`, `backend/app/zk_prover.py`) are **prototype, unaudited crypto** for research and demonstration only.

- **Frozen Snapshots & Fixed-Width Merkle-DAG (`:DecisionSnapshot`):** At decision creation time, immutable AI core fields (integer basis-point representation only, no floats) and UUID-ordered `G_context` leaves (embedding parent precedent `root_hash` values) are frozen in a `:DecisionSnapshot` node and sealed via $H_{\text{node}} = \text{SHA256}(H_{\text{state}} \parallel H_{\text{policy}} \parallel H_{\text{llm}} \parallel H_{\text{prompt}} \parallel \text{MerkleRoot}(G_{\text{context}}) \parallel H_{\text{nonce}})$ + Ed25519 institution signature. Integrity verification recomputes exclusively from `:DecisionSnapshot` so legitimate updates to live `Person`/`Policy` nodes never cause false tamper alerts. Backfilled historical records are labeled `legacy-sealed`.
- **Append-Only `:AuditAttestation` Chain:** Post-hoc human reviews, overrides, and real-world outcomes are stored in signed, hash-chained `:AuditAttestation` nodes without mutating the sealed AI core.
- **Cross-Bank Zero-Knowledge Proofs (`coincurve` secp256k1):** Pedersen commitments (`risk_score_bps`, `confidence_bps`, `credit_score`) are computed at creation time with a hash-to-curve generator `H`, embedded in the `zk_commitments` leaf of `G_context`, and bound by `H_node`. ZK proofs reuse those sealed commitments (never creating fresh ones) alongside Fiat-Shamir Schnorr opening proofs, 16-bit Pedersen range proofs, verifier challenge nonces, and salted Merkle inclusion proofs—allowing Bank B to verify precedent & policy compliance via `/api/zk/verify` with zero customer PII exposed.

---

## Core Scenarios

![Trading Limit Override Toolcall](img/trading_limit_override_toolcall.png)

### Scenario 1: INR Credit Evaluation with TIB Compression & Precedent Lookup
```
User: "Should we approve a ₹4,50,000 personal loan for Aarav Sharma? What do his past records say?"

Pipeline:
1. Agent resolves Aarav Sharma & retrieves deep 2-hop Neo4j candidate neighborhood
2. TIB (Balanced) compresses candidate nodes & deduplicates repetitive transactions in ~38 ms
3. Precedents retrieve past human overrides & verified real-world outcomes (e.g., loan_repaid / loan_defaulted)
4. AI presents plain-language "In Simple Terms" summary + Recommendation (Approve / Reject / Escalate)
5. UI shows % Tokens Saved, Kept vs. Ghosted Pruned nodes in 2D/3D, Human Review card & Audit PDF button
```

### Scenario 2: Late-Night UPI / Business Loan Counterfactual & Policy Backtest
```
User: "What if Vikram Patel reduced the loan request or cleared open alerts?" (or uses What-If Explorer)

Pipeline:
1. Read-only simulator evaluates modified INR parameters against Neo4j policies in memory
2. Computes exact variable flipping the verdict & minimal tipping points (0 Neo4j mutations)
3. Analysts can stress-test Indian policy limits (e.g., Credit Card Limit Upgrade Rule) across past decisions
```

---

## Architecture

```
┌─────────────────────────────┐     ┌────────────────────────────────┐     ┌───────────────────────────┐
│         Next.js UI          │────▶│        FastAPI Backend         │────▶│      Neo4j + Vectors      │
│  / Overview & /workspace    │     │  TIB Subgraph Compressor (NP)  │     │  283 Nodes · 599 Rels     │
│  2D NVL & 3D WebGL Overlay  │     │  Gemini + Groq/Grok Failover   │     │  768d Text + 128d FastRP  │
│  What-If, Reviews & PDFs    │     │  Simulator + ReportLab PDFs    │     │  Human Overrides/Outcomes │
└─────────────────────────────┘     └────────────────────────────────┘     └───────────────────────────┘
```

![Trading Limit Override Toolcard](img/trading_limit_override_toolcard.png)

---

## Prerequisites

- Python 3.11+ (tested on Python 3.13)
- Node.js 18+
- Neo4j AuraDB / AuraDS instance (or Neo4j 5+ database)
- Google Gemini API Key (`GOOGLE_API_KEY` / `GEMINI_API_KEY`, supporting comma-separated keys in `GOOGLE_API_KEYS` / `GEMINI_API_KEYS`)
- Optional fallback LLM key: **Groq Cloud** (`GROQ_API_KEY`) or **xAI Grok** (`GROK_API_KEY`)

---

## Quick Start (Native Setup — No Docker Required)

See [RUN_PROJECT.md](RUN_PROJECT.md) for the complete step-by-step installation, seeding, testing, and troubleshooting guide.

1. **Create `.env` in project root** (based on `.env.example`) with Neo4j credentials, `GOOGLE_API_KEY` (or `GEMINI_API_KEY`), and optional `GROQ_API_KEY` / `GROK_API_KEY`.
2. **Backend setup (`backend/`):**
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -e . truststore
   .\.venv\Scripts\python.exe scripts\generate_indian_data.py
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
   ```
3. **Frontend setup (`frontend/`):**
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
4. Open **http://localhost:3000** (or jump directly to **http://localhost:3000/workspace**).

---

## Testing & TIB Benchmark

Run all backend unit tests (LLM fallback + TIB algorithmic tests):
```powershell
backend\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```
All **14 tests** (`test_llm_fallback.py` + `test_tib_compressor.py`) verify `beta` monotonicity, redundancy pruning, multi-hop bridge preservation, bypass mode, missing-embedding fallback, and Gemini → Groq/Grok tool handoff.

Run the reproducible TIB benchmark (uses live Neo4j or `--mock` offline fixture):
```powershell
backend\.venv\Scripts\python.exe backend\scripts\benchmark_tib.py
```

Measured live Indian INR Neo4j dataset averages (5 multi-hop queries, avg `73.4` raw candidate nodes):

| Mode | Avg Nodes Kept | Avg Token Reduction | Anchor Connectivity | Avg Solver Latency |
|------|----------------|---------------------|---------------------|--------------------|
| Baseline (`β = 0.00`) | 73.4 / 73.4 | 0.0% | 100.0% | 82.03 ms |
| **Low** (`β = 0.25`) | 53.6 / 73.4 | **40.6%** | 100.0% | 52.61 ms |
| **Balanced** (`β = 0.50`) | 28.4 / 73.4 | **70.2%** | 100.0% | **38.03 ms** |
| **Tight** (`β = 1.00`) | 11.6 / 73.4 | **88.3%** | 100.0% | **37.43 ms** |

---

## API Endpoints

### Core, Chat, TIB Compression & Graph
| Endpoint | Description |
|----------|-------------|
| `GET /health` | Health check (`neo4j_connected` + active `llm_providers` status) |
| `POST /api/chat` | Synchronous chat (`tib_enabled`, `tib_beta`, `max_context_tokens` supported) |
| `POST /api/chat/stream` | Streaming chat with SSE (`agent_context`, `text`, `tool_use`, `tool_result`, `tib_telemetry`, `review_context`, `simulation_context`, `done`) |
| `POST /api/tib/compress-preview` | Read-only TIB subgraph diff, prompt token comparison, telemetry & overlay preview |
| `GET /api/customers/search?query=` | Search customers by name, email, or account number |
| `GET /api/customers/{customer_id}` | Get customer details & accounts |
| `GET /api/customers/{customer_id}/decisions` | Get customer decisions |
| `GET /api/graph` / `GET /api/graph/expand/{node_id}` | Fetch or expand graph visualization data |
| `POST /api/graph/relationships` | Get relationships between node sets |
| `GET /api/graph/schema` / `GET /api/graph/statistics` | Live graph schema & entity counts |
| `GET /api/policies` / `GET /api/policies/{policy_id}` | List or inspect compliance policies |

### Decisions, Human Review & Outcomes
| Endpoint | Description |
|----------|-------------|
| `GET /api/decisions` | List decisions (supports `category`, `decision_type`, `review_status`, `outcome_status`, `is_human_override`, `limit`) |
| `POST /api/decisions/review` | Persist Human Review (`Approve`/`Reject`/`Escalate`), override flag, rationale & embedding |
| `PATCH /api/decisions/{decision_id}/outcome` | Record verified real-world outcome and refresh vector memory |
| `GET /api/decisions/{decision_id}` / `POST /api/decisions` | Inspect or create a decision node |
| `GET /api/decisions/{decision_id}/similar` | Find hybrid similar decisions |
| `GET /api/decisions/{decision_id}/causal-chain` | Get causal causes & effects |
| `GET /api/decisions/search/precedents` | Search historical precedents |

### What-If & Policy Impact Simulator (Read-Only)
| Endpoint | Description |
|----------|-------------|
| `GET /api/simulate/case/{decision_id}/context` | Fetch baseline scenario inputs & policy parameters |
| `POST /api/simulate/what-if` | Run in-memory counterfactual simulation for one decision |
| `POST /api/simulate/tipping-point` | Discover minimal adjustments to flip a denied/review case |
| `GET /api/simulate/policies` | List policies with parsed baseline threshold parameters |
| `POST /api/simulate/policy-backtest` | Replay modified policy rules against historical decisions in memory |
| `POST /api/simulate/policy-backtest/explain` | Generate selective LLM or deterministic explanation for policy backtests |

### Audit Dossier PDF Export
| Endpoint | Description |
|----------|-------------|
| `GET /api/decisions/{decision_id}/audit-pdf` | Download A4 Audit Dossier PDF for a persisted decision |
| `POST /api/decisions/{decision_id}/audit-pdf` | Download Audit PDF with optional live graph canvas snapshot PNG |
| `POST /api/audit-pdf/export` | Unified Audit PDF export supporting persisted decisions and live chat evaluations |

### Analytics & Vector Search
| Endpoint | Description |
|----------|-------------|
| `POST /api/analytics/fastrp` | Run FastRP graph embedding generation |
| `GET /api/analytics/communities` / `influence` / `fraud-patterns` / `entity-resolution` / `projections` | Structural GDS / Cypher fallback analytics |
| `GET /api/search/decisions` / `GET /api/search/policies` | Semantic vector search |
| `POST /api/embeddings/batch-update` | Batch generate missing decision embeddings |

---

## Project Structure

```
context-graph-demo-ui-change/
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── __init__.py               # OS certificate store setup (truststore)
│   │   ├── main.py                   # FastAPI routes, SSE streaming & TIB preview endpoint
│   │   ├── agent.py                  # Multi-provider AI agent (13 tools) + turn TIB compression
│   │   ├── context_compressor.py     # Topological Information Bottleneck (TIB) engine
│   │   ├── llm_fallback.py           # Unified Gemini -> Groq / xAI Grok failover client
│   │   ├── config.py                 # AppConfig, Neo4jConfig, GeminiConfig, GrokConfig
│   │   ├── gemini_pool.py            # RotatingKeyPool & GeminiKeyPool failover manager
│   │   ├── context_graph_client.py   # Neo4j queries, deep TIB candidate fetcher, review/audit queries
│   │   ├── simulator.py              # Read-only INR What-If, Tipping-Point & Policy Backtest engine
│   │   ├── audit_pdf.py              # ReportLab A4 regulatory PDF generator & SHA-256 footer
│   │   ├── gds_client.py             # GDS algorithms with direct Cypher fallbacks
│   │   ├── vector_client.py          # Hybrid vector search + Cypher keyword fallback
│   │   └── models/                   # Pydantic API, entity & decision models
│   ├── scripts/
│   │   ├── generate_indian_data.py   # Primary clean Indian INR dataset seeder (283 nodes, 599 rels)
│   │   ├── benchmark_tib.py          # Reproducible TIB benchmark script (live Neo4j or --mock)
│   │   ├── generate_sample_data.py   # Legacy US Faker sample generator
│   │   └── seed_ashik_data.py        # Legacy supplemental domain seeder
│   └── tests/
│       ├── test_llm_fallback.py      # Gemini -> Groq/Grok & keyword fallback tests
│       └── test_tib_compressor.py    # TIB monotonicity, redundancy, bridge & bypass tests
├── frontend/
│   ├── package.json
│   ├── app/
│   │   ├── page.tsx                  # Overview landing page (renders LandingPage)
│   │   ├── workspace/page.tsx        # Main interactive Workspace route (/workspace)
│   │   ├── dashboard/page.tsx        # Redirects cleanly to /workspace
│   │   └── globals.css               # Dark/light theme, landing & TIB styling
│   ├── components/
│   │   ├── LandingPage.tsx           # Overview landing page with Indian INR dossier previews
│   │   ├── WorkspaceView.tsx         # Two-column workspace, TIB state & graph/simulator drawers
│   │   ├── ChatInterface.tsx         # Streaming AI chat, TIB Low/Balanced/Tight bar, Human Review
│   │   ├── DecisionTracePanel.tsx    # TIB Telemetry Card, In Simple Words, Outcomes & Audit PDFs
│   │   ├── ContextGraphOverlay.tsx   # Full-screen 2D/3D modal + Show/Ghosted Pruned toggle
│   │   ├── ContextGraphView.tsx      # 2D NVL graph with kept/bridge/ghosted pruned overlays
│   │   ├── Graph3DView.tsx           # 3D WebGL graph with ghosted opacity & canvas capture
│   │   ├── SimulatorDrawer.tsx       # Plain-language INR What-If Explorer & Policy Backtester
│   │   └── SchemaDrawer.tsx          # Interactive schema explorer
│   └── lib/
│       ├── api.ts                    # Typed REST/SSE client, TIB presets & preview API
│       ├── auditExport.ts            # Live 2D/3D canvas PNG capture & PDF download helper
│       └── system.ts                 # Chakra UI v3 theme system
├── cypher/
│   ├── schema.cypher                 # Neo4j constraints, vector & property indexes
│   └── gds_projections.cypher        # GDS graph projection definitions
├── .env.example                      # Sample environment variable template
└── RUN_PROJECT.md                    # Complete step-by-step run & verification guide
```

---

## References

- [AI's Trillion-Dollar Opportunity: Context Graphs](https://foundationcapital.com/context-graphs-ais-trillion-dollar-opportunity/) — Foundation Capital
- [Google Gemini API](https://ai.google.dev/)
- [NVL Visualization Library](https://neo4j.com/docs/nvl/)

## License

MIT
