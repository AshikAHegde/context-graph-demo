# Context Graph

An enterprise platform showing how to build and use **Context Graphs** with Neo4j for AI-powered decision tracing, closed-loop human governance, read-only "What-If" simulation, and regulator-ready audit reporting in financial institutions.

![Architecture Diagram](img/arch_diagram.png)

## What is a Context Graph?

Context Graphs are the infrastructure layer that enables AI agents to make enterprise-grade decisions. They capture **decision traces** — the tribal knowledge, exception logic, human overrides, verified outcomes, and reasoning that traditionally lives only in human experts' heads.

Key concepts:
- **State Clock**: What is true now (traditional databases)
- **Event Clock**: What happened, when, and why (context graphs)
- **Closed-Loop Learning**: Human decisions, override rationales, and real-world outcomes indexed back into Neo4j and vector memory
- **Counterfactual & Policy Simulation**: Safe read-only "What-If" testing on individual cases and historical policy backtesting

---

## AI-Powered Decision Intelligence Workspace

![Graph Data Model](img/graph_data_model.png)

### 1. AI Assistant (with Live Review & Simple Summaries)
- Ask natural-language questions about customers, transactions, fraud patterns, policies, and counterfactual *"What if..."* scenarios.
- Automatically resets the graph and Decision Trace per query so each question renders its own fresh evidence subgraph.
- Supports GitHub-flavored Markdown tables (`remark-gfm`), includes an **"In Simple Words"** plain-language summary section, and provides an inline **Human Review** card (**Approve**, **Reject**, **Escalate**) right in chat.

### 2. Interactive Context Graph (2D & 3D)
- Toggle seamlessly between **2D** (`@neo4j-nvl/react`) and **3D** (`@react-three/fiber` + `@react-three/drei`) views with dark/light theme support.
- Inspect node and relationship properties, double-click to expand neighborhoods, and inspect live simulation overlays showing modified `:Policy` nodes, pulsing flipped `:Decision` nodes, and changed edges.

### 3. Decision Trace & Real-World Outcome Tracking
- Browse decisions either from the current graph (**In Graph**) or across historical Neo4j records (**All Decisions**, filterable by *Reviewed*, *Overrides*, *Pending Outcome*, and *Outcome Recorded*).
- View a plain-language **"In Simple Words"** explanation alongside causal chains, hybrid similar precedents, and human review/override details.
- Record real-world outcomes (*Loan Repaid*, *Loan Defaulted*, *Fraud Confirmed*, *False Positive*, *Compliant / No Issue*, etc.) directly on any decision and immediately update its semantic vector embedding so future AI recommendations learn from what actually happened.

### 4. Closed-Loop Learning (Human Review + Real Outcomes)
- **Human Override Detection**: Highlights when a reviewer chooses a different action than the AI's recommendation and saves the rationale to Neo4j as a searchable precedent.
- **Outcome-Aware Precedent Retrieval**: Future AI queries warn explicitly when similar historical approvals later ended in `loan_defaulted` or `fraud_confirmed`, and weight verified positive outcomes (`loan_repaid`, `compliant`, `false_positive`) more strongly.

### 5. What-If Explorer (Read-Only Sandbox)
Accessible from the topbar (**What-If Explorer**), any Decision Trace (**Try What-If**), or chat counterfactuals (**Open What-If Explorer**). Strictly **read-only** — zero mutations to Neo4j nodes, relationships, or vector embeddings:
- **1. Test One Decision (Case What-If)**: Adjust money involved, customer risk level, active warning alerts, credit score, monthly debt ratio, warning flags, or manager exception approval with instant live updates, quick presets, and **"Show Me How This Gets Approved"** 1-click tipping-point suggestions.
- **2. Test a Company Rule (Policy Impact Backtesting)**: Modify any Neo4j `:Policy` monetary limit, risk tolerance, alert allowance, or exception rule in memory and replay it across up to 200 historical decisions—showing impact counts (*Would Now Be Blocked*, *Would Now Pass*, *Stay the Same*), real-outcome risk/business tradeoffs, selective Gemini explanations, and 2D/3D graph overlays.

### 6. One-Click Regulator-Ready Audit PDF Export
Generate a downloadable compliance dossier (`Audit_Dossier_<DecisionID>_<Date>.pdf`) from any live chat evaluation, Decision Trace detail view, or historical decision list card:
- Captures the live 2D/3D graph canvas PNG snapshot when viewing that decision (or renders a crisp ReportLab vector subgraph directly from Neo4j as fallback).
- Includes 7 print-ready A4 sections: **Header & Verdict Summary Banner** (with Human Review & Real-World Outcome), **Key Reasons & Explainability Summary**, **Visual Proof Graph Snapshot**, **Policies & Compliance Rules Evaluated**, **Historical Precedents Cited**, **Chronological AI Reasoning & Audit Trace**, and a repeating **SHA-256 Tamper-Evident Footer** (`Page X of Y`, Report ID, and governance notice).

---

## Core Scenarios

![Trading Limit Override Toolcall](img/trading_limit_override_toolcall.png)

### Scenario 1: Credit Decision with Closed-Loop Precedent Lookup
```
User: "Should we approve a $50K credit line increase for John Smith?"

Agent:
1. Searches customer profile & linked accounts
2. Retrieves semantically & structurally similar past decisions (including Human Overrides & Real Outcomes)
3. Evaluates applicable policies & warns on any past defaults/fraud
4. Presents "In Simple Terms" explanation + Recommendation (Approve / Reject / Escalate)
5. Lets a reviewer confirm/override in chat, record real outcomes later, and export an Audit PDF
```

### Scenario 2: Counterfactual Testing & Policy Stress-Testing
```
User: "What if the wire amount was half as much?" (or uses What-If Explorer)

Agent / Simulator:
1. Runs in-memory counterfactual evaluation via simulate_what_if (zero DB writes)
2. Computes exact variable & policy check changes responsible for flipping or keeping the verdict
3. Discovers minimal approval paths ("Show Me How This Gets Approved")
4. Lets analysts backtest stricter/looser company thresholds across historical decisions
```

---

## Key Differentiators

![Trading Limit Override Toolcard](img/trading_limit_override_toolcard.png)

1. **Data Model Fit**: Entities, decisions, human overrides, policies, and causal chains map naturally to Neo4j nodes and relationships.
2. **Graph Data Science Algorithms**: FastRP structural embeddings, KNN, Node Similarity, Louvain community detection, and PageRank (with clean direct-Cypher fallbacks for Aura Graph Analytics).
3. **Hybrid Vector + Graph Memory**: Combines Gemini text embeddings with FastRP structural embeddings for hybrid precedent retrieval updated live on reviews and outcomes.

---

## Architecture

```
┌───────────────────────────┐     ┌─────────────────────────────┐     ┌───────────────────────┐
│        Next.js UI         │────▶│        FastAPI Backend      │────▶│    Neo4j + Vectors    │
│  Chakra UI v3 + 2D/3D NVL │     │  Gemini Key-Pooled Agent    │     │  Graph + Hybrid Search│
│  What-If Explorer & PDFs  │     │  Simulator + ReportLab PDF  │     │  Human Review Write-  │
│  Canvas Snapshot Capture  │     │  13 Custom Agent Tools      │     │  Back & Outcomes      │
└───────────────────────────┘     └─────────────────────────────┘     └───────────────────────┘
```

---

## Prerequisites

- Python 3.11+ (tested on Python 3.13) with `pip` or [uv](https://docs.astral.sh/uv/)
- Node.js 18+
- Neo4j AuraDB / AuraDS instance (or local Neo4j Enterprise with GDS plugin)
- Google Gemini API Key (supports multi-key comma-separated rotation via `GEMINI_API_KEY` or `GEMINI_API_KEYS`)

---

## Quick Start (Native Setup — No Docker Required)

### 1. Setup Environment Variables
Create a `.env` file in the project root:

```env
# Neo4j Connection
NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

# Google Gemini API Key (for LLM agent + text embeddings)
GEMINI_API_KEY=your_gemini_key
```

### 2. Install Backend Dependencies
Includes `reportlab` & `pillow` for Audit Dossier PDF rendering (and `truststore` if using Neo4j Aura TLS on Windows):

**Windows (PowerShell):**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
```

**macOS / Linux (`uv`):**
```bash
cd backend
uv venv
uv pip install -e .
```

### 3. Generate Sample Data (Optional for Fresh Databases)
```bash
cd backend
# Activate venv first, ensure .env variables are loaded
python scripts/generate_sample_data.py
```

This seeds:
- 200 persons, 50 organizations, 30 employees
- 350 accounts, 2,000 transactions
- 600+ decisions with causal chains and 15+ compliance policies

### 4. Start Backend

**Windows (PowerShell):**
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

**macOS / Linux:**
```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --port 8000
```

Backend runs at http://localhost:8000

### 5. Start Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at http://localhost:3000

---

## Deploying in Multihomed Environments

Open `backend/app/main.py` and update `CORSMiddleware` origins (`allow_origins`) to include your public frontend origin (keeping `expose_headers=["Content-Disposition", "X-Audit-SHA256", "X-Audit-Report-Id"]` intact so Audit PDF downloads can read filenames and checksums). Before starting the frontend, set:

```bash
export NEXT_PUBLIC_API_URL="http://<public ip>:8000"
```

---

## API Endpoints

### Core, Chat & Graph
| Endpoint | Description |
|----------|-------------|
| `GET /health` | Health check (`neo4j_connected` status) |
| `POST /api/chat` | Synchronous chat with AI agent |
| `POST /api/chat/stream` | Streaming chat with SSE (`agent_context`, `text`, `tool_use`, `tool_result`, `review_context`, `simulation_context`, `done`) |
| `GET /api/customers/search?query=` | Search customers |
| `GET /api/customers/{customer_id}` | Get customer details |
| `GET /api/customers/{customer_id}/decisions` | Get customer decisions |
| `GET /api/graph` | Get graph visualization data |
| `GET /api/graph/expand/{node_id}` | Expand node connections |
| `POST /api/graph/relationships` | Get relationships between nodes |
| `GET /api/graph/schema` | Get live graph schema & counts |
| `GET /api/graph/statistics` | Get graph node & relationship counts |
| `GET /api/policies` / `GET /api/policies/{policy_id}` | List or inspect policies |

### Decisions, Human Review & Outcomes
| Endpoint | Description |
|----------|-------------|
| `GET /api/decisions` | List decisions (supports `category`, `decision_type`, `review_status`, `outcome_status`, `is_human_override`, `limit`) |
| `POST /api/decisions/review` | Persist Human Review (`Approve`/`Reject`/`Escalate`), override flag, rationale, graph links & updated vector embedding |
| `PATCH /api/decisions/{decision_id}/outcome` | Record or update verified real-world outcome and refresh vector memory |
| `GET /api/decisions/{decision_id}` | Get decision details |
| `POST /api/decisions` | Create a new decision node |
| `GET /api/decisions/{decision_id}/similar` | Find hybrid similar decisions |
| `GET /api/decisions/{decision_id}/causal-chain` | Get causal causes & effects |
| `GET /api/decisions/search/precedents` | Search historical precedents |

### What-If & Policy Impact Simulator (Read-Only)
| Endpoint | Description |
|----------|-------------|
| `GET /api/simulate/case/{decision_id}/context` | Fetch baseline scenario inputs & policy parameters without DB mutation |
| `POST /api/simulate/what-if` | Run in-memory counterfactual simulation for one decision |
| `POST /api/simulate/tipping-point` | Discover minimal adjustments to get a denied/review case approved |
| `GET /api/simulate/policies` | List policies with parsed baseline threshold parameters |
| `POST /api/simulate/policy-backtest` | Replay modified policy rules against historical decisions in memory |
| `POST /api/simulate/policy-backtest/explain` | Generate selective Gemini or fallback summary for backtest tradeoffs or flipped cases |

### Audit Dossier PDF Export
| Endpoint | Description |
|----------|-------------|
| `GET /api/decisions/{decision_id}/audit-pdf` | Download A4 Audit Dossier PDF for a persisted Neo4j decision |
| `POST /api/decisions/{decision_id}/audit-pdf` | Download Audit Dossier PDF with optional live graph canvas snapshot PNG |
| `POST /api/audit-pdf/export` | Unified Audit PDF export supporting both persisted decisions and unsaved live chat evaluations |

### Analytics & Vector Search
| Endpoint | Description |
|----------|-------------|
| `POST /api/analytics/fastrp` | Run FastRP graph embedding generation |
| `GET /api/analytics/communities` | Detect decision communities |
| `GET /api/analytics/influence` | Score influential decisions |
| `GET /api/analytics/fraud-patterns` | Find structural fraud patterns |
| `GET /api/analytics/entity-resolution` | Detect potential duplicate entities |
| `GET /api/analytics/projections` | List GDS projections |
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
│   │   ├── main.py                   # FastAPI routes & SSE streaming
│   │   ├── agent.py                  # Gemini Agent with 13 custom tools & review/sim extraction
│   │   ├── config.py                 # AppConfig, Neo4jConfig, GeminiConfig
│   │   ├── gemini_pool.py            # Gemini key pool & rotation
│   │   ├── context_graph_client.py   # Neo4j queries, review write-back, read-only sim & audit bundles
│   │   ├── simulator.py              # Read-only What-If, Tipping-Point & Policy Backtest engine
│   │   ├── audit_pdf.py              # ReportLab A4 regulatory PDF generator & SHA-256 integrity footer
│   │   ├── gds_client.py             # GDS algorithms with direct Cypher fallbacks
│   │   ├── vector_client.py          # Hybrid vector search & outcome-enriched text embeddings
│   │   └── models/                   # Pydantic API, entity & decision models
│   └── scripts/
│       └── generate_sample_data.py
├── frontend/
│   ├── package.json
│   ├── app/
│   │   ├── page.tsx                  # Workspace shell, What-If Explorer, 2D/3D graph sync
│   │   └── globals.css               # Dark/light theme styling
│   ├── components/
│   │   ├── ChatInterface.tsx         # Streaming AI chat, Human Review card, What-If & PDF actions
│   │   ├── ContextGraphView.tsx      # 2D NVL graph + simulation overlays
│   │   ├── Graph3DView.tsx           # 3D Three.js graph (pulsing overlays & preserveDrawingBuffer)
│   │   ├── DecisionTracePanel.tsx    # Decision browser, In Simple Words, Outcomes, What-If & PDF triggers
│   │   ├── SimulatorDrawer.tsx       # Plain-language What-If Explorer & Policy Backtester
│   │   └── SchemaDrawer.tsx          # Interactive schema explorer
│   └── lib/
│       ├── api.ts                    # Typed REST & SSE client
│       ├── auditExport.ts            # Live 2D/3D canvas PNG capture & PDF download helper
│       └── system.ts                 # Chakra UI v3 theme system
├── cypher/
│   ├── schema.cypher                 # Neo4j constraints, vector & property indexes
│   └── gds_projections.cypher        # GDS graph projection definitions
├── docker-compose.yml                # Optional containerized Neo4j setup
└── .env                              # Environment variables (not committed)
```

---

## Agent Tools

The Gemini Agent has access to 13 tools declared in `backend/app/agent.py`:

| Tool | Description |
|------|-------------|
| `search_customer` | Search customers by name, email, or account number |
| `get_customer_decisions` | Get prior decisions (with review & outcome history) about a customer |
| `find_similar_decisions` | FastRP structural similarity search |
| `find_precedents` | Hybrid semantic + structural precedent search enriched with human overrides & outcomes |
| `get_causal_chain` | Trace causes and effects of a decision |
| `record_decision` | Persist a new decision trace with reasoning and links |
| `detect_fraud_patterns` | Graph-based fraud similarity analysis |
| `find_decision_community` | Detect communities of related decisions |
| `find_accounts_with_high_shared_transaction_volume` | Identify accounts connected by high shared transaction volume |
| `get_policy` | Retrieve policy rules by category or policy name |
| `execute_cypher` | Read-only Cypher query execution for custom analysis |
| `get_schema` | Retrieve the current Neo4j schema and counts |
| `simulate_what_if` | Read-only counterfactual simulation & tipping-point check for chat queries |

---

## Neo4j Data Model

### Core Entities
- `Person` — Individual customer/employee with FastRP embedding and `risk_score`
- `Account` — Bank/trading account with balance, currency, and `risk_tier`
- `Transaction` — Financial transaction with amount and risk score
- `Organization` — Corporate entity with sanctions status and industry
- `Alert` / `SupportTicket` / `Employee` — Governance alerts, tickets, and reviewers

### Decision Trace Nodes & Relationships
- `Decision` — Decision type/status, category, reasoning, `confidence_score`, `risk_factors`, Human Review (`ai_recommendation`, `human_decision`, `is_human_override`, `reviewed_by`, `reviewer_role`, `review_rationale`), Real Outcomes (`real_outcome`, `outcome_notes`), and embeddings
- `Policy` — Compliance rules with `threshold_rules` JSON and descriptions
- Key relationships: `CAUSED`, `INFLUENCED`, `PRECEDENT_FOR`, `ABOUT`, `APPLIED_POLICY`, `MADE_BY`, `OWNS_ACCOUNT`, `FROM_ACCOUNT`, `TO_ACCOUNT`, `TRIGGERED_BY`

## References

- [AI's Trillion-Dollar Opportunity: Context Graphs](https://foundationcapital.com/context-graphs-ais-trillion-dollar-opportunity/) — Foundation Capital
- [Google Gemini API](https://ai.google.dev/)
- [NVL Visualization Library](https://neo4j.com/docs/nvl/)

## License

MIT
