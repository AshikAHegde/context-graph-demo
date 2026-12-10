# Context Graph — Complete Feature Guide & Technical Reference

This document provides an in-depth explanation of every capability, workflow, architecture layer, UI component, backend engine, and Neo4j data structure implemented across the **Context Graph** Decision Intelligence platform.

---

## Table of Contents
1. [Platform Vision & Architecture](#1-platform-vision--architecture)
2. [AI Decision Intelligence Assistant](#2-ai-decision-intelligence-assistant)
3. [Interactive 2D & 3D Context Graph Visualizer](#3-interactive-2d--3d-context-graph-visualizer)
4. [Decision Trace Explorer & Plain-Language Explanations](#4-decision-trace-explorer--plain-language-explanations)
5. [Closed-Loop Learning: Human Review & Real-World Outcome Tracking](#5-closed-loop-learning-human-review--real-world-outcome-tracking)
6. [What-If Explorer & Policy Impact Simulator (Read-Only Sandbox)](#6-what-if-explorer--policy-impact-simulator-read-only-sandbox)
7. [One-Click Regulator-Ready Audit Dossier PDF Export](#7-one-click-regulator-ready-audit-dossier-pdf-export)
8. [Graph Data Science (GDS) & Hybrid Vector Search](#8-graph-data-science-gds--hybrid-vector-search)
9. [Neo4j Data Model & Database Indexing](#9-neo4j-data-model--database-indexing)
10. [UI Architecture, Theme System & Platform Reliability](#10-ui-architecture-theme-system--platform-reliability)

---

## 1. Platform Vision & Architecture

Traditional databases only record **what is true right now** (*State Clock* — current account balance, risk tier, status). **Context Graphs** record the **Event Clock**: *why* each decision happened, *which rules* were checked, *which historical precedents* influenced it, *whether a human reviewer overrode the AI*, and *what happened afterward in reality*.

```text
┌────────────────────────────────────┐
│        Frontend (Next.js 14)       │
│  Chakra UI v3 · Light/Dark Themes  │
│  - AI Assistant (SSE Stream)       │
│  - 2D NVL & 3D Three.js Graph      │
│  - Decision Trace & Outcomes       │
│  - What-If Explorer Drawer         │
│  - Schema Explorer & PDF Export    │
└─────────────────┬──────────────────┘
                  │ HTTP + Server-Sent Events (SSE)
                  ▼
┌────────────────────────────────────┐
│        Backend (FastAPI Py3.13)    │
│  - Gemini Agent (13 Tools + Pool)  │
│  - ContextGraphClient (Neo4j)      │
│  - Shadow Simulator Engine         │
│  - ReportLab Audit Dossier Engine  │
│  - Vector & GDS Analytics Clients  │
└─────────────────┬──────────────────┘
                  │ Bolt TLS (truststore) + Vector/Cypher
                  ▼
┌────────────────────────────────────┐
│       Neo4j AuraDB / Neo4j 5       │
│  Entities + Decisions + Policies   │
│  768d Text + 128d FastRP Vectors   │
└────────────────────────────────────┘
```

---

## 2. AI Decision Intelligence Assistant

Implemented in [ChatInterface.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ChatInterface.tsx), [agent.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/agent.py), and [gemini_pool.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/gemini_pool.py).

### 2.1 Real-Time Streaming & Multi-Stage Event Pipeline
Queries run via `POST /api/chat/stream` using Server-Sent Events (SSE) and emit structured lifecycle events:
- `agent_context`: Exposes the active system prompt, Gemini model name (`config.gemini.chat_model`, default `gemini-2.5-flash`), and list of 13 tools inside a collapsible **Agent Context** card.
- `tool_use` & `tool_result`: Streams live tool calls and exact structured parameters/results inside **Tool Calls** disclosures.
- `text`: Streams assistant prose formatted with `react-markdown` + `remark-gfm` (supporting responsive GitHub-flavored Markdown tables, headings, lists, and code blocks cleanly in both light and dark modes).
- `review_context`: Emitted when `_extract_review_context` identifies an actionable case evaluation (`approval`, `rejection`, or `escalation`), triggering the inline **Human Review** card.
- `simulation_context`: Emitted when the agent invokes `simulate_what_if`, syncing overlays directly to the graph and offering a 1-click **Open What-If Explorer** card.
- `done` / `ping`: Finalizes tool call logs and maintains keepalive during multi-hop graph reasoning.

### 2.2 Per-Query Workspace Synchronization
- Whenever a user submits a new question, `onNewQuery` resets the previous graph canvas and Decision Trace selection so each query produces its own clean, relevant subgraph (`activeQueryIdRef` prevents stale asynchronous updates across turns).
- Graph evidence is automatically assembled both from high-level tools (`search_customer`, `get_customer_decisions`, `find_precedents`, `find_similar_decisions`, `get_causal_chain`, `record_decision`, `detect_fraud_patterns`, `simulate_what_if`) **and** dynamically from raw `execute_cypher` result rows (`_extract_graph_from_cypher_rows` + `get_graph_data_for_entities`).

### 2.3 All 13 Gemini Agent Tools
Declared in `TOOL_DECLARATIONS` inside [agent.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/agent.py) and executed inside worker threads (`asyncio.to_thread`):

| Tool | Purpose |
|------|---------|
| `search_customer` | Case-insensitive lookup across `Person` (`normalized_name`, `email`) and connected `Account` numbers; returns customer list and subgraph. |
| `get_customer_decisions` | Fetches chronological historical `:Decision` records linked to a customer, enriched with review, override, and outcome metadata. |
| `find_similar_decisions` | Structural similarity lookup using FastRP embeddings or shared graph neighborhood fallback. |
| `find_precedents` | Hybrid semantic + structural precedent search for a natural-language scenario, returning outcome sentiment warnings and override rationales. |
| `get_causal_chain` | Multi-hop traversal (`CAUSED` / `INFLUENCED`) showing upstream causes and downstream effects of a decision. |
| `record_decision` | Persists a formal decision trace with reasoning, category, confidence score, risk factors, entity/policy/precedent links, and vector embedding. |
| `detect_fraud_patterns` | Compares an account against confirmed fraud typologies and suspicious multi-account transaction patterns. |
| `find_decision_community` | Runs community grouping (`Louvain` or category-based fallback) to locate clustered decision cohorts. |
| `find_accounts_with_high_shared_transaction_volume` | Identifies accounts linked by `SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH` or high bilateral transfer volume. |
| `get_policy` | Searches `:Policy` rules by `category` or tokenized keyword matching on `policy_name`. |
| `execute_cypher` | Executes validated **read-only** Cypher queries (`MATCH`/`RETURN`/`CALL`) and extracts visual graph subgraphs from returned entity/account references. |
| `get_schema` | Inspects Neo4j labels, node counts, relationship patterns, property keys, indexes, and constraints. |
| `simulate_what_if` | Runs strictly in-memory counterfactual testing and optional tipping-point discovery on a decision without writing to Neo4j. |

### 2.4 Plain-Language Explanations ("In Simple Words")
- `CONTEXT_GRAPH_SYSTEM_PROMPT` instructs the AI to include a concise `### In Simple Terms` section (2–3 everyday sentences free of technical jargon) whenever evaluating a case.
- `_extract_plain_summary` parses that summary (or synthesizes one cleanly) so both Chat and Decision Trace display an approachable explanation alongside technical rule reasoning.

### 2.5 Thread-Safe Multi-Key Gemini Failover Pool
[gemini_pool.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/gemini_pool.py) parses API keys from `GOOGLE_API_KEYS`, `GOOGLE_API_KEY`, `GEMINI_API_KEYS`, `GEMINI_API_KEY`, and numbered keys (`*_1`, `*_2`, etc.). If a request encounters rate limits (`429`), quota exhaustion, or transient service failures, `GeminiKeyPool` automatically rotates to the next available key for both chat generation and text embedding calls.

---

## 3. Interactive 2D & 3D Context Graph Visualizer

Implemented in [ContextGraphView.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ContextGraphView.tsx), [Graph3DView.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/Graph3DView.tsx), and [SchemaDrawer.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/SchemaDrawer.tsx).

### 3.1 Node Styling & Human-Readable Captions
`getNodeCaption` derives clear labels instead of raw UUIDs across every node type:
- `Person` / `Organization` / `Employee` / `Policy` -> `properties.name`
- `Account` -> `properties.account_number` (e.g., `ACC00000148`)
- `Transaction` -> `type · $amount` or `transaction_id`
- `Decision` -> human-formatted `decision_type` (`approval`, `rejection`, `escalation`, `exception`)
- Color palette differentiates `Person` (blue), `Organization` (teal), `Account` (green), `Transaction` (orange), `Decision` (violet), `Policy` (amber), and `Alert` (red).

### 3.2 2D View vs. 3D WebGL View
- **2D Interactive Mode (`@neo4j-nvl/react`)**: Supports mouse-wheel zoom, canvas drag panning, node dragging, single-click property inspection, and double-click dynamic neighborhood expansion (`GET /api/graph/expand/{node_id}` + `POST /api/graph/relationships`).
- **3D Interactive Mode (`@react-three/fiber` + `@react-three/drei`)**: Maps nodes onto concentric spherical coordinates (`positions` memo), renders lit metallic-roughness spheres with soft glow halos and 3D relationship lines, supports `OrbitControls` rotation/zoom, pulses nodes using `useFrame` when highlighted during What-If simulations, and enables `preserveDrawingBuffer: true` for sharp screenshot capture into Audit PDFs.

### 3.3 Property Inspector & Schema Explorer Drawer
- **Node & Edge Inspector**: Clicking any node or edge opens an overlay properties card (automatically filtering high-dimensional embedding arrays `fast_rp_embedding`, `fastrp_embedding`, `reasoning_embedding` for clarity).
- **Schema Explorer (`SchemaDrawer.tsx`)**: Triggered from topbar **About & schema** or footer **Explore the schema**, visualizing Neo4j node labels with live node counts, relationship patterns, indexes, and constraints from `GET /api/graph/schema`.

---

## 4. Decision Trace Explorer & Plain-Language Explanations

Implemented in [DecisionTracePanel.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/DecisionTracePanel.tsx).

- **In Graph vs. All Decisions**:
  - **In Graph**: Lists `:Decision` nodes currently present in the middle visualization.
  - **All Decisions**: Browses historical decisions persisted in Neo4j with one-click cohort filter pills: `All`, `Reviewed`, `Overrides`, `Pending Outcome`, and `Outcome Recorded`.
- **In Simple Words Card**: `buildSimpleExplanation` turns technical Neo4j properties, confidence scores, causal causes/effects, and human overrides into plain everyday takeaways right above technical metadata.
- **Full Audit Context**: Displays confidence & risk factor badges, complete reasoning text, connected **Causal Chain** cards (`▲ Causes` and `▼ Effects` via `/api/decisions/{decision_id}/causal-chain`), and **Similar Past Decisions** via hybrid vector+graph scoring (`/api/decisions/{decision_id}/similar`).
- **Quick Actions**: Every selected decision offers **← Back to list**, **Try What-If** (launching What-If Explorer pre-loaded with that case), and **Download Audit PDF** (plus compact one-click `PDF` buttons directly on list cards).

---

## 5. Closed-Loop Learning: Human Review & Real-World Outcome Tracking

Implemented across [ChatInterface.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ChatInterface.tsx), [DecisionTracePanel.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/DecisionTracePanel.tsx), [context_graph_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/context_graph_client.py), [vector_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/vector_client.py), and [main.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/main.py).

### 5.1 Step 1 — Human-in-the-Loop Review (Live Write-Back)
- Whenever the AI recommends an action (`Approve`, `Reject`, or `Escalate`), `HumanReviewCard` renders directly beneath the response.
- A reviewer enters their **Reviewer Name**, **Role**, and **Rationale**, and clicks one of the three decisions.
- **Override Detection**: If the human's choice differs from `ai_recommendation`, an amber **Human Override** warning banner appears (`Override detected...`) and the decision is marked `is_human_override = true`.
- Submitting calls `POST /api/decisions/review`:
  1. Writes the new `:Decision` node to Neo4j with full review properties (`ai_recommendation`, `human_decision`, `is_human_override`, `reviewed_by`, `reviewer_role`, `review_rationale`, `review_status: "reviewed"`, `reviewed_at`).
  2. Links relationships (`ABOUT` customer/account/transaction, `APPLIED_POLICY`, `PRECEDENT_FOR`).
  3. Builds enriched embedding text via `build_decision_embedding_text` and updates `d.reasoning_embedding` immediately (`update_decision_embedding`).
  4. Returns the refreshed subgraph so the live Context Graph shows the new decision right away.

### 5.2 Step 2 — Real-World Outcome Tracking
- Later (after a loan matures or an investigation concludes), reviewers open any decision in **Decision Trace** and record what happened in reality under **Real-World Outcome** (`PATCH /api/decisions/{decision_id}/outcome`):
  - Presets: **Loan Repaid**, **Loan Defaulted**, **Fraud Confirmed**, **False Positive**, **Compliant / No Issue**, **Escalated Issue**, or any custom outcome + optional `outcome_notes`.
- Updates `real_outcome`, `outcome_status`, `outcome_notes`, and `outcome_recorded_at` in Neo4j, and automatically re-generates `d.reasoning_embedding` via `build_decision_embedding_text` so semantic search indexes the outcome immediately.

### 5.3 Step 3 — Closed-Loop AI Learning Without Model Retraining
- When `search_decisions_semantic` or `find_precedents_hybrid` retrieves historical cases for future AI queries, `_enrich_precedent_record` classifies outcomes (`classify_outcome_sentiment` -> `positive`, `negative`, `neutral`, `unknown`), boosts verified/overridden precedents slightly (`+0.04` for recorded outcomes, `+0.02` for human overrides), and attaches explicit `learning_signal` strings (e.g., `ADVERSE OUTCOME WARNING (loan_defaulted): exercise heightened caution...`).
- `CONTEXT_GRAPH_SYSTEM_PROMPT` instructs Gemini to warn users explicitly when a similar past approval resulted in default/confirmed fraud, cite prior human overrides & rationales, and give stronger evidentiary weight to verified positive outcomes.
- Legacy seeded decisions without review/outcome properties are handled gracefully everywhere (`None`/`Not Recorded` safe).

---

## 6. What-If Explorer & Policy Impact Simulator (Read-Only Sandbox)

Implemented in [SimulatorDrawer.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/SimulatorDrawer.tsx), [simulator.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/simulator.py), and [context_graph_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/context_graph_client.py).

### 6.1 Strict Read-Only Isolation
All simulation paths (`get_case_simulation_context`, `get_policy_backtest_corpus`, `evaluate_case_what_if`, `find_tipping_points`, `run_policy_backtest`) execute **zero** Neo4j writes and **zero** vector index updates. Everything executes deterministically in memory (`<50ms` rule evaluation) with Gemini invoked only selectively when the user asks for an expanded AI narrative.

### 6.2 Mode 1: `1. Test One Decision` (Counterfactual Case Sandbox)
Designed for clarity so non-technical users understand every control immediately:
- **Live Answer Banner**: Automatically re-evaluates as sliders or toggles change (180ms debounce), comparing **Real Decision in System** (`Approved` / `Needs Review` / `Denied`) side-by-side with **What Would Happen Now**, accompanied by an **"In Simple Words"** causal takeaway.
- **Human-Friendly Controls**:
  - **Money Involved ($)** slider & input
  - **How Risky Is the Customer?** slider (`0–100%` color-coded into **Low Risk**, **Medium Risk**, **High Risk**)
  - **Active Warning Alerts** stepper
  - **Credit Score** & **Monthly Debt Load (%)** (displayed whenever present on credit cases)
  - **Warning Signs on This Case**: Translates technical flags (`high_amount`, `velocity_trigger`, `new_account`, `unusual_pattern`, `high_risk_country`, `new_device`, `round_amount`, `after_hours`) into plain toggleable English pills
  - **Pretend a Manager Gave Special Approval** toggle + 1-click **"Quick examples"** (*Cut amount in half*, *Clear warning alerts*, *Remove all flags*, *Add manager approval*)
- **"Show Me How This Gets Approved" (`find_tipping_points`)**: Runs fast binary searches across continuous variables (`requested_amount`, `customer_risk_score`) and discrete checks (alerts, credit score, warning flags, manager approval, combined fallback) to surface 1-click **`Try This`** recipes.
- **Collapsible Rule-by-Rule Checkup**: Lists individual checks (`Monetary Limit Check`, `Customer Risk Ceiling`, `Unresolved Alerts Tolerance`, `Credit Score`, `Debt-to-Income Ratio`, `Risk Indicators & Standing`, `Policy Exception Approval`) with `Passed` / `Needs Review` / `Failed` badges and data provenance notes.

### 6.3 Mode 2: `2. Test a Company Rule` (Historical Policy Backtesting)
- Parses baseline rule limits from `:Policy` nodes' `threshold_rules` JSON and `description` text (supporting both seeded JSON policies like `High-Value Transaction Review` and domain policies whose limits appear in prose).
- Lets users adjust **Maximum Amount Allowed ($)**, **Highest Customer Risk Allowed (%)**, **Max Open Alerts Allowed**, and **Let managers override borderline cases** — plus 1-click **"Make It Stricter"** / **"Make It More Flexible"** presets.
- Replays against up to 200 historical Neo4j decisions (`APPLIED_POLICY` + matching `category`) and displays:
  - **Past Cases Checked**, **Would Now Be Blocked** (*approved → rejected*), **Would Now Pass** (*rejected → approved*), and **Stay the Same**
  - Cross-referenced real-world outcome & human override tradeoff metrics (`adverse_prevented`, `clean_blocked`, `clean_unlocked`, `adverse_allowed`, `human_overrides_matched`)
  - Selective AI takeaway (`POST /api/simulate/policy-backtest/explain`) with deterministic fallback
  - Filterable affected customer rows with 1-click **Explain Simply** and **Test This Customer** (switching seamlessly into Mode 1).

### 6.4 2D/3D Graph Overlays & Natural-Language Chat Entry
- Active simulations display a glowing **`SIMULATION MODE (READ-ONLY)`** pill on the graph header (with an **Exit** button restoring the prior non-simulated graph).
- Modified `:Policy` nodes highlight in cyan (`#38bdf8`), flipped `:Decision` nodes turn emerald green (`#22c55e`) or red (`#ef4444`) and pulse in 3D, and flipped `APPLIED_POLICY`/`ABOUT` edges glow cyan.
- Users can also ask counterfactual questions in chat (*"What if the wire amount was half?"*); the `simulate_what_if` tool computes the counterfactual safely in memory and renders an **Open What-If Explorer** card.

---

## 7. One-Click Regulator-Ready Audit Dossier PDF Export

Implemented in [audit_pdf.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/audit_pdf.py), [auditExport.ts](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/lib/auditExport.ts), [DecisionTracePanel.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/DecisionTracePanel.tsx), and [ChatInterface.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ChatInterface.tsx).

### 7.1 Dual Export Modes (Persisted Decisions + Unsaved Live Evaluations)
- **Persisted/Historical Decisions**: `GET` or `POST /api/decisions/{decision_id}/audit-pdf` gathers Neo4j `:Decision`, entities, policies, causal/hybrid precedents, human review override, and real outcome metadata via `get_decision_audit_bundle`.
- **Live Chat AI Evaluations**: `POST /api/audit-pdf/export` supports exporting right after an AI evaluation (before Human Review is submitted) using exact chronological `tool_calls` + `ReviewContext` + Neo4j lookup (`get_live_audit_context`), or merging `tool_calls` with the saved `submittedReview.decisionId` after review submission.
- Downloads as `Audit_Dossier_<DecisionID>_<YYYY-MM-DD>.pdf` (`Content-Disposition`, `X-Audit-SHA256`, `X-Audit-Report-Id` exposed via CORS).

### 7.2 Print-Ready 7-Section Executive A4 Layout (`reportlab` + `pillow`)
1. **Header & Decision Summary Banner**: Deep slate navy header with `Report ID` (`AUD-YYYYMMDD-<8-hex>`), UTC generation timestamp, Decision ID, Domain Category, Primary Entity, AI Recommendation, Confidence/Risk Index, color-coded **FINAL VERDICT** box, connected entity strip, and conditional **Human Review / Real-World Outcome** callout.
2. **Key Reasons & Explainability Summary**: Full non-truncated **"In Simple Terms"** narrative plus bulleted key causal & adverse-action drivers.
3. **Visual Proof Graph Snapshot**: Captures live 2D/3D canvas PNG (only verified when the mounted canvas corresponds to the exported decision) framed inside the dossier; automatically renders a crisp high-contrast **vector subgraph diagram** (`_build_vector_proof_graph` via `reportlab.graphics.shapes.Drawing`) when the canvas is unmounted or called directly via API.
4. **Policies & Compliance Rules Evaluated**: Repeated-header table (`repeatRows=1`) listing evaluated policy rules, threshold vs. observed values, `Passed` / `Warning / Review` / `Violated` / `Exception Applied` statuses, and evaluation notes.
5. **Historical Precedents Cited**: Table of direct causal links (`PRECEDENT_FOR`/`INFLUENCED`/`CAUSED`) and hybrid similar precedents with recorded outcomes and override flags.
6. **Chronological AI Reasoning & Audit Trace**: Numbered verification steps (`#1, #2, ...`) built from live chat `tool_calls` or Neo4j verification provenance, Human Review override events, and Real Outcome updates.
7. **Audit Integrity Footer**: Custom two-pass `AuditIntegrityCanvas` drawing `Page X of Y`, `"AI-Assisted Decision Record · Regulator-Ready Explainability & Governance Audit Dossier"`, continuation page headers, and a deterministic 64-character **SHA-256** hash over canonicalized dossier records (`canonical_core`).

---

## 8. Graph Data Science (GDS) & Hybrid Vector Search

Implemented in [gds_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/gds_client.py) and [vector_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/vector_client.py).

- **Structural Algorithms (`gds_client.py`)**: FastRP structural embeddings (`128` dimensions), KNN (`HAS_SIMILAR_FACTORS` edges), Node Similarity (`SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH`), Louvain community clustering, and PageRank influence scoring.
- **Aura Graph Analytics Resilience**: When running against AuraDB / Aura Graph Analytics without mutable GDS graph projection support (`Aura Graph Analytics is versionless`), `gds_client.py` automatically falls back to direct Cypher queries so startup and all analytics endpoints succeed cleanly.
- **Hybrid Search (`vector_client.py`)**: Combines `decision_reasoning_idx` (`768d` Gemini semantic embeddings) with `decision_fastrp_idx` (`128d` structural FastRP cosine similarity) to rank both textually and topologically comparable precedents.

---

## 9. Neo4j Data Model & Database Indexing

Defined in [schema.cypher](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/cypher/schema.cypher) and auto-verified at startup by `context_graph_client.ensure_indexes()`:
- **Uniqueness Constraints**: 15 ID uniqueness constraints across `Person`, `Account`, `Transaction`, `Organization`, `Employee`, `Decision`, `DecisionContext`, `Precedent`, `Policy`, `Exception`, `Escalation`, `SupportTicket`, `Alert`, `AgentSession`, `Message`.
- **Property & Governance Indexes**: Name, email, account number, timestamps, `review_status`, `outcome_status`, `is_human_override`, and `policy_category`.
- **Vector Indexes (Cosine)**: `person_fastrp_idx`, `account_fastrp_idx`, `decision_fastrp_idx`, `transaction_fastrp_idx` (128d) and `decision_reasoning_idx`, `policy_description_idx` (768d).

---

## 10. UI Architecture, Theme System & Platform Reliability

- **3-Column Responsive Workspace ([page.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/app/page.tsx), [globals.css](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/app/globals.css))**: Collapsible **AI Assistant** (left), interactive **Context Graph 2D/3D** (center), and **Decision Trace** (right), plus Chakra UI v3 + `next-themes` Dark/Light theme toggle and live Neo4j/Backend connection status pill (`Connected` / `Database offline` / `Backend offline`).
- **Non-Blocking FastAPI Concurrency**: Synchronous Neo4j driver calls and Gemini SDK calls in streaming routes, simulator routes, and PDF export endpoints run via `asyncio.to_thread(...)` so `/health` polling and concurrent UI requests stay responsive.
- **Windows TLS Compatibility ([backend/app/__init__.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/__init__.py))**: Injects native OS certificates via `truststore.inject_into_ssl()` so Neo4j Aura `neo4j+s://` TLS handshakes work cleanly outside Docker on Windows.
- **Safe JSON & Neo4j Type Conversion**: Custom `convert_neo4j_value` / `_sse_json` serializes Neo4j `DateTime` / `Date` objects cleanly and strips bulky embedding vectors from visualization and chat payloads.
