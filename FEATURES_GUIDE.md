# Context Graph — Complete Feature Guide & Technical Reference

This document provides an in-depth explanation of every capability, workflow, architecture layer, UI component, backend engine, and Neo4j data structure implemented across the **Context Graph** Decision Intelligence platform.

---

## Table of Contents
1. [Platform Vision & Architecture](#1-platform-vision--architecture)
2. [AI Decision Intelligence Assistant & LLM Failover](#2-ai-decision-intelligence-assistant--llm-failover)
3. [Topological Information Bottleneck (TIB) Context Compression](#3-topological-information-bottleneck-tib-context-compression)
4. [Interactive 2D & 3D Context Graph Visualizer](#4-interactive-2d--3d-context-graph-visualizer)
5. [Decision Trace Explorer & Plain-Language Explanations](#5-decision-trace-explorer--plain-language-explanations)
6. [Closed-Loop Learning: Human Review & Real-World Outcome Tracking](#6-closed-loop-learning-human-review--real-world-outcome-tracking)
7. [What-If Explorer & Policy Impact Simulator (INR Sandbox)](#7-what-if-explorer--policy-impact-simulator-inr-sandbox)
8. [One-Click Regulator-Ready Audit Dossier PDF Export](#8-one-click-regulator-ready-audit-dossier-pdf-export)
9. [Graph Data Science (GDS) & Hybrid Vector Search](#9-graph-data-science-gds--hybrid-vector-search)
10. [Neo4j Data Model & Indian INR Dataset](#10-neo4j-data-model--indian-inr-dataset)
11. [UI Architecture, Theme System & Platform Reliability](#11-ui-architecture-theme-system--platform-reliability)

---

## 1. Platform Vision & Architecture

Traditional databases only record **what is true right now** (*State Clock* — current account balance, risk tier, status). **Context Graphs** record the **Event Clock**: *why* each decision happened, *which rules* were checked, *which historical precedents* influenced it, *whether a human reviewer overrode the AI*, and *what happened afterward in reality*.

```text
┌────────────────────────────────────┐
│        Frontend (Next.js 14)       │
│  / Overview · /workspace · Overlay │
│  - AI Assistant + TIB Presets      │
│  - 2D NVL & 3D WebGL Ghost Overlay │
│  - Decision Trace & TIB Telemetry  │
│  - What-If Explorer Drawer (₹)     │
│  - Schema Explorer & PDF Export    │
└─────────────────┬──────────────────┘
                  │ HTTP + Server-Sent Events (SSE)
                  ▼
┌────────────────────────────────────┐
│        Backend (FastAPI Py3.13)    │
│  - Gemini Agent + Groq/Grok Pool   │
│  - TIB Compression Engine (NumPy)  │
│  - ContextGraphClient (Neo4j)      │
│  - Shadow Simulator Engine (INR)   │
│  - ReportLab Audit Dossier Engine  │
│  - Vector & GDS Analytics Clients  │
└─────────────────┬──────────────────┘
                  │ Bolt TLS (truststore) + Vector/Cypher
                  ▼
┌────────────────────────────────────┐
│       Neo4j AuraDB / Neo4j 5       │
│  283 Indian INR Nodes · 599 Rels   │
│  768d Text + 128d FastRP Vectors   │
└────────────────────────────────────┘
```

---

## 2. AI Decision Intelligence Assistant & LLM Failover

Implemented in [ChatInterface.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ChatInterface.tsx), [agent.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/agent.py), [gemini_pool.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/gemini_pool.py), and [llm_fallback.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/llm_fallback.py).

### 2.1 Real-Time Streaming & Multi-Stage Event Pipeline
Queries run via `POST /api/chat/stream` using Server-Sent Events (SSE) and emit structured lifecycle events:
- `agent_context`: Exposes the active system prompt, primary Gemini model, fallback provider/model, TIB preset config, and the 13 agent tools inside a collapsible **Agent Context** card.
- `tool_use` & `tool_result`: Streams live tool calls and structured results inside **Tool Calls** disclosures.
- `tib_telemetry`: Streams real-time compression metrics (`raw_tokens`, `compressed_tokens`, `token_reduction_pct`, `kept_node_count`, `pruned_node_count`, `compression_latency_ms`) and candidate `tib_overlay` states.
- `text`: Streams assistant prose formatted with `react-markdown` + `remark-gfm` cleanly across light and dark themes.
- `review_context`: Emitted when `_extract_review_context` identifies an actionable case evaluation (`approval`, `rejection`, or `escalation`), triggering the inline **Human Review** card.
- `simulation_context`: Emitted when the agent invokes `simulate_what_if`, syncing overlays directly to the graph and offering a 1-click **Open What-If Explorer** card.
- `done` / `ping`: Finalizes tool call logs, TIB telemetry, and keepalive during multi-hop graph reasoning.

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

### 2.5 Multi-Key Pool & Automatic Gemini → Groq / xAI Grok Failover
- [gemini_pool.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/gemini_pool.py): `RotatingKeyPool` and `GeminiKeyPool` parse keys from `GOOGLE_API_KEYS`, `GOOGLE_API_KEY`, `GEMINI_API_KEYS`, `GEMINI_API_KEY`, and numbered keys (`*_1`, `*_2`), rotating automatically on quota exhaustion (`429`) or transient failures.
- [llm_fallback.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/llm_fallback.py): `LLMFallbackClient` automatically translates Gemini `FunctionDeclaration` schemas and multi-turn tool call transcripts into OpenAI-compatible Chat Completions requests for **Groq Cloud** (`GROQ_API_KEY` / `openai/gpt-oss-120b`) or **xAI Grok** (`GROK_API_KEY` / `grok-3-mini`) whenever Gemini fails or times out.
- [vector_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/vector_client.py): `_keyword_fallback_decisions` executes a Cypher token-matching fallback cleanly if Gemini embedding calls are unavailable.

---

## 3. Topological Information Bottleneck (TIB) Context Compression

Implemented in [context_compressor.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/context_compressor.py), [context_graph_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/context_graph_client.py), [agent.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/agent.py), [DecisionTracePanel.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/DecisionTracePanel.tsx), [ContextGraphOverlay.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ContextGraphOverlay.tsx), [ContextGraphView.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ContextGraphView.tsx), and [Graph3DView.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/Graph3DView.tsx).

### 3.1 Three-Stage Optimization Engine (`context_compressor.py`)
TIB runs strictly read-only in Python/NumPy (`0` Neo4j writes, `0` extra LLM calls) between subgraph retrieval and LLM prompt construction, solving $\max_{G_{\text{sub}} \subseteq G} [\hat{I}(G_{\text{sub}}; Q) - \beta \cdot \text{TokenCost}(G_{\text{sub}})]$:
- **Stage A — Deep Acquisition & Prompt Token Estimation:** `context_graph_client.get_candidate_subgraph_for_entities` retrieves 2–3 hop neighborhoods (`~100` nodes) and extracts `768d` semantic and `128d` FastRP structural vectors into an internal backend lookup before `convert_node_properties` strips vectors from API/UI payloads. `estimate_text_tokens` scores serialized canonical prompt cost per node and incident edge.
- **Stage B — Submodular Mutual Information & Redundancy Kernel:** Combines query cosine similarity + hashed lexical matching (`128d`), BFS anchor hop distance decay ($0.58^d$), FastRP structural affinity, degree centrality, and domain salience weighting (`Policy`, high-severity `Alert`, `is_human_override`, and adverse `real_outcome` decisions), attenuated by a vectorized $N \times N$ peer-similarity kernel $K(u, v)$ so near-duplicate transactions and redundant precedents yield sharply diminishing marginal gain $\Delta I(v \mid S, Q)$.
- **Stage C — Greedy Subgraph Selection & Bridge Preservation:** Iteratively selects the highest net-gain nodes up to an optional `max_context_tokens` cap, then runs shortest-hop, lowest-cost BFS (`_preserve_bridges`) inside candidate graph $G$ to retain connecting bridge nodes (`tib_role = "bridge"`) so multi-hop causal chains never fracture.

### 3.2 Simple Presets, Incremental Turn Context & Live Preview
- **UI Presets (`TIB_MODE_PRESETS`):** Above the chat input, users toggle **TIB Compression: ON / OFF** and choose **Low** (`β = 0.25`), **Balanced** (`β = 0.50`, default), or **Tight** (`β = 1.00`).
- **Incremental Turn Compression:** `_TurnTibState` deduplicates already-emitted kept nodes across multi-tool iterations (`emitted_context_node_ids`) and compacts repetitive decision prose, preventing context bloat on tight token-per-minute limits (e.g., Groq's 8,000 TPM tier).
- **Standalone Preview (`POST /api/tib/compress-preview`):** Returns exact `candidate_graph`, `compressed_graph`, before/after prompt previews, `telemetry`, and `overlay` without calling an LLM or mutating Neo4j.
- **TIB Telemetry Card & 2D/3D Pruned Overlay:** `TibTelemetryCard` displays prompt tokens (`raw → compressed`), `% Tokens Saved`, node counts (`kept / raw` + bridge count), latency (`ms`), objective score, and expandable keep/prune reasons (`high_redundancy`, `low_info_per_token`, `threshold cutoff`, `budget_limit`). The 2D/3D graph modal provides a **Ghosted / Show Pruned (N)** toggle drawing pruned candidates semi-transparently (`disabled: true` in NVL, `opacity: 0.22` in Three.js) alongside click-to-inspect TIB node scores.

---

## 4. Interactive 2D & 3D Context Graph Visualizer

Implemented in [ContextGraphOverlay.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ContextGraphOverlay.tsx), [ContextGraphView.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ContextGraphView.tsx), [Graph3DView.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/Graph3DView.tsx), and [SchemaDrawer.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/SchemaDrawer.tsx).

### 4.1 Node Styling & Human-Readable Captions
`getNodeCaption` derives clear labels instead of raw UUIDs across every node type:
- `Person` / `Organization` / `Employee` / `Policy` -> `properties.name`
- `Account` -> `properties.account_number` (e.g., `HDFC-4010`, `SBI-4011`)
- `Transaction` -> `type · ₹amount` (Indian `en-IN` formatting, e.g. `₹1,65,000`) or `transaction_id`
- `Decision` -> human-formatted `decision_type` (`approval`, `rejection`, `escalation`, `exception`)
- Color palette differentiates `Person` (blue), `Organization` (teal), `Account` (green), `Transaction` (orange), `Decision` (violet), `Policy` (amber), and `Alert` (red), plus `[Bridge]` (amber highlight) and `[Pruned]` (ghosted slate) overlays when TIB is active.

### 4.2 2D View vs. 3D WebGL View
- **2D Interactive Mode (`@neo4j-nvl/react`)**: Supports mouse-wheel zoom, canvas drag panning, node dragging, single-click property inspection, double-click dynamic neighborhood expansion (`GET /api/graph/expand/{node_id}` + `POST /api/graph/relationships`), and `disabled` ghosting for TIB-pruned candidates.
- **3D Interactive Mode (`@react-three/fiber` + `@react-three/drei`)**: Maps nodes onto concentric spherical coordinates (`positions` memo), renders lit metallic-roughness spheres with soft glow halos and 3D relationship lines, supports `OrbitControls` rotation/zoom, pulses nodes using `useFrame` during What-If simulations, renders TIB-pruned nodes semi-transparently (`opacity: 0.22`), and enables `preserveDrawingBuffer: true` for crisp screenshot capture into Audit PDFs.

### 4.3 Property Inspector & Schema Explorer Drawer
- **Node & Edge Inspector**: Clicking any node or edge opens an overlay properties card displaying TIB decision metadata (status/role, relevance, marginal gain `ΔI`, token cost, and keep/prune reason) while filtering raw embedding arrays (`fast_rp_embedding`, `fastrp_embedding`, `reasoning_embedding`).
- **Schema Explorer (`SchemaDrawer.tsx`)**: Triggered from topbar **Schema**, visualizing Neo4j node labels with live node counts, relationship patterns, indexes, and constraints from `GET /api/graph/schema`.

---

## 5. Decision Trace Explorer & Plain-Language Explanations

Implemented in [DecisionTracePanel.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/DecisionTracePanel.tsx).

- **In Graph vs. All Decisions**:
  - **In Graph**: Lists `:Decision` nodes currently present in the active visualization.
  - **All Decisions**: Browses historical decisions persisted in Neo4j with one-click cohort filter pills: `All`, `Reviewed`, `Overrides`, `Pending Outcome`, and `Outcome Recorded`.
- **TIB Compression Card (`TibTelemetryCard`)**: Displays active TIB mode (`Low`, `Balanced`, `Tight`, or `TIB OFF`), prompt token savings, kept/bridge/pruned node breakdown, latency, objective score, and 1-click live re-scoring via `/api/tib/compress-preview`.
- **In Simple Words Card**: `buildSimpleExplanation` turns technical Neo4j properties, confidence scores, causal causes/effects, and human overrides into plain everyday takeaways right above technical metadata.
- **Full Audit Context**: Displays confidence & risk factor badges, complete reasoning text, connected **Causal Chain** cards (`▲ Causes` and `▼ Effects` via `/api/decisions/{decision_id}/causal-chain`), and **Similar Past Decisions** via hybrid vector+graph scoring (`/api/decisions/{decision_id}/similar`).
- **Quick Actions**: Every selected decision offers **← Back**, **View Graph** (opens the 2D/3D `ContextGraphOverlay`), **What-If**, and **Audit PDF** (plus compact one-click `PDF` buttons directly on list cards).

---

## 6. Closed-Loop Learning: Human Review & Real-World Outcome Tracking

Implemented across [ChatInterface.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ChatInterface.tsx), [DecisionTracePanel.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/DecisionTracePanel.tsx), [context_graph_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/context_graph_client.py), [vector_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/vector_client.py), and [main.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/main.py).

### 6.1 Step 1 — Human-in-the-Loop Review (Live Write-Back)
- Whenever the AI recommends an action (`Approve`, `Reject`, or `Escalate`), `HumanReviewCard` renders directly beneath the response.
- A reviewer enters their **Reviewer Name**, **Role**, and **Rationale**, and clicks one of the three decisions.
- **Override Detection**: If the human's choice differs from `ai_recommendation`, an amber **Human Override** warning banner appears (`Override detected...`) and the decision is marked `is_human_override = true`.
- Submitting calls `POST /api/decisions/review`:
  1. Writes the new `:Decision` node to Neo4j with full review properties (`ai_recommendation`, `human_decision`, `is_human_override`, `reviewed_by`, `reviewer_role`, `review_rationale`, `review_status: "reviewed"`, `reviewed_at`).
  2. Links relationships (`ABOUT` customer/account/transaction, `APPLIED_POLICY`, `PRECEDENT_FOR`).
  3. Builds enriched embedding text via `build_decision_embedding_text` and updates `d.reasoning_embedding` immediately (`update_decision_embedding`).
  4. Returns the refreshed subgraph so the live Context Graph shows the new decision right away.

### 6.2 Step 2 — Real-World Outcome Tracking
- Later (after a loan matures or an investigation concludes), reviewers open any decision in **Decision Trace** and record what happened in reality under **Real-World Outcome** (`PATCH /api/decisions/{decision_id}/outcome`):
  - Presets: **Loan Repaid**, **Loan Defaulted**, **Fraud Confirmed**, **False Positive**, **Compliant / No Issue**, **Escalated Issue**, or any custom outcome + optional `outcome_notes`.
- Updates `real_outcome`, `outcome_status`, `outcome_notes`, and `outcome_recorded_at` in Neo4j, and automatically re-generates `d.reasoning_embedding` via `build_decision_embedding_text` so semantic search indexes the outcome immediately.

### 6.3 Step 3 — Closed-Loop AI Learning Without Model Retraining
- When `search_decisions_semantic` or `find_precedents_hybrid` retrieves historical cases for future AI queries, `_enrich_precedent_record` classifies outcomes (`classify_outcome_sentiment` -> `positive`, `negative`, `neutral`, `unknown`), boosts verified/overridden precedents slightly (`+0.04` for recorded outcomes, `+0.02` for human overrides), and attaches explicit `learning_signal` strings (e.g., `ADVERSE OUTCOME WARNING (loan_defaulted): exercise heightened caution...`).
- `CONTEXT_GRAPH_SYSTEM_PROMPT` instructs the AI to warn users explicitly when a similar past approval resulted in default/confirmed fraud, cite prior human overrides & rationales, and give stronger evidentiary weight to verified positive outcomes.
- Legacy seeded decisions without review/outcome properties are handled gracefully everywhere (`None`/`Not Recorded` safe).

---

## 7. What-If Explorer & Policy Impact Simulator (INR Sandbox)

Implemented in [SimulatorDrawer.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/SimulatorDrawer.tsx), [simulator.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/simulator.py), and [context_graph_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/context_graph_client.py).

### 7.1 Strict Read-Only Isolation
All simulation paths (`get_case_simulation_context`, `get_policy_backtest_corpus`, `evaluate_case_what_if`, `find_tipping_points`, `run_policy_backtest`) execute **zero** Neo4j writes and **zero** vector index updates. Amounts and policy thresholds format natively in **Indian Rupees (`₹` / `en-IN`, via `format_inr`)**, and selective narratives run via `llm_client` (Gemini → Groq/Grok fallback).

### 7.2 Mode 1: `1. Test One Decision` (Counterfactual Case Sandbox)
Designed for clarity so non-technical users understand every control immediately:
- **Live Answer Banner**: Automatically re-evaluates as sliders or toggles change (180ms debounce), comparing **Real Decision in System** (`Approved` / `Needs Review` / `Denied`) side-by-side with **What Would Happen Now**, accompanied by an **"In Simple Words"** causal takeaway.
- **Human-Friendly Controls**:
  - **Money Involved (`₹`)** slider & input (`₹5,000` steps, `en-IN` formatting)
  - **How Risky Is the Customer?** slider (`0–100%` color-coded into **Low Risk**, **Medium Risk**, **High Risk**)
  - **Active Warning Alerts** stepper
  - **Credit Score (CIBIL)** & **Monthly Debt Load (%)** (displayed whenever present on credit cases)
  - **Warning Signs on This Case**: Translates technical flags (`high_amount`, `velocity_trigger`, `new_account`, `unusual_pattern`, `high_risk_country`, `new_device`, `round_amount`, `after_hours`) into plain toggleable English pills
  - **Pretend a Manager Gave Special Approval** toggle + 1-click **"Quick examples"** (*Cut amount in half*, *Clear warning alerts*, *Remove all flags*, *Add manager approval*)
- **"Show Me How This Gets Approved" (`find_tipping_points`)**: Runs fast binary searches across continuous variables (`requested_amount`, `customer_risk_score`) and discrete checks (alerts, CIBIL score, warning flags, manager approval, combined fallback) to surface 1-click **`Try This`** recipes.
- **Collapsible Rule-by-Rule Checkup**: Lists individual checks (`Monetary Limit Check`, `Customer Risk Ceiling`, `Unresolved Alerts Tolerance`, `Credit Score`, `Debt-to-Income Ratio`, `Risk Indicators & Standing`, `Policy Exception Approval`) with `Passed` / `Needs Review` / `Failed` badges and data provenance notes.

### 7.3 Mode 2: `2. Test a Company Rule` (Historical Policy Backtesting)
- Parses baseline rule limits from `:Policy` nodes' `threshold_rules` JSON and `description` text in INR (e.g. `Credit Card Limit Upgrade Rule`, `Standard Personal Loan Approval Rule`, `RBI Overseas Remittance & Student Fee Rule`).
- Lets users adjust **Maximum Amount Allowed (`₹`)**, **Highest Customer Risk Allowed (%)**, **Max Open Alerts Allowed**, and **Let managers override borderline cases** — plus 1-click **"Make It Stricter"** / **"Make It More Flexible"** presets.
- Replays against up to 200 historical Neo4j decisions (`APPLIED_POLICY` + matching `category`) and displays:
  - **Past Cases Checked**, **Would Now Be Blocked** (*approved → rejected*), **Would Now Pass** (*rejected → approved*), and **Stay the Same**
  - Cross-referenced real-world outcome & human override tradeoff metrics (`adverse_prevented`, `clean_blocked`, `clean_unlocked`, `adverse_allowed`, `human_overrides_matched`)
  - Selective AI takeaway (`POST /api/simulate/policy-backtest/explain`) with deterministic fallback
  - Filterable affected customer rows with 1-click **Explain Simply** and **Test This Customer** (switching seamlessly into Mode 1).

### 7.4 2D/3D Graph Overlays & Natural-Language Chat Entry
- Active simulations display a glowing **`SIMULATION MODE (READ-ONLY)`** pill on the graph header (with an **Exit** button restoring the prior non-simulated graph).
- Modified `:Policy` nodes highlight in cyan (`#38bdf8`), flipped `:Decision` nodes turn emerald green (`#22c55e`) or red (`#ef4444`) and pulse in 3D, and flipped `APPLIED_POLICY`/`ABOUT` edges glow cyan.
- Users can also ask counterfactual questions in chat (*"What if Vikram Patel reduced the loan request?"*); the `simulate_what_if` tool computes the counterfactual safely in memory and renders an **Open What-If Explorer** card.

---

## 8. One-Click Regulator-Ready Audit Dossier PDF Export

Implemented in [audit_pdf.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/audit_pdf.py), [auditExport.ts](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/lib/auditExport.ts), [DecisionTracePanel.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/DecisionTracePanel.tsx), and [ChatInterface.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ChatInterface.tsx).

### 8.1 Dual Export Modes & ReportLab `INR ` Normalization
- **Persisted/Historical Decisions**: `GET` or `POST /api/decisions/{decision_id}/audit-pdf` gathers Neo4j `:Decision`, entities, policies, causal/hybrid precedents, human review override, and real outcome metadata via `get_decision_audit_bundle`.
- **Live Chat AI Evaluations**: `POST /api/audit-pdf/export` supports exporting right after an AI evaluation (before or after Human Review submission) using exact chronological `tool_calls` + `ReviewContext` + Neo4j lookup (`get_live_audit_context`).
- **Clean Typography Safety**: Because built-in Type1 Helvetica PDF fonts lack the Unicode `₹` glyph (`U+20B9`), `_esc` and `format_inr(..., prefix="INR ")` automatically normalize currency amounts to crisp `INR ` strings (`INR 7,80,000`) with zero missing-glyph boxes.

### 8.2 Print-Ready 7-Section Executive A4 Layout (`reportlab` + `pillow`)
1. **Header & Decision Summary Banner**: Deep slate navy header with `Report ID` (`AUD-YYYYMMDD-<8-hex>`), UTC generation timestamp, Decision ID, Domain Category, Primary Entity, AI Recommendation, Confidence/Risk Index, color-coded **FINAL VERDICT** box, connected entity strip, and conditional **Human Review / Real-World Outcome** callout.
2. **Key Reasons & Explainability Summary**: Full non-truncated **"In Simple Terms"** narrative plus bulleted key causal & adverse-action drivers.
3. **Visual Proof Graph Snapshot**: Captures live 2D/3D canvas PNG when mounted or renders a crisp high-contrast **vector subgraph diagram** (`_build_vector_proof_graph` via `reportlab.graphics.shapes.Drawing`) directly from Neo4j relationships.
4. **Policies & Compliance Rules Evaluated**: Repeated-header table (`repeatRows=1`) listing evaluated policy rules, INR threshold vs. observed values, `Passed` / `Warning / Review` / `Violated` / `Exception Applied` statuses, and evaluation notes.
5. **Historical Precedents Cited**: Table of direct causal links (`PRECEDENT_FOR`/`INFLUENCED`/`CAUSED`) and hybrid similar precedents with recorded outcomes and override flags.
6. **Chronological AI Reasoning & Audit Trace**: Numbered verification steps (`#1, #2, ...`) built from live chat `tool_calls` or Neo4j verification provenance, Human Review override events, and Real Outcome updates.
7. **Audit Integrity Footer**: Custom two-pass `AuditIntegrityCanvas` drawing `Page X of Y`, `"AI-Assisted Decision Record · Regulator-Ready Explainability & Governance Audit Dossier"`, continuation page headers, and a deterministic 64-character **SHA-256** hash over canonicalized dossier records (`canonical_core`).

---

## 9. Graph Data Science (GDS) & Hybrid Vector Search

Implemented in [gds_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/gds_client.py) and [vector_client.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/vector_client.py).

- **Structural Algorithms (`gds_client.py`)**: FastRP structural embeddings (`128` dimensions), KNN (`HAS_SIMILAR_FACTORS` edges), Node Similarity (`SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH`), Louvain community clustering, and PageRank influence scoring.
- **Aura Graph Analytics Resilience**: When running against AuraDB / Aura Graph Analytics without mutable GDS graph projection support (`Aura Graph Analytics is versionless`), `gds_client.py` automatically falls back to direct Cypher queries so startup and all analytics endpoints succeed cleanly.
- **Hybrid Search + Keyword Fallback (`vector_client.py`)**: Combines `decision_reasoning_idx` (`768d` Gemini semantic embeddings) with `decision_fastrp_idx` (`128d` structural FastRP cosine similarity) and falls back gracefully to `_keyword_fallback_decisions` if embeddings fail.

---

## 10. Neo4j Data Model & Indian INR Dataset

- **Clean Indian INR Seeder ([generate_indian_data.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/scripts/generate_indian_data.py))**: Seeds **283 nodes** and **599 relationships** designed for clear readability across chat, graphs, What-If, and Audit PDFs:
  - `25` People (e.g., *Ashik Hegde*, *Aarav Sharma*, *Priya Nair*, *Vikram Patel*), `10` Organizations, `6` Employees, `45` INR Accounts (`HDFC`, `SBI`, `ICICI`, `Zerodha`), `105` INR Transactions, `14` Alerts, `10` Support Tickets, `8` Indian Policies (*RBI Overseas Remittance & Student Fee Rule*, *KYC & Aadhaar/PAN Update Rule*, *Credit Card Limit Upgrade Rule*, *SEBI Margin Rule*, etc.), and `60` plain-English Decisions (`reasoning_summary` + `plain_summary` + `768d` + `128d` embeddings).
- **Schema & Indexes ([schema.cypher](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/cypher/schema.cypher))**: 15 uniqueness constraints, property & governance indexes (`review_status`, `outcome_status`, `is_human_override`, `policy_category`), and cosine vector indexes (`person_fastrp_idx`, `account_fastrp_idx`, `decision_fastrp_idx`, `transaction_fastrp_idx` 128d; `decision_reasoning_idx`, `policy_description_idx` 768d).

---

## 11. UI Architecture, Theme System & Platform Reliability

- **Multi-Page App & Responsive Workspace ([LandingPage.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/LandingPage.tsx), [WorkspaceView.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/WorkspaceView.tsx), [ContextGraphOverlay.tsx](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/components/ContextGraphOverlay.tsx), [globals.css](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/frontend/app/globals.css))**: Editorial `/` landing overview with Indian INR sample cards; collapsible `/workspace` (`AI Assistant` + `Decision Trace` + on-demand full-screen 2D/3D `ContextGraphOverlay` modal); `/dashboard` redirect to `/workspace`; Chakra UI v3 + `next-themes` Dark/Light toggle; live Neo4j & Backend health status pill.
- **Automated Verification Suite ([test_tib_compressor.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/tests/test_tib_compressor.py), [test_llm_fallback.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/tests/test_llm_fallback.py), [benchmark_tib.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/scripts/benchmark_tib.py))**: 14 offline `unittest` assertions plus reproducible live Neo4j / `--mock` TIB compression benchmarks.
- **Non-Blocking FastAPI Concurrency & Windows TLS ([backend/app/__init__.py](file:///C:/Users/Dell/Downloads/context-graph-demo-ui-change/backend/app/__init__.py))**: Synchronous Neo4j/LLM/PDF work runs inside `asyncio.to_thread(...)` while `truststore.inject_into_ssl()` ensures Neo4j Aura TLS works seamlessly outside Docker on Windows.
- **Safe JSON & Neo4j Serialization**: `convert_neo4j_value` / `_sse_json` serialize Neo4j `DateTime` / `Date` types cleanly and isolate vector arrays inside backend memory so large embeddings never leak to frontend or LLM prompts.
