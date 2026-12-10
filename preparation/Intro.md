# Context Graph — Spoken Interview Introduction

## Three-Minute Project Introduction

### Why

Most financial systems are built around the "State Clock"—relational tables show a customer's current balance, credit score, or loan status, but lose the causal story of *why* a decision happened at the moment it was made. For underwriting, fraud holds, and compliance reviews, auditors ask what risk signals and policies existed *when* the AI recommended an action, which past cases served as precedents, whether a human overrode it, and what happened afterward. Standard database logs can also be altered retroactively, and sharing traces across banks risks exposing PII. I built **Context Graph** as a full-stack prototype to capture that "Event Clock" as a verifiable graph.

### What

Context Graph lets a risk analyst investigate customers, loans, and transactions in a streaming Next.js workspace (`/workspace`, paired with a `/` overview) backed by FastAPI and Neo4j. In one interface, the analyst chats with a tool-calling agent, opens a glassmorphic 2D or 3D subgraph overlay to inspect causal links and policies, submits human overrides or real-world outcomes like repayment or fraud, runs read-only "What-If" and policy backtest simulations in INR, and exports regulator-style Audit Dossier PDFs. We also built a prototype Merkle-DAG sealing and zero-knowledge proof layer so an institution can prove a past decision wasn't tampered with and satisfied thresholds without revealing customer PII.

### How

The system is a Next.js 14 and FastAPI modular monolith talking to Neo4j. Sending raw multi-hop subgraphs to an LLM inflates token cost and breaks causal context when truncated, so I added an in-memory NumPy Topological Information Bottleneck compressor that scores relevance against a `beta` token budget and stitches bridge edges back in. For resilience, a round-robin Gemini pool automatically fails over to Groq or xAI Grok by translating tool schemas dynamically, alongside pure-Cypher fallbacks when Neo4j GDS or embeddings are unavailable.

Our strongest design decision was separating mutable entity state from cryptographic seals. Because customer scores and policies update legitimately over time, hashing live graph nodes creates false tamper alerts. Instead, we freeze an immutable `:DecisionSnapshot` with integer canonical JSON and `secp256k1` Pedersen commitments inside `G_context` at decision time, while subsequent reviews and outcomes append hash-chained, Ed25519-signed `:AuditAttestation` nodes. The trade-off is duplicating snapshot JSON per decision and relying on custom `coincurve` Schnorr and bit-decomposition proofs, which we clearly label as prototype, unaudited crypto.

### What Now

Today, it's a functional prototype with 45 API routes and 19 mocked unit tests covering LLM failover, TIB compression, and Merkle/ZK tamper checks. Its largest production gaps are security and concurrency: there is no API authentication or RBAC yet, `execute_cypher` needs strict read-only isolation, and Ed25519 keys live on local disk rather than KMS. Next, I would add JWT/OIDC auth with verified reviewer identity, unify Neo4j writes inside async ACID transactions, and add live integration and UI tests—and I'd be glad to dive into any part of the architecture.

---

## Thirty-Second Version

Context Graph is a financial decision-intelligence prototype I built with Next.js, FastAPI, and Neo4j to solve the "Event Clock" problem—recording *why* an AI or analyst approved a loan or flagged a UPI transaction, which policies and precedents applied, and what happened afterward. It pairs a streaming Gemini-and-Groq tool-calling agent with an in-memory Topological Information Bottleneck subgraph compressor, a read-only counterfactual What-If simulator, and ReportLab audit PDF export. To prevent retroactive tampering without false alarms when customer records evolve, we freeze immutable decision snapshots in a SHA-256 Merkle-DAG and anchor prototype `secp256k1` zero-knowledge proofs directly to sealed commitments.

---

## Key Points to Remember

1. **State Clock vs Event Clock:** Databases track current state; Context Graph stores causal links (`ABOUT`, `APPLIED_POLICY`, `CAUSED`, `PRECEDENT_FOR`) plus human overrides and real-world outcomes.
2. **Core Stack:** Next.js 14 (`/workspace`, 2D NVL + 3D R3F overlay) -> FastAPI (45 routes, SSE streaming) -> Neo4j (graph + `768d` vectors + GDS with Cypher fallbacks).
3. **LLM & TIB Pipeline:** Multi-key Gemini primary with Groq/xAI tool-schema translation failover; NumPy TIB compressor (`I_hat - beta * cost`) prunes noise while stitching bridge edges.
4. **Best Engineering Decision (Crypto Split):** Freeze `:DecisionSnapshot` + sealed Pedersen commitments at AI time; append human reviews/outcomes as hash-chained Ed25519 `:AuditAttestation` nodes so live `:Person`/`:Policy` updates don't break historical seals.
5. **Read-Only Shadow Simulator:** `simulator.py` tests borrower What-Ifs and portfolio policy backtests purely in memory—never mutating Neo4j.
6. **Proactive Honesty on Stage & Gaps:** Prototype / unaudited ZK crypto (`coincurve`), no auth/RBAC yet, local `.keys/` storage, mocked `unittest` suite only (no live Neo4j/UI tests yet).
7. **Logical Next Steps:** Auth + verified reviewer identity -> read-only Cypher guard + unified async Neo4j transactions -> KMS & audited ZK backend.
