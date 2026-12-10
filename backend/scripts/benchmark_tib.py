"""
Reproducible Benchmark & Evaluation Script for Topological Information Bottleneck (TIB).

Usage:
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\benchmark_tib.py
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\benchmark_tib.py --mock
    backend\\.venv\\Scripts\\python.exe backend\\scripts\\benchmark_tib.py --json

Sweeps beta across [0.0, 0.25, 0.50, 1.00] over representative multi-hop queries and prints
token reduction, subgraph pruning counts, bridge stitching, connectivity preservation, and solver latency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.context_compressor import context_compressor

BENCHMARK_QUERIES = [
    (
        "Aarav Personal Loan",
        "Should we approve a ₹4,50,000 personal loan for Aarav Sharma? What do his past records say?",
    ),
    (
        "Ashik Hegde Audit",
        "Show me Ashik Hegde's profile, bank accounts, and past decisions",
    ),
    (
        "Priya Late-Night UPI",
        "Priya Nair wants to send ₹1,65,000 via UPI late at night. Should we allow or hold it?",
    ),
    (
        "Vikram Business Loan",
        "Vikram Patel applied for a ₹12,50,000 business loan. Check if any rules block it and what precedents exist.",
    ),
    (
        "RBI FEMA & Card Upgrades",
        "Review recent credit card limit upgrade escalations and RBI FEMA overseas transfer compliance rules",
    ),
]

BETA_SWEEP = [0.0, 0.25, 0.50, 1.00]


def _build_deterministic_mock_subgraph(query_label: str, idx: int) -> tuple[dict, dict, list[str]]:
    """Generate a deterministic 32-node multi-hop financial subgraph when Neo4j is offline (--mock)."""
    anchor_id = f"mock-per-{idx}"
    acc_id = f"mock-acc-{idx}"
    pol_id = f"mock-pol-{idx}"
    dec_main = f"mock-dec-main-{idx}"
    alert_id = f"mock-alt-{idx}"

    nodes = [
        {
            "id": anchor_id,
            "labels": ["Person"],
            "properties": {
                "id": anchor_id,
                "name": query_label.split()[0],
                "credit_score": 760,
                "risk_score": 0.22,
                "city": "Bengaluru",
            },
        },
        {
            "id": acc_id,
            "labels": ["Account"],
            "properties": {
                "id": acc_id,
                "account_number": f"HDFC-{4000 + idx}",
                "account_type": "savings",
                "bank_name": "HDFC Bank",
                "balance": 840000,
                "risk_tier": "low",
            },
        },
        {
            "id": pol_id,
            "labels": ["Policy"],
            "properties": {
                "id": pol_id,
                "category": "credit" if "Loan" in query_label or "Card" in query_label else "fraud",
                "name": f"Indian Rule for {query_label}",
                "description": "Compliance threshold INR 5,00,000; KYC and CIBIL verification required before release.",
            },
        },
        {
            "id": dec_main,
            "labels": ["Decision"],
            "properties": {
                "id": dec_main,
                "category": "credit",
                "decision_type": "escalation",
                "status": "escalated",
                "reasoning": f"Evaluated {query_label} against policy thresholds with human review note.",
                "is_human_override": True,
                "human_decision": "approval",
                "real_outcome": "loan_repaid",
                "confidence_score": 0.87,
            },
        },
        {
            "id": alert_id,
            "labels": ["Alert"],
            "properties": {
                "id": alert_id,
                "alert_number": f"ALT-MOCK-{idx}",
                "alert_type": "threshold_check",
                "severity": "high",
                "status": "open",
                "description": f"Monitoring trigger for {query_label}",
            },
        },
    ]

    edges = [
        {"id": f"e-own-{idx}", "type": "OWNS_ACCOUNT", "startNodeId": anchor_id, "endNodeId": acc_id, "properties": {}},
        {"id": f"e-abt-{idx}", "type": "ABOUT", "startNodeId": dec_main, "endNodeId": anchor_id, "properties": {}},
        {"id": f"e-pol-{idx}", "type": "APPLIED_POLICY", "startNodeId": dec_main, "endNodeId": pol_id, "properties": {}},
        {"id": f"e-alt-{idx}", "type": "TRIGGERED_BY", "startNodeId": alert_id, "endNodeId": acc_id, "properties": {}},
    ]

    node_embs = {
        pol_id: {"semantic": [0.85, 0.40, 0.15, 0.10], "structural": [0.7, 0.4, 0.2]},
        dec_main: {"semantic": [0.65, 0.60, 0.30, 0.15], "structural": [0.5, 0.7, 0.3]},
    }

    # Add 15 near-duplicate routine UPI transactions
    for k in range(1, 16):
        tid = f"mock-txn-{idx}-{k}"
        nodes.append(
            {
                "id": tid,
                "labels": ["Transaction"],
                "properties": {
                    "id": tid,
                    "transaction_id": f"TXN-M-{idx}-{k:02d}",
                    "transaction_type": "upi",
                    "amount": 1800 + (k % 3) * 100,
                    "status": "completed",
                    "description": "Routine monthly broadband and grocery UPI autopay settlement bill",
                },
            }
        )
        node_embs[tid] = {"semantic": [0.22, 0.10, 0.05, 0.02], "structural": [0.9, 0.1, 0.05]}
        edges.append({"id": f"et-{idx}-{k}", "type": "FROM_ACCOUNT", "startNodeId": tid, "endNodeId": acc_id, "properties": {}})

    # Add 12 redundant/low-signal precedent decisions & resolved support tickets
    for m in range(1, 13):
        did = f"mock-hist-{idx}-{m}"
        nodes.append(
            {
                "id": did,
                "labels": ["Decision" if m <= 8 else "SupportTicket"],
                "properties": {
                    "id": did,
                    "category": "support",
                    "decision_type": "approval",
                    "status": "resolved" if m > 8 else "approved",
                    "reasoning": "Standard low-value routine monthly fee refund under fast track rule resolved cleanly.",
                    "subject": "Routine statement format request resolved cleanly",
                },
            }
        )
        node_embs[did] = {"semantic": [-0.15, 0.08, 0.02, 0.85], "structural": [0.1, 0.1, 0.9]}
        edges.append({"id": f"eh-{idx}-{m}", "type": "PRECEDENT_FOR", "startNodeId": did, "endNodeId": dec_main, "properties": {}})

    return {"nodes": nodes, "relationships": edges}, node_embs, [anchor_id]


def _load_live_subgraph(query_text: str):
    """Fetch read-only multi-hop candidate subgraph from live Neo4j database."""
    from app.agent import _format_graph_data
    from app.context_graph_client import context_graph_client
    from app.vector_client import vector_client

    anchors = context_graph_client.resolve_tib_preview_anchors(query=query_text, limit=4)
    graph_model, node_embs, anchor_eids = context_graph_client.get_candidate_subgraph_for_entities(
        ids=anchors, depth=2, primary_limit=20, total_limit=100
    )
    q_emb = None
    try:
        q_emb = vector_client.generate_embedding(query_text)
    except Exception:
        q_emb = None

    formatted = _format_graph_data(graph_model)
    merged_anchors = list(dict.fromkeys([*anchor_eids, *anchors]))
    return formatted, q_emb, node_embs, merged_anchors


def run_benchmark(force_mock: bool = False, output_json: bool = False):
    use_mock = force_mock
    if not force_mock:
        try:
            from app.context_graph_client import context_graph_client

            if not context_graph_client.verify_connectivity():
                use_mock = True
        except Exception:
            use_mock = True

    mode_label = "DETERMINISTIC MOCK FIXTURE" if use_mock else "LIVE NEO4J INDIAN INR GRAPH"
    rows = []

    for idx, (label, query_text) in enumerate(BENCHMARK_QUERIES, start=1):
        if use_mock:
            graph_data, node_embs, anchor_ids = _build_deterministic_mock_subgraph(label, idx)
            q_emb = None
        else:
            graph_data, q_emb, node_embs, anchor_ids = _load_live_subgraph(query_text)

        for beta in BETA_SWEEP:
            res = context_compressor.compress_subgraph(
                graph_data=graph_data,
                query_text=query_text,
                query_embedding=q_emb,
                node_embeddings=node_embs,
                anchor_ids=anchor_ids,
                beta=beta,
                tib_enabled=beta > 0.0,
            )
            tel = res["telemetry"]
            rows.append(
                {
                    "query": label,
                    "beta": beta,
                    "raw_nodes": tel["raw_node_count"],
                    "kept_nodes": tel["kept_node_count"],
                    "bridges": tel["bridge_node_count"],
                    "raw_tokens": tel["raw_tokens"],
                    "compressed_tokens": tel["compressed_tokens"],
                    "token_reduction_pct": tel["token_reduction_pct"],
                    "connectivity_pct": tel["anchor_reachability_pct"],
                    "objective_score": tel["objective_score"],
                    "latency_ms": tel["compression_latency_ms"],
                }
            )

    if output_json:
        print(json.dumps({"mode": mode_label, "results": rows}, indent=2))
        return

    print(f"\n=== Topological Information Bottleneck (TIB) Benchmark [{mode_label}] ===\n")
    header = (
        f"{'Query':<24} | {'beta':>4} | {'Nodes (Keep/Raw)':>16} | "
        f"{'Tokens (Cmp/Raw)':>16} | {'Saved %':>7} | {'Conn %':>6} | {'Obj F':>6} | {'Lat ms':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        nodes_str = f"{r['kept_nodes']}/{r['raw_nodes']} (+{r['bridges']}b)"
        tok_str = f"{r['compressed_tokens']}/{r['raw_tokens']}"
        print(
            f"{r['query']:<24} | {r['beta']:>4.2f} | {nodes_str:>16} | "
            f"{tok_str:>16} | {r['token_reduction_pct']:>6.1f}% | {r['connectivity_pct']:>5.1f}% | "
            f"{r['objective_score']:>6.2f} | {r['latency_ms']:>6.2f}"
        )

    print("\n--- Average by beta ---")
    for b in BETA_SWEEP:
        subset = [r for r in rows if abs(r["beta"] - b) < 1e-6]
        avg_save = sum(r["token_reduction_pct"] for r in subset) / len(subset)
        avg_nodes = sum(r["kept_nodes"] for r in subset) / len(subset)
        avg_raw_nodes = sum(r["raw_nodes"] for r in subset) / len(subset)
        avg_lat = sum(r["latency_ms"] for r in subset) / len(subset)
        avg_conn = sum(r["connectivity_pct"] for r in subset) / len(subset)
        print(
            f"beta={b:<4.2f} | avg kept={avg_nodes:.1f}/{avg_raw_nodes:.1f} nodes | "
            f"avg token saved={avg_save:.1f}% | avg connectivity={avg_conn:.1f}% | avg solver={avg_lat:.2f}ms"
        )
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark TIB Context Compression.")
    parser.add_argument("--mock", action="store_true", help="Use deterministic mock subgraphs without Neo4j.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args()
    run_benchmark(force_mock=args.mock, output_json=args.json)
