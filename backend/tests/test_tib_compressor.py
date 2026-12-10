"""Automated unit and algorithmic tests for Topological Information Bottleneck (TIB)."""

import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.context_compressor import TopologicalInformationBottleneck


def _build_realistic_multihop_graph():
    """Construct a rich 18-node multi-hop Indian banking graph without Neo4j dependencies."""
    q_emb = [0.90, 0.30, 0.15, 0.05]

    nodes = [
        {
            "id": "p-aarav",
            "labels": ["Person"],
            "properties": {
                "id": "per-in-001",
                "name": "Aarav Sharma",
                "city": "Mumbai",
                "credit_score": 785,
                "risk_score": 0.14,
            },
        },
        {
            "id": "acc-hdfc",
            "labels": ["Account"],
            "properties": {
                "id": "acc-in-001",
                "account_number": "HDFC-1010",
                "account_type": "savings",
                "bank_name": "HDFC Bank",
                "balance": 650000,
                "risk_tier": "low",
                "status": "active",
            },
        },
        {
            "id": "pol-loan",
            "labels": ["Policy"],
            "properties": {
                "id": "pol-in-loan-approval",
                "category": "credit",
                "name": "Standard Personal Loan Approval Rule",
                "description": "Personal loan limit INR 10,00,000; minimum CIBIL 720; EMI under 40% income.",
            },
        },
        {
            "id": "dec-override",
            "labels": ["Decision"],
            "properties": {
                "id": "dec-override-01",
                "category": "credit",
                "decision_type": "rejection",
                "status": "rejected",
                "reasoning": "Aarav Sharma prior business credit review flagged high existing obligations resulting in loan_defaulted cautionary note.",
                "is_human_override": True,
                "human_decision": "rejection",
                "reviewed_by": "Rajesh Khanna",
                "review_rationale": "Hold until older EMI clears.",
                "real_outcome": "loan_defaulted",
                "confidence_score": 0.89,
            },
        },
        {
            "id": "alt-device",
            "labels": ["Alert"],
            "properties": {
                "id": "alt-01",
                "alert_number": "ALT-IN-201",
                "alert_type": "velocity_check",
                "severity": "medium",
                "status": "open",
                "description": "Personal loan inquiry follow-up verification.",
            },
        },
    ]

    node_embeddings = {
        "pol-loan": {"semantic": [0.85, 0.42, 0.10, 0.05], "structural": [0.7, 0.5, 0.2]},
        "dec-override": {"semantic": [0.40, 0.85, 0.20, 0.10], "structural": [0.4, 0.8, 0.3]},
    }

    edges = [
        {"id": "e1", "type": "OWNS_ACCOUNT", "startNodeId": "p-aarav", "endNodeId": "acc-hdfc", "properties": {}},
        {"id": "e2", "type": "ABOUT", "startNodeId": "dec-override", "endNodeId": "p-aarav", "properties": {}},
        {"id": "e3", "type": "APPLIED_POLICY", "startNodeId": "dec-override", "endNodeId": "pol-loan", "properties": {}},
        {"id": "e4", "type": "TRIGGERED_BY", "startNodeId": "alt-device", "endNodeId": "acc-hdfc", "properties": {}},
    ]

    # Add 7 near-duplicate utility/SIP transactions around HDFC-1010
    for i in range(1, 8):
        tid = f"txn-dup-{i}"
        nodes.append(
            {
                "id": tid,
                "labels": ["Transaction"],
                "properties": {
                    "id": tid,
                    "transaction_id": f"TXN-DUP-{i:03d}",
                    "transaction_type": "upi",
                    "amount": 2500,
                    "status": "completed",
                    "description": "Monthly electricity utility bill auto-debit MSEB Mumbai regular bill payment.",
                },
            }
        )
        node_embeddings[tid] = {"semantic": [0.35, 0.12, 0.05, 0.01], "structural": [0.9, 0.1, 0.1]}
        edges.append({"id": f"et-{i}", "type": "FROM_ACCOUNT", "startNodeId": tid, "endNodeId": "acc-hdfc", "properties": {}})

    # Add 6 verbose, distant 2-hop / tangential employees & support noise nodes
    for j in range(1, 7):
        nid = f"noise-{j}"
        nodes.append(
            {
                "id": nid,
                "labels": ["Employee" if j % 2 == 0 else "SupportTicket"],
                "properties": {
                    "id": nid,
                    "name": f"Backoffice Agent {j}" if j % 2 == 0 else None,
                    "subject": f"Routine passbook address formatting enquiry number {j} from archived ticket queue",
                    "ticket_type": "routine",
                    "status": "resolved",
                    "description": "Routine archival administrative branch ticket unrelated to personal loan eligibility or credit limits or fraud scoring.",
                },
            }
        )
        node_embeddings[nid] = {"semantic": [-0.2, 0.0, 0.05, 0.9], "structural": [0.0, 0.0, 1.0]}
        edges.append({"id": f"en-{j}", "type": "MADE_BY", "startNodeId": "dec-override", "endNodeId": nid, "properties": {}})

    return {"nodes": nodes, "relationships": edges}, q_emb, node_embeddings


class TestTibCompressor(unittest.TestCase):
    def setUp(self):
        self.solver = TopologicalInformationBottleneck()

    def test_beta_monotonicity(self):
        graph, q_emb, node_embs = _build_realistic_multihop_graph()
        query = "Should we approve a 450000 personal loan for Aarav Sharma given past loan records and policy?"
        betas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]

        results = [
            self.solver.compress_subgraph(
                graph_data=graph,
                query_text=query,
                query_embedding=q_emb,
                node_embeddings=node_embs,
                anchor_ids=["p-aarav"],
                beta=b,
                tib_enabled=True,
            )["telemetry"]
            for b in betas
        ]

        # At beta=0.0, zero penalty means no compression penalty pruning
        self.assertEqual(results[0]["compressed_tokens"], results[0]["raw_tokens"])
        self.assertEqual(results[0]["kept_node_count"], results[0]["raw_node_count"])

        # Monotonically non-increasing node count and token count as beta rises
        for prev, curr in zip(results, results[1:]):
            self.assertGreaterEqual(
                prev["kept_node_count"],
                curr["kept_node_count"],
                f"Expected kept_node_count({prev['beta']}) >= kept_node_count({curr['beta']})",
            )
            self.assertGreaterEqual(
                prev["compressed_tokens"],
                curr["compressed_tokens"],
                f"Expected compressed_tokens({prev['beta']}) >= compressed_tokens({curr['beta']})",
            )

        # Higher beta achieves significant compression
        self.assertLess(results[2]["compressed_tokens"], results[0]["raw_tokens"])
        self.assertGreater(results[3]["token_reduction_pct"], 25.0)

    def test_redundancy_prunes_near_duplicates_preserves_diversity(self):
        graph, q_emb, node_embs = _build_realistic_multihop_graph()
        query = "Personal loan check for Aarav Sharma with policy and past default warnings"

        res = self.solver.compress_subgraph(
            graph_data=graph,
            query_text=query,
            query_embedding=q_emb,
            node_embeddings=node_embs,
            anchor_ids=["p-aarav"],
            beta=0.55,
            tib_enabled=True,
        )
        overlay = res["tib_overlay"]
        kept_ids = set(overlay["kept_node_ids"])
        pruned_ids = set(overlay["pruned_node_ids"])

        # Core diverse entities must stay
        self.assertIn("p-aarav", kept_ids)
        self.assertIn("pol-loan", kept_ids)
        self.assertIn("dec-override", kept_ids)

        # Majority of the 7 identical utility transactions should be pruned
        kept_dups = [i for i in range(1, 8) if f"txn-dup-{i}" in kept_ids]
        pruned_dups = [i for i in range(1, 8) if f"txn-dup-{i}" in pruned_ids]
        self.assertLessEqual(len(kept_dups), 2, f"Expected near-duplicates pruned, kept={kept_dups}")
        self.assertGreaterEqual(len(pruned_dups), 5)

        # At least some pruned duplicates should be tagged with high_redundancy or bottleneck cutoff
        reasons = {overlay["node_scores"][f"txn-dup-{i}"]["reason_code"] for i in pruned_dups}
        self.assertTrue(bool(reasons & {"high_redundancy", "negative_bottleneck_gain", "low_info_per_token"}))

    def test_bridge_preservation_keeps_multi_hop_chain(self):
        """Ensure disconnected high-value nodes retain the connecting intermediate bridge node."""
        graph = {
            "nodes": [
                {
                    "id": "anchor-person",
                    "labels": ["Person"],
                    "properties": {"id": "anchor-person", "name": "Priya Nair", "risk_score": 0.2},
                },
                {
                    "id": "bridge-acc",
                    "labels": ["Account"],
                    "properties": {
                        "id": "bridge-acc",
                        "account_number": "XX00",
                        "description": "zzzz miscellaneous intermediary ledger entry " + ("padding " * 18),
                    },
                },
                {
                    "id": "critical-alert",
                    "labels": ["Alert"],
                    "properties": {
                        "id": "critical-alert",
                        "alert_number": "ALT-CRIT",
                        "alert_type": "fraud_confirmed",
                        "severity": "critical",
                        "status": "open",
                        "description": "Priya Nair urgent late night UPI fraud alert confirmed",
                    },
                },
            ],
            "relationships": [
                {"id": "r1", "type": "OWNS_ACCOUNT", "startNodeId": "anchor-person", "endNodeId": "bridge-acc", "properties": {}},
                {"id": "r2", "type": "TRIGGERED_BY", "startNodeId": "critical-alert", "endNodeId": "bridge-acc", "properties": {}},
            ],
        }
        res = self.solver.compress_subgraph(
            graph_data=graph,
            query_text="Priya Nair urgent late night UPI fraud alert",
            anchor_ids=["anchor-person"],
            beta=0.9,
            tib_enabled=True,
        )
        overlay = res["tib_overlay"]
        kept = set(overlay["kept_node_ids"])
        self.assertIn("anchor-person", kept)
        self.assertIn("critical-alert", kept)
        # Intermediate bridge node should be stitched back to preserve path connectivity
        self.assertIn("bridge-acc", kept)
        self.assertTrue(res["telemetry"]["connectivity_preserved"])
        self.assertEqual(res["telemetry"]["kept_components"], 1)

    def test_bypass_and_missing_embeddings_graceful_fallback(self):
        graph, _, _ = _build_realistic_multihop_graph()
        query = "Check Aarav Sharma loan request"

        # Bypass mode (tib_enabled=False) returns 100% of nodes untouched with 0% pruning
        bypass = self.solver.compress_subgraph(
            graph_data=graph,
            query_text=query,
            query_embedding=None,
            node_embeddings=None,
            anchor_ids=["p-aarav"],
            beta=1.0,
            tib_enabled=False,
        )
        self.assertFalse(bypass["telemetry"]["tib_enabled"])
        self.assertEqual(bypass["telemetry"]["kept_node_count"], len(graph["nodes"]))
        self.assertEqual(bypass["telemetry"]["pruned_node_count"], 0)
        self.assertEqual(bypass["telemetry"]["token_reduction_pct"], 0.0)
        self.assertEqual(bypass["raw_context_text"], bypass["compressed_context_text"])

        # Missing dense embeddings with tib_enabled=True still compresses cleanly via lexical+topology
        compressed = self.solver.compress_subgraph(
            graph_data=graph,
            query_text=query,
            query_embedding=None,
            node_embeddings=None,
            anchor_ids=["p-aarav"],
            beta=0.75,
            tib_enabled=True,
        )
        self.assertGreater(compressed["telemetry"]["pruned_node_count"], 0)
        self.assertGreater(compressed["telemetry"]["token_reduction_pct"], 10.0)

    def test_max_context_tokens_ceiling(self):
        graph, q_emb, node_embs = _build_realistic_multihop_graph()
        res = self.solver.compress_subgraph(
            graph_data=graph,
            query_text="Aarav Sharma loan approval policy",
            query_embedding=q_emb,
            node_embeddings=node_embs,
            anchor_ids=["p-aarav"],
            beta=0.1,
            max_context_tokens=160,
            tib_enabled=True,
        )
        self.assertLessEqual(res["telemetry"]["compressed_tokens"], 160)
        self.assertGreater(res["telemetry"]["kept_node_count"], 0)

    def test_preview_endpoint_and_agent_bypass_flag(self):
        """Verify FastAPI /api/tib/compress-preview & agent _apply_tib_for_tool keep DB untouched."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from app.context_compressor import context_compressor
        from app.models.api import TibPreviewRequest

        graph, q_emb, node_embs = _build_realistic_multihop_graph()
        req = TibPreviewRequest(query="Approve Aarav Sharma loan?", tib_enabled=True, tib_beta=0.5)
        res_on = context_compressor.compress_subgraph(
            graph_data=graph,
            query_text=req.query,
            query_embedding=q_emb,
            node_embeddings=node_embs,
            anchor_ids=["p-aarav"],
            beta=req.tib_beta,
            tib_enabled=req.tib_enabled,
        )
        res_off = context_compressor.compress_subgraph(
            graph_data=graph,
            query_text=req.query,
            query_embedding=q_emb,
            node_embeddings=node_embs,
            anchor_ids=["p-aarav"],
            beta=req.tib_beta,
            tib_enabled=False,
        )
        self.assertGreater(res_on["telemetry"]["token_reduction_pct"], 0.0)
        self.assertEqual(res_off["telemetry"]["token_reduction_pct"], 0.0)
        self.assertLess(res_on["telemetry"]["compressed_tokens"], res_off["telemetry"]["raw_tokens"])

        # Check _apply_tib_for_tool wiring in app.agent without touching live Neo4j
        from app import agent
        from app.models import GraphData, GraphNode, GraphRelationship

        fake_graph_model = GraphData(
            nodes=[
                GraphNode(id=n["id"], labels=n["labels"], properties=n["properties"])
                for n in graph["nodes"]
            ],
            relationships=[
                GraphRelationship(
                    id=e["id"],
                    type=e["type"],
                    startNodeId=e["startNodeId"],
                    endNodeId=e["endNodeId"],
                    properties=e.get("properties", {}),
                )
                for e in graph["relationships"]
            ],
        )

        # Enabled turn prunes redundant decisions & emits telemetry
        state_on = agent._TurnTibState(
            query_text=req.query,
            query_embedding=q_emb,
            query_embedding_attempted=True,
            tib_enabled=True,
            tib_beta=0.5,
        )
        tok = agent._ACTIVE_TIB_STATE.set(state_on)
        try:
            with patch.object(
                agent.context_graph_client,
                "get_candidate_subgraph_for_entities",
                return_value=(fake_graph_model, node_embs, ["p-aarav"]),
            ):
                out_on = agent._apply_tib_for_tool(
                    {"precedents": [{"id": "noise-1"}, {"id": "dec-override-01"}]},
                    ids=["p-aarav"],
                )
        finally:
            agent._ACTIVE_TIB_STATE.reset(tok)

        self.assertIn("tib_compressed_context", out_on)
        self.assertIn("tib_telemetry", out_on)
        self.assertTrue(out_on["tib_telemetry"]["tib_enabled"])
        self.assertGreater(out_on["tib_telemetry"]["pruned_node_count"], 0)
        # Stripped payload passed to LLM omits giant graph_data & overlay
        stripped = agent._strip_graph_data(out_on)
        self.assertNotIn("graph_data", stripped)
        self.assertNotIn("tib_overlay", stripped)
        self.assertIn("tib_compressed_context", stripped)

        # Disabled turn bypasses pruning and injects raw context for comparison
        state_off = agent._TurnTibState(
            query_text=req.query,
            query_embedding=q_emb,
            query_embedding_attempted=True,
            tib_enabled=False,
            tib_beta=0.5,
        )
        tok2 = agent._ACTIVE_TIB_STATE.set(state_off)
        try:
            with patch.object(
                agent.context_graph_client,
                "get_candidate_subgraph_for_entities",
                return_value=(fake_graph_model, node_embs, ["p-aarav"]),
            ):
                out_off = agent._apply_tib_for_tool(
                    {"precedents": [{"id": "noise-1"}, {"id": "dec-override-01"}]},
                    ids=["p-aarav"],
                )
        finally:
            agent._ACTIVE_TIB_STATE.reset(tok2)

        self.assertIn("tib_raw_context", out_off)
        self.assertEqual(out_off["tib_telemetry"]["pruned_node_count"], 0)
        self.assertEqual(len(out_off["precedents"]), 2)


if __name__ == "__main__":
    unittest.main()
