"""
AI Agent integration with Context Graph tools.
Uses Google Gemini as primary LLM with automatic fallback to xAI Grok.
"""

import asyncio
import contextvars
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from google.genai import types

from .config import config
from .context_compressor import context_compressor
from .context_graph_client import context_graph_client
from .gds_client import gds_client
from .llm_fallback import grok_pool, llm_client
from .vector_client import vector_client


@dataclass
class _TurnTibState:
    """Per-query read-only accumulator for Topological Information Bottleneck compression."""

    query_text: str
    query_embedding: Optional[list[float]] = None
    query_embedding_attempted: bool = False
    tib_enabled: bool = True
    tib_beta: float = 0.5
    max_context_tokens: Optional[int] = None
    candidate_nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    candidate_rels: dict[str, dict[str, Any]] = field(default_factory=dict)
    node_embeddings: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    anchor_ids: set[str] = field(default_factory=set)
    emitted_context_node_ids: set[str] = field(default_factory=set)
    last_result: Optional[dict[str, Any]] = None


_ACTIVE_TIB_STATE: contextvars.ContextVar[Optional[_TurnTibState]] = contextvars.ContextVar(
    "_active_tib_state", default=None
)


def _compute_query_embedding_safe(text: str) -> Optional[list[float]]:
    if not text or not text.strip():
        return None
    try:
        return vector_client.generate_embedding(text.strip())
    except Exception:
        return None


def slim_properties(props: dict) -> dict:
    """Remove large properties to reduce response size."""
    slim = {}
    for key, value in props.items():
        # Skip embedding vectors
        if key in ("fast_rp_embedding", "reasoning_embedding", "embedding"):
            continue
        # Truncate long strings
        if isinstance(value, str) and len(value) > 200:
            slim[key] = value[:200] + "..."
        # Limit list sizes
        elif isinstance(value, list) and len(value) > 10:
            slim[key] = value[:10]
        else:
            slim[key] = value
    return slim


def _format_graph_data(graph_data) -> dict:
    """Convert a GraphData model into a slim serializable dict."""
    nodes = [
        {
            "id": node.id,
            "labels": node.labels,
            "properties": slim_properties(node.properties),
        }
        for node in graph_data.nodes
    ]
    node_ids = {node["id"] for node in nodes}
    relationships = [
        {
            "id": rel.id,
            "type": rel.type,
            "startNodeId": rel.start_node_id,
            "endNodeId": rel.end_node_id,
            "properties": slim_properties(rel.properties),
        }
        for rel in graph_data.relationships
        if rel.start_node_id in node_ids and rel.end_node_id in node_ids
    ]
    return {"nodes": nodes, "relationships": relationships}


def get_graph_data_for_entity(entity_id: str, depth: int = 2, limit: int = 30) -> dict:
    """Get graph visualization data centered on an entity."""
    try:
        graph_data = context_graph_client.get_graph_data(
            center_node_id=entity_id, depth=depth, limit=limit
        )
        return _format_graph_data(graph_data)
    except Exception as e:
        print(f"Error getting graph data for entity {entity_id}: {e}")
        return {"nodes": [], "relationships": []}


def get_graph_data_for_entities(
    ids: list[str] | None = None,
    names: list[str] | None = None,
    emails: list[str] | None = None,
    account_numbers: list[str] | None = None,
    transaction_ids: list[str] | None = None,
    primary_limit: int = 25,
    total_limit: int = 45,
) -> dict:
    """Get graph visualization data for multiple matched entities."""
    try:
        graph_data = context_graph_client.get_graph_data_for_entities(
            ids=ids,
            names=names,
            emails=emails,
            account_numbers=account_numbers,
            transaction_ids=transaction_ids,
            primary_limit=primary_limit,
            total_limit=total_limit,
        )
        return _format_graph_data(graph_data)
    except Exception as e:
        print(f"Error getting graph data for entities: {e}")
        return {"nodes": [], "relationships": []}


def _extract_graph_from_cypher_rows(rows: list[dict]) -> dict | None:
    """Extract entity identifiers from Cypher result rows and build graph data."""
    if not rows:
        return None

    ids: list[str] = []
    names: list[str] = []
    emails: list[str] = []
    account_numbers: list[str] = []
    transaction_ids: list[str] = []

    def inspect_value(key: str, val: Any):
        if isinstance(val, dict):
            if val.get("id"):
                ids.append(str(val["id"]))
            if val.get("name"):
                names.append(str(val["name"]))
            if val.get("email"):
                emails.append(str(val["email"]))
            if val.get("account_number"):
                account_numbers.append(str(val["account_number"]))
            if val.get("transaction_id"):
                transaction_ids.append(str(val["transaction_id"]))
            return
        if not isinstance(val, str) or not val.strip():
            return
        k = key.lower().split(".")[-1]
        if k in ("id", "customer_id", "person_id", "decision_id", "account_id", "policy_id", "org_id", "organization_id", "employee_id"):
            ids.append(val)
        elif k in ("name", "customer_name", "person_name", "policy_name", "organization_name", "employee_name"):
            names.append(val)
        elif k == "email":
            emails.append(val)
        elif k == "account_number":
            account_numbers.append(val)
        elif k == "transaction_id":
            transaction_ids.append(val)

    for row in rows[:25]:
        if isinstance(row, dict):
            for key, val in row.items():
                inspect_value(key, val)

    graph_data = get_graph_data_for_entities(
        ids=list(dict.fromkeys(ids)),
        names=list(dict.fromkeys(names)),
        emails=list(dict.fromkeys(emails)),
        account_numbers=list(dict.fromkeys(account_numbers)),
        transaction_ids=list(dict.fromkeys(transaction_ids)),
    )
    return graph_data if graph_data["nodes"] else None


EMBEDDING_KEYS = {
    "fast_rp_embedding",
    "fastrp_embedding",
    "reasoning_embedding",
    "description_embedding",
    "embedding",
}


def _strip_graph_data(result: Any) -> Any:
    """Omit bulky UI visualization payloads and embedding vectors when serializing tool output for the LLM."""
    if isinstance(result, list):
        return [_strip_graph_data(item) for item in result]
    if isinstance(result, dict):
        return {
            k: _strip_graph_data(v)
            for k, v in result.items()
            if k not in ("graph_data", "tib_overlay", "tib_telemetry") and k not in EMBEDDING_KEYS
        }
    return result


def _prune_records_with_tib(
    records: Any,
    pruned_domain_ids: set[str],
    compact_covered: bool = False,
) -> Any:
    """Filter redundant/dropped records and strip duplicate prose already in tib_compressed_context."""
    if not isinstance(records, list):
        return records
    kept = [
        item for item in records
        if not (
            pruned_domain_ids
            and len(records) > 1
            and isinstance(item, dict)
            and item.get("id")
            and str(item["id"]) in pruned_domain_ids
        )
    ]
    if not kept and records:
        kept = records[:1]
    if not compact_covered:
        return kept

    compacted = []
    for item in kept:
        if not isinstance(item, dict):
            compacted.append(item)
            continue
        slim_item = {
            k: v
            for k, v in item.items()
            if k not in ("reasoning", "reasoning_summary", "plain_summary", "decision_timestamp", "created_at", "updated_at")
            and k not in EMBEDDING_KEYS
            and v not in (None, "", [])
        }
        compacted.append(slim_item)
    return compacted


def _apply_tib_for_tool(
    result_payload: dict[str, Any],
    *,
    ids: list[str] | None = None,
    names: list[str] | None = None,
    emails: list[str] | None = None,
    account_numbers: list[str] | None = None,
    transaction_ids: list[str] | None = None,
    fallback_entity_id: str | None = None,
    fallback_depth: int = 2,
) -> dict[str, Any]:
    """
    Acquire multi-hop candidate subgraph, run read-only TIB compression for active turn,
    and update both graph_data (with kept/pruned overlay annotations) and pruned LLM payload.
    """
    state = _ACTIVE_TIB_STATE.get(None)
    if state is None:
        if fallback_entity_id:
            gd = get_graph_data_for_entity(fallback_entity_id, depth=fallback_depth)
        else:
            gd = get_graph_data_for_entities(
                ids=ids,
                names=names,
                emails=emails,
                account_numbers=account_numbers,
                transaction_ids=transaction_ids,
            )
        if gd and gd.get("nodes"):
            result_payload["graph_data"] = gd
        return result_payload

    q_ids = list(ids or [])
    if fallback_entity_id and fallback_entity_id not in q_ids:
        q_ids.insert(0, fallback_entity_id)

    try:
        cand_graph_model, node_embs, anchor_eids = context_graph_client.get_candidate_subgraph_for_entities(
            ids=q_ids or None,
            names=names,
            emails=emails,
            account_numbers=account_numbers,
            transaction_ids=transaction_ids,
            depth=max(2, fallback_depth),
            primary_limit=25,
            total_limit=100,
        )
        formatted = _format_graph_data(cand_graph_model)
    except Exception:
        formatted = {"nodes": [], "relationships": []}
        node_embs = {}
        anchor_eids = []

    for node in formatted.get("nodes", []):
        nid = str(node["id"])
        state.candidate_nodes.setdefault(nid, node)
    for rel in formatted.get("relationships", []):
        rid = str(rel["id"])
        state.candidate_rels.setdefault(rid, rel)
    state.node_embeddings.update(node_embs)
    for aid in anchor_eids:
        state.anchor_ids.add(str(aid))
    for did in q_ids:
        if did:
            state.anchor_ids.add(str(did))

    merged_candidate_graph = {
        "nodes": list(state.candidate_nodes.values()),
        "relationships": [
            r for r in state.candidate_rels.values()
            if str(r.get("startNodeId")) in state.candidate_nodes
            and str(r.get("endNodeId")) in state.candidate_nodes
        ],
    }

    if not merged_candidate_graph["nodes"]:
        return result_payload

    if not state.query_embedding_attempted:
        state.query_embedding_attempted = True
        state.query_embedding = _compute_query_embedding_safe(state.query_text)

    tib_res = context_compressor.compress_subgraph(
        graph_data=merged_candidate_graph,
        query_text=state.query_text,
        query_embedding=state.query_embedding,
        node_embeddings=state.node_embeddings,
        anchor_ids=list(state.anchor_ids),
        beta=state.tib_beta,
        max_context_tokens=state.max_context_tokens,
        tib_enabled=state.tib_enabled,
    )
    state.last_result = tib_res

    result_payload["graph_data"] = tib_res["candidate_graph"]
    result_payload["tib_overlay"] = tib_res["tib_overlay"]
    result_payload["tib_telemetry"] = tib_res["telemetry"]

    if state.tib_enabled:
        node_scores = tib_res["tib_overlay"].get("node_scores") or {}
        pruned_domain_ids = {
            str(info.get("domain_id") or info.get("id"))
            for info in node_scores.values()
            if info.get("status") == "pruned"
        }
        for key in (
            "decisions",
            "similar_decisions",
            "precedents",
            "matching_policies",
            "policies",
            "related_accounts",
        ):
            if key in result_payload:
                result_payload[key] = _prune_records_with_tib(
                    result_payload[key],
                    pruned_domain_ids,
                    compact_covered=True,
                )

        # Serialize only newly added kept/bridge nodes so multi-tool turns avoid repeating prior lines
        from .context_compressor import serialize_edge_for_prompt, serialize_node_for_prompt

        kept_nodes = tib_res["compressed_graph"].get("nodes") or []
        new_nodes = [n for n in kept_nodes if str(n["id"]) not in state.emitted_context_node_ids]
        if new_nodes:
            new_ids = {str(n["id"]) for n in new_nodes}
            captions = {str(k): str(v.get("caption") or k) for k, v in node_scores.items()}
            lines = [serialize_node_for_prompt(n) for n in new_nodes]
            new_edges = [
                e for e in (tib_res["compressed_graph"].get("relationships") or [])
                if str(e.get("startNodeId")) in new_ids or str(e.get("endNodeId")) in new_ids
            ]
            if new_edges:
                lines.append("Relationships:")
                for e in new_edges:
                    lines.append("  " + serialize_edge_for_prompt(e, captions))
            state.emitted_context_node_ids.update(new_ids)
            result_payload["tib_compressed_context"] = "\n".join(lines)
        else:
            result_payload["tib_compressed_context"] = (
                "All kept sufficient subgraph nodes were already supplied in earlier tool context."
            )

        result_payload["tib_compression_stats"] = {
            "mode": "compressed",
            "beta": tib_res["telemetry"]["beta"],
            "raw_tokens": tib_res["telemetry"]["raw_tokens"],
            "compressed_tokens": tib_res["telemetry"]["compressed_tokens"],
            "token_reduction_pct": tib_res["telemetry"]["token_reduction_pct"],
            "kept_nodes": tib_res["telemetry"]["kept_node_count"],
            "pruned_nodes": tib_res["telemetry"]["pruned_node_count"],
        }
    else:
        result_payload["tib_raw_context"] = tib_res["raw_context_text"]
        result_payload["tib_compression_stats"] = {
            "mode": "uncompressed_baseline",
            "beta": tib_res["telemetry"]["beta"],
            "raw_tokens": tib_res["telemetry"]["raw_tokens"],
            "compressed_tokens": tib_res["telemetry"]["compressed_tokens"],
            "token_reduction_pct": 0.0,
            "kept_nodes": tib_res["telemetry"]["raw_node_count"],
            "pruned_nodes": 0,
        }

    return result_payload


def _infer_ai_recommendation(text: str) -> str | None:
    """Infer whether the AI recommended approval, rejection, or escalation."""
    if not text:
        return None
    lower = text.lower()
    # Check explicit recommendation lines/headings first
    rec_patterns = [
        r"(?:recommendation|recommended action|decision|verdict)\s*[:\-–*]+\s*(?:\*\*)?\s*(approve|approval|reject|rejection|deny|denial|decline|escalate|escalation|hold|review)",
        r"(?:i\s+recommend|we\s+recommend|recommend\s+to|recommendation\s+is\s+to)\s+(?:\*\*)?(approve|reject|deny|decline|escalate)",
    ]
    for pattern in rec_patterns:
        match = re.search(pattern, lower)
        if match:
            word = match.group(1)
            if word in ("approve", "approval"):
                return "approval"
            if word in ("reject", "rejection", "deny", "denial", "decline"):
                return "rejection"
            if word in ("escalate", "escalation", "hold", "review"):
                return "escalation"

    # Secondary check on strong phrasing in the response
    if any(p in lower for p in ("recommend rejection", "recommend denying", "should be rejected", "do not approve", "deny the")):
        return "rejection"
    if any(p in lower for p in ("recommend escalation", "escalate for", "escalate to", "manual review", "enhanced due diligence", "requires escalation")):
        return "escalation"
    if any(p in lower for p in ("recommend approval", "recommend approving", "approve the", "should be approved", "conditional approval")):
        return "approval"
    return None


def _strip_markdown(text: str) -> str:
    """Strip markdown formatting into clean plain text."""
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*|__([^_]+)__", r"\1\2", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*|_([^_]+)_", r"\1\2", cleaned)
    cleaned = re.sub(r"\|", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _extract_plain_summary(full_text: str, ai_rec: str, category: str) -> str:
    """Extract or synthesize a simple, everyday-language summary of the decision."""
    if not full_text:
        return f"The AI recommends {ai_rec} for this {category.replace('_', ' ')} case."

    # Look for an explicit "In Simple Terms" / "Plain Summary" section if the model included one
    match = re.search(
        r"(?:^|\n)#{0,4}\s*\*?\*?(?:in simple terms|simple summary|plain[- ]language summary|in plain english)\*?\*?\s*:?\s*\n+([\s\S]+?)(?=\n#{1,4}\s|\n\*\*recommendation|\Z)",
        full_text,
        flags=re.IGNORECASE,
    )
    if match:
        plain = _strip_markdown(match.group(1))
        if len(plain) > 320:
            plain = plain[:317].rsplit(" ", 1)[0] + "..."
        if plain:
            return plain

    plain_full = _strip_markdown(full_text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", plain_full) if len(s.strip()) > 15]
    if sentences:
        selected = " ".join(sentences[:2])
        if len(selected) > 280:
            selected = selected[:277].rsplit(" ", 1)[0] + "..."
        return selected
    return plain_full[:240]


def _extract_review_context(
    user_message: str,
    full_text: str,
    tool_records: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Build structured case evaluation metadata so the UI can offer Human Review."""
    eval_tools = {
        "find_precedents",
        "get_customer_decisions",
        "find_similar_decisions",
        "detect_fraud_patterns",
        "search_customer",
        "get_policy",
    }
    used_eval_tool = any(t.get("name") in eval_tools for t in tool_records)
    ai_rec = _infer_ai_recommendation(full_text)

    lower_msg = user_message.lower()
    is_lookup_only = (
        any(p in lower_msg for p in ("list of customers", "list customers", "all customers", "show schema", "graph schema"))
        and ai_rec is None
    )
    if is_lookup_only or (not ai_rec and not used_eval_tool):
        return None
    if not ai_rec:
        return None

    customer_id = None
    customer_name = None
    account_id = None
    transaction_id = None
    policy_ids: list[str] = []
    precedent_ids: list[str] = []
    category = None
    risk_factors: list[str] = []

    for rec in tool_records:
        name = rec.get("name")
        inp = rec.get("input") or {}
        out = rec.get("output")

        if inp.get("customer_id") and not customer_id:
            customer_id = str(inp["customer_id"])
        if inp.get("account_id") and not account_id:
            account_id = str(inp["account_id"])
        if inp.get("category") and not category:
            category = str(inp["category"])

        if isinstance(out, dict):
            customers = out.get("customers")
            if isinstance(customers, list) and customers:
                first_c = customers[0]
                if isinstance(first_c, dict):
                    customer_id = customer_id or first_c.get("id")
                    customer_name = customer_name or first_c.get("name")

            for p_key in ("precedents", "similar_decisions", "decisions"):
                items = out.get(p_key)
                if isinstance(items, list):
                    for item in items[:5]:
                        if isinstance(item, dict):
                            if item.get("id"):
                                precedent_ids.append(str(item["id"]))
                            if not category and item.get("category"):
                                category = str(item["category"])
                            if isinstance(item.get("risk_factors"), list):
                                for rf in item["risk_factors"][:3]:
                                    if rf not in risk_factors:
                                        risk_factors.append(str(rf))

            for pol_key in ("matching_policies", "policies", "all_policies_in_category"):
                pols = out.get(pol_key)
                if isinstance(pols, list):
                    for pol in pols[:5]:
                        if isinstance(pol, dict):
                            if pol.get("id"):
                                policy_ids.append(str(pol["id"]))
                            if not category and pol.get("category"):
                                category = str(pol["category"])
        elif isinstance(out, list) and name == "get_policy":
            for pol in out[:5]:
                if isinstance(pol, dict):
                    if pol.get("id"):
                        policy_ids.append(str(pol["id"]))
                    if not category and pol.get("category"):
                        category = str(pol["category"])

    if not category:
        if any(w in lower_msg for w in ("fraud", "suspicious", "wire", "flagged", "aml")):
            category = "fraud"
        elif any(w in lower_msg for w in ("credit", "loan", "limit increase")):
            category = "credit"
        elif any(w in lower_msg for w in ("trading", "margin", "position")):
            category = "trading"
        elif any(w in lower_msg for w in ("compliance", "kyc", "sanction")):
            category = "compliance"
        else:
            category = "credit"

    clean_summary = _strip_markdown(full_text)
    if len(clean_summary) > 220:
        clean_summary = clean_summary[:217].rsplit(" ", 1)[0] + "..."
    plain_summary = _extract_plain_summary(full_text, ai_rec, category)

    return {
        "is_actionable": True,
        "ai_recommendation": ai_rec,
        "category": category,
        "confidence_score": 0.8,
        "risk_factors": risk_factors[:5],
        "reasoning": full_text.strip(),
        "reasoning_summary": clean_summary,
        "plain_summary": plain_summary,
        "customer_id": customer_id,
        "customer_name": customer_name,
        "account_id": account_id,
        "transaction_id": transaction_id,
        "policy_ids": list(dict.fromkeys(policy_ids)),
        "precedent_ids": list(dict.fromkeys(precedent_ids)),
    }


# ============================================
# SYSTEM PROMPT
# ============================================

CONTEXT_GRAPH_SYSTEM_PROMPT = """You are an AI assistant for a financial institution with access to a Context Graph.

The Context Graph stores decision traces - the reasoning, context, and causal relationships behind every significant decision made in the organization. This enables you to:

1. **Find Precedents**: Search for similar past decisions to inform current recommendations
2. **Trace Causality**: Understand how past decisions influenced subsequent outcomes
3. **Record Decisions**: Create new decision traces with full reasoning context
4. **Detect Patterns**: Identify fraud patterns and entity duplicates using graph structure

## Key Concepts

**Event Clock vs State Clock**:
- Traditional systems store the "state clock" - what is true right now
- The Context Graph stores the "event clock" - what happened, when, and with what reasoning

**Decision Traces**:
- Every significant decision is recorded with full reasoning
- Risk factors, confidence scores, and applied policies are captured
- Causal chains show how decisions influenced each other

## Guidelines

When helping users:
1. **Always search for precedents** before making recommendations
2. **Explain your reasoning thoroughly** - this becomes part of the decision trace
3. **Cite specific past decisions** when they inform your recommendation
4. **Flag exceptions or escalations** that may be needed
5. **Consider both structural and semantic similarity** when finding related cases

## Closed-Loop Learning from Human Overrides & Real-World Outcomes

Retrieved precedents and customer decisions may carry **human review** metadata (`ai_recommendation`, `human_decision`, `is_human_override`, `reviewed_by`, `reviewer_role`, `review_rationale`) and **verified real-world outcomes** (`real_outcome`, `outcome_notes`, `learning_signal`). When present:
1. **Heed Adverse Outcomes**: If a similar past approval or decision resulted in a negative real-world outcome (such as `loan_defaulted` or `fraud_confirmed`), **explicitly warn the user**, cite that case, and tighten your recommendation (e.g., reject or escalate) unless strong mitigating factors exist.
2. **Weight Verified Positive Outcomes**: Give stronger evidentiary weight to precedents with verified good outcomes (`loan_repaid`, `false_positive`, `compliant`).
3. **Learn from Human Overrides**: When `is_human_override` is true, explicitly cite what the AI originally recommended, what the human reviewer decided instead, and their `review_rationale`.
4. **Clear Recommendation**: Whenever evaluating a case or request, conclude with an explicit **Recommendation:** (`Approve`, `Reject`, or `Escalate`) so a human reviewer can confirm or override it.
5. **In Simple Terms**: When evaluating a case, include a brief `### In Simple Terms` section (2–3 clear, everyday sentences with no banking or graph jargon) explaining what the decision means and the main reason why.

## Read-Only What-If & Counterfactual Simulation

When a user asks a hypothetical question (such as *"What if the requested amount was half as much?"*, *"What if open alerts were cleared?"*, or *"What would need to change for this case to be approved?"*):
- Use `simulate_what_if` with the relevant `decision_id` (find the `decision_id` first via customer/precedent search if you don't already have it).
- NEVER call `record_decision` for a counterfactual or hypothetical scenario — `simulate_what_if` runs strictly in memory with zero database mutation.
- Clearly state the **Original vs. Simulated** verdict, the exact threshold or variable responsible for flipping (or keeping) the outcome, and any tipping-point paths discovered.

You have access to tools that leverage both:
- **Semantic similarity** (text embeddings) - for matching by meaning
- **Structural similarity** (FastRP graph embeddings) - for matching by relationship patterns

This combination provides insights that are impossible with traditional databases."""


# ============================================
# TOOL DEFINITIONS (Gemini Function Declarations)
# ============================================


TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="search_customer",
        description="Search for customers by name, email, or account number. Returns customer profiles with risk scores and related account counts.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "query": types.Schema(type="STRING", description="Search query string"),
                "limit": types.Schema(type="INTEGER", description="Max results to return", default=10),
            },
            required=["query"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_customer_decisions",
        description="Get all decisions made about a specific customer, including approvals, rejections, escalations, and exceptions.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "customer_id": types.Schema(type="STRING", description="The customer ID"),
                "decision_type": types.Schema(type="STRING", description="Filter by decision type"),
                "limit": types.Schema(type="INTEGER", description="Max results", default=20),
            },
            required=["customer_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="find_similar_decisions",
        description="Find structurally similar past decisions using FastRP graph embeddings. Returns decisions with similar influences, causes, and precedents as well as decisions about related accounts.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "decision_id": types.Schema(type="STRING", description="The internal decision ID (decision.id)"),
                "limit": types.Schema(type="INTEGER", description="Number of similar decisions to return", default=5),
            },
            required=["decision_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="find_precedents",
        description="Find precedent decisions that could inform the current decision. Uses both semantic similarity (meaning) and structural similarity (graph patterns).",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "scenario": types.Schema(type="STRING", description="Description of the current scenario"),
                "category": types.Schema(type="STRING", description="Decision category filter"),
                "limit": types.Schema(type="INTEGER", description="Max results", default=5),
            },
            required=["scenario"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_causal_chain",
        description="Trace the causal chain of a decision - what caused it and what it led to. Useful for understanding decision impact and history.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "decision_id": types.Schema(type="STRING", description="The decision ID"),
                "direction": types.Schema(type="STRING", description="'upstream', 'downstream', or 'both'", default="both"),
                "depth": types.Schema(type="INTEGER", description="Max depth to traverse", default=3),
            },
            required=["decision_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="record_decision",
        description="Record a new decision with full reasoning context. Creates a decision trace in the context graph that can be referenced by future decisions.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "decision_type": types.Schema(type="STRING", description="Type of decision"),
                "category": types.Schema(type="STRING", description="Decision category"),
                "reasoning": types.Schema(type="STRING", description="Full reasoning text"),
                "customer_id": types.Schema(type="STRING", description="Related customer ID"),
                "account_id": types.Schema(type="STRING", description="Related account ID"),
                "risk_factors": types.Schema(type="ARRAY", items=types.Schema(type="STRING"), description="List of risk factors"),
                "precedent_ids": types.Schema(type="ARRAY", items=types.Schema(type="STRING"), description="IDs of precedent decisions"),
                "confidence_score": types.Schema(type="NUMBER", description="Confidence score 0-1", default=0.8),
            },
            required=["decision_type", "category", "reasoning"],
        ),
    ),
    types.FunctionDeclaration(
        name="detect_fraud_patterns",
        description="Analyze accounts or transactions for potential fraud patterns using graph structure analysis. Checks an account's proximity to flagged transactions as well as the prevalence of flagged transactions in the community of related accounts.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "account_id": types.Schema(type="STRING", description="The internal account ID (account.id), not the customer-facing account number"),
                "neighbor_count": types.Schema(type="INTEGER", description="Number of example decisions to return from the community", default=5),
            },
            required=["account_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="find_decision_community",
        description="Find decisions in the same community using Leiden community detection. Returns decisions that are structurally related through causal chains and precedent relationships.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "decision_id": types.Schema(type="STRING", description="The internal decision ID (decision.id)"),
                "example_count": types.Schema(type="INTEGER", description="Number of example decisions to return from the community", default=5),
            },
            required=["decision_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="find_accounts_with_high_shared_transaction_volume",
        description="Find accounts that share high transaction volumes with a given account.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "account_id": types.Schema(type="STRING", description="The internal account ID (account.id), not the customer-facing account number"),
            },
            required=["account_id"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_policy",
        description="Get the current policy rules for a specific category. Returns policy details including thresholds and requirements. If policy_name is provided, returns policies matching any words in the name.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "category": types.Schema(type="STRING", description="Policy category"),
                "policy_name": types.Schema(type="STRING", description="Policy name to search for"),
            },
            required=[],
        ),
    ),
    types.FunctionDeclaration(
        name="execute_cypher",
        description="Execute a read-only Cypher query against the context graph for custom analysis. Only SELECT/MATCH queries are allowed.",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "cypher": types.Schema(type="STRING", description="The Cypher query to execute"),
            },
            required=["cypher"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_schema",
        description="Get the graph database schema including node labels, relationship types, property keys, indexes, and constraints. Also returns counts for each node label and relationship type.",
        parameters=types.Schema(
            type="OBJECT",
            properties={},
            required=[],
        ),
    ),
    types.FunctionDeclaration(
        name="simulate_what_if",
        description=(
            "Run a strictly READ-ONLY counterfactual What-If simulation or Tipping-Point search on a decision in memory "
            "without mutating the database. Use when the user asks hypothetical questions like 'what if the amount was half?', "
            "'what if alerts were cleared?', or 'what would flip this rejection to approval?'."
        ),
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "decision_id": types.Schema(
                    type="STRING",
                    description="The Decision node ID to simulate counterfactual scenarios against",
                ),
                "requested_amount": types.Schema(
                    type="NUMBER",
                    description="Absolute hypothetical monetary amount to test",
                ),
                "amount_multiplier": types.Schema(
                    type="NUMBER",
                    description="Multiplier on baseline amount (e.g. 0.5 for half the original amount)",
                ),
                "customer_risk_score": types.Schema(
                    type="NUMBER",
                    description="Hypothetical customer risk score (0.0 to 1.0)",
                ),
                "open_alerts_count": types.Schema(
                    type="INTEGER",
                    description="Hypothetical count of unresolved alerts (0 to 50)",
                ),
                "credit_score": types.Schema(
                    type="INTEGER",
                    description="Hypothetical credit score (300 to 900)",
                ),
                "dti_percent": types.Schema(
                    type="NUMBER",
                    description="Hypothetical debt-to-income percentage (0 to 100)",
                ),
                "has_exception_approval": types.Schema(
                    type="BOOLEAN",
                    description="Whether a senior policy exception approval is applied in the sandbox",
                ),
                "clear_risk_factors": types.Schema(
                    type="BOOLEAN",
                    description="If true, clears active risk indicator flags in the counterfactual test",
                ),
                "find_tipping_point": types.Schema(
                    type="BOOLEAN",
                    description="If true, automatically discovers minimal changes needed to flip a rejection/escalation to APPROVED",
                ),
            },
            required=["decision_id"],
        ),
    ),
]


# ============================================
# TOOL EXECUTION
# ============================================


def merge_graph_data(graphs: list[dict], max_nodes: int = 50, max_rels: int = 75) -> dict:
    """Merge multiple graph data objects, removing duplicates and limiting size."""
    all_nodes = {}
    all_relationships = {}

    for graph in graphs:
        if not graph:
            continue
        for node in graph.get("nodes", []):
            if len(all_nodes) < max_nodes:
                all_nodes[node["id"]] = node
        for rel in graph.get("relationships", []):
            # Only include relationships where both nodes are in the graph
            if rel.get("startNodeId") in all_nodes and rel.get("endNodeId") in all_nodes:
                if len(all_relationships) < max_rels:
                    all_relationships[rel["id"]] = rel

    return {
        "nodes": list(all_nodes.values()),
        "relationships": list(all_relationships.values()),
    }


async def execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute a tool by name in a worker thread so the event loop stays responsive."""
    return await asyncio.to_thread(_execute_tool_sync, name, args)


def _execute_tool_sync(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Synchronous tool execution implementation."""
    try:
        if name == "search_customer":
            results = context_graph_client.search_customers(
                query=args["query"], limit=args.get("limit", 10)
            )
            customer_ids = [str(c["id"]) for c in results if c.get("id")]
            payload: dict[str, Any] = {"customers": results}
            if customer_ids:
                _apply_tib_for_tool(payload, ids=customer_ids)
            if "graph_data" not in payload:
                payload["graph_data"] = {"nodes": [], "relationships": []}
            return payload

        elif name == "get_customer_decisions":
            results = context_graph_client.get_customer_decisions(
                customer_id=args["customer_id"],
                decision_type=args.get("decision_type"),
                limit=args.get("limit", 20),
            )
            payload = {"decisions": results}
            _apply_tib_for_tool(
                payload,
                ids=[str(args["customer_id"])],
                fallback_entity_id=str(args["customer_id"]),
                fallback_depth=2,
            )
            return payload

        elif name == "find_similar_decisions":
            decision_id = args["decision_id"]
            limit = int(args.get("limit", 10))
            similar_decisions = gds_client.find_similar_decisions(decision_id, limit=limit)
            sim_ids = [str(d["id"]) for d in similar_decisions[:5] if isinstance(d, dict) and d.get("id")]
            payload = {"similar_decisions": similar_decisions}
            _apply_tib_for_tool(
                payload,
                ids=[decision_id, *sim_ids],
                fallback_entity_id=decision_id,
                fallback_depth=2,
            )
            return payload

        elif name == "find_precedents":
            results = vector_client.find_precedents_hybrid(
                scenario=args["scenario"],
                category=args.get("category"),
                limit=args.get("limit", 5),
            )
            precedent_ids = [
                str(r["id"]) for r in results[:5] if isinstance(r, dict) and r.get("id")
            ]
            payload = {"precedents": results}
            if precedent_ids:
                _apply_tib_for_tool(payload, ids=precedent_ids)
            if "graph_data" not in payload:
                payload["graph_data"] = None
            return payload

        elif name == "get_causal_chain":
            results = context_graph_client.get_causal_chain(
                decision_id=args["decision_id"],
                direction=args.get("direction", "both"),
                depth=args.get("depth", 3),
            )
            payload = {"causal_chain": results}
            _apply_tib_for_tool(
                payload,
                ids=[str(args["decision_id"])],
                fallback_entity_id=str(args["decision_id"]),
                fallback_depth=3,
            )
            return payload

        elif name == "record_decision":
            reasoning_embedding = None
            try:
                reasoning_embedding = vector_client.generate_embedding(args["reasoning"])
            except Exception:
                pass
            decision_id = context_graph_client.record_decision(
                decision_type=args["decision_type"],
                category=args["category"],
                reasoning=args["reasoning"],
                customer_id=args.get("customer_id"),
                account_id=args.get("account_id"),
                risk_factors=args.get("risk_factors", []),
                precedent_ids=args.get("precedent_ids", []),
                confidence_score=args.get("confidence_score", 0.8),
                reasoning_embedding=reasoning_embedding,
            )
            return {
                "success": True,
                "decision_id": decision_id,
                "message": f"Decision recorded successfully with ID {decision_id}",
            }

        elif name == "detect_fraud_patterns":
            neighbor_count = int(args.get("neighbor_count", 5))
            account_id = args.get("account_id")
            results = gds_client.detect_fraud_patterns(
                account_id=account_id,
                neighbor_count=neighbor_count,
            )
            if isinstance(results, dict) and account_id:
                payload = {**results}
                _apply_tib_for_tool(payload, ids=[account_id], fallback_entity_id=account_id, fallback_depth=2)
                return payload
            return results

        elif name == "find_decision_community":
            decision_id = args["decision_id"]
            example_count = int(args.get("example_count", 5))
            results = gds_client.get_decision_community(
                decision_id=decision_id, example_count=example_count
            )
            payload = {"community_decisions": results}
            _apply_tib_for_tool(payload, ids=[decision_id], fallback_entity_id=decision_id, fallback_depth=2)
            return payload

        elif name == "find_accounts_with_high_shared_transaction_volume":
            account_id = args.get("account_id")
            results = gds_client.find_accounts_with_high_shared_transaction_volume(
                account_id=account_id
            )
            if account_id:
                payload = {"related_accounts": results}
                _apply_tib_for_tool(payload, ids=[account_id], fallback_entity_id=account_id, fallback_depth=2)
                if payload.get("graph_data") and payload["graph_data"].get("nodes"):
                    return payload
            return results

        elif name == "get_policy":
            policies = context_graph_client.get_policies(category=args.get("category"))
            if args.get("policy_name"):
                stop_words = {"the", "a", "an", "for", "and", "or", "of", "in", "to", "with"}
                search_words = [
                    word.lower()
                    for word in args["policy_name"].split()
                    if word.lower() not in stop_words and len(word) > 2
                ]
                scored_policies = []
                for policy in policies:
                    policy_name_lower = policy.get("name", "").lower()
                    matches = sum(1 for word in search_words if word in policy_name_lower)
                    if matches > 0:
                        scored_policies.append({"policy": policy, "relevance_score": matches})
                scored_policies.sort(key=lambda x: x["relevance_score"], reverse=True)
                if scored_policies:
                    matched = [
                        {**sp["policy"], "relevance_score": sp["relevance_score"]}
                        for sp in scored_policies
                    ]
                    policy_ids = [str(p["id"]) for p in matched[:5] if p.get("id")]
                    payload = {
                        "matching_policies": matched,
                        "search_terms": search_words,
                        "total_matches": len(scored_policies),
                    }
                    if policy_ids:
                        _apply_tib_for_tool(payload, ids=policy_ids)
                    return payload
                else:
                    policy_ids = [str(p["id"]) for p in policies[:5] if p.get("id")]
                    payload = {
                        "matching_policies": [],
                        "search_terms": search_words,
                        "total_matches": 0,
                        "all_policies_in_category": policies,
                        "note": f"No policies matched '{args['policy_name']}'. Showing all policies in category.",
                    }
                    if policy_ids:
                        _apply_tib_for_tool(payload, ids=policy_ids)
                    return payload
            policy_ids = [str(p["id"]) for p in policies[:5] if p.get("id")]
            payload = {"policies": policies}
            if policy_ids:
                _apply_tib_for_tool(payload, ids=policy_ids)
            if payload.get("graph_data") and payload["graph_data"].get("nodes"):
                return payload
            return policies

        elif name == "execute_cypher":
            rows = context_graph_client.execute_cypher(cypher=args["cypher"])
            if isinstance(rows, list) and rows:
                tib_state = _ACTIVE_TIB_STATE.get(None)
                if tib_state is not None:
                    c_ids: list[str] = []
                    c_names: list[str] = []
                    for r in rows[:25]:
                        if isinstance(r, dict):
                            for k, v in r.items():
                                if isinstance(v, dict):
                                    if v.get("id"):
                                        c_ids.append(str(v["id"]))
                                    if v.get("name"):
                                        c_names.append(str(v["name"]))
                                elif isinstance(v, str) and v.strip():
                                    kl = k.lower().split(".")[-1]
                                    if kl in ("id", "customer_id", "person_id", "decision_id", "account_id", "policy_id"):
                                        c_ids.append(v)
                                    elif kl in ("name", "customer_name", "person_name", "policy_name"):
                                        c_names.append(v)
                    if c_ids or c_names:
                        payload = {"rows": rows}
                        _apply_tib_for_tool(
                            payload,
                            ids=list(dict.fromkeys(c_ids)) or None,
                            names=list(dict.fromkeys(c_names)) or None,
                        )
                        if payload.get("graph_data") and payload["graph_data"].get("nodes"):
                            return payload
                graph_data = _extract_graph_from_cypher_rows(rows)
                if graph_data:
                    return {"rows": rows, "graph_data": graph_data}
            return rows

        elif name == "get_schema":
            return context_graph_client.get_schema()

        elif name == "simulate_what_if":
            from .simulator import (
                evaluate_case_what_if,
                find_tipping_points,
                get_case_simulation_context_payload,
            )

            decision_id = args["decision_id"]
            ctx_payload = get_case_simulation_context_payload(decision_id)
            if not ctx_payload:
                return {"error": f"Decision not found for simulation: {decision_id}"}

            mod_inputs = dict(ctx_payload["baseline_inputs"])
            if args.get("amount_multiplier") is not None:
                mod_inputs["requested_amount"] = round(
                    float(mod_inputs.get("requested_amount") or 0.0)
                    * float(args["amount_multiplier"]),
                    2,
                )
            if args.get("requested_amount") is not None:
                mod_inputs["requested_amount"] = float(args["requested_amount"])
            if args.get("customer_risk_score") is not None:
                mod_inputs["customer_risk_score"] = float(args["customer_risk_score"])
            if args.get("open_alerts_count") is not None:
                mod_inputs["open_alerts_count"] = int(args["open_alerts_count"])
            if args.get("credit_score") is not None:
                mod_inputs["credit_score"] = int(args["credit_score"])
            if args.get("dti_percent") is not None:
                mod_inputs["dti_percent"] = float(args["dti_percent"])
            if args.get("has_exception_approval") is not None:
                mod_inputs["has_exception_approval"] = bool(args["has_exception_approval"])
            if args.get("clear_risk_factors"):
                mod_inputs["risk_factors"] = []

            sim_res = evaluate_case_what_if(
                decision_id=decision_id,
                modified_inputs=mod_inputs,
                use_ai_reasoning=False,
            )
            tipping_res = None
            if args.get("find_tipping_point") or (
                sim_res and not sim_res["verdict_flipped"] and sim_res["original"]["verdict"] != "APPROVED"
            ):
                tipping_res = find_tipping_points(decision_id, current_inputs=mod_inputs)

            return {
                "read_only": True,
                "decision_id": decision_id,
                "what_if": {
                    k: v
                    for k, v in (sim_res or {}).items()
                    if k != "graph_data"
                },
                "tipping_points": tipping_res,
                "graph_data": (sim_res or {}).get("graph_data") or {"nodes": [], "relationships": []},
                "simulation_context": {
                    "mode": "case_what_if",
                    "decision_id": decision_id,
                    "modified_inputs": mod_inputs,
                    "what_if_result": {
                        k: v for k, v in (sim_res or {}).items() if k != "graph_data"
                    },
                    "tipping_points": tipping_res,
                    "overlay": (sim_res or {}).get("overlay"),
                },
            }

        else:
            return {"error": f"Unknown tool: {name}"}

    except Exception as e:
        return {"error": str(e)}


# ============================================
# AGENT CONTEXT
# ============================================

AVAILABLE_TOOLS = [
    "search_customer",
    "get_customer_decisions",
    "find_similar_decisions",
    "find_precedents",
    "get_causal_chain",
    "record_decision",
    "detect_fraud_patterns",
    "find_decision_community",
    "find_accounts_with_high_shared_transaction_volume",
    "get_policy",
    "execute_cypher",
    "get_schema",
    "simulate_what_if",
]


def get_agent_context(
    tib_enabled: bool = True,
    tib_beta: float = 0.5,
    max_context_tokens: Optional[int] = None,
) -> dict[str, Any]:
    """Get agent context information for transparency/debugging."""
    return {
        "system_prompt": CONTEXT_GRAPH_SYSTEM_PROMPT,
        "model": config.gemini.chat_model,
        "fallback_provider": config.grok.provider_name,
        "fallback_model": (
            config.grok.chat_model
            if (config.grok.enabled and grok_pool.count > 0)
            else None
        ),
        "available_tools": AVAILABLE_TOOLS,
        "tib_config": {
            "enabled": tib_enabled,
            "beta": round(float(tib_beta), 3),
            "max_context_tokens": max_context_tokens,
        },
    }


# ============================================
# AGENT SESSION MANAGEMENT
# ============================================


class ContextGraphAgent:
    """Wrapper for managing Context Graph Agent sessions with Gemini -> Grok fallback."""

    def __init__(self):
        self.model = config.gemini.chat_model

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def query(
        self,
        message: str,
        conversation_history: list[dict[str, str]] | None = None,
        tib_enabled: bool = True,
        tib_beta: float = 0.5,
        max_context_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Send a query to the agent and get the response with automatic provider fallback."""
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        decisions_made: list[str] = []
        tib_telemetry: Optional[dict[str, Any]] = None

        async for event in self.query_stream(
            message,
            conversation_history,
            tib_enabled=tib_enabled,
            tib_beta=tib_beta,
            max_context_tokens=max_context_tokens,
        ):
            event_type = event.get("type")
            if event_type == "text" and event.get("content"):
                text_parts.append(event["content"])
            elif event_type == "tib_telemetry" and event.get("telemetry"):
                tib_telemetry = event["telemetry"]
            elif event_type == "done":
                tool_calls = event.get("tool_calls", [])
                decisions_made = event.get("decisions_made", [])
                if event.get("tib_telemetry"):
                    tib_telemetry = event["tib_telemetry"]

        response_text = (
            "\n".join(text_parts)
            if text_parts
            else "I encountered an issue processing your request. Please try again."
        )
        return {
            "response": response_text,
            "tool_calls": tool_calls,
            "decisions_made": decisions_made,
            "tib_telemetry": tib_telemetry,
        }

    async def query_stream(
        self,
        message: str,
        conversation_history: list[dict[str, str]] | None = None,
        tib_enabled: bool = True,
        tib_beta: float = 0.5,
        max_context_tokens: int | None = None,
    ):
        """Send a query to the agent and stream the response with Gemini -> Grok fallback."""
        yield {
            "type": "agent_context",
            "context": get_agent_context(
                tib_enabled=tib_enabled,
                tib_beta=tib_beta,
                max_context_tokens=max_context_tokens,
            ),
        }

        messages: list[dict[str, Any]] = []
        if conversation_history:
            for msg in conversation_history[-6:]:
                role = "user" if msg["role"] == "user" else "assistant"
                messages.append({"role": role, "content": msg["content"]})
        messages.append({"role": "user", "content": message})

        tool_calls: list[dict[str, Any]] = []
        tool_records: list[dict[str, Any]] = []
        text_chunks: list[str] = []
        decisions_made: list[str] = []
        active_provider = "gemini"
        active_model = self.model
        notified_fallback = False
        max_iterations = 10

        tib_state = _TurnTibState(
            query_text=message,
            tib_enabled=bool(tib_enabled),
            tib_beta=max(0.0, float(tib_beta)),
            max_context_tokens=max_context_tokens,
        )
        tib_token = _ACTIVE_TIB_STATE.set(tib_state)

        try:
            for _ in range(max_iterations):
                llm_resp = await asyncio.to_thread(
                    llm_client.chat_completion,
                    messages=messages,
                    system_prompt=CONTEXT_GRAPH_SYSTEM_PROMPT,
                    tool_declarations=TOOL_DECLARATIONS,
                    temperature=0.7,
                )
                active_provider = llm_resp.provider
                active_model = llm_resp.model

                if active_provider != "gemini" and not notified_fallback:
                    notified_fallback = True
                    yield {
                        "type": "provider_fallback",
                        "from": "gemini",
                        "to": active_provider,
                        "model": active_model,
                    }

                if llm_resp.text:
                    text_chunks.append(llm_resp.text)
                    yield {"type": "text", "content": llm_resp.text}

                if not llm_resp.tool_calls:
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": llm_resp.text,
                        "tool_calls": llm_resp.tool_calls,
                        "raw_gemini_content": llm_resp.raw_gemini_content,
                    }
                )

                tool_results_payload: list[dict[str, Any]] = []
                for tc in llm_resp.tool_calls:
                    tool_name = tc.name
                    tool_args = tc.arguments
                    tool_call = {"name": tool_name, "input": tool_args}
                    tool_calls.append(tool_call)

                    yield {"type": "tool_use", **tool_call}

                    result = await execute_tool(tool_name, tool_args)
                    if isinstance(result, dict) and result.get("simulation_context"):
                        yield {
                            "type": "simulation_context",
                            "simulation_context": result["simulation_context"],
                        }
                    if isinstance(result, dict) and result.get("tib_telemetry"):
                        yield {
                            "type": "tib_telemetry",
                            "telemetry": result["tib_telemetry"],
                            "overlay": result.get("tib_overlay"),
                        }
                    stripped_result = _strip_graph_data(result)
                    tool_records.append(
                        {"name": tool_name, "input": tool_args, "output": stripped_result}
                    )
                    result_str = json.dumps(stripped_result, indent=2, default=str)

                    yield {
                        "type": "tool_result",
                        "name": tool_name,
                        "output": result,
                    }

                    tool_results_payload.append(
                        {
                            "id": tc.id,
                            "name": tool_name,
                            "content": result_str,
                        }
                    )

                messages.append({"role": "tool_results", "results": tool_results_payload})
        finally:
            _ACTIVE_TIB_STATE.reset(tib_token)

        full_text = "\n\n".join(text_chunks)
        review_context = _extract_review_context(message, full_text, tool_records)
        if review_context:
            yield {"type": "review_context", "review_context": review_context}

        final_telemetry = (
            tib_state.last_result.get("telemetry") if tib_state.last_result else None
        )
        final_overlay = (
            tib_state.last_result.get("tib_overlay") if tib_state.last_result else None
        )
        if final_telemetry:
            yield {
                "type": "tib_telemetry",
                "telemetry": final_telemetry,
                "overlay": final_overlay,
            }

        yield {
            "type": "done",
            "tool_calls": tool_calls,
            "decisions_made": decisions_made,
            "provider": active_provider,
            "model": active_model,
            "tib_telemetry": final_telemetry,
            "tib_overlay": final_overlay,
        }
