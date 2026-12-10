"""
Topological Information Bottleneck (TIB) Context Compression & Dynamic Graph Token Pruning.

Read-only, inference-time subgraph compression solver maximizing:
    maximize_{G_sub subset of G} [ I_hat(G_sub ; Q) - beta * TokenCost(G_sub) ]

Operates purely in memory using vectorized NumPy operations with zero Neo4j mutations
and zero LLM calls inside the inner pruning loop.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

NOISE_REL_TYPES = {
    "HAS_SIMILAR_FACTORS",
    "BELONGS_TO_DECISION_COMMUNITY",
    "BELONGS_TO_ACCOUNT_COMMUNITY",
    "SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH",
}

EMBEDDING_KEYS = {
    "reasoning_embedding",
    "fastrp_embedding",
    "fast_rp_embedding",
    "description_embedding",
    "embedding",
}

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "what", "which", "when", "where", "should", "could",
    "would", "about", "there", "their", "they", "them", "been", "being", "into",
    "onto", "will", "can", "all", "any", "not", "but", "you", "your", "our",
    "please", "show", "give", "tell", "check", "find", "does", "past", "records",
}

LABEL_SALIENCE: dict[str, float] = {
    "Policy": 1.28,
    "Alert": 1.15,
    "Decision": 1.05,
    "Person": 1.08,
    "Organization": 1.05,
    "Account": 1.03,
    "Transaction": 0.94,
    "SupportTicket": 0.92,
    "Employee": 0.90,
}


def estimate_text_tokens(text: str) -> int:
    """Fast deterministic approximation of LLM prompt tokens (~3.8 chars/token + overhead)."""
    if not text:
        return 1
    return max(1, int(math.ceil(len(text) / 3.8)) + 3)


def _format_amount_inr(val: Any) -> Optional[str]:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num):
        return None
    return f"INR {num:,.0f}" if abs(num - round(num)) < 1e-6 else f"INR {num:,.2f}"


def _extract_node_caption(labels: list[str], props: dict[str, Any], node_id: str) -> str:
    label = labels[0] if labels else "Node"
    for key in ("name", "title", "subject", "account_number", "alert_number", "ticket_number"):
        val = props.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:60]
    first = str(props.get("first_name") or "").strip()
    last = str(props.get("last_name") or "").strip()
    if first or last:
        return f"{first} {last}".strip()[:60]
    if label == "Decision":
        cat = str(props.get("category") or "").strip()
        dtype = str(props.get("decision_type") or "decision").strip()
        did = str(props.get("id") or node_id)
        return f"{did} ({cat}/{dtype})" if cat else f"{did} ({dtype})"
    if label == "Transaction" and props.get("amount") is not None:
        amt = _format_amount_inr(props.get("amount")) or str(props.get("amount"))
        tx_type = str(props.get("transaction_type") or "txn")
        return f"{tx_type} {amt}"
    return str(props.get("id") or node_id)[:40]


def serialize_node_for_prompt(node: dict[str, Any]) -> str:
    """Serialize a graph node into compact canonical text for prompt cost & LLM reasoning."""
    labels = node.get("labels") or []
    primary = labels[0] if labels else "Entity"
    props = node.get("properties") or {}
    nid = str(props.get("id") or node.get("id") or "")

    parts: list[str] = []
    if primary == "Decision":
        cat = props.get("category", "")
        dtype = props.get("decision_type", "")
        status = props.get("status", "")
        conf = props.get("confidence_score")
        head = f"[Decision {nid} | {cat}/{dtype} ({status})"
        if conf is not None:
            try:
                head += f" conf={float(conf):.2f}"
            except (TypeError, ValueError):
                pass
        head += "]"
        parts.append(head)
        if props.get("plain_summary") or props.get("reasoning_summary") or props.get("reasoning"):
            summary = str(
                props.get("plain_summary")
                or props.get("reasoning_summary")
                or props.get("reasoning")
            )
            parts.append(summary[:220])
        if props.get("risk_factors"):
            rf = props["risk_factors"]
            if isinstance(rf, list) and rf:
                parts.append("flags=" + ",".join(str(x) for x in rf[:5]))
        if props.get("is_human_override") or props.get("human_decision"):
            parts.append(
                f"human={props.get('human_decision')} (override={bool(props.get('is_human_override'))}"
                + (f", by={props.get('reviewed_by')}" if props.get("reviewed_by") else "")
                + (f": {str(props.get('review_rationale'))[:110]}" if props.get("review_rationale") else "")
                + ")"
            )
        if props.get("real_outcome"):
            parts.append(
                f"outcome={props.get('real_outcome')}"
                + (f" ({str(props.get('outcome_notes'))[:90]})" if props.get("outcome_notes") else "")
            )
    elif primary == "Policy":
        parts.append(f"[Policy {nid} | {props.get('category', '')}] {props.get('name', nid)}")
        if props.get("description"):
            parts.append(str(props["description"])[:220])
        if props.get("rules"):
            parts.append("rules=" + str(props["rules"])[:140])
    elif primary == "Person":
        name = _extract_node_caption(labels, props, nid)
        parts.append(f"[Person {name} | id={nid}]")
        meta = []
        if props.get("risk_score") is not None:
            meta.append(f"risk={props.get('risk_score')}")
        if props.get("credit_score") is not None:
            meta.append(f"cibil={props.get('credit_score')}")
        if props.get("city"):
            meta.append(str(props.get("city")))
        if props.get("occupation"):
            meta.append(str(props.get("occupation")))
        if meta:
            parts.append(", ".join(meta))
    elif primary == "Account":
        anum = props.get("account_number") or nid
        parts.append(f"[Account {anum} | {props.get('account_type', 'account')} | id={nid}]")
        meta = []
        if props.get("bank_name"):
            meta.append(str(props.get("bank_name")))
        if props.get("balance") is not None:
            meta.append(f"bal={_format_amount_inr(props.get('balance')) or props.get('balance')}")
        if props.get("risk_tier"):
            meta.append(f"tier={props.get('risk_tier')}")
        if props.get("status"):
            meta.append(f"status={props.get('status')}")
        if meta:
            parts.append(", ".join(meta))
    elif primary == "Transaction":
        amt = _format_amount_inr(props.get("amount")) or str(props.get("amount", ""))
        parts.append(
            f"[Transaction {props.get('transaction_id') or nid} | {props.get('transaction_type', 'txn')} | {amt} | {props.get('status', '')}]"
        )
        if props.get("description"):
            parts.append(str(props["description"])[:140])
    elif primary == "Alert":
        parts.append(
            f"[Alert {props.get('alert_number') or nid} | {props.get('alert_type', '')} | sev={props.get('severity', '')} | {props.get('status', '')}]"
        )
        if props.get("description"):
            parts.append(str(props["description"])[:160])
    elif primary == "SupportTicket":
        parts.append(
            f"[SupportTicket {props.get('ticket_number') or nid} | {props.get('ticket_type', '')} | {props.get('status', '')}] {props.get('subject', '')}"
        )
        if props.get("description"):
            parts.append(str(props["description"])[:140])
    elif primary == "Organization":
        parts.append(
            f"[Organization {props.get('name', nid)} | {props.get('industry', '')} | id={nid}]"
        )
    else:
        caption = _extract_node_caption(labels, props, nid)
        compact_props = {
            k: v for k, v in props.items()
            if k not in EMBEDDING_KEYS and v not in (None, "", [])
        }
        parts.append(f"[{primary} {caption} | id={nid}] " + " ".join(f"{k}={v}" for k, v in list(compact_props.items())[:6]))

    return " ".join(p for p in parts if p).strip()


def serialize_edge_for_prompt(edge: dict[str, Any], captions: dict[str, str]) -> str:
    src = captions.get(str(edge.get("startNodeId")), str(edge.get("startNodeId")))
    dst = captions.get(str(edge.get("endNodeId")), str(edge.get("endNodeId")))
    rtype = str(edge.get("type") or "RELATED_TO")
    return f"({src}) -[{rtype}]-> ({dst})"


def _tokenize(text: str) -> list[str]:
    cleaned = text.lower().replace(",", "")
    raw_tokens = re.findall(r"[a-z0-9_]+", cleaned)
    return [t for t in raw_tokens if len(t) >= 2 and t not in STOP_WORDS]


def _hashed_lexical_vector(text: str, dim: int = 128) -> np.ndarray:
    """Fast signed/positive feature hashing of unigrams & bigrams normalized to unit L2."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h % dim] += 1.0
    for i in range(len(tokens) - 1):
        bg = f"{tokens[i]}_{tokens[i + 1]}"
        h = int(hashlib.blake2b(bg.encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[h % dim] += 0.65
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _normalize_vec(raw: Any) -> Optional[np.ndarray]:
    if raw is None or not isinstance(raw, (list, tuple, np.ndarray)):
        return None
    if len(raw) == 0:
        return None
    arr = np.asarray(raw, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not np.isfinite(norm):
        return None
    return arr / norm


def _build_node_lookup_keys(node: dict[str, Any]) -> set[str]:
    props = node.get("properties") or {}
    keys = {str(node["id"])}
    for k in ("id", "account_number", "transaction_id", "alert_number", "ticket_number"):
        if props.get(k):
            keys.add(str(props[k]))
    return keys


@dataclass
class TibNodeRecord:
    index: int
    id: str
    domain_id: str
    primary_label: str
    labels: list[str]
    caption: str
    canonical_text: str
    token_cost: int
    node_dict: dict[str, Any]
    semantic_vec: Optional[np.ndarray]
    structural_vec: Optional[np.ndarray]
    lexical_vec: np.ndarray
    tokens: set[str]
    signature: str
    is_anchor: bool
    hop_distance: int
    domain_salience: float


class TopologicalInformationBottleneck:
    """
    Solves:
        max_{S subset V} I_hat(S; Q) - beta * TokenCost(S)
    using submodular mutual information estimation, pairwise similarity-based
    redundancy penalties, domain/causal salience weighting, and connectivity-preserving
    Steiner-like shortest-path bridge stitching.
    """

    def __init__(
        self,
        token_ref_scale: float = 140.0,
        redundancy_gamma: float = 0.88,
        max_bridge_hops: int = 3,
    ):
        self.token_ref_scale = token_ref_scale
        self.redundancy_gamma = redundancy_gamma
        self.max_bridge_hops = max_bridge_hops

    def compress_subgraph(
        self,
        graph_data: Optional[dict[str, Any]],
        query_text: str,
        query_embedding: Optional[Sequence[float]] = None,
        node_embeddings: Optional[dict[str, dict[str, Sequence[float]]]] = None,
        anchor_ids: Optional[Sequence[str]] = None,
        beta: float = 0.5,
        max_context_tokens: Optional[int] = None,
        tib_enabled: bool = True,
    ) -> dict[str, Any]:
        """Compress a candidate Neo4j subgraph into a minimal sufficient subgraph G_sub."""
        t0 = time.perf_counter()

        raw_nodes = list((graph_data or {}).get("nodes") or [])
        raw_edges = [
            e for e in ((graph_data or {}).get("relationships") or [])
            if str(e.get("type") or "") not in NOISE_REL_TYPES
        ]

        if not raw_nodes:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return self._empty_result(
                beta=beta,
                max_context_tokens=max_context_tokens,
                tib_enabled=tib_enabled,
                latency_ms=latency_ms,
            )

        beta = max(0.0, float(beta))
        anchor_token_set = {str(a).strip() for a in (anchor_ids or []) if str(a).strip()}
        node_emb_lookup = node_embeddings or {}
        q_emb = _normalize_vec(query_embedding)
        q_lex = _hashed_lexical_vector(query_text)
        q_tokens = set(_tokenize(query_text))

        # Normalize nodes & deduplicate by node id preserving order
        seen_ids: set[str] = set()
        nodes_clean: list[dict[str, Any]] = []
        for n in raw_nodes:
            nid = str(n.get("id") or "")
            if not nid or nid in seen_ids:
                continue
            seen_ids.add(nid)
            nodes_clean.append(n)

        id_to_idx = {str(n["id"]): i for i, n in enumerate(nodes_clean)}

        # Filter edges to valid endpoints inside candidate node pool
        valid_edges: list[dict[str, Any]] = []
        seen_edge_ids: set[str] = set()
        adj: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for e in raw_edges:
            eid = str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}")
            u_id = str(e.get("startNodeId") or "")
            v_id = str(e.get("endNodeId") or "")
            if u_id in id_to_idx and v_id in id_to_idx and u_id != v_id and eid not in seen_edge_ids:
                seen_edge_ids.add(eid)
                valid_edges.append(e)
                ui, vi = id_to_idx[u_id], id_to_idx[v_id]
                adj[ui].append((vi, e))
                adj[vi].append((ui, e))

        # Precompute node records (Stage A)
        records: list[TibNodeRecord] = []
        captions_map: dict[str, str] = {}
        explicit_anchor_indices: list[int] = []

        for idx, n in enumerate(nodes_clean):
            nid = str(n["id"])
            labels = list(n.get("labels") or ["Entity"])
            primary = labels[0] if labels else "Entity"
            props = dict(n.get("properties") or {})
            domain_id = str(props.get("id") or nid)
            caption = _extract_node_caption(labels, props, nid)
            captions_map[nid] = caption

            # Strip any embedded vectors from exposed properties copy
            clean_props = {k: v for k, v in props.items() if k not in EMBEDDING_KEYS}
            clean_node = {"id": nid, "labels": labels, "properties": clean_props}
            canonical = serialize_node_for_prompt(clean_node)
            tok_cost = estimate_text_tokens(canonical)

            emb_entry = node_emb_lookup.get(nid) or node_emb_lookup.get(domain_id) or {}
            sem_vec = _normalize_vec(
                emb_entry.get("semantic")
                or props.get("reasoning_embedding")
                or props.get("description_embedding")
                or props.get("embedding")
            )
            str_vec = _normalize_vec(
                emb_entry.get("structural")
                or props.get("fastrp_embedding")
                or props.get("fast_rp_embedding")
            )

            lookup_keys = _build_node_lookup_keys(clean_node)
            is_anchor = bool(anchor_token_set & lookup_keys)
            if is_anchor:
                explicit_anchor_indices.append(idx)

            salience = LABEL_SALIENCE.get(primary, 1.0)
            if primary == "Decision":
                if props.get("is_human_override"):
                    salience = max(salience, 1.26)
                out_val = str(props.get("real_outcome") or "").lower()
                if out_val in ("loan_defaulted", "fraud_confirmed", "defaulted"):
                    salience = max(salience, 1.30)
                elif out_val:
                    salience = max(salience, 1.15)
            elif primary == "Alert":
                sev = str(props.get("severity") or "").lower()
                st = str(props.get("status") or "").lower()
                if sev in ("high", "critical") or st in ("open", "flagged"):
                    salience = max(salience, 1.24)

            sig = "|".join([
                primary,
                str(props.get("category") or ""),
                str(props.get("decision_type") or props.get("transaction_type") or props.get("alert_type") or ""),
                str(props.get("status") or ""),
            ])

            records.append(
                TibNodeRecord(
                    index=idx,
                    id=nid,
                    domain_id=domain_id,
                    primary_label=primary,
                    labels=labels,
                    caption=caption,
                    canonical_text=canonical,
                    token_cost=tok_cost,
                    node_dict=clean_node,
                    semantic_vec=sem_vec,
                    structural_vec=str_vec,
                    lexical_vec=_hashed_lexical_vector(canonical),
                    tokens=set(_tokenize(canonical)),
                    signature=sig,
                    is_anchor=is_anchor,
                    hop_distance=0 if is_anchor else 99,
                    domain_salience=salience,
                )
            )

        n_nodes = len(records)
        n_edges = len(valid_edges)

        # Edge token costs
        edge_costs: dict[str, int] = {}
        raw_edge_tokens = 0
        for e in valid_edges:
            eid = str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}")
            eline = serialize_edge_for_prompt(e, captions_map)
            etok = max(4, int(math.ceil(len(eline) / 4.2)) + 1)
            edge_costs[eid] = etok
            raw_edge_tokens += etok

        raw_node_tokens = sum(r.token_cost for r in records)
        raw_tokens = raw_node_tokens + raw_edge_tokens

        # If no explicit anchor provided, designate best lexical/central nodes as implicit query anchors
        if not explicit_anchor_indices and q_tokens:
            scored_lex = sorted(
                range(n_nodes),
                key=lambda i: (len(q_tokens & records[i].tokens), float(np.dot(q_lex, records[i].lexical_vec))),
                reverse=True,
            )
            for idx in scored_lex[:2]:
                if len(q_tokens & records[idx].tokens) > 0:
                    records[idx].is_anchor = True
                    records[idx].hop_distance = 0
                    explicit_anchor_indices.append(idx)
        elif not explicit_anchor_indices:
            best_deg_idx = max(range(n_nodes), key=lambda i: len(adj[i]))
            records[best_deg_idx].is_anchor = True
            records[best_deg_idx].hop_distance = 0
            explicit_anchor_indices.append(best_deg_idx)

        # Stage B.1: BFS Hop Distance from Anchors
        queue = deque(explicit_anchor_indices)
        visited_hop = {i: 0 for i in explicit_anchor_indices}
        while queue:
            curr = queue.popleft()
            d = visited_hop[curr]
            for nbr, _ in adj[curr]:
                if nbr not in visited_hop:
                    visited_hop[nbr] = d + 1
                    queue.append(nbr)
        for r in records:
            r.hop_distance = visited_hop.get(r.index, 6)

        # Stage B.2: Anchor Structural Centroid (FastRP)
        anchor_str_vecs = [records[i].structural_vec for i in explicit_anchor_indices if records[i].structural_vec is not None]
        anchor_str_centroid: Optional[np.ndarray] = None
        if anchor_str_vecs:
            # Ensure uniform dimension
            dim0 = anchor_str_vecs[0].shape[0]
            compatible = [v for v in anchor_str_vecs if v.shape[0] == dim0]
            if compatible:
                mean_vec = np.mean(np.stack(compatible, axis=0), axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 1e-8:
                    anchor_str_centroid = mean_vec / norm

        # Stage B.3: Vectorized Query-Relevance Utility r[i]
        max_deg = max((len(adj[i]) for i in range(n_nodes)), default=1)
        rel_scores = np.zeros(n_nodes, dtype=np.float32)

        for i, rec in enumerate(records):
            lex_dot = float(np.dot(q_lex, rec.lexical_vec)) if np.any(q_lex) else 0.0
            overlap_ratio = (
                len(q_tokens & rec.tokens) / float(max(1, min(len(q_tokens), 6)))
                if q_tokens
                else 0.0
            )
            lex_score = min(1.0, 0.65 * overlap_ratio + 0.35 * max(0.0, lex_dot))

            if q_emb is not None and rec.semantic_vec is not None and q_emb.shape == rec.semantic_vec.shape:
                sem_cos = float(np.dot(q_emb, rec.semantic_vec))
                sem_norm = float(np.clip((sem_cos - 0.20) / 0.65, 0.0, 1.0))
                s_sem = 0.68 * sem_norm + 0.32 * lex_score
            else:
                s_sem = lex_score

            hop_score = (0.58 ** rec.hop_distance) if rec.hop_distance < 6 else 0.06
            fastrp_aff = 0.0
            if (
                anchor_str_centroid is not None
                and rec.structural_vec is not None
                and anchor_str_centroid.shape == rec.structural_vec.shape
            ):
                fastrp_aff = float(np.clip((np.dot(anchor_str_centroid, rec.structural_vec) + 1.0) * 0.5, 0.0, 1.0))

            deg_score = math.log1p(len(adj[i])) / max(1e-6, math.log1p(max_deg))
            s_struct = 0.62 * hop_score + 0.20 * fastrp_aff + 0.18 * deg_score

            base_rel = (0.54 * s_sem + 0.46 * s_struct) * rec.domain_salience
            if rec.is_anchor:
                base_rel = max(base_rel, 0.92) + 0.18
            rel_scores[i] = float(round(base_rel, 6))

        # Stage B.4: Vectorized Pairwise Redundancy Kernel K[i, j] in [0, 1]
        lex_mat = np.stack([r.lexical_vec for r in records], axis=0)
        k_lex = np.clip(lex_mat @ lex_mat.T, 0.0, 1.0)

        # Pairwise dense semantic matrix (group by dimensionality if present)
        k_sem = k_lex.copy()
        sem_groups: dict[int, list[int]] = defaultdict(list)
        for i, r in enumerate(records):
            if r.semantic_vec is not None:
                sem_groups[r.semantic_vec.shape[0]].append(i)
        for dim, idxs in sem_groups.items():
            if len(idxs) >= 2:
                sub_mat = np.stack([records[i].semantic_vec for i in idxs], axis=0)
                sub_cos = np.clip((sub_mat @ sub_mat.T + 1.0) * 0.5, 0.0, 1.0)
                # Sharpen strong semantic similarity so duplicates exceed ~0.85 while unrelated stays low
                sub_sharp = np.clip((sub_cos - 0.55) / 0.45, 0.0, 1.0)
                for a_pos, i in enumerate(idxs):
                    for b_pos, j in enumerate(idxs):
                        k_sem[i, j] = float(max(k_lex[i, j], sub_sharp[a_pos, b_pos]))

        # Pairwise FastRP structural matrix
        k_str = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        str_groups: dict[int, list[int]] = defaultdict(list)
        for i, r in enumerate(records):
            if r.structural_vec is not None:
                str_groups[r.structural_vec.shape[0]].append(i)
        for dim, idxs in str_groups.items():
            if len(idxs) >= 2:
                sub_mat = np.stack([records[i].structural_vec for i in idxs], axis=0)
                sub_cos = np.clip(sub_mat @ sub_mat.T, 0.0, 1.0)
                for a_pos, i in enumerate(idxs):
                    for b_pos, j in enumerate(idxs):
                        k_str[i, j] = float(sub_cos[a_pos, b_pos])

        kernel = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        for i in range(n_nodes):
            ri = records[i]
            for j in range(i, n_nodes):
                if i == j:
                    kernel[i, j] = 1.0
                    continue
                rj = records[j]
                same_label = ri.primary_label == rj.primary_label
                same_sig = ri.signature == rj.signature
                if same_label:
                    val = 0.65 * float(k_sem[i, j]) + 0.20 * float(k_str[i, j]) + (0.15 if same_sig else 0.0)
                else:
                    # Cross-label peers do not strongly suppress complementary evidence types
                    val = 0.16 * float(k_lex[i, j])
                val = float(np.clip(val, 0.0, 1.0))
                kernel[i, j] = val
                kernel[j, i] = val

        # ============================================
        # BYPASS MODE (tib_enabled=False Baseline)
        # ============================================
        if not tib_enabled:
            selected_roles = {
                r.id: ("anchor" if r.is_anchor else "core")
                for r in records
            }
            kept_nodes_list = [r.node_dict for r in records]
            per_node_info = self._build_per_node_telemetry(
                records=records,
                rel_scores=rel_scores,
                final_marginal={r.id: float(rel_scores[r.index]) for r in records},
                final_redundancy={r.id: 0.0 for r in records},
                selected_roles=selected_roles,
                prune_reasons={},
                beta=beta,
            )
            mi_score = float(np.sum(rel_scores))
            obj_score = float(mi_score - beta * (raw_tokens / self.token_ref_scale))
            raw_prompt_txt = self._render_context_text(records, valid_edges, captions_map)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return self._package_result(
                tib_enabled=False,
                beta=beta,
                max_context_tokens=max_context_tokens,
                records=records,
                valid_edges=valid_edges,
                kept_indices=set(range(n_nodes)),
                selected_roles=selected_roles,
                kept_edges=valid_edges,
                captions_map=captions_map,
                per_node_info=per_node_info,
                raw_tokens=raw_tokens,
                compressed_tokens=raw_tokens,
                mi_score=mi_score,
                obj_score=obj_score,
                connectivity_stats=self._connectivity_metrics(records, adj, set(range(n_nodes))),
                raw_context_text=raw_prompt_txt,
                compressed_context_text=raw_prompt_txt,
                compressed_graph={"nodes": kept_nodes_list, "relationships": valid_edges},
                latency_ms=latency_ms,
            )

        # ============================================
        # STAGE C: GREEDY SUBMODULAR BOTTLENECK SOLVER
        # ============================================
        selected_mask = np.zeros(n_nodes, dtype=bool)
        max_sim_to_S = np.zeros(n_nodes, dtype=np.float32)
        selection_order: list[int] = []
        selected_roles: dict[str, str] = {}
        marginal_gain_at_decision: dict[str, float] = {}
        redundancy_at_decision: dict[str, float] = {}

        budget = int(max_context_tokens) if (max_context_tokens is not None and max_context_tokens > 0) else None
        current_tokens = 0
        mi_accum = 0.0

        # Track incident edges from candidate idx to already-selected nodes
        def incident_edge_token_delta(cand_idx: int) -> int:
            total = 0
            for nbr, e in adj[cand_idx]:
                if selected_mask[nbr]:
                    eid = str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}")
                    total += edge_costs.get(eid, 6)
            return total

        for _ in range(n_nodes):
            best_idx = -1
            best_net_gain = 0.0
            best_mi_gain = 0.0
            best_tok_delta = 0

            for i in range(n_nodes):
                if selected_mask[i]:
                    continue
                red_pen = self.redundancy_gamma * float(max_sim_to_S[i])
                mi_gain = float(rel_scores[i]) * (1.0 - red_pen)
                tok_delta = records[i].token_cost + incident_edge_token_delta(i)
                if budget is not None and (current_tokens + tok_delta) > budget:
                    continue
                cost_norm = tok_delta / self.token_ref_scale
                net_gain = mi_gain - beta * cost_norm
                if net_gain > 1e-6:
                    # Slight tie-breaker favoring anchors and lower token cost
                    if (
                        best_idx == -1
                        or net_gain > best_net_gain + 1e-9
                        or (abs(net_gain - best_net_gain) <= 1e-9 and records[i].is_anchor and not records[best_idx].is_anchor)
                    ):
                        best_idx = i
                        best_net_gain = net_gain
                        best_mi_gain = mi_gain
                        best_tok_delta = tok_delta

            if best_idx == -1:
                break

            selected_mask[best_idx] = True
            selection_order.append(best_idx)
            rec = records[best_idx]
            selected_roles[rec.id] = "anchor" if rec.is_anchor else "core"
            marginal_gain_at_decision[rec.id] = round(best_mi_gain, 4)
            redundancy_at_decision[rec.id] = round(float(max_sim_to_S[best_idx]), 4)
            current_tokens += best_tok_delta
            mi_accum += best_mi_gain

            # Vectorized update of redundancy ceiling max_sim_to_S
            np.maximum(max_sim_to_S, kernel[:, best_idx], out=max_sim_to_S)

        # Fallback: if an extreme budget or beta selected nothing, include top 1 highest net-value node fitting budget
        if not selection_order and n_nodes > 0:
            fallback_order = sorted(
                range(n_nodes),
                key=lambda i: (records[i].is_anchor, float(rel_scores[i]) / max(1, records[i].token_cost)),
                reverse=True,
            )
            for cand in fallback_order:
                if budget is None or records[cand].token_cost <= budget:
                    selected_mask[cand] = True
                    selection_order.append(cand)
                    rec = records[cand]
                    selected_roles[rec.id] = "anchor" if rec.is_anchor else "core"
                    marginal_gain_at_decision[rec.id] = round(float(rel_scores[cand]), 4)
                    redundancy_at_decision[rec.id] = 0.0
                    current_tokens += rec.token_cost
                    mi_accum += float(rel_scores[cand])
                    np.maximum(max_sim_to_S, kernel[:, cand], out=max_sim_to_S)
                    break

        # ============================================
        # STAGE C.2: TOPOLOGICAL BRIDGE PRESERVATION
        # ============================================
        kept_indices = set(selection_order)
        bridge_indices = self._preserve_bridges(
            records=records,
            adj=adj,
            rel_scores=rel_scores,
            kept_indices=kept_indices,
            selected_mask=selected_mask,
            edge_costs=edge_costs,
            budget=budget,
            current_tokens=current_tokens,
        )
        for bi in bridge_indices:
            rec = records[bi]
            selected_mask[bi] = True
            kept_indices.add(bi)
            selected_roles[rec.id] = "bridge"
            red_b = float(max_sim_to_S[bi])
            mi_b = float(rel_scores[bi]) * (1.0 - self.redundancy_gamma * red_b)
            marginal_gain_at_decision[rec.id] = round(mi_b, 4)
            redundancy_at_decision[rec.id] = round(red_b, 4)
            mi_accum += mi_b
            np.maximum(max_sim_to_S, kernel[:, bi], out=max_sim_to_S)

        # Build induced edges for G_sub
        kept_edges = [
            e for e in valid_edges
            if id_to_idx[str(e["startNodeId"])] in kept_indices
            and id_to_idx[str(e["endNodeId"])] in kept_indices
        ]
        compressed_node_tokens = sum(records[i].token_cost for i in kept_indices)
        compressed_edge_tokens = sum(
            edge_costs.get(str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}"), 6)
            for e in kept_edges
        )
        compressed_tokens = compressed_node_tokens + compressed_edge_tokens
        if compressed_tokens > raw_tokens:
            compressed_tokens = raw_tokens

        # Assign prune reasons & residual marginal gain for dropped nodes
        prune_reasons: dict[str, dict[str, str]] = {}
        for i, rec in enumerate(records):
            if i in kept_indices:
                continue
            red = float(max_sim_to_S[i])
            mi_rem = float(rel_scores[i]) * (1.0 - self.redundancy_gamma * red)
            tok_delta = rec.token_cost + sum(
                edge_costs.get(str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}"), 6)
                for nbr, e in adj[i]
                if nbr in kept_indices
            )
            cost_norm = tok_delta / self.token_ref_scale
            net_rem = mi_rem - beta * cost_norm
            unpenalized_net = float(rel_scores[i]) - beta * cost_norm

            marginal_gain_at_decision[rec.id] = round(mi_rem, 4)
            redundancy_at_decision[rec.id] = round(red, 4)

            if budget is not None and (compressed_tokens + tok_delta) > budget and net_rem > 0:
                code = "budget_limit"
                msg = f"Dropped to stay within max_context_tokens ({budget})"
            elif red >= 0.45 and unpenalized_net > 0 and net_rem <= 0:
                code = "high_redundancy"
                msg = f"Redundant with kept context (similarity {red:.2f} > info threshold)"
            elif float(rel_scores[i]) < 0.30:
                code = "low_info_per_token"
                msg = f"Low query relevance ({rel_scores[i]:.2f}) vs cost ({rec.token_cost} tokens)"
            else:
                code = "negative_bottleneck_gain"
                msg = f"Net TIB gain ({net_rem:+.3f}) below bottleneck threshold at β={beta:.2f}"
            prune_reasons[rec.id] = {"code": code, "reason": msg}

        per_node_info = self._build_per_node_telemetry(
            records=records,
            rel_scores=rel_scores,
            final_marginal=marginal_gain_at_decision,
            final_redundancy=redundancy_at_decision,
            selected_roles=selected_roles,
            prune_reasons=prune_reasons,
            beta=beta,
        )

        # Preserve original ordering stability among kept nodes (anchors first, then score)
        kept_sorted = sorted(
            kept_indices,
            key=lambda idx: (
                0 if selected_roles.get(records[idx].id) == "anchor"
                else (1 if selected_roles.get(records[idx].id) == "core" else 2),
                -float(rel_scores[idx]),
                idx,
            ),
        )
        compressed_graph_nodes = [records[idx].node_dict for idx in kept_sorted]
        compressed_graph = {
            "nodes": compressed_graph_nodes,
            "relationships": kept_edges,
        }

        raw_context_text = self._render_context_text(records, valid_edges, captions_map)
        compressed_context_text = self._render_context_text(
            [records[idx] for idx in kept_sorted],
            kept_edges,
            captions_map,
        )

        obj_score = round(mi_accum - beta * (compressed_tokens / self.token_ref_scale), 4)
        connectivity_stats = self._connectivity_metrics(records, adj, kept_indices)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return self._package_result(
            tib_enabled=True,
            beta=beta,
            max_context_tokens=max_context_tokens,
            records=records,
            valid_edges=valid_edges,
            kept_indices=kept_indices,
            selected_roles=selected_roles,
            kept_edges=kept_edges,
            captions_map=captions_map,
            per_node_info=per_node_info,
            raw_tokens=raw_tokens,
            compressed_tokens=compressed_tokens,
            mi_score=round(mi_accum, 4),
            obj_score=obj_score,
            connectivity_stats=connectivity_stats,
            raw_context_text=raw_context_text,
            compressed_context_text=compressed_context_text,
            compressed_graph=compressed_graph,
            latency_ms=latency_ms,
        )

    def _preserve_bridges(
        self,
        records: list[TibNodeRecord],
        adj: dict[int, list[tuple[int, dict[str, Any]]]],
        rel_scores: np.ndarray,
        kept_indices: set[int],
        selected_mask: np.ndarray,
        edge_costs: dict[str, int],
        budget: Optional[int],
        current_tokens: int,
    ) -> list[int]:
        """Connect disconnected kept nodes along shortest paths inside candidate G."""
        if len(kept_indices) <= 1:
            return []

        n = len(records)
        # Union-find on full candidate G to identify true connected components
        parent_g = list(range(n))

        def find_g(x: int) -> int:
            while parent_g[x] != x:
                parent_g[x] = parent_g[parent_g[x]]
                x = parent_g[x]
            return x

        for u, nbrs in adj.items():
            ru = find_g(u)
            for v, _ in nbrs:
                rv = find_g(v)
                if ru != rv:
                    parent_g[rv] = ru
                    ru = ru

        # Build induced components over currently kept nodes
        bridges_added: list[int] = []
        working_kept = set(kept_indices)
        tok_used = current_tokens

        def induced_components(active: set[int]) -> dict[int, set[int]]:
            parent_s = {i: i for i in active}

            def find_s(x: int) -> int:
                while parent_s[x] != x:
                    parent_s[x] = parent_s[parent_s[x]]
                    x = parent_s[x]
                return x

            for u in active:
                for v, _ in adj[u]:
                    if v in active:
                        ru, rv = find_s(u), find_s(v)
                        if ru != rv:
                            parent_s[rv] = ru
            groups: dict[int, set[int]] = defaultdict(set)
            for u in active:
                groups[find_s(u)].add(u)
            return groups

        # Iteratively bridge separated components belonging to the same full-G component
        max_stitch_rounds = len(kept_indices)
        for _ in range(max_stitch_rounds):
            comps = induced_components(working_kept)
            if len(comps) <= 1:
                break

            # Group induced components by their global G component root
            by_global: dict[int, list[set[int]]] = defaultdict(list)
            for comp_nodes in comps.values():
                rep = next(iter(comp_nodes))
                by_global[find_g(rep)].append(comp_nodes)

            best_bridge_path: Optional[list[int]] = None
            best_path_key: Optional[tuple[int, int, float]] = None

            for comp_list in by_global.values():
                if len(comp_list) <= 1:
                    continue
                # Find shortest path (<= max_bridge_hops + 1 edges) from one induced component to any other
                for src_comp in comp_list:
                    other_nodes = set().union(*(c for c in comp_list if c is not src_comp))
                    q = deque()
                    prev: dict[int, Optional[int]] = {}
                    dist: dict[int, int] = {}
                    for s in sorted(src_comp):
                        q.append(s)
                        prev[s] = None
                        dist[s] = 0
                    found_target: Optional[int] = None
                    while q:
                        curr = q.popleft()
                        if curr in other_nodes:
                            found_target = curr
                            break
                        if dist[curr] >= self.max_bridge_hops + 1:
                            continue
                        # Deterministically visit higher-relevance / lower-cost neighbors first
                        sorted_nbrs = sorted(
                            (nbr for nbr, _ in adj[curr]),
                            key=lambda x: (x not in other_nodes, records[x].token_cost, -float(rel_scores[x]), x),
                        )
                        for nbr in sorted_nbrs:
                            if nbr not in dist:
                                dist[nbr] = dist[curr] + 1
                                prev[nbr] = curr
                                q.append(nbr)
                    if found_target is not None:
                        path_nodes: list[int] = []
                        trace = prev.get(found_target)
                        while trace is not None and trace not in src_comp:
                            path_nodes.append(trace)
                            trace = prev.get(trace)
                        inter = [x for x in reversed(path_nodes) if x not in working_kept]
                        if inter:
                            added_cost = sum(records[x].token_cost for x in inter)
                            key = (len(inter), added_cost, -sum(float(rel_scores[x]) for x in inter))
                            if best_path_key is None or key < best_path_key:
                                best_path_key = key
                                best_bridge_path = inter

            if not best_bridge_path:
                break

            # Estimate exact incremental tokens including induced edges
            added_tokens = 0
            temp_set = set(working_kept)
            for bi in best_bridge_path:
                added_tokens += records[bi].token_cost
                for nbr, e in adj[bi]:
                    if nbr in temp_set:
                        eid = str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}")
                        added_tokens += edge_costs.get(eid, 6)
                temp_set.add(bi)

            if budget is not None and (tok_used + added_tokens) > budget:
                break

            tok_used += added_tokens
            for bi in best_bridge_path:
                if bi not in working_kept:
                    working_kept.add(bi)
                    bridges_added.append(bi)

        return bridges_added

    def _connectivity_metrics(
        self,
        records: list[TibNodeRecord],
        adj: dict[int, list[tuple[int, dict[str, Any]]]],
        kept_indices: set[int],
    ) -> dict[str, Any]:
        """Compute anchor reachability and connected component preservation stats."""
        if not kept_indices:
            return {
                "connectivity_preserved": False,
                "anchor_reachability_pct": 0.0,
                "kept_components": 0,
            }

        anchors_kept = [r.index for r in records if r.is_anchor and r.index in kept_indices]
        # Traverse within induced G_sub from kept anchors
        if anchors_kept:
            seen = set(anchors_kept)
            q = deque(anchors_kept)
            while q:
                curr = q.popleft()
                for nbr, _ in adj[curr]:
                    if nbr in kept_indices and nbr not in seen:
                        seen.add(nbr)
                        q.append(nbr)
            reach_pct = round(100.0 * len(seen) / float(len(kept_indices)), 1)
        else:
            reach_pct = 100.0 if len(kept_indices) <= 1 else 0.0

        # Count induced connected components
        visited: set[int] = set()
        comp_count = 0
        for idx in kept_indices:
            if idx in visited:
                continue
            comp_count += 1
            q = deque([idx])
            visited.add(idx)
            while q:
                curr = q.popleft()
                for nbr, _ in adj[curr]:
                    if nbr in kept_indices and nbr not in visited:
                        visited.add(nbr)
                        q.append(nbr)

        return {
            "connectivity_preserved": comp_count <= 1 or reach_pct >= 85.0,
            "anchor_reachability_pct": reach_pct,
            "kept_components": comp_count,
        }

    def _build_per_node_telemetry(
        self,
        records: list[TibNodeRecord],
        rel_scores: np.ndarray,
        final_marginal: dict[str, float],
        final_redundancy: dict[str, float],
        selected_roles: dict[str, str],
        prune_reasons: dict[str, dict[str, str]],
        beta: float,
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for rec in records:
            role = selected_roles.get(rec.id)
            status = "bridge" if role == "bridge" else ("kept" if role in ("anchor", "core") else "pruned")
            rel_val = round(float(rel_scores[rec.index]), 4)
            mg_val = float(final_marginal.get(rec.id, rel_val))
            red_val = float(final_redundancy.get(rec.id, 0.0))
            if status in ("kept", "bridge"):
                if role == "anchor":
                    reason = f"Direct query anchor (relevance {rel_val:.2f})"
                elif role == "bridge":
                    reason = f"Topological bridge keeping multi-hop chain connected"
                else:
                    reason = f"High non-redundant info ΔI={mg_val:.2f} for {rec.token_cost} tokens"
                reason_code = role
            else:
                pr = prune_reasons.get(rec.id) or {}
                reason_code = pr.get("code", "negative_bottleneck_gain")
                reason = pr.get("reason", f"Pruned at β={beta:.2f}")

            out[rec.id] = {
                "id": rec.id,
                "domain_id": rec.domain_id,
                "label": rec.primary_label,
                "caption": rec.caption,
                "status": status,
                "role": role or "pruned",
                "relevance_score": rel_val,
                "marginal_gain": round(mg_val, 4),
                "redundancy_score": round(red_val, 4),
                "token_cost": rec.token_cost,
                "hop_distance": rec.hop_distance,
                "reason_code": reason_code,
                "reason": reason,
            }
        return out

    def _render_context_text(
        self,
        records: list[TibNodeRecord],
        edges: list[dict[str, Any]],
        captions_map: dict[str, str],
    ) -> str:
        lines = [rec.canonical_text for rec in records]
        if edges:
            lines.append("Relationships:")
            for e in edges:
                lines.append("  " + serialize_edge_for_prompt(e, captions_map))
        return "\n".join(lines)

    def _package_result(
        self,
        *,
        tib_enabled: bool,
        beta: float,
        max_context_tokens: Optional[int],
        records: list[TibNodeRecord],
        valid_edges: list[dict[str, Any]],
        kept_indices: set[int],
        selected_roles: dict[str, str],
        kept_edges: list[dict[str, Any]],
        captions_map: dict[str, str],
        per_node_info: dict[str, dict[str, Any]],
        raw_tokens: int,
        compressed_tokens: int,
        mi_score: float,
        obj_score: float,
        connectivity_stats: dict[str, Any],
        raw_context_text: str,
        compressed_context_text: str,
        compressed_graph: dict[str, Any],
        latency_ms: float,
    ) -> dict[str, Any]:
        raw_node_count = len(records)
        kept_node_count = len(kept_indices)
        bridge_node_count = sum(1 for r in selected_roles.values() if r == "bridge")
        pruned_node_count = max(0, raw_node_count - kept_node_count)
        raw_edge_count = len(valid_edges)
        kept_edge_count = len(kept_edges)
        pruned_edge_count = max(0, raw_edge_count - kept_edge_count)
        tokens_saved = max(0, raw_tokens - compressed_tokens)
        reduction_pct = round((100.0 * tokens_saved / float(raw_tokens)), 1) if raw_tokens > 0 else 0.0

        kept_nodes_summary = sorted(
            [info for info in per_node_info.values() if info["status"] in ("kept", "bridge")],
            key=lambda x: (
                0 if x["role"] == "anchor" else (1 if x["role"] == "core" else 2),
                -x["marginal_gain"],
            ),
        )
        pruned_nodes_summary = sorted(
            [info for info in per_node_info.values() if info["status"] == "pruned"],
            key=lambda x: (-x["token_cost"], x["marginal_gain"]),
        )

        # Full candidate graph annotated cleanly with non-invasive TIB properties for UI
        candidate_nodes = []
        for rec in records:
            info = per_node_info[rec.id]
            annotated_props = {
                **rec.node_dict["properties"],
                "tib_status": info["status"],
                "tib_role": info["role"],
                "tib_relevance": info["relevance_score"],
                "tib_marginal_gain": info["marginal_gain"],
                "tib_token_cost": info["token_cost"],
                "tib_reason": info["reason"],
            }
            candidate_nodes.append({
                "id": rec.id,
                "labels": rec.labels,
                "properties": annotated_props,
            })

        candidate_graph = {
            "nodes": candidate_nodes,
            "relationships": valid_edges,
        }

        kept_node_ids = [info["id"] for info in kept_nodes_summary]
        bridge_node_ids = [info["id"] for info in kept_nodes_summary if info["role"] == "bridge"]
        pruned_node_ids = [info["id"] for info in pruned_nodes_summary]
        kept_edge_id_set = {
            str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}")
            for e in kept_edges
        }
        pruned_edge_ids = [
            str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}")
            for e in valid_edges
            if str(e.get("id") or f"{e.get('startNodeId')}-{e.get('type')}-{e.get('endNodeId')}") not in kept_edge_id_set
        ]

        telemetry = {
            "tib_enabled": tib_enabled,
            "beta": round(beta, 3),
            "max_context_tokens": max_context_tokens,
            "raw_node_count": raw_node_count,
            "kept_node_count": kept_node_count,
            "bridge_node_count": bridge_node_count,
            "pruned_node_count": pruned_node_count,
            "raw_edge_count": raw_edge_count,
            "kept_edge_count": kept_edge_count,
            "pruned_edge_count": pruned_edge_count,
            "raw_tokens": raw_tokens,
            "compressed_tokens": compressed_tokens,
            "tokens_saved": tokens_saved,
            "token_reduction_pct": reduction_pct,
            "objective_score": round(obj_score, 4),
            "mutual_information_score": round(mi_score, 4),
            "connectivity_preserved": connectivity_stats["connectivity_preserved"],
            "anchor_reachability_pct": connectivity_stats["anchor_reachability_pct"],
            "kept_components": connectivity_stats["kept_components"],
            "compression_latency_ms": latency_ms,
            "kept_nodes": kept_nodes_summary[:18],
            "pruned_nodes": pruned_nodes_summary[:18],
        }

        tib_overlay = {
            "enabled": tib_enabled,
            "beta": round(beta, 3),
            "raw_node_count": raw_node_count,
            "kept_node_count": kept_node_count,
            "pruned_node_count": pruned_node_count,
            "token_reduction_pct": reduction_pct,
            "kept_node_ids": kept_node_ids,
            "bridge_node_ids": bridge_node_ids,
            "pruned_node_ids": pruned_node_ids,
            "pruned_edge_ids": pruned_edge_ids,
            "node_scores": per_node_info,
        }

        return {
            "compressed_graph": compressed_graph,
            "candidate_graph": candidate_graph,
            "compressed_context_text": compressed_context_text,
            "raw_context_text": raw_context_text,
            "telemetry": telemetry,
            "tib_overlay": tib_overlay,
        }

    def _empty_result(
        self,
        *,
        beta: float,
        max_context_tokens: Optional[int],
        tib_enabled: bool,
        latency_ms: float,
    ) -> dict[str, Any]:
        return {
            "compressed_graph": {"nodes": [], "relationships": []},
            "candidate_graph": {"nodes": [], "relationships": []},
            "compressed_context_text": "",
            "raw_context_text": "",
            "telemetry": {
                "tib_enabled": tib_enabled,
                "beta": round(beta, 3),
                "max_context_tokens": max_context_tokens,
                "raw_node_count": 0,
                "kept_node_count": 0,
                "bridge_node_count": 0,
                "pruned_node_count": 0,
                "raw_edge_count": 0,
                "kept_edge_count": 0,
                "pruned_edge_count": 0,
                "raw_tokens": 0,
                "compressed_tokens": 0,
                "tokens_saved": 0,
                "token_reduction_pct": 0.0,
                "objective_score": 0.0,
                "mutual_information_score": 0.0,
                "connectivity_preserved": True,
                "anchor_reachability_pct": 100.0,
                "kept_components": 0,
                "compression_latency_ms": latency_ms,
                "kept_nodes": [],
                "pruned_nodes": [],
            },
            "tib_overlay": {
                "enabled": tib_enabled,
                "beta": round(beta, 3),
                "raw_node_count": 0,
                "kept_node_count": 0,
                "pruned_node_count": 0,
                "token_reduction_pct": 0.0,
                "kept_node_ids": [],
                "bridge_node_ids": [],
                "pruned_node_ids": [],
                "pruned_edge_ids": [],
                "node_scores": {},
            },
        }


# Global read-only solver instance
context_compressor = TopologicalInformationBottleneck()
