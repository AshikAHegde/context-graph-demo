"""
Regulator-Ready Audit Dossier PDF Generator for Context Graph Decisions.

Generates print-ready A4 compliance dossiers using ReportLab Platypus + vector
proof-graph fallback, supporting both persisted Neo4j decisions (including
Human Reviews, Overrides, and Real Outcomes) and live AI chat evaluations.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Optional
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .context_graph_client import context_graph_client
from .crypto_merkle import CRYPTO_DISCLAIMER
from .simulator import (
    _evaluate_checks,
    _extract_metrics_from_bundle,
    _normalize_verdict,
    format_inr,
    parse_policy_parameters,
)
from .vector_client import vector_client

# ============================================
# COLOR PALETTE & BANKING THEME
# ============================================

NAVY = colors.HexColor("#0F172A")
SLATE_DARK = colors.HexColor("#1E293B")
SLATE_TEXT = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
BG_LIGHT = colors.HexColor("#F8FAFC")
BG_ALT = colors.HexColor("#F1F5F9")
ACCENT_BLUE = colors.HexColor("#1D4ED8")

VERDICT_COLORS = {
    "APPROVED": (colors.HexColor("#15803D"), colors.HexColor("#DCFCE7")),
    "ESCALATED": (colors.HexColor("#B45309"), colors.HexColor("#FEF3C7")),
    "REJECTED": (colors.HexColor("#B91C1C"), colors.HexColor("#FEE2E2")),
}

CHECK_STATUS_LABELS = {
    "pass": ("Passed", colors.HexColor("#15803D"), colors.HexColor("#DCFCE7")),
    "warn": ("Warning / Review", colors.HexColor("#B45309"), colors.HexColor("#FEF3C7")),
    "fail": ("Violated", colors.HexColor("#B91C1C"), colors.HexColor("#FEE2E2")),
}

NODE_HEX = {
    "Decision": "#7C3AED",
    "Person": "#2563EB",
    "Organization": "#0D9488",
    "Account": "#059669",
    "Policy": "#D97706",
    "Transaction": "#EA580C",
    "Alert": "#DC2626",
}


def _esc(val: Any, fallback: str = "—") -> str:
    """Escape text safely for ReportLab Paragraph XML and WinAnsi Helvetica."""
    if val is None:
        return fallback
    text = str(val).strip().replace("₹", "INR ")
    if not text or text.lower() in ("none", "null", "undefined"):
        return fallback
    return escape(text)


def _fmt_ts(ts: Any) -> str:
    if not ts:
        return "—"
    raw = str(ts).strip()
    try:
        cleaned = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return raw[:32]


def _humanize_outcome(outcome: Optional[str]) -> str:
    mapping = {
        "loan_repaid": "Loan Repaid (Clean)",
        "loan_defaulted": "Loan Defaulted (Adverse)",
        "fraud_confirmed": "Fraud Confirmed (Adverse)",
        "false_positive": "False Positive (Clean)",
        "compliant": "Compliant / No Issue",
        "escalated_issue": "Escalated Issue",
    }
    if not outcome:
        return "Not Yet Recorded"
    return mapping.get(outcome.lower(), outcome.replace("_", " ").title())


def _humanize_action(action: Optional[str]) -> str:
    if not action:
        return "—"
    return str(action).replace("_", " ").title()


def _extract_plain_summary_fallback(
    decision: dict[str, Any],
    verdict: str,
    entity_label: str,
    metrics: dict[str, Any],
) -> str:
    """Produce clear plain-language explanation without banking jargon."""
    explicit = decision.get("plain_summary")
    raw_summary = str(decision.get("reasoning_summary") or "").strip()
    if not explicit and raw_summary and not raw_summary.endswith("..."):
        explicit = raw_summary
    reasoning = str(decision.get("reasoning") or "").strip()
    if reasoning and not explicit:
        # Check for an explicit 'In Simple Terms' section in LLM text
        m = re.search(
            r"(?:^|\n)#{0,4}\s*\*?\*?(?:in simple terms|simple summary|plain[- ]language summary)\*?\*?\s*:?\s*\n+([\s\S]+?)(?=\n#{1,4}\s|\Z)",
            reasoning,
            re.IGNORECASE,
        )
        if m:
            explicit = re.sub(r"\*+|`", "", m.group(1)).strip()

    if explicit and len(str(explicit).strip()) > 20:
        return re.sub(r"\*+|`", "", str(explicit).strip())

    category_clean = str(decision.get("category") or "financial review").replace("_", " ")
    risk_score = metrics.get("customer_risk_score")
    amount = metrics.get("requested_amount")
    parts = [
        f"This {category_clean} case involving {entity_label} resulted in a verdict of {verdict}."
    ]
    if amount and amount > 0:
        parts.append(f"The evaluated transaction/exposure amount was {format_inr(amount, prefix='INR ')}.")
    if risk_score is not None:
        parts.append(f"Customer risk profile scored {risk_score:.2f} (0.00 low to 1.00 high).")
    if decision.get("is_human_override") and decision.get("human_decision"):
        parts.append(
            f"A human reviewer ({decision.get('reviewed_by') or 'Compliance Officer'}) overrode the AI recommendation "
            f"to {_humanize_action(decision.get('human_decision'))}."
        )
    elif reasoning:
        clean_reason = re.sub(r"\*+|`|#{1,6}\s*", "", reasoning).strip()
        if len(clean_reason) > 260:
            clean_reason = clean_reason[:257].rsplit(" ", 1)[0] + "..."
        parts.append(clean_reason)
    return " ".join(parts)


# ============================================
# DOSSIER NORMALIZER (PERSISTED + LIVE CHAT)
# ============================================


def _summarize_tool_output(name: str, output: Any) -> str:
    """Create a concise audit-grade description of a chat tool output."""
    if output is None:
        return "Completed without structured output."
    if isinstance(output, dict):
        if output.get("error"):
            return f"Error encountered: {output['error']}"
        if "customers" in output:
            custs = output.get("customers") or []
            names = [c.get("name") for c in custs[:3] if isinstance(c, dict) and c.get("name")]
            return f"Matched {len(custs)} customer profile(s)" + (f" ({', '.join(names)})" if names else "") + "."
        if "precedents" in output:
            prs = output.get("precedents") or []
            return f"Retrieved {len(prs)} historical precedent(s) with semantic + structural context."
        if "similar_decisions" in output:
            sims = output.get("similar_decisions") or []
            return f"Identified {len(sims)} structurally/semantically similar past decision(s)."
        if "decisions" in output:
            decs = output.get("decisions") or []
            return f"Inspected {len(decs)} prior decision record(s) from Neo4j."
        if "matching_policies" in output or "policies" in output:
            pols = output.get("matching_policies") or output.get("policies") or []
            pnames = [p.get("name") for p in pols[:3] if isinstance(p, dict) and p.get("name")]
            return f"Loaded {len(pols)} governance policy rule(s)" + (f" ({', '.join(pnames)})" if pnames else "") + "."
        if "patterns" in output:
            pats = output.get("patterns") or []
            return f"Evaluated account fraud-ring similarity; {len(pats)} pattern alert(s) checked."
        if "what_if" in output:
            wi = output.get("what_if") or {}
            return f"Ran counterfactual check ({wi.get('flip_direction', 'evaluated')})."
        if "rows" in output:
            return f"Executed read-only graph query returning {len(output.get('rows') or [])} record(s)."
    elif isinstance(output, list):
        return f"Returned {len(output)} record(s) for verification."
    return "Inspected supporting graph evidence."


def build_audit_dossier_data(
    decision_id: Optional[str] = None,
    live_evaluation: Optional[dict[str, Any]] = None,
    graph_image_base64: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """
    Assemble canonical audit dossier data for either:
      1) A persisted Neo4j decision (`decision_id`)
      2) A live chat AI evaluation (`live_evaluation`) prior to/around persistence
    """
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()

    if decision_id:
        bundle = context_graph_client.get_decision_audit_bundle(decision_id)
        if not bundle:
            return None
        dec = bundle["decision"]
        about_entities = bundle.get("about_entities") or []
        owned_accounts = bundle.get("owned_accounts") or []
        alerts = bundle.get("alerts") or []
        transactions = bundle.get("transactions") or []
        applied_policies = bundle.get("applied_policies") or []
        category_policies = bundle.get("category_policies") or []
        exceptions = bundle.get("exceptions") or []
        causal_precedents = bundle.get("causal_precedents") or []
        made_by = bundle.get("made_by")
        graph_data = bundle.get("graph_data") or {"nodes": [], "relationships": []}
        tool_calls: list[dict[str, Any]] = (live_evaluation or {}).get("tool_calls") or []
        source_mode = "persisted_decision"
        # Allow live plain summary if newly evaluated in chat
        if live_evaluation and live_evaluation.get("plain_summary") and not dec.get("plain_summary"):
            dec["plain_summary"] = live_evaluation["plain_summary"]
    elif live_evaluation:
        source_mode = "live_ai_evaluation"
        live_ctx = context_graph_client.get_live_audit_context(
            customer_id=live_evaluation.get("customer_id"),
            account_id=live_evaluation.get("account_id"),
            policy_ids=live_evaluation.get("policy_ids"),
            precedent_ids=live_evaluation.get("precedent_ids"),
            category=live_evaluation.get("category"),
        )
        temp_id = (
            f"LIVE-{now_utc.strftime('%Y%m%d%H%M%S')}"
        )
        dec = {
            "id": temp_id,
            "decision_type": live_evaluation.get("ai_recommendation") or "escalation",
            "category": live_evaluation.get("category") or "general",
            "status": "pending_review",
            "confidence_score": live_evaluation.get("confidence_score") or 0.8,
            "reasoning": live_evaluation.get("reasoning") or "",
            "reasoning_summary": live_evaluation.get("reasoning_summary"),
            "plain_summary": live_evaluation.get("plain_summary"),
            "risk_factors": live_evaluation.get("risk_factors") or [],
            "decision_timestamp": now_iso,
            "ai_recommendation": live_evaluation.get("ai_recommendation"),
            "source_system": "Context Graph AI Assistant (Pre-Review Live Evaluation)",
        }
        about_entities = live_ctx.get("about_entities") or []
        if not about_entities and (live_evaluation.get("customer_name") or live_evaluation.get("customer_id")):
            about_entities = [
                {
                    "id": live_evaluation.get("customer_id") or "customer-eval",
                    "labels": ["Person"],
                    "properties": {
                        "name": live_evaluation.get("customer_name") or live_evaluation.get("customer_id"),
                    },
                }
            ]
        owned_accounts = live_ctx.get("owned_accounts") or []
        alerts = live_ctx.get("alerts") or []
        transactions = []
        all_pols = live_ctx.get("policies") or []
        applied_policies = [p for p in all_pols if p.get("is_applied")]
        category_policies = [p for p in all_pols if not p.get("is_applied")]
        exceptions = []
        causal_precedents = live_ctx.get("precedents") or []
        made_by = {"name": "Context Graph AI Agent", "role": "Automated Advisory"}
        graph_data = live_evaluation.get("graph_data") or {"nodes": [], "relationships": []}
        tool_calls = live_evaluation.get("tool_calls") or []
    else:
        return None

    # Primary Entity & Customer Summary
    entity_summaries: list[dict[str, str]] = []
    primary_entity_name = "Unspecified Entity"
    for ent in about_entities:
        props = ent.get("properties") or {}
        labels = ent.get("labels") or ["Entity"]
        ename = props.get("name") or props.get("account_number") or ent.get("id")
        if primary_entity_name == "Unspecified Entity" and ename:
            primary_entity_name = str(ename)
        detail_bits: list[str] = []
        if props.get("email"):
            detail_bits.append(str(props["email"]))
        if props.get("risk_score") is not None:
            detail_bits.append(f"Risk {float(props['risk_score']):.2f}")
        if props.get("account_number"):
            detail_bits.append(f"Acct {props['account_number']}")
        if props.get("balance") is not None:
            detail_bits.append(f"Balance {format_inr(float(props['balance']), prefix='INR ')}")
        if props.get("risk_tier"):
            detail_bits.append(f"Tier: {props['risk_tier']}")
        if props.get("sanctions_status"):
            detail_bits.append(f"Sanctions: {props['sanctions_status']}")
        entity_summaries.append(
            {
                "label": ", ".join(labels),
                "name": str(ename or "Entity"),
                "id": str(ent.get("id") or "—"),
                "details": " · ".join(detail_bits) if detail_bits else "Verified entity record",
            }
        )

    for acc in owned_accounts[:3]:
        props = acc.get("properties") or {}
        acc_id = str(acc.get("id") or "")
        if any(e["id"] == acc_id for e in entity_summaries):
            continue
        acc_name = props.get("account_number") or acc_id
        detail_bits = []
        if props.get("account_type"):
            detail_bits.append(str(props["account_type"]).title())
        if props.get("balance") is not None:
            detail_bits.append(f"Balance {format_inr(float(props['balance']), prefix='INR ')}")
        if props.get("risk_tier"):
            detail_bits.append(f"Risk Tier: {props['risk_tier']}")
        if props.get("status"):
            detail_bits.append(f"Status: {props['status']}")
        entity_summaries.append(
            {
                "label": "Account",
                "name": str(acc_name),
                "id": acc_id,
                "details": " · ".join(detail_bits) if detail_bits else "Linked customer account",
            }
        )

    # Verdict (prefer Human Review final decision when overridden/reviewed)
    verdict_raw = dec.get("human_decision") or dec.get("decision_type") or dec.get("status")
    verdict = _normalize_verdict(verdict_raw, dec.get("status"))
    ai_rec = _normalize_verdict(dec.get("ai_recommendation") or dec.get("decision_type"), dec.get("status"))

    # Deduplicate Policies & Evaluate Compliance Checks
    seen_pols: set[str] = set()
    candidate_policies: list[dict[str, Any]] = []
    for p in [*applied_policies, *category_policies]:
        pid = p.get("id")
        if pid and pid not in seen_pols:
            seen_pols.add(pid)
            candidate_policies.append(p)

    if not candidate_policies:
        candidate_policies = [
            {
                "id": "policy-default-governance",
                "name": f"{str(dec.get('category') or 'General').replace('_', ' ').title()} Governance Policy",
                "category": dec.get("category") or "general",
                "description": "Standard category risk and threshold review.",
                "is_applied": True,
            }
        ]

    metrics, metric_assumptions = _extract_metrics_from_bundle(
        decision=dec,
        about_entities=about_entities,
        owned_accounts=owned_accounts,
        alerts=alerts,
        transactions=transactions,
        exceptions_count=len(exceptions),
    )

    primary_params, _ = parse_policy_parameters(candidate_policies[0])
    _, computed_risk_index, _, rule_checks = _evaluate_checks(
        metrics,
        primary_params,
        candidate_policies[0].get("name") or "Primary Policy",
    )

    has_exception = bool(
        exceptions or str(dec.get("decision_type") or "").lower() == "exception" or metrics.get("has_exception_approval")
    )

    policies_table: list[dict[str, Any]] = []
    # Map each rule check and policy into clean compliance rows
    for chk in rule_checks:
        status_key = chk["status"]
        if status_key in ("warn", "fail") and has_exception and chk["rule_id"] != "exception_override":
            status_display = "Exception Applied"
            status_code = "exception"
        else:
            status_display = CHECK_STATUS_LABELS.get(status_key, ("Reviewed", MUTED, BG_LIGHT))[0]
            status_code = status_key
        policies_table.append(
            {
                "policy_name": f"{chk['policy_name']} — {chk['label']}",
                "condition": f"{chk['threshold_display']} (Observed: {chk['actual_display']})",
                "status": status_display,
                "status_code": status_code,
                "notes": chk["detail"],
            }
        )

    for extra_pol in candidate_policies[1:4]:
        ep, _ = parse_policy_parameters(extra_pol)
        thresh_txt = (
            f"Limit <= {format_inr(ep['monetary_threshold'], prefix='INR ')}"
            if ep.get("monetary_threshold")
            else f"Risk <= {ep.get('max_risk_score', 0.65):.2f}"
        )
        p_status = "Exception Applied" if has_exception else ("Passed" if verdict == "APPROVED" else "Reviewed")
        p_code = "exception" if has_exception else ("pass" if verdict == "APPROVED" else "warn")
        policies_table.append(
            {
                "policy_name": extra_pol.get("name") or "Category Policy",
                "condition": thresh_txt,
                "status": p_status,
                "status_code": p_code,
                "notes": str(extra_pol.get("description") or "Category governance policy evaluated.")[:140],
            }
        )

    # Historical Precedents Cited (combine direct causal/cited + hybrid vector fallback)
    precedents_rows: list[dict[str, Any]] = []
    seen_prec_ids: set[str] = {str(dec["id"])}

    for cp in causal_precedents:
        pid = str(cp.get("id") or "")
        if not pid or pid in seen_prec_ids:
            continue
        seen_prec_ids.add(pid)
        rel_kind = cp.get("relation_type") or "CITED_PRECEDENT"
        precedents_rows.append(
            {
                "id": pid,
                "category_verdict": f"{cp.get('category', '—')} / {_normalize_verdict(cp.get('decision_type'), cp.get('status'))}",
                "basis": f"Graph Link ({rel_kind})",
                "outcome": _humanize_outcome(cp.get("real_outcome")),
                "is_override": bool(cp.get("is_human_override")),
                "note": str(cp.get("reasoning_summary") or cp.get("reasoning") or "Cited during decision evaluation.")[:150],
            }
        )

    if decision_id and len(precedents_rows) < 4:
        try:
            sim_res = vector_client.find_similar_decisions_hybrid(
                decision_id=decision_id, limit=4
            )
            for s in sim_res:
                sid = str(s.get("id") or "")
                if not sid or sid in seen_prec_ids:
                    continue
                seen_prec_ids.add(sid)
                sem = s.get("semantic_score")
                struc = s.get("structural_score")
                comb = s.get("combined_score")
                basis_parts = []
                if comb is not None:
                    basis_parts.append(f"Hybrid {float(comb):.2f}")
                if sem is not None:
                    basis_parts.append(f"Sem {float(sem):.2f}")
                if struc is not None:
                    basis_parts.append(f"Graph {float(struc):.2f}")
                precedents_rows.append(
                    {
                        "id": sid,
                        "category_verdict": f"{s.get('category', '—')} / {_normalize_verdict(s.get('decision_type'), s.get('status'))}",
                        "basis": " · ".join(basis_parts) if basis_parts else "Vector + Structural Similarity",
                        "outcome": _humanize_outcome(s.get("real_outcome")),
                        "is_override": bool(s.get("is_human_override")),
                        "note": str(s.get("reasoning_summary") or s.get("reasoning") or "Comparable historical precedent.")[:150],
                    }
                )
        except Exception:
            pass

    # Key Reasons & Adverse Action Bullets
    key_reasons: list[str] = []
    for chk in rule_checks:
        if chk["status"] in ("fail", "warn"):
            key_reasons.append(f"[{chk['label']}] {chk['detail']}")
    if dec.get("risk_factors"):
        rfs = ", ".join(str(r).replace("_", " ") for r in (dec.get("risk_factors") or [])[:6])
        key_reasons.append(f"Identified risk indicators: {rfs}.")
    if any(p["outcome"] != "Not Yet Recorded" and ("Default" in p["outcome"] or "Fraud" in p["outcome"]) for p in precedents_rows):
        key_reasons.append(
            "Adverse historical precedent warning: one or more comparable past cases resulted in default or confirmed fraud."
        )
    if dec.get("is_human_override"):
        key_reasons.append(
            f"Human Override recorded by {dec.get('reviewed_by') or 'Reviewer'}: changed AI recommendation "
            f"({ai_rec}) to {_normalize_verdict(dec.get('human_decision'))}. Rationale: {dec.get('review_rationale') or 'Reviewer discretion'}."
        )
    if not key_reasons:
        for chk in rule_checks[:3]:
            key_reasons.append(f"[{chk['label']}] {chk['detail']}")

    # Chronological AI Reasoning Trace
    trace_steps: list[dict[str, str]] = []
    if tool_calls:
        if live_evaluation and live_evaluation.get("user_prompt"):
            trace_steps.append(
                {
                    "step": "1",
                    "action": "Case Evaluation Initiated",
                    "evidence": f"Query: {str(live_evaluation['user_prompt'])[:120]}",
                    "finding": f"Initiated context-graph investigation in '{dec.get('category')}' domain.",
                }
            )
        offset = len(trace_steps) + 1
        for idx, tc in enumerate(tool_calls[:12]):
            t_name = tc.get("name") or "tool_call"
            t_in = tc.get("input") or {}
            t_out = tc.get("output")
            in_summary = ", ".join(f"{k}={str(v)[:32]}" for k, v in list(t_in.items())[:3]) or "—"
            trace_steps.append(
                {
                    "step": str(idx + offset),
                    "action": f"Tool: {t_name}",
                    "evidence": in_summary,
                    "finding": _summarize_tool_output(t_name, t_out),
                }
            )
        trace_steps.append(
            {
                "step": str(len(trace_steps) + 1),
                "action": "AI Recommendation Synthesized",
                "evidence": f"Policies checked: {len(policies_table)} · Precedents cited: {len(precedents_rows)}",
                "finding": f"Recommended {ai_rec} (confidence {float(dec.get('confidence_score') or 0.8):.0%}).",
            }
        )
    else:
        trace_steps.append(
            {
                "step": "1",
                "action": "Entity & Account Verification",
                "evidence": f"{len(entity_summaries)} linked entity/account node(s) ({primary_entity_name})",
                "finding": (
                    f"Baseline customer risk score {metrics['customer_risk_score']:.2f}; "
                    f"{metrics['open_alerts_count']} unresolved alert(s); "
                    f"exposure {format_inr(metrics['requested_amount'], prefix='INR ')}."
                ),
            }
        )
        trace_steps.append(
            {
                "step": "2",
                "action": "Compliance & Policy Evaluation",
                "evidence": ", ".join(p.get("name", "Policy") for p in candidate_policies[:3]),
                "finding": (
                    f"Evaluated {len(policies_table)} rule check(s): "
                    f"{sum(1 for r in policies_table if r['status_code'] == 'pass')} passed, "
                    f"{sum(1 for r in policies_table if r['status_code'] in ('warn', 'fail'))} flagged/violated."
                ),
            }
        )
        trace_steps.append(
            {
                "step": "3",
                "action": "Precedent & Causal Cross-Check",
                "evidence": f"{len(precedents_rows)} cited/similar historical decision(s)",
                "finding": (
                    precedents_rows[0]["note"]
                    if precedents_rows
                    else "No direct causal precedents stored; evaluated against policy baselines."
                ),
            }
        )
        trace_steps.append(
            {
                "step": "4",
                "action": "Automated Decision Recorded",
                "evidence": f"Timestamp {_fmt_ts(dec.get('decision_timestamp'))}",
                "finding": f"Verdict {_normalize_verdict(dec.get('decision_type'), dec.get('status'))} with confidence {float(dec.get('confidence_score') or 0.8):.0%}.",
            }
        )

    if dec.get("reviewed_by") or dec.get("human_decision"):
        trace_steps.append(
            {
                "step": str(len(trace_steps) + 1),
                "action": "Human-in-the-Loop Governance Review",
                "evidence": f"{dec.get('reviewed_by') or 'Reviewer'} ({dec.get('reviewer_role') or 'Compliance'}) · {_fmt_ts(dec.get('reviewed_at'))}",
                "finding": (
                    f"Human decided {_normalize_verdict(dec.get('human_decision'))}"
                    + (" [HUMAN OVERRIDE]" if dec.get("is_human_override") else " [CONFIRMED AI]")
                    + (f" — {dec.get('review_rationale')}" if dec.get("review_rationale") else "")
                ),
            }
        )

    if dec.get("real_outcome"):
        trace_steps.append(
            {
                "step": str(len(trace_steps) + 1),
                "action": "Verified Real-World Outcome",
                "evidence": f"Recorded {_fmt_ts(dec.get('outcome_recorded_at'))}",
                "finding": f"Outcome: {_humanize_outcome(dec.get('real_outcome'))}"
                + (f" — {dec.get('outcome_notes')}" if dec.get("outcome_notes") else ""),
            }
        )

    plain_summary = _extract_plain_summary_fallback(dec, verdict, primary_entity_name, metrics)

    seal_info = {
        "has_seal": bool(dec.get("root_hash")),
        "seal_status": dec.get("seal_status") or ("unsealed" if not dec.get("root_hash") else "live-sealed"),
        "root_hash": dec.get("root_hash") or "—",
        "context_merkle_root": dec.get("context_merkle_root") or "—",
        "policy_hash": dec.get("policy_hash") or "—",
        "llm_version": dec.get("llm_version") or "—",
        "prompt_hash": dec.get("prompt_hash") or "—",
        "signature": dec.get("signature") or "—",
        "signer_key_id": dec.get("signer_key_id") or "—",
        "disclaimer": CRYPTO_DISCLAIMER,
        "verified": None,
    }
    if source_mode != "live_evaluation" and dec.get("id") and dec.get("root_hash"):
        try:
            ver = context_graph_client.verify_decision_integrity(str(dec["id"]))
            if ver is not None:
                seal_info["verified"] = bool(ver.get("verified"))
        except Exception:
            seal_info["verified"] = None

    dossier = {
        "source_mode": source_mode,
        "cryptographic_seal": seal_info,
        "generated_at": now_iso,
        "generated_display": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "decision_id": str(dec["id"]),
        "category": str(dec.get("category") or "general").replace("_", " ").title(),
        "verdict": verdict,
        "ai_recommendation": ai_rec,
        "confidence_score": float(dec.get("confidence_score") or 0.8),
        "risk_index": float(computed_risk_index),
        "decision_timestamp": _fmt_ts(dec.get("decision_timestamp")),
        "primary_entity_name": primary_entity_name,
        "entities": entity_summaries,
        "made_by": made_by,
        "human_review": {
            "has_review": bool(dec.get("reviewed_by") or dec.get("human_decision") or dec.get("is_human_override")),
            "human_decision": _normalize_verdict(dec.get("human_decision")) if dec.get("human_decision") else None,
            "is_human_override": bool(dec.get("is_human_override")),
            "reviewed_by": dec.get("reviewed_by"),
            "reviewer_role": dec.get("reviewer_role"),
            "review_rationale": dec.get("review_rationale"),
            "reviewed_at": _fmt_ts(dec.get("reviewed_at")),
        },
        "real_outcome": {
            "has_outcome": bool(dec.get("real_outcome")),
            "outcome": _humanize_outcome(dec.get("real_outcome")) if dec.get("real_outcome") else None,
            "outcome_notes": dec.get("outcome_notes"),
            "recorded_at": _fmt_ts(dec.get("outcome_recorded_at")),
        },
        "plain_summary": plain_summary,
        "full_reasoning": str(dec.get("reasoning") or "").strip(),
        "key_reasons": key_reasons[:7],
        "policies": policies_table,
        "precedents": precedents_rows[:8],
        "trace_steps": trace_steps,
        "assumptions": metric_assumptions,
        "graph_data": graph_data,
        "graph_image_base64": graph_image_base64,
    }

    # Deterministic SHA-256 tamper-evident fingerprint over canonical dossier payload
    canonical_core = {
        "decision_id": dossier["decision_id"],
        "decision_timestamp": dossier["decision_timestamp"],
        "category": dossier["category"],
        "verdict": dossier["verdict"],
        "ai_recommendation": dossier["ai_recommendation"],
        "confidence_score": dossier["confidence_score"],
        "entities": [{"id": e["id"], "name": e["name"]} for e in entity_summaries],
        "human_review": dossier["human_review"],
        "real_outcome": dossier["real_outcome"],
        "policies": [
            {"policy_name": p["policy_name"], "status": p["status"]}
            for p in policies_table
        ],
        "precedents": [p["id"] for p in precedents_rows],
        "trace_steps": trace_steps,
    }
    canonical_json = json.dumps(canonical_core, sort_keys=True, ensure_ascii=False)
    sha256_hex = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    dossier["sha256"] = sha256_hex
    dossier["report_id"] = f"AUD-{now_utc.strftime('%Y%m%d')}-{sha256_hex[:8].upper()}"

    return dossier


# ============================================
# VISUAL PROOF GRAPH RENDERERS
# ============================================


def _decode_canvas_png(raw_b64: Optional[str]) -> Optional[io.BytesIO]:
    """Safely decode a base64 canvas PNG snapshot and validate dimensions."""
    if not raw_b64 or not isinstance(raw_b64, str):
        return None
    try:
        payload = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
        raw_bytes = base64.b64decode(payload, validate=False)
        if len(raw_bytes) < 200:
            return None
        img = PILImage.open(io.BytesIO(raw_bytes))
        if img.width < 80 or img.height < 80:
            return None
        if img.mode in ("RGBA", "LA", "P"):
            bg = PILImage.new("RGB", img.size, (11, 17, 27))
            rgba = img.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[3])
            img = bg
        else:
            img = img.convert("RGB")
        out = io.BytesIO()
        img.save(out, format="PNG")
        out.seek(0)
        return out
    except Exception:
        return None


def _build_vector_proof_graph(
    decision_id: str,
    primary_entity_name: str,
    graph_data: dict[str, Any],
    width: float = 495.0,
    height: float = 225.0,
) -> Drawing:
    """
    Build a crisp vector subgraph diagram using ReportLab shapes as a structured
    print-ready fallback (or direct API export diagram).
    """
    d = Drawing(width, height)
    # Card frame
    d.add(
        Rect(
            0,
            0,
            width,
            height,
            rx=6,
            ry=6,
            fillColor=colors.HexColor("#F8FAFC"),
            strokeColor=colors.HexColor("#CBD5E1"),
            strokeWidth=1,
        )
    )

    nodes = list((graph_data or {}).get("nodes") or [])
    rels = list((graph_data or {}).get("relationships") or [])

    if not nodes:
        nodes = [
            {
                "id": decision_id,
                "labels": ["Decision"],
                "properties": {"decision_type": "Decision Record"},
            },
            {
                "id": "primary-entity",
                "labels": ["Person"],
                "properties": {"name": primary_entity_name},
            },
        ]
        rels = [
            {
                "id": "rel-about",
                "type": "ABOUT",
                "startNodeId": decision_id,
                "endNodeId": "primary-entity",
            }
        ]

    # Pick central node (Decision node) and up to 10 satellite nodes
    center_node = next(
        (n for n in nodes if str(n.get("id")) == str(decision_id)),
        next((n for n in nodes if "Decision" in (n.get("labels") or [])), nodes[0]),
    )
    center_id = str(center_node["id"])
    satellites = [n for n in nodes if str(n.get("id")) != center_id][:10]

    cx, cy = width / 2.0, height / 2.0 + 10.0
    rx, ry = width * 0.34, height * 0.31

    coords: dict[str, tuple[float, float]] = {center_id: (cx, cy)}
    count = len(satellites)
    for idx, sat in enumerate(satellites):
        angle = (2 * math.pi * idx / max(count, 1)) - (math.pi / 2.0)
        sx = cx + rx * math.cos(angle)
        sy = cy + ry * math.sin(angle)
        coords[str(sat["id"])] = (sx, sy)

    # Draw edges first
    drawn_edges = 0
    for rel in rels:
        s_id = str(rel.get("startNodeId") or "")
        e_id = str(rel.get("endNodeId") or "")
        if s_id in coords and e_id in coords and s_id != e_id:
            x1, y1 = coords[s_id]
            x2, y2 = coords[e_id]
            d.add(
                Line(
                    x1,
                    y1,
                    x2,
                    y2,
                    strokeColor=colors.HexColor("#94A3B8"),
                    strokeWidth=1.1,
                )
            )
            mx = x1 + 0.62 * (x2 - x1)
            my = y1 + 0.62 * (y2 - y1)
            rel_label = str(rel.get("type") or "")[:16]
            if rel_label and drawn_edges < 12:
                d.add(
                    String(
                        mx,
                        my + 3,
                        rel_label,
                        fontName="Helvetica",
                        fontSize=6.2,
                        fillColor=colors.HexColor("#475569"),
                        textAnchor="middle",
                    )
                )
            drawn_edges += 1

    # Helper to extract clean label
    def _caption(n: dict[str, Any]) -> str:
        props = n.get("properties") or {}
        lbl = (n.get("labels") or ["Node"])[0]
        raw = (
            props.get("name")
            or props.get("account_number")
            or props.get("decision_type")
            or lbl
        )
        txt = str(raw).replace("_", " ").strip()
        return (txt[:18] + "...") if len(txt) > 21 else txt

    # Draw satellite nodes
    for sat in satellites:
        sid = str(sat["id"])
        sx, sy = coords[sid]
        lbl = (sat.get("labels") or ["Node"])[0]
        fill_hex = NODE_HEX.get(lbl, "#64748B")
        d.add(
            Circle(
                sx,
                sy,
                11,
                fillColor=colors.HexColor(fill_hex),
                strokeColor=colors.white,
                strokeWidth=1.5,
            )
        )
        d.add(
            String(
                sx,
                sy - 2.2,
                lbl[:3].upper(),
                fontName="Helvetica-Bold",
                fontSize=5.8,
                fillColor=colors.white,
                textAnchor="middle",
            )
        )
        label_y = sy - 19 if sy <= cy else sy + 14
        d.add(
            String(
                sx,
                label_y,
                _caption(sat),
                fontName="Helvetica-Bold",
                fontSize=7,
                fillColor=colors.HexColor("#0F172A"),
                textAnchor="middle",
            )
        )

    # Draw focal Decision node on top
    d.add(
        Circle(
            cx,
            cy,
            16,
            fillColor=colors.HexColor("#7C3AED"),
            strokeColor=colors.HexColor("#DDD6FE"),
            strokeWidth=2.5,
        )
    )
    d.add(
        String(
            cx,
            cy - 2.5,
            "DEC",
            fontName="Helvetica-Bold",
            fontSize=7,
            fillColor=colors.white,
            textAnchor="middle",
        )
    )
    d.add(
        Rect(
            cx - 46,
            cy - 28,
            92,
            11,
            rx=3,
            ry=3,
            fillColor=colors.HexColor("#F8FAFC"),
            strokeWidth=0,
        )
    )
    d.add(
        String(
            cx,
            cy - 25,
            f"Decision: {_caption(center_node)}",
            fontName="Helvetica-Bold",
            fontSize=7.5,
            fillColor=colors.HexColor("#4C1D95"),
            textAnchor="middle",
        )
    )

    # Bottom Legend Strip
    legend_items = [
        ("Decision", "#7C3AED"),
        ("Person", "#2563EB"),
        ("Organization", "#0D9488"),
        ("Account", "#059669"),
        ("Policy", "#D97706"),
    ]
    lx = 16.0
    for lname, lhex in legend_items:
        d.add(Circle(lx, 12, 4, fillColor=colors.HexColor(lhex), strokeWidth=0))
        d.add(
            String(
                lx + 8,
                9.5,
                lname,
                fontName="Helvetica",
                fontSize=6.8,
                fillColor=colors.HexColor("#475569"),
                textAnchor="start",
            )
        )
        lx += 78.0

    d.add(
        String(
            width - 12,
            9.5,
            f"{len(nodes)} nodes · {len(rels)} edges (Neo4j Evidence Subgraph)",
            fontName="Helvetica",
            fontSize=6.5,
            fillColor=colors.HexColor("#64748B"),
            textAnchor="end",
        )
    )
    return d


# ============================================
# NUMBERED AUDIT CANVAS (REPEATING FOOTER)
# ============================================


class AuditIntegrityCanvas(canvas.Canvas):
    """Two-pass canvas rendering repeating regulatory footer, SHA-256 hash, and Page X of Y."""

    def __init__(self, *args, sha256_hash: str = "", report_id: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._sha256_hash = sha256_hash
        self._report_id = report_id

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int):
        page_w, page_h = A4
        margin = 0.55 * inch

        # Header rule on continuation pages (page 2+)
        if self._pageNumber > 1:
            self.saveState()
            self.setStrokeColor(BORDER)
            self.setLineWidth(0.6)
            self.line(margin, page_h - 0.42 * inch, page_w - margin, page_h - 0.42 * inch)
            self.setFont("Helvetica-Bold", 7.5)
            self.setFillColor(MUTED)
            self.drawString(margin, page_h - 0.35 * inch, "CONTEXT GRAPH COMPLIANCE AUDIT DOSSIER")
            self.setFont("Helvetica", 7.5)
            self.drawRightString(page_w - margin, page_h - 0.35 * inch, f"Report {self._report_id}")
            self.restoreState()

        # Footer integrity bar on every page
        self.saveState()
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.75)
        self.line(margin, 0.58 * inch, page_w - margin, 0.58 * inch)

        self.setFont("Helvetica-Bold", 7.2)
        self.setFillColor(SLATE_TEXT)
        self.drawString(
            margin,
            0.44 * inch,
            "AI-Assisted Decision Record · Regulator-Ready Explainability & Governance Audit Dossier",
        )
        self.setFont("Helvetica", 7.2)
        self.setFillColor(MUTED)
        self.drawRightString(
            page_w - margin,
            0.44 * inch,
            f"Page {self._pageNumber} of {page_count}",
        )
        self.setFont("Courier", 6.6)
        self.setFillColor(MUTED)
        self.drawString(margin, 0.31 * inch, f"SHA-256: {self._sha256_hash}")
        self.restoreState()


# ============================================
# PDF DOCUMENT RENDERER
# ============================================


def render_audit_pdf(dossier: dict[str, Any]) -> bytes:
    """Render structured audit dossier dict into print-ready A4 PDF bytes."""
    buf = io.BytesIO()
    margin = 0.55 * inch
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=0.52 * inch,
        bottomMargin=0.72 * inch,
        title=f"Audit Dossier {dossier['decision_id']}",
        author="Context Graph Decision Intelligence",
    )
    content_width = A4[0] - 2 * margin

    base_styles = getSampleStyleSheet()
    s_section = ParagraphStyle(
        "SectionHdr",
        parent=base_styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=10.5,
        textColor=NAVY,
        spaceBefore=8,
        spaceAfter=4,
    )
    s_body = ParagraphStyle(
        "AuditBody",
        parent=base_styles["Normal"],
        fontName="Helvetica",
        fontSize=8.7,
        leading=12.5,
        textColor=SLATE_TEXT,
    )
    s_small = ParagraphStyle(
        "AuditSmall",
        parent=base_styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=MUTED,
    )
    s_th = ParagraphStyle(
        "TblHdr",
        parent=base_styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.0,
        leading=10.0,
        textColor=colors.white,
    )
    s_cell = ParagraphStyle(
        "TblCell",
        parent=base_styles["Normal"],
        fontName="Helvetica",
        fontSize=7.8,
        leading=10.5,
        textColor=SLATE_TEXT,
    )
    s_cell_bold = ParagraphStyle(
        "TblCellBold",
        parent=s_cell,
        fontName="Helvetica-Bold",
        textColor=NAVY,
    )

    story: list[Any] = []

    # ----------------------------------------
    # 1. HEADER & DECISION SUMMARY BANNER
    # ----------------------------------------
    verdict = dossier["verdict"]
    v_fg, v_bg = VERDICT_COLORS.get(verdict, (SLATE_DARK, BG_ALT))

    banner_tbl = Table(
        [
            [
                Paragraph(
                    "<font color='#94A3B8' size='7.5'><b>CONTEXT GRAPH COMPLIANCE DOSSIER</b></font><br/>"
                    "<font color='#FFFFFF' size='14'><b>Regulatory Decision Audit Report</b></font>",
                    s_body,
                ),
                Paragraph(
                    f"<font color='#CBD5E1' size='7.5'>Report ID: <b>{_esc(dossier['report_id'])}</b></font><br/>"
                    f"<font color='#CBD5E1' size='7.5'>Generated: {_esc(dossier['generated_display'])}</font>",
                    ParagraphStyle("BannerRight", parent=s_body, alignment=TA_RIGHT),
                ),
            ]
        ],
        colWidths=[content_width * 0.62, content_width * 0.38],
    )
    banner_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 11),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(banner_tbl)
    story.append(Spacer(1, 8))

    # Decision Metadata Grid + Verdict Pill
    verdict_pill = Table(
        [
            [
                Paragraph(
                    f"<b>FINAL VERDICT</b><br/><font size='11'><b>{_esc(verdict)}</b></font>",
                    ParagraphStyle("VP", parent=s_body, textColor=v_fg, alignment=TA_CENTER, leading=14),
                )
            ]
        ],
        colWidths=[content_width * 0.25],
    )
    verdict_pill.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), v_bg),
                ("BOX", (0, 0), (-1, -1), 1.0, v_fg),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )

    summary_rows = [
        [
            Paragraph("<b>Decision ID:</b>", s_cell_bold),
            Paragraph(_esc(dossier["decision_id"]), s_cell),
            Paragraph("<b>Domain Category:</b>", s_cell_bold),
            Paragraph(_esc(dossier["category"]), s_cell),
        ],
        [
            Paragraph("<b>Primary Entity:</b>", s_cell_bold),
            Paragraph(_esc(dossier["primary_entity_name"]), s_cell),
            Paragraph("<b>Decision Date:</b>", s_cell_bold),
            Paragraph(_esc(dossier["decision_timestamp"]), s_cell),
        ],
        [
            Paragraph("<b>AI Recommendation:</b>", s_cell_bold),
            Paragraph(_esc(dossier["ai_recommendation"]), s_cell),
            Paragraph("<b>Confidence / Risk:</b>", s_cell_bold),
            Paragraph(
                f"{dossier['confidence_score']:.0%} Confidence · Risk Index {dossier['risk_index']:.2f}",
                s_cell,
            ),
        ],
    ]
    meta_left = Table(
        summary_rows,
        colWidths=[
            content_width * 0.16,
            content_width * 0.21,
            content_width * 0.16,
            content_width * 0.19,
        ],
    )
    meta_left.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )

    hero_box = Table(
        [[meta_left, verdict_pill]],
        colWidths=[content_width * 0.73, content_width * 0.27],
    )
    hero_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(hero_box)

    # Connected Entities Strip (if >1 or details exist)
    if dossier["entities"]:
        ent_lines = "<br/>".join(
            f"<b>{_esc(e['label'])}</b>: {_esc(e['name'])} ({_esc(e['details'])})"
            for e in dossier["entities"][:4]
        )
        story.append(Spacer(1, 5))
        ent_tbl = Table([[Paragraph(ent_lines, s_cell)]], colWidths=[content_width])
        ent_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                    ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(ent_tbl)

    # Human Review & Real-World Outcome Panel (rendered cleanly when present)
    hr = dossier["human_review"]
    ro = dossier["real_outcome"]
    if hr["has_review"] or ro["has_outcome"]:
        story.append(Spacer(1, 6))
        gov_rows: list[list[Any]] = []
        if hr["has_review"]:
            override_tag = (
                "<font color='#C2410C'><b>[HUMAN OVERRIDE OF AI]</b></font>"
                if hr["is_human_override"]
                else "<font color='#15803D'><b>[CONFIRMED AI]</b></font>"
            )
            gov_rows.append(
                [
                    Paragraph("<b>Human Review:</b>", s_cell_bold),
                    Paragraph(
                        f"Decision: <b>{_esc(hr['human_decision'])}</b> {override_tag}<br/>"
                        f"Reviewer: {_esc(hr['reviewed_by'])} ({_esc(hr['reviewer_role'])}) · {_esc(hr['reviewed_at'])}<br/>"
                        f"Rationale: {_esc(hr['review_rationale'])}",
                        s_cell,
                    ),
                ]
            )
        if ro["has_outcome"]:
            gov_rows.append(
                [
                    Paragraph("<b>Real-World Outcome:</b>", s_cell_bold),
                    Paragraph(
                        f"<b>{_esc(ro['outcome'])}</b> (Recorded {_esc(ro['recorded_at'])})"
                        + (f"<br/>Notes: {_esc(ro['outcome_notes'])}" if ro["outcome_notes"] else ""),
                        s_cell,
                    ),
                ]
            )
        gov_tbl = Table(gov_rows, colWidths=[content_width * 0.22, content_width * 0.78])
        gov_bg = colors.HexColor("#FFF7ED") if hr.get("is_human_override") else colors.HexColor("#EFF6FF")
        gov_border = colors.HexColor("#F97316") if hr.get("is_human_override") else ACCENT_BLUE
        gov_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), gov_bg),
                    ("BOX", (0, 0), (-1, -1), 0.75, gov_border),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, gov_border),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(gov_tbl)

    # ----------------------------------------
    # 2. KEY REASONS & ADVERSE ACTION SUMMARY
    # ----------------------------------------
    bullets_html = "<br/>".join(f"• {_esc(r)}" for r in dossier["key_reasons"])
    reason_card = Table(
        [
            [
                Paragraph(
                    f"<b>In Simple Terms:</b> {_esc(dossier['plain_summary'])}",
                    s_body,
                )
            ],
            [
                Paragraph(
                    f"<b>Key Explanatory & Adverse-Action Factors:</b><br/>{bullets_html}",
                    s_cell,
                )
            ],
        ],
        colWidths=[content_width],
    )
    reason_card.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BG_LIGHT),
                ("BACKGROUND", (0, 1), (-1, 1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                Paragraph("1. Key Reasons & Explainability Summary", s_section),
                reason_card,
            ]
        )
    )

    # ----------------------------------------
    # 3. VISUAL PROOF GRAPH SNAPSHOT
    # ----------------------------------------
    png_stream = _decode_canvas_png(dossier.get("graph_image_base64"))
    if png_stream is not None:
        img_reader = ImageReader(png_stream)
        iw, ih = img_reader.getSize()
        max_w = content_width - 12
        max_h = 225.0
        scale = min(max_w / max(iw, 1), max_h / max(ih, 1))
        graph_flowable: Any = RLImage(png_stream, width=iw * scale, height=ih * scale)
        cap_text = "Captured live Context Graph proof snapshot centered on inspected entities and policies."
    else:
        graph_flowable = _build_vector_proof_graph(
            decision_id=dossier["decision_id"],
            primary_entity_name=dossier["primary_entity_name"],
            graph_data=dossier.get("graph_data") or {},
            width=content_width,
            height=215.0,
        )
        cap_text = "High-contrast evidence subgraph rendered directly from Neo4j relationships."

    graph_frame = Table(
        [
            [graph_flowable],
            [Paragraph(f"<i>{_esc(cap_text)}</i>", ParagraphStyle("GC", parent=s_small, alignment=TA_CENTER))],
        ],
        colWidths=[content_width],
    )
    graph_frame.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT if png_stream else colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(
        KeepTogether(
            [
                Paragraph("2. Visual Proof Graph Snapshot", s_section),
                graph_frame,
            ]
        )
    )

    # ----------------------------------------
    # 4. POLICIES & COMPLIANCE RULES EVALUATED
    # ----------------------------------------
    pol_rows: list[list[Any]] = [
        [
            Paragraph("Policy / Compliance Rule", s_th),
            Paragraph("Threshold & Observed", s_th),
            Paragraph("Status", s_th),
            Paragraph("Evaluation Notes", s_th),
        ]
    ]
    for pr in dossier["policies"]:
        st_code = pr["status_code"]
        if st_code == "exception":
            st_fg, st_bg = colors.HexColor("#1D4ED8"), colors.HexColor("#DBEAFE")
        else:
            _, st_fg, st_bg = CHECK_STATUS_LABELS.get(st_code, ("Reviewed", SLATE_TEXT, BG_ALT))
        pol_rows.append(
            [
                Paragraph(_esc(pr["policy_name"]), s_cell_bold),
                Paragraph(_esc(pr["condition"]), s_cell),
                Paragraph(
                    f"<b><font color='#{st_fg.hexval()[2:]}'>{_esc(pr['status'])}</font></b>",
                    ParagraphStyle("PS", parent=s_cell, alignment=TA_CENTER),
                ),
                Paragraph(_esc(pr["notes"]), s_cell),
            ]
        )

    pol_tbl = Table(
        pol_rows,
        colWidths=[
            content_width * 0.27,
            content_width * 0.25,
            content_width * 0.14,
            content_width * 0.34,
        ],
        repeatRows=1,
    )
    pol_style = [
        ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("NOSPLIT", (0, 0), (-1, -1)),
    ]
    # Remove single-table NOSPLIT if many rows so multi-row tables break cleanly per row
    pol_style[-1] = ("NOSPLIT", (0, 0), (-1, 1))
    pol_tbl.setStyle(TableStyle(pol_style))

    story.append(Paragraph("3. Policies & Compliance Rules Evaluated", s_section))
    story.append(pol_tbl)

    # ----------------------------------------
    # 5. HISTORICAL PRECEDENTS CITED
    # ----------------------------------------
    story.append(Paragraph("4. Historical Precedents Cited", s_section))
    if dossier["precedents"]:
        prec_rows: list[list[Any]] = [
            [
                Paragraph("Case ID", s_th),
                Paragraph("Category / Verdict", s_th),
                Paragraph("Similarity Basis", s_th),
                Paragraph("Real Outcome", s_th),
                Paragraph("Influence / Context", s_th),
            ]
        ]
        for pc in dossier["precedents"]:
            out_txt = pc["outcome"]
            if pc.get("is_override"):
                out_txt += " (Override)"
            prec_rows.append(
                [
                    Paragraph(_esc(pc["id"][:14] + ("..." if len(pc["id"]) > 14 else "")), s_cell_bold),
                    Paragraph(_esc(pc["category_verdict"]), s_cell),
                    Paragraph(_esc(pc["basis"]), s_cell),
                    Paragraph(_esc(out_txt), s_cell),
                    Paragraph(_esc(pc["note"]), s_cell),
                ]
            )
        prec_tbl = Table(
            prec_rows,
            colWidths=[
                content_width * 0.14,
                content_width * 0.18,
                content_width * 0.19,
                content_width * 0.17,
                content_width * 0.32,
            ],
            repeatRows=1,
        )
        prec_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(prec_tbl)
    else:
        story.append(
            Paragraph(
                "No historical precedent cases were linked or matched closely to this case record.",
                s_small,
            )
        )

    # ----------------------------------------
    # 6. CHRONOLOGICAL AI REASONING TRACE
    # ----------------------------------------
    story.append(Paragraph("5. Chronological AI Reasoning & Audit Trace", s_section))
    trace_rows: list[list[Any]] = [
        [
            Paragraph("#", s_th),
            Paragraph("Verification Step", s_th),
            Paragraph("Evidence Inspected", s_th),
            Paragraph("Finding & Rationale", s_th),
        ]
    ]
    for st in dossier["trace_steps"]:
        trace_rows.append(
            [
                Paragraph(_esc(st["step"]), ParagraphStyle("SN", parent=s_cell_bold, alignment=TA_CENTER)),
                Paragraph(_esc(st["action"]), s_cell_bold),
                Paragraph(_esc(st["evidence"]), s_cell),
                Paragraph(_esc(st["finding"]), s_cell),
            ]
        )

    trace_tbl = Table(
        trace_rows,
        colWidths=[
            content_width * 0.06,
            content_width * 0.24,
            content_width * 0.28,
            content_width * 0.42,
        ],
        repeatRows=1,
    )
    trace_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_DARK),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(trace_tbl)

    if dossier["assumptions"]:
        story.append(Spacer(1, 6))
        story.append(
            Paragraph(
                "<b>Data Provenance Notes:</b> "
                + _esc(" ".join(dossier["assumptions"][:3])),
                s_small,
            )
        )

    seal = dossier.get("cryptographic_seal") or {}
    story.append(Spacer(1, 8))
    story.append(Paragraph("6. Cryptographic Merkle-DAG Non-Repudiation Seal", s_section))
    seal_status_text = (
        f"{str(seal.get('seal_status', 'unsealed')).upper()} · "
        + (
            "VERIFIED"
            if seal.get("verified") is True
            else ("FAILED" if seal.get("verified") is False else "NOT VERIFIED")
        )
        + f" ({seal.get('disclaimer', CRYPTO_DISCLAIMER)})"
    )
    seal_rows = [
        [Paragraph("Seal Status", s_cell_bold), Paragraph(_esc(seal_status_text), s_cell)],
        [Paragraph("H_node (Root Hash)", s_cell_bold), Paragraph(_esc(seal.get("root_hash")), s_cell)],
        [Paragraph("MerkleRoot(G_context)", s_cell_bold), Paragraph(_esc(seal.get("context_merkle_root")), s_cell)],
        [Paragraph("PolicyHash / LLMVersion", s_cell_bold), Paragraph(_esc(f"{seal.get('policy_hash')} | {seal.get('llm_version')}"), s_cell)],
        [Paragraph("Ed25519 Key / Sig", s_cell_bold), Paragraph(_esc(f"{seal.get('signer_key_id')} | {str(seal.get('signature', ''))[:48]}..."), s_cell)],
    ]
    seal_tbl = Table(seal_rows, colWidths=[content_width * 0.28, content_width * 0.72])
    seal_tbl.setStyle(
        TableStyle(
            [
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, BG_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(seal_tbl)

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: AuditIntegrityCanvas(
            *args,
            sha256_hash=dossier["sha256"],
            report_id=dossier["report_id"],
            **kwargs,
        ),
    )
    return buf.getvalue()
