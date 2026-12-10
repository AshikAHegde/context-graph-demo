"""
Read-Only Shadow Simulator Engine for Case-Level "What-If" Testing
and System-Wide Policy Impact Backtesting.

Strict Read-Only Guarantee:
This module NEVER mutates Neo4j nodes, relationships, or vector embeddings.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from .config import config
from .context_graph_client import context_graph_client
from .llm_fallback import llm_client

SEVERE_RISK_FACTORS = {
    "sanctions_hit",
    "confirmed_fraud",
    "fraud_pattern",
    "structuring",
    "identity_mismatch",
    "shell_company",
}

ADVERSE_OUTCOMES = {"loan_defaulted", "fraud_confirmed"}
CLEAN_OUTCOMES = {"loan_repaid", "compliant", "false_positive"}


def _normalize_verdict(decision_type: Optional[str], status: Optional[str] = None) -> str:
    """Normalize Neo4j decision_type / status into APPROVED, ESCALATED, or REJECTED."""
    dt = (decision_type or status or "approval").strip().lower()
    if dt in ("approval", "approved", "exception", "compliant"):
        return "APPROVED"
    if dt in ("escalation", "escalated", "pending_review", "review", "flagged"):
        return "ESCALATED"
    if dt in ("rejection", "rejected", "blocked", "denied"):
        return "REJECTED"
    return "ESCALATED"


def _parse_number(raw: str) -> Optional[float]:
    try:
        return float(raw.replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def format_inr(value: float, prefix: str = "₹") -> str:
    """Format a numeric amount using Indian numbering commas (e.g. ₹10,00,000)."""
    sign = "-" if value < 0 else ""
    n = int(round(abs(float(value or 0.0))))
    s = str(n)
    if len(s) <= 3:
        return f"{sign}{prefix}{s}"
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"{sign}{prefix}{','.join(reversed(groups))},{last3}"


def parse_policy_parameters(policy: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """
    Extract normalized PolicyParameters from a Neo4j :Policy node's
    `threshold_rules` JSON and `description` text, recording provenance notes.
    """
    notes: list[str] = []
    category = (policy.get("category") or "general").lower()
    name = policy.get("name") or "Policy"
    desc = str(policy.get("description") or "")

    monetary_threshold: Optional[float] = None
    max_risk_score: float = 0.55 if category in ("fraud", "compliance") else 0.65
    max_open_alerts: int = 0 if category == "fraud" else 1
    min_credit_score: Optional[int] = 680 if category == "credit" else None
    max_dti_percent: Optional[float] = 40.0 if category == "credit" else None
    allow_exception: bool = True

    raw_rules = policy.get("threshold_rules")
    parsed_rules: dict[str, Any] = {}
    if isinstance(raw_rules, dict):
        parsed_rules = raw_rules
    elif isinstance(raw_rules, str) and raw_rules.strip():
        try:
            maybe = json.loads(raw_rules)
            if isinstance(maybe, dict):
                parsed_rules = maybe
        except json.JSONDecodeError:
            pass

    if "threshold" in parsed_rules and parsed_rules["threshold"] is not None:
        val = _parse_number(str(parsed_rules["threshold"]))
        if val is not None:
            monetary_threshold = val
            notes.append(f"Monetary limit {format_inr(val)} parsed from Neo4j policy rules.")

    if "monetary_threshold" in parsed_rules and parsed_rules["monetary_threshold"] is not None:
        val = _parse_number(str(parsed_rules["monetary_threshold"]))
        if val is not None:
            monetary_threshold = val
            notes.append(f"Monetary limit {format_inr(val)} parsed from Neo4j policy rules.")

    if "max_risk_score" in parsed_rules and parsed_rules["max_risk_score"] is not None:
        max_risk_score = float(parsed_rules["max_risk_score"])
    if "max_open_alerts" in parsed_rules and parsed_rules["max_open_alerts"] is not None:
        max_open_alerts = int(parsed_rules["max_open_alerts"])
    if "min_credit_score" in parsed_rules and parsed_rules["min_credit_score"] is not None:
        min_credit_score = int(parsed_rules["min_credit_score"])
    if "max_dti_percent" in parsed_rules and parsed_rules["max_dti_percent"] is not None:
        max_dti_percent = float(parsed_rules["max_dti_percent"])
    if "allow_exception" in parsed_rules:
        allow_exception = bool(parsed_rules["allow_exception"])

    # Fallback description parsing for custom domain policies with null threshold_rules
    if monetary_threshold is None and desc:
        m = re.search(r"(?:[₹$]|INR\s*|Rs\.?\s*|USD\s*)([\d,]+(?:\.\d+)?)", desc, re.I)
        if m:
            val = _parse_number(m.group(1))
            if val is not None and val >= 100:
                monetary_threshold = val
                notes.append(f"Monetary limit ({format_inr(val)}) inferred from policy description.")

    if desc:
        cibil = re.search(r"(?:CIBIL|credit\s*score)\s*(?:>=|>|of|at least)?\s*(\d{3})", desc, re.I)
        if cibil:
            min_credit_score = int(cibil.group(1))
            notes.append(f"Minimum CIBIL / credit score {min_credit_score} parsed from description.")
        dti = re.search(r"(?:DTI|EMI)\s*(?:<=|<|below|under)?\s*(\d+(?:\.\d+)?)\s*%", desc, re.I)
        if dti:
            max_dti_percent = float(dti.group(1))
            notes.append(f"Max monthly EMI / debt limit {max_dti_percent:.0f}% parsed from description.")

    if monetary_threshold is None:
        # Sensible INR sandbox default so users can test threshold sensitivity on every policy
        monetary_threshold = 250000.0 if category in ("credit", "trading", "compliance") else 100000.0
        notes.append(
            f"No numeric limit stored on '{name}'; initialized sandbox baseline to {format_inr(monetary_threshold)}."
        )

    return (
        {
            "monetary_threshold": monetary_threshold,
            "max_risk_score": round(max_risk_score, 2),
            "max_open_alerts": max_open_alerts,
            "min_credit_score": min_credit_score,
            "max_dti_percent": max_dti_percent,
            "allow_exception": allow_exception,
        },
        notes,
    )


def _extract_metrics_from_bundle(
    decision: dict[str, Any],
    about_entities: list[dict[str, Any]],
    owned_accounts: Optional[list[dict[str, Any]]] = None,
    alerts: Optional[list[dict[str, Any]]] = None,
    transactions: Optional[list[dict[str, Any]]] = None,
    exceptions_count: int = 0,
    direct_alert_count: int = 0,
) -> tuple[dict[str, Any], list[str]]:
    """Extract normalized numeric & risk metrics from a decision + entity bundle."""
    assumptions: list[str] = []
    reasoning = str(decision.get("reasoning") or "")
    category = str(decision.get("category") or "general").lower()

    # 1. Requested / Transaction Amount
    requested_amount: Optional[float] = None
    for tx in transactions or []:
        amt = tx.get("amount")
        if amt is not None:
            requested_amount = max(requested_amount or 0.0, float(amt))

    if requested_amount is None:
        for ent in about_entities:
            if "Transaction" in (ent.get("labels") or []):
                amt = (ent.get("properties") or {}).get("amount")
                if amt is not None:
                    requested_amount = max(requested_amount or 0.0, float(amt))

    if requested_amount is None and reasoning:
        # Prefer limit/transfer/loan numbers over annual income (/year)
        focused = re.search(
            r"(?:transfer|limit(?:\s+increase)?(?:\s+to)?|loan|amount|wire|exposure|transaction|payment|refund)"
            r"[^.\n$₹]{0,30}(?:[₹$]|INR\s*|Rs\.?\s*|USD\s*)([\d,]+(?:\.\d+)?)",
            reasoning,
            re.I,
        )
        if focused:
            requested_amount = _parse_number(focused.group(1))
        else:
            for m in re.finditer(r"(?:[₹$]|INR\s*|Rs\.?\s*|USD\s*)([\d,]+(?:\.\d+)?)", reasoning, re.I):
                tail = reasoning[m.end() : m.end() + 12].lower()
                if "/year" in tail or "per year" in tail or "annual" in tail or "/month" in tail:
                    continue
                val = _parse_number(m.group(1))
                if val is not None:
                    requested_amount = val
                    break

    all_accounts = [
        e["properties"]
        for e in about_entities
        if "Account" in (e.get("labels") or []) and e.get("properties")
    ] + [
        a["properties"]
        for a in (owned_accounts or [])
        if a.get("properties")
    ]

    if requested_amount is None:
        if all_accounts and all_accounts[0].get("balance") is not None:
            bal = float(all_accounts[0]["balance"])
            # Indicative transaction exposure derived conservatively when no explicit amount exists
            requested_amount = round(min(max(bal * 0.35, 15000.0), 1200000.0), 2)
            assumptions.append(
                f"No explicit transaction amount on decision; estimated {format_inr(requested_amount)} from linked account balance."
            )
        else:
            requested_amount = 150000.0 if category in ("credit", "trading", "compliance") else 50000.0
            assumptions.append(
                f"No explicit amount stored on node; started with {format_inr(requested_amount)} so you can test changes."
            )

    # 2. Customer Risk Score & Account Tier
    customer_risk_score: Optional[float] = None
    for ent in about_entities:
        props = ent.get("properties") or {}
        if props.get("risk_score") is not None:
            customer_risk_score = float(props["risk_score"])
            break

    account_risk_tier = "low"
    for acc in all_accounts:
        tier = str(acc.get("risk_tier") or "").lower()
        if tier in ("low", "medium", "high", "critical"):
            account_risk_tier = tier
            break

    risk_factors = list(decision.get("risk_factors") or [])

    if customer_risk_score is None:
        if account_risk_tier == "critical":
            customer_risk_score = 0.85
        elif account_risk_tier == "high":
            customer_risk_score = 0.72
        elif account_risk_tier == "medium":
            customer_risk_score = 0.45
        else:
            dt_norm = _normalize_verdict(decision.get("decision_type"), decision.get("status"))
            base = 0.58 if dt_norm == "REJECTED" else (0.42 if dt_norm == "ESCALATED" else 0.18)
            customer_risk_score = min(0.95, base + 0.06 * min(len(risk_factors), 3))
        assumptions.append(
            f"Customer risk score not directly linked; estimated baseline {customer_risk_score:.2f} from account tier and risk indicators."
        )

    # 3. Credit score & DTI
    credit_score: Optional[int] = None
    dti_percent: Optional[float] = None
    if reasoning:
        cs_match = re.search(r"credit score (?:of )?(\d{3})", reasoning, re.I)
        if cs_match:
            credit_score = int(cs_match.group(1))
        dti_match = re.search(r"(?:debt-to-income ratio|DTI)\s*(?:of )?(\d+(?:\.\d+)?)\s*%", reasoning, re.I)
        if dti_match:
            dti_percent = float(dti_match.group(1))

    # 4. Open Alerts
    open_alerts_count = 0
    if alerts:
        open_alerts_count = sum(
            1
            for al in alerts
            if str(al.get("status") or "open").lower() not in ("resolved", "closed", "dismissed")
        )
    elif direct_alert_count > 0:
        open_alerts_count = direct_alert_count
    elif any("velocity" in rf or "unusual" in rf or "fraud" in rf for rf in risk_factors):
        if _normalize_verdict(decision.get("decision_type"), decision.get("status")) != "APPROVED":
            open_alerts_count = 1
            assumptions.append("Inferred 1 active alert flag from decision risk indicators.")

    # 5. Policy Exception
    has_exception_approval = (
        exceptions_count > 0
        or str(decision.get("decision_type") or "").lower() == "exception"
    )

    return (
        {
            "requested_amount": round(float(requested_amount), 2),
            "customer_risk_score": round(float(customer_risk_score), 3),
            "credit_score": credit_score,
            "dti_percent": dti_percent,
            "open_alerts_count": int(open_alerts_count),
            "account_risk_tier": account_risk_tier,
            "risk_factors": risk_factors,
            "has_exception_approval": has_exception_approval,
        },
        assumptions,
    )


def _evaluate_checks(
    inputs: dict[str, Any],
    policy_params: dict[str, Any],
    policy_name: str = "Active Category Policy",
) -> tuple[str, float, float, list[dict[str, Any]]]:
    """
    Deterministically evaluate case inputs against policy parameters.
    Returns (verdict, risk_index, confidence, checks).
    """
    checks: list[dict[str, Any]] = []
    hard_fails = 0
    soft_warns = 0

    amount = float(inputs.get("requested_amount") or 0.0)
    mon_thresh = policy_params.get("monetary_threshold")
    risk_score = float(inputs.get("customer_risk_score") or 0.0)
    max_risk = float(policy_params.get("max_risk_score") or 0.65)
    open_alerts = int(inputs.get("open_alerts_count") or 0)
    max_alerts = int(policy_params.get("max_open_alerts") if policy_params.get("max_open_alerts") is not None else 1)
    credit_score = inputs.get("credit_score")
    min_credit = policy_params.get("min_credit_score")
    dti = inputs.get("dti_percent")
    max_dti = policy_params.get("max_dti_percent")
    risk_tier = str(inputs.get("account_risk_tier") or "low").lower()
    risk_factors = list(inputs.get("risk_factors") or [])
    has_exception = bool(inputs.get("has_exception_approval"))
    allow_exception = bool(policy_params.get("allow_exception", True))

    # Check 1: Monetary threshold
    if mon_thresh is not None and mon_thresh > 0:
        if amount <= mon_thresh:
            checks.append(
                {
                    "rule_id": "monetary_threshold",
                    "label": "Monetary Limit Check",
                    "policy_name": policy_name,
                    "threshold_display": f"<= {format_inr(mon_thresh)}",
                    "actual_display": format_inr(amount),
                    "status": "pass",
                    "detail": f"Amount ({format_inr(amount)}) is within the {format_inr(mon_thresh)} policy limit.",
                }
            )
        elif amount <= mon_thresh * 1.5:
            soft_warns += 1
            checks.append(
                {
                    "rule_id": "monetary_threshold",
                    "label": "Monetary Limit Check",
                    "policy_name": policy_name,
                    "threshold_display": f"<= {format_inr(mon_thresh)}",
                    "actual_display": format_inr(amount),
                    "status": "warn",
                    "detail": f"Amount ({format_inr(amount)}) is over the {format_inr(mon_thresh)} limit (needs extra check).",
                }
            )
        else:
            hard_fails += 1
            checks.append(
                {
                    "rule_id": "monetary_threshold",
                    "label": "Monetary Limit Check",
                    "policy_name": policy_name,
                    "threshold_display": f"<= {format_inr(mon_thresh)}",
                    "actual_display": format_inr(amount),
                    "status": "fail",
                    "detail": f"Amount ({format_inr(amount)}) exceeds 1.5x limit ({format_inr(mon_thresh * 1.5)}) under {policy_name}.",
                }
            )

    # Check 2: Customer risk score
    if risk_score <= max_risk * 0.78:
        checks.append(
            {
                "rule_id": "customer_risk_score",
                "label": "Customer Risk Ceiling",
                "policy_name": policy_name,
                "threshold_display": f"<= {max_risk:.2f}",
                "actual_display": f"{risk_score:.2f}",
                "status": "pass",
                "detail": f"Risk score {risk_score:.2f} is safely below policy ceiling {max_risk:.2f}.",
            }
        )
    elif risk_score <= max_risk:
        # Watch zone if very close to limit, still pass
        checks.append(
            {
                "rule_id": "customer_risk_score",
                "label": "Customer Risk Ceiling",
                "policy_name": policy_name,
                "threshold_display": f"<= {max_risk:.2f}",
                "actual_display": f"{risk_score:.2f}",
                "status": "pass",
                "detail": f"Risk score {risk_score:.2f} is within acceptable limit ({max_risk:.2f}).",
            }
        )
    elif risk_score <= max_risk + 0.12:
        soft_warns += 1
        checks.append(
            {
                "rule_id": "customer_risk_score",
                "label": "Customer Risk Ceiling",
                "policy_name": policy_name,
                "threshold_display": f"<= {max_risk:.2f}",
                "actual_display": f"{risk_score:.2f}",
                "status": "warn",
                "detail": f"Risk score {risk_score:.2f} exceeds {max_risk:.2f}, triggering manual escalation.",
            }
        )
    else:
        hard_fails += 1
        checks.append(
            {
                "rule_id": "customer_risk_score",
                "label": "Customer Risk Ceiling",
                "policy_name": policy_name,
                "threshold_display": f"<= {max_risk:.2f}",
                "actual_display": f"{risk_score:.2f}",
                "status": "fail",
                "detail": f"Risk score {risk_score:.2f} significantly breaches ceiling {max_risk:.2f}.",
            }
        )

    # Check 3: Open Alerts
    if open_alerts <= max_alerts:
        checks.append(
            {
                "rule_id": "open_alerts",
                "label": "Unresolved Alerts Tolerance",
                "policy_name": policy_name,
                "threshold_display": f"<= {max_alerts}",
                "actual_display": str(open_alerts),
                "status": "pass",
                "detail": f"{open_alerts} unresolved alert(s) within policy tolerance (<= {max_alerts}).",
            }
        )
    elif open_alerts == max_alerts + 1:
        soft_warns += 1
        checks.append(
            {
                "rule_id": "open_alerts",
                "label": "Unresolved Alerts Tolerance",
                "policy_name": policy_name,
                "threshold_display": f"<= {max_alerts}",
                "actual_display": str(open_alerts),
                "status": "warn",
                "detail": f"{open_alerts} unresolved alert(s) exceed threshold ({max_alerts}), requiring investigation.",
            }
        )
    else:
        hard_fails += 1
        checks.append(
            {
                "rule_id": "open_alerts",
                "label": "Unresolved Alerts Tolerance",
                "policy_name": policy_name,
                "threshold_display": f"<= {max_alerts}",
                "actual_display": str(open_alerts),
                "status": "fail",
                "detail": f"{open_alerts} active alerts breach tolerance (max {max_alerts}).",
            }
        )

    # Check 4: Credit Score (when available)
    if credit_score is not None and min_credit is not None:
        if credit_score >= min_credit:
            checks.append(
                {
                    "rule_id": "credit_score",
                    "label": "Minimum Credit Score",
                    "policy_name": policy_name,
                    "threshold_display": f">= {min_credit}",
                    "actual_display": str(credit_score),
                    "status": "pass",
                    "detail": f"Credit score {credit_score} meets minimum {min_credit}.",
                }
            )
        elif credit_score >= min_credit - 50:
            soft_warns += 1
            checks.append(
                {
                    "rule_id": "credit_score",
                    "label": "Minimum Credit Score",
                    "policy_name": policy_name,
                    "threshold_display": f">= {min_credit}",
                    "actual_display": str(credit_score),
                    "status": "warn",
                    "detail": f"Credit score {credit_score} is slightly below {min_credit}.",
                }
            )
        else:
            hard_fails += 1
            checks.append(
                {
                    "rule_id": "credit_score",
                    "label": "Minimum Credit Score",
                    "policy_name": policy_name,
                    "threshold_display": f">= {min_credit}",
                    "actual_display": str(credit_score),
                    "status": "fail",
                    "detail": f"Credit score {credit_score} falls materially below {min_credit}.",
                }
            )

    # Check 5: DTI % (when available)
    if dti is not None and max_dti is not None:
        if dti <= max_dti:
            checks.append(
                {
                    "rule_id": "dti_percent",
                    "label": "Debt-to-Income Ratio",
                    "policy_name": policy_name,
                    "threshold_display": f"<= {max_dti:.0f}%",
                    "actual_display": f"{dti:.1f}%",
                    "status": "pass",
                    "detail": f"DTI {dti:.1f}% satisfies max {max_dti:.0f}%.",
                }
            )
        elif dti <= max_dti + 10.0:
            soft_warns += 1
            checks.append(
                {
                    "rule_id": "dti_percent",
                    "label": "Debt-to-Income Ratio",
                    "policy_name": policy_name,
                    "threshold_display": f"<= {max_dti:.0f}%",
                    "actual_display": f"{dti:.1f}%",
                    "status": "warn",
                    "detail": f"DTI {dti:.1f}% exceeds {max_dti:.0f}% limit.",
                }
            )
        else:
            hard_fails += 1
            checks.append(
                {
                    "rule_id": "dti_percent",
                    "label": "Debt-to-Income Ratio",
                    "policy_name": policy_name,
                    "threshold_display": f"<= {max_dti:.0f}%",
                    "actual_display": f"{dti:.1f}%",
                    "status": "fail",
                    "detail": f"DTI {dti:.1f}% severely breaches max {max_dti:.0f}%.",
                }
            )

    # Check 6: Risk Factors & Account Standing
    severe_hits = [rf for rf in risk_factors if rf.lower() in SEVERE_RISK_FACTORS]
    rf_count = len(risk_factors)
    if len(severe_hits) >= 2 or (len(severe_hits) >= 1 and risk_tier in ("high", "critical")):
        hard_fails += 1
        rf_status = "fail"
        rf_detail = f"Severe risk indicators detected ({', '.join(severe_hits)}) on {risk_tier}-risk account."
    elif rf_count >= 3 or risk_tier in ("high", "critical") or len(severe_hits) == 1:
        soft_warns += 1
        rf_status = "warn"
        rf_detail = f"{rf_count} active risk indicator(s) and {risk_tier} account risk tier warrant review."
    else:
        rf_status = "pass"
        rf_detail = f"{rf_count} minor indicator(s) with {risk_tier} account standing within tolerance."

    checks.append(
        {
            "rule_id": "risk_indicators",
            "label": "Risk Indicators & Standing",
            "policy_name": policy_name,
            "threshold_display": "< 3 flags & non-severe",
            "actual_display": f"{rf_count} flags ({risk_tier})",
            "status": rf_status,
            "detail": rf_detail,
        }
    )

    # Check 7: Exception Override
    exception_applied = False
    if has_exception:
        if allow_exception and risk_score <= 0.85 and len(severe_hits) < 2 and open_alerts <= 2:
            exception_applied = True
            checks.append(
                {
                    "rule_id": "exception_override",
                    "label": "Policy Exception Approval",
                    "policy_name": policy_name,
                    "threshold_display": "Allowed under policy" if allow_exception else "Disallowed",
                    "actual_display": "Granted",
                    "status": "pass",
                    "detail": "Senior policy exception overrides moderate threshold warnings/breaches.",
                }
            )
        else:
            checks.append(
                {
                    "rule_id": "exception_override",
                    "label": "Policy Exception Approval",
                    "policy_name": policy_name,
                    "threshold_display": "Allowed & risk <= 0.85",
                    "actual_display": "Blocked",
                    "status": "fail",
                    "detail": "Exception cannot override severe compliance/fraud risk or policy disallowance.",
                }
            )

    # Determine Verdict & Synthetic Risk/Confidence
    risk_index = min(
        0.99,
        max(
            0.05,
            risk_score * 0.55
            + (0.14 if hard_fails > 0 else 0.0)
            + 0.06 * soft_warns
            + 0.04 * min(rf_count, 4)
            + 0.08 * min(open_alerts, 3)
            - (0.18 if exception_applied else 0.0),
        ),
    )

    if exception_applied:
        verdict = "APPROVED"
        confidence = round(max(0.72, 0.90 - risk_index * 0.25), 3)
    elif hard_fails > 0 or soft_warns >= 2:
        verdict = "REJECTED"
        confidence = round(min(0.96, 0.72 + risk_index * 0.24), 3)
    elif soft_warns == 1:
        verdict = "ESCALATED"
        confidence = round(max(0.58, 0.76 - abs(0.5 - risk_index) * 0.2), 3)
    else:
        verdict = "APPROVED"
        confidence = round(min(0.97, max(0.74, 0.96 - risk_index * 0.35)), 3)

    return verdict, round(risk_index, 3), confidence, checks


def _build_case_summary_payload(decision_context: dict[str, Any]) -> dict[str, Any]:
    """Prepare baseline inputs, policy info, and readable case metadata."""
    decision = decision_context["decision"]
    applied_policies = decision_context.get("applied_policies") or []
    category_policies = decision_context.get("category_policies") or []

    seen_ids: set[str] = set()
    policies: list[dict[str, Any]] = []
    for p in [*applied_policies, *category_policies]:
        pid = p.get("id")
        if pid and pid not in seen_ids:
            seen_ids.add(pid)
            policies.append(p)

    primary_policy = policies[0] if policies else {
        "id": "default-policy",
        "name": f"{(decision.get('category') or 'General').title()} Governance Policy",
        "category": decision.get("category") or "general",
        "description": "Standard category governance threshold.",
    }
    policy_params, policy_notes = parse_policy_parameters(primary_policy)

    # Extract strictest credit/DTI/monetary constraint across linked policies if multiple exist
    for extra in policies[1:4]:
        ep, _ = parse_policy_parameters(extra)
        if ep.get("monetary_threshold") and policy_params.get("monetary_threshold"):
            policy_params["monetary_threshold"] = min(
                float(policy_params["monetary_threshold"]),
                float(ep["monetary_threshold"]),
            )

    baseline_inputs, case_assumptions = _extract_metrics_from_bundle(
        decision=decision,
        about_entities=decision_context.get("about_entities") or [],
        owned_accounts=decision_context.get("owned_accounts") or [],
        alerts=decision_context.get("alerts") or [],
        transactions=decision_context.get("transactions") or [],
        exceptions_count=len(decision_context.get("exceptions") or []),
    )

    entity_names = [
        (e.get("properties") or {}).get("name")
        or (e.get("properties") or {}).get("account_number")
        for e in (decision_context.get("about_entities") or [])
    ]
    entity_names = [n for n in entity_names if n]

    return {
        "decision": decision,
        "entity_names": entity_names,
        "primary_policy": primary_policy,
        "policies": policies[:4],
        "policy_params": policy_params,
        "baseline_inputs": baseline_inputs,
        "assumptions": [*policy_notes, *case_assumptions],
        "graph_data": decision_context.get("graph_data"),
    }


def get_case_simulation_context_payload(decision_id: str) -> Optional[dict[str, Any]]:
    """Build the initial context payload for launching Mode 1 Case What-If."""
    raw = context_graph_client.get_case_simulation_context(decision_id)
    if not raw:
        return None
    bundle = _build_case_summary_payload(raw)
    decision = bundle["decision"]
    orig_verdict = _normalize_verdict(decision.get("decision_type"), decision.get("status"))
    _, base_risk, _, checks = _evaluate_checks(
        bundle["baseline_inputs"],
        bundle["policy_params"],
        bundle["primary_policy"].get("name") or "Primary Policy",
    )

    return {
        "read_only": True,
        "decision_id": decision_id,
        "category": decision.get("category") or "general",
        "decision_type": decision.get("decision_type") or orig_verdict.lower(),
        "original_verdict": orig_verdict,
        "original_confidence": float(decision.get("confidence_score") or 0.8),
        "original_risk_index": base_risk,
        "original_reasoning": decision.get("reasoning") or "",
        "entity_names": bundle["entity_names"],
        "primary_policy": {
            "id": bundle["primary_policy"].get("id"),
            "name": bundle["primary_policy"].get("name"),
            "category": bundle["primary_policy"].get("category"),
            "parameters": bundle["policy_params"],
        },
        "baseline_inputs": bundle["baseline_inputs"],
        "baseline_checks": checks,
        "assumptions": bundle["assumptions"],
        "graph_data": bundle["graph_data"],
    }


def _inputs_modified(base: dict[str, Any], mod: dict[str, Any]) -> bool:
    keys = (
        "requested_amount",
        "customer_risk_score",
        "credit_score",
        "dti_percent",
        "open_alerts_count",
        "account_risk_tier",
        "has_exception_approval",
    )
    for k in keys:
        if base.get(k) != mod.get(k):
            return True
    return sorted(base.get("risk_factors") or []) != sorted(mod.get("risk_factors") or [])


def _generate_what_if_ai_narrative(
    decision: dict[str, Any],
    orig_verdict: str,
    sim_verdict: str,
    baseline_inputs: dict[str, Any],
    modified_inputs: dict[str, Any],
    changed_checks: list[dict[str, Any]],
) -> Optional[str]:
    """Optional Gemini counterfactual commentary (sync; run via asyncio.to_thread)."""
    try:
        prompt = (
            "You are a financial risk & policy analyst reviewing a READ-ONLY What-If counterfactual simulation.\n"
            f"Original decision ({decision.get('category')}): {orig_verdict}. Reasoning: {decision.get('reasoning')}\n"
            f"Baseline inputs: {json.dumps(baseline_inputs)}\n"
            f"Simulated inputs: {json.dumps(modified_inputs)}\n"
            f"Simulated verdict: {sim_verdict}\n"
            f"Changed policy checks: {json.dumps(changed_checks)}\n"
            "Write 2-3 crisp sentences explaining in plain language why the simulated verdict stayed the same or flipped, "
            "referencing exact numbers."
        )
        text, _ = llm_client.generate_text(prompt, temperature=0.2)
        return text or None
    except Exception:
        return None


def evaluate_case_what_if(
    decision_id: str,
    modified_inputs: dict[str, Any],
    use_ai_reasoning: bool = False,
    _cached_bundle: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    Execute a zero-mutation counterfactual simulation for a single decision.
    """
    if _cached_bundle is None:
        raw = context_graph_client.get_case_simulation_context(decision_id)
        if not raw:
            return None
        bundle = _build_case_summary_payload(raw)
    else:
        bundle = _cached_bundle

    decision = bundle["decision"]
    baseline_inputs = bundle["baseline_inputs"]
    policy_params = bundle["policy_params"]
    policy_name = bundle["primary_policy"].get("name") or "Primary Policy"
    policy_id = bundle["primary_policy"].get("id")

    orig_verdict = _normalize_verdict(decision.get("decision_type"), decision.get("status"))
    orig_confidence = float(decision.get("confidence_score") or 0.8)

    _, orig_risk_index, _, base_checks = _evaluate_checks(
        baseline_inputs, policy_params, policy_name
    )
    sim_verdict, sim_risk_index, sim_confidence, sim_checks = _evaluate_checks(
        modified_inputs, policy_params, policy_name
    )

    is_changed = _inputs_modified(baseline_inputs, modified_inputs)
    if not is_changed:
        # Unmodified scenario preserves the exact stored verdict so no phantom flip occurs
        sim_verdict = orig_verdict
        sim_confidence = orig_confidence
        sim_risk_index = orig_risk_index

    # Handle qualitative historical rejections/escalations where rule metrics improved materially
    elif orig_verdict in ("REJECTED", "ESCALATED") and sim_verdict != "APPROVED":
        amt_improved = (
            baseline_inputs["requested_amount"] > 0
            and modified_inputs["requested_amount"] <= baseline_inputs["requested_amount"] * 0.65
        )
        risk_improved = (
            modified_inputs["customer_risk_score"] <= max(0.05, baseline_inputs["customer_risk_score"] - 0.15)
        )
        flags_cleared = len(modified_inputs.get("risk_factors") or []) < len(baseline_inputs.get("risk_factors") or [])
        if modified_inputs.get("has_exception_approval") and policy_params.get("allow_exception", True):
            sim_verdict = "APPROVED"
        elif (amt_improved or risk_improved) and flags_cleared and all(c["status"] == "pass" for c in sim_checks):
            sim_verdict = "APPROVED"

    verdict_flipped = sim_verdict != orig_verdict
    flip_direction = f"{orig_verdict} → {sim_verdict}" if verdict_flipped else "No Verdict Flip"

    # Build check diff
    base_map = {c["rule_id"]: c for c in base_checks}
    check_diffs: list[dict[str, Any]] = []
    newly_satisfied: list[str] = []
    newly_violated: list[str] = []

    for sc in sim_checks:
        rid = sc["rule_id"]
        bc = base_map.get(rid)
        orig_status = bc["status"] if bc else sc["status"]
        changed = orig_status != sc["status"]
        if changed:
            if sc["status"] == "pass" and orig_status in ("warn", "fail"):
                newly_satisfied.append(sc["label"])
            elif sc["status"] in ("warn", "fail") and orig_status == "pass":
                newly_violated.append(sc["label"])
        check_diffs.append(
            {
                "rule_id": rid,
                "label": sc["label"],
                "policy_name": sc["policy_name"],
                "threshold_display": sc["threshold_display"],
                "original_status": orig_status,
                "simulated_status": sc["status"],
                "changed": changed,
                "detail": sc["detail"],
            }
        )

    # Identify changed input variables for causal explanation
    causal_changes: list[str] = []
    if modified_inputs.get("requested_amount") != baseline_inputs.get("requested_amount"):
        causal_changes.append(
            f"Amount changed from {format_inr(baseline_inputs['requested_amount'])} to {format_inr(modified_inputs['requested_amount'])}"
        )
    if modified_inputs.get("customer_risk_score") != baseline_inputs.get("customer_risk_score"):
        causal_changes.append(
            f"Customer risk score changed from {baseline_inputs['customer_risk_score']:.2f} to {modified_inputs['customer_risk_score']:.2f}"
        )
    if modified_inputs.get("open_alerts_count") != baseline_inputs.get("open_alerts_count"):
        causal_changes.append(
            f"Open alerts changed from {baseline_inputs['open_alerts_count']} to {modified_inputs['open_alerts_count']}"
        )
    if modified_inputs.get("credit_score") != baseline_inputs.get("credit_score"):
        causal_changes.append(
            f"Credit score changed from {baseline_inputs.get('credit_score')} to {modified_inputs.get('credit_score')}"
        )
    if modified_inputs.get("dti_percent") != baseline_inputs.get("dti_percent"):
        causal_changes.append(
            f"DTI ratio changed from {baseline_inputs.get('dti_percent')}% to {modified_inputs.get('dti_percent')}%"
        )
    if sorted(modified_inputs.get("risk_factors") or []) != sorted(baseline_inputs.get("risk_factors") or []):
        causal_changes.append(
            f"Risk indicators updated ({len(baseline_inputs.get('risk_factors') or [])} -> {len(modified_inputs.get('risk_factors') or [])} active)"
        )
    if modified_inputs.get("has_exception_approval") != baseline_inputs.get("has_exception_approval"):
        causal_changes.append(
            "Senior policy exception granted" if modified_inputs.get("has_exception_approval") else "Policy exception removed"
        )

    if verdict_flipped:
        driver_text = "; ".join(causal_changes) if causal_changes else "rule checks updated"
        if sim_verdict == "APPROVED":
            plain_summary = (
                f"Good news — with your test changes, this decision changes from {orig_verdict.title()} to Approved! "
                f"What changed it: {driver_text}."
            )
        else:
            plain_summary = (
                f"This decision changes from {orig_verdict.title()} to {sim_verdict.title()}. "
                f"Why: {driver_text}."
            )
        if newly_satisfied:
            plain_summary += f" Rules now passing: {', '.join(newly_satisfied)}."
        if newly_violated:
            plain_summary += f" New warnings/issues: {', '.join(newly_violated)}."
    elif is_changed:
        remaining_blockers = [c["label"] for c in sim_checks if c["status"] in ("warn", "fail")]
        plain_summary = (
            f"The decision stays {sim_verdict.title()} even with your test changes"
            + (f" ({'; '.join(causal_changes)})." if causal_changes else ".")
            + (
                f" Still needs attention on: {', '.join(remaining_blockers)}."
                if remaining_blockers and sim_verdict != "APPROVED"
                else ""
            )
        )
    else:
        plain_summary = "This is the original decision. Move any slider or click a quick example below to see what happens!"

    ai_narrative: Optional[str] = None
    if use_ai_reasoning and is_changed:
        ai_narrative = _generate_what_if_ai_narrative(
            decision=decision,
            orig_verdict=orig_verdict,
            sim_verdict=sim_verdict,
            baseline_inputs=baseline_inputs,
            modified_inputs=modified_inputs,
            changed_checks=[c for c in check_diffs if c["changed"]],
        )

    # Graph overlay metadata for 2D/3D visual sync
    flipped_edge_ids: list[str] = []
    raw_graph = bundle.get("graph_data") or {"nodes": [], "relationships": []}
    graph_data = (
        raw_graph.model_dump(by_alias=True)
        if hasattr(raw_graph, "model_dump")
        else raw_graph
    )
    for rel in graph_data.get("relationships") or []:
        rel_type = rel.get("type")
        s_id = rel.get("startNodeId")
        e_id = rel.get("endNodeId")
        if verdict_flipped and (s_id == decision_id or e_id == decision_id):
            if rel_type in ("APPLIED_POLICY", "ABOUT"):
                flipped_edge_ids.append(rel["id"])

    overlay = {
        "mode": "case_what_if",
        "read_only": True,
        "label": f"SIMULATION: {flip_direction}",
        "focus_decision_id": decision_id,
        "modified_policy_ids": [policy_id] if (policy_id and (newly_satisfied or newly_violated or verdict_flipped)) else [],
        "flipped_decision_states": (
            {
                decision_id: {
                    "original": orig_verdict,
                    "simulated": sim_verdict,
                    "direction": "to_approved" if sim_verdict == "APPROVED" else "to_rejected",
                }
            }
            if verdict_flipped
            else {}
        ),
        "flipped_edge_ids": flipped_edge_ids,
    }

    return {
        "read_only": True,
        "decision_id": decision_id,
        "category": decision.get("category") or "general",
        "entity_names": bundle["entity_names"],
        "primary_policy": {
            "id": policy_id,
            "name": policy_name,
            "category": bundle["primary_policy"].get("category"),
            "parameters": policy_params,
        },
        "original": {
            "verdict": orig_verdict,
            "confidence": orig_confidence,
            "risk_index": orig_risk_index,
            "inputs": baseline_inputs,
        },
        "simulated": {
            "verdict": sim_verdict,
            "confidence": sim_confidence,
            "risk_index": sim_risk_index,
            "confidence_delta": round(sim_confidence - orig_confidence, 3),
            "risk_delta": round(sim_risk_index - orig_risk_index, 3),
            "inputs": modified_inputs,
        },
        "verdict_flipped": verdict_flipped,
        "flip_direction": flip_direction,
        "checks": check_diffs,
        "newly_satisfied": newly_satisfied,
        "newly_violated": newly_violated,
        "causal_changes": causal_changes,
        "plain_language_summary": plain_summary,
        "ai_narrative": ai_narrative,
        "assumptions": bundle["assumptions"],
        "graph_data": graph_data,
        "overlay": overlay,
    }


def find_tipping_points(
    decision_id: str,
    current_inputs: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    Counterfactual search discovering minimal realistic adjustments that flip
    a rejected or escalated decision to APPROVED. Strictly read-only.
    """
    raw = context_graph_client.get_case_simulation_context(decision_id)
    if not raw:
        return None
    bundle = _build_case_summary_payload(raw)
    base = dict(current_inputs or bundle["baseline_inputs"])
    orig_verdict = _normalize_verdict(
        bundle["decision"].get("decision_type"), bundle["decision"].get("status")
    )
    policy_params = bundle["policy_params"]
    policy_name = bundle["primary_policy"].get("name") or "Primary Policy"

    def _is_approved(candidate: dict[str, Any]) -> bool:
        res = evaluate_case_what_if(
            decision_id=decision_id,
            modified_inputs=candidate,
            use_ai_reasoning=False,
            _cached_bundle=bundle,
        )
        return bool(res and res["simulated"]["verdict"] == "APPROVED")

    if _is_approved(base) and orig_verdict == "APPROVED":
        return {
            "read_only": True,
            "decision_id": decision_id,
            "original_verdict": orig_verdict,
            "already_approved": True,
            "tipping_points": [],
            "message": "This case is already APPROVED under baseline conditions.",
        }

    candidates: list[dict[str, Any]] = []

    # 1. Binary search on requested_amount
    base_amt = float(base.get("requested_amount") or 0.0)
    if base_amt > 100.0:
        test_zero = {**base, "requested_amount": 0.0}
        if _is_approved(test_zero):
            lo, hi = 0.0, base_amt
            for _ in range(18):
                mid = (lo + hi) / 2.0
                if _is_approved({**base, "requested_amount": round(mid, 0)}):
                    lo = mid
                else:
                    hi = mid
            target_amt = max(0.0, float(int(lo // 100) * 100) if lo > 500 else round(lo, 0))
            if not _is_approved({**base, "requested_amount": target_amt}):
                target_amt = round(lo, 0)
            pct = round(((base_amt - target_amt) / base_amt) * 100.0, 1)
            candidates.append(
                {
                    "id": "reduce_amount",
                    "title": f"Lower the amount to {format_inr(target_amt)} or less",
                    "description": f"Reducing the amount by {pct}% (from {format_inr(base_amt)} to {format_inr(target_amt)}) keeps it safely inside the {policy_name} limit.",
                    "effort_score": round(pct / 100.0, 3),
                    "modified_inputs": {**base, "requested_amount": target_amt},
                }
            )

    # 2. Binary search on customer_risk_score
    base_risk = float(base.get("customer_risk_score") or 0.0)
    if base_risk > 0.15 and _is_approved({**base, "customer_risk_score": 0.10}):
        lo, hi = 0.05, base_risk
        for _ in range(15):
            mid = (lo + hi) / 2.0
            if _is_approved({**base, "customer_risk_score": round(mid, 2)}):
                lo = mid
            else:
                hi = mid
        target_risk = round(max(0.05, lo - 0.01), 2)
        if not _is_approved({**base, "customer_risk_score": target_risk}):
            target_risk = round(lo, 2)
        delta_risk = round(base_risk - target_risk, 2)
        candidates.append(
            {
                "id": "lower_risk_score",
                "title": f"Bring customer risk down to {int(round(target_risk * 100))}% or lower",
                "description": f"If verified ID/history checks lower the customer's risk from {int(round(base_risk * 100))}% to {int(round(target_risk * 100))}%, it qualifies for approval.",
                "effort_score": round(delta_risk, 3),
                "modified_inputs": {**base, "customer_risk_score": target_risk},
            }
        )

    # 3. Clear unresolved alerts
    if int(base.get("open_alerts_count") or 0) > 0:
        cand_alerts = {**base, "open_alerts_count": 0}
        if _is_approved(cand_alerts):
            candidates.append(
                {
                    "id": "clear_alerts",
                    "title": f"Resolve all {base['open_alerts_count']} warning alert(s)",
                    "description": "Once the open warning alerts on this account are checked and cleared, nothing blocks approval.",
                    "effort_score": 0.25,
                    "modified_inputs": cand_alerts,
                }
            )

    # 4. Credit score improvement (if tracked)
    if base.get("credit_score") is not None and _is_approved({**base, "credit_score": 820}):
        min_cs = int(policy_params.get("min_credit_score") or 680)
        if _is_approved({**base, "credit_score": min_cs}):
            candidates.append(
                {
                    "id": "improve_credit_score",
                    "title": f"Have a credit score of {min_cs} or higher",
                    "description": f"A credit score of {min_cs}+ (instead of {base['credit_score']}) meets company lending guidelines.",
                    "effort_score": 0.45,
                    "modified_inputs": {**base, "credit_score": min_cs},
                }
            )

    # 5. Clear risk factors
    base_rf = list(base.get("risk_factors") or [])
    if base_rf:
        cand_no_rf = {**base, "risk_factors": []}
        if _is_approved(cand_no_rf):
            candidates.append(
                {
                    "id": "clear_risk_flags",
                    "title": f"Clear the {len(base_rf)} warning flag(s)",
                    "description": "If these warning flags are reviewed and confirmed harmless, the case clears.",
                    "effort_score": 0.35 + 0.05 * len(base_rf),
                    "modified_inputs": cand_no_rf,
                }
            )

    # 6. Policy Exception approval
    if not base.get("has_exception_approval") and policy_params.get("allow_exception", True):
        cand_exc = {**base, "has_exception_approval": True}
        if _is_approved(cand_exc):
            candidates.append(
                {
                    "id": "grant_exception",
                    "title": "Get a manager's special approval",
                    "description": f"A senior reviewer can approve this with a special exception under {policy_name}.",
                    "effort_score": 0.3,
                    "modified_inputs": cand_exc,
                }
            )

    # 7. Combined counterfactual if single-variable tweaks weren't enough
    if not candidates:
        combo = {
            **base,
            "requested_amount": round(min(base_amt, float(policy_params.get("monetary_threshold") or 10000.0) * 0.8), 0),
            "open_alerts_count": 0,
            "has_exception_approval": bool(policy_params.get("allow_exception", True)),
            "risk_factors": [],
        }
        if _is_approved(combo):
            candidates.append(
                {
                    "id": "combined_mitigation",
                    "title": "Combined threshold + alert remediation",
                    "description": (
                        f"Cap amount at {format_inr(combo['requested_amount'])}, resolve open alerts, clear risk flags, "
                        "and attach policy exception approval."
                    ),
                    "effort_score": 0.75,
                    "modified_inputs": combo,
                }
            )

    candidates.sort(key=lambda c: c["effort_score"])
    top_candidates = candidates[:4]

    return {
        "read_only": True,
        "decision_id": decision_id,
        "original_verdict": orig_verdict,
        "already_approved": False,
        "tipping_points": top_candidates,
        "message": (
            f"Here are {len(top_candidates)} simple way(s) this case could get Approved:"
            if top_candidates
            else "No single small change approved this case under the current company rule."
        ),
    }


# ============================================
# MODE 2: SYSTEM-WIDE POLICY IMPACT BACKTESTER
# ============================================


def list_simulation_policies() -> list[dict[str, Any]]:
    """List all policies enriched with parsed baseline sandbox parameters."""
    policies = context_graph_client.get_policies()
    enriched = []
    for p in policies:
        params, notes = parse_policy_parameters(p)
        enriched.append(
            {
                **p,
                "baseline_parameters": params,
                "parameter_notes": notes,
            }
        )
    return enriched


def run_policy_backtest(
    policy_id: str,
    modified_parameters: dict[str, Any],
    category: Optional[str] = None,
    limit: int = 200,
) -> Optional[dict[str, Any]]:
    """
    Replay modified policy parameters across historical Neo4j decisions strictly in memory.
    Cross-references flipped decisions against real_outcome and is_human_override.
    """
    corpus_payload = context_graph_client.get_policy_backtest_corpus(
        policy_id=policy_id, category=category, limit=limit
    )
    if not corpus_payload:
        return None

    policy = corpus_payload["policy"]
    policy_name = policy.get("name") or "Selected Policy"
    baseline_params, param_notes = parse_policy_parameters(policy)
    corpus = corpus_payload["corpus"]

    total_tested = len(corpus)
    approved_to_rejected = 0
    rejected_to_approved = 0
    other_flips = 0
    unchanged = 0

    adverse_prevented = 0
    clean_blocked = 0
    adverse_allowed = 0
    clean_unlocked = 0
    human_overrides_matched = 0
    outcomes_tracked_in_flips = 0

    flipped_cases: list[dict[str, Any]] = []
    graph_nodes_map: dict[str, dict[str, Any]] = {}
    graph_rels: list[dict[str, Any]] = []
    flipped_decision_states: dict[str, dict[str, str]] = {}
    flipped_edge_ids: list[str] = []

    # Add central modified Policy node to backtest graph
    graph_nodes_map[policy_id] = {
        "id": policy_id,
        "labels": ["Policy"],
        "properties": {
            "id": policy_id,
            "name": policy_name,
            "category": policy.get("category"),
            "description": policy.get("description"),
            "simulation_modified": True,
        },
    }

    for item in corpus:
        dec = item["decision"]
        dec_id = dec["id"]
        entities = item["about_entities"]
        metrics, _ = _extract_metrics_from_bundle(
            decision=dec,
            about_entities=entities,
            exceptions_count=item.get("exception_count") or 0,
            direct_alert_count=item.get("direct_alert_count") or 0,
        )

        base_verdict, _, _, base_checks = _evaluate_checks(metrics, baseline_params, policy_name)
        mod_verdict, _, _, mod_checks = _evaluate_checks(metrics, modified_parameters, policy_name)
        stored_verdict = _normalize_verdict(dec.get("decision_type"), dec.get("status"))

        is_flipped = base_verdict != mod_verdict
        if not is_flipped:
            unchanged += 1
            continue

        # Classify flip direction
        flip_type = "other"
        if base_verdict == "APPROVED" and mod_verdict in ("REJECTED", "ESCALATED"):
            approved_to_rejected += 1
            flip_type = "approved_to_rejected"
        elif base_verdict in ("REJECTED", "ESCALATED") and mod_verdict == "APPROVED":
            rejected_to_approved += 1
            flip_type = "rejected_to_approved"
        else:
            other_flips += 1
            flip_type = f"{base_verdict.lower()}_to_{mod_verdict.lower()}"

        # Outcome & Human Override cross-reference
        real_outcome = (dec.get("real_outcome") or "").lower() or None
        is_override = bool(dec.get("is_human_override"))
        if is_override:
            human_overrides_matched += 1

        if real_outcome:
            outcomes_tracked_in_flips += 1
            if flip_type == "approved_to_rejected":
                if real_outcome in ADVERSE_OUTCOMES:
                    adverse_prevented += 1
                elif real_outcome in CLEAN_OUTCOMES:
                    clean_blocked += 1
            elif flip_type == "rejected_to_approved":
                if real_outcome in ADVERSE_OUTCOMES:
                    adverse_allowed += 1
                elif real_outcome in CLEAN_OUTCOMES:
                    clean_unlocked += 1

        # Build concise diff reason
        base_map = {c["rule_id"]: c for c in base_checks}
        changed_rules = [
            f"{c['label']}: {base_map.get(c['rule_id'], {}).get('status', '?')} → {c['status']}"
            for c in mod_checks
            if base_map.get(c["rule_id"], {}).get("status") != c["status"]
        ]

        entity_label = "Unknown Entity"
        entity_node: Optional[dict[str, Any]] = None
        for ent in entities:
            props = ent.get("properties") or {}
            name = props.get("name") or props.get("account_number")
            if name:
                entity_label = name
                entity_node = ent
                break

        flipped_cases.append(
            {
                "decision_id": dec_id,
                "category": dec.get("category") or "general",
                "entity_name": entity_label,
                "stored_verdict": stored_verdict,
                "baseline_verdict": base_verdict,
                "simulated_verdict": mod_verdict,
                "flip_type": flip_type,
                "flip_label": f"{base_verdict} → {mod_verdict}",
                "requested_amount": metrics["requested_amount"],
                "customer_risk_score": metrics["customer_risk_score"],
                "open_alerts_count": metrics["open_alerts_count"],
                "real_outcome": real_outcome,
                "is_human_override": is_override,
                "changed_rules": changed_rules,
                "reasoning": dec.get("reasoning") or "",
            }
        )

        # Keep up to 30 flipped cases in graph overlay so 2D/3D canvas stays crisp
        if len(flipped_decision_states) < 30:
            flipped_decision_states[dec_id] = {
                "original": base_verdict,
                "simulated": mod_verdict,
                "direction": "to_rejected" if flip_type == "approved_to_rejected" else "to_approved",
            }
            graph_nodes_map[dec_id] = {
                "id": dec_id,
                "labels": ["Decision"],
                "properties": {
                    "id": dec_id,
                    "decision_type": mod_verdict.lower(),
                    "original_verdict": base_verdict,
                    "simulated_verdict": mod_verdict,
                    "category": dec.get("category"),
                    "confidence_score": dec.get("confidence_score"),
                    "real_outcome": real_outcome,
                },
            }
            pol_edge_id = f"sim-pol-{dec_id}-{policy_id}"
            flipped_edge_ids.append(pol_edge_id)
            graph_rels.append(
                {
                    "id": pol_edge_id,
                    "type": "APPLIED_POLICY" if item.get("directly_applied") else "SIMULATED_POLICY",
                    "startNodeId": dec_id,
                    "endNodeId": policy_id,
                    "properties": {"flip": f"{base_verdict} -> {mod_verdict}"},
                }
            )
            if entity_node and entity_node.get("id"):
                eid = entity_node["id"]
                if eid not in graph_nodes_map:
                    graph_nodes_map[eid] = {
                        "id": eid,
                        "labels": entity_node.get("labels") or ["Person"],
                        "properties": entity_node.get("properties") or {},
                    }
                graph_rels.append(
                    {
                        "id": f"sim-about-{dec_id}-{eid}",
                        "type": "ABOUT",
                        "startNodeId": dec_id,
                        "endNodeId": eid,
                        "properties": {},
                    }
                )

    tradeoff_parts: list[str] = []
    if approved_to_rejected > 0:
        tradeoff_parts.append(
            f"{approved_to_rejected} previously approved case(s) would now be stopped or reviewed"
        )
    if rejected_to_approved > 0:
        tradeoff_parts.append(
            f"{rejected_to_approved} previously blocked case(s) would now pass"
        )
    if outcomes_tracked_in_flips > 0:
        tradeoff_parts.append(
            f"based on known real outcomes: {adverse_prevented} problem case(s) caught early, "
            f"{clean_blocked} good customer(s) blocked, {clean_unlocked} good customer(s) unlocked, "
            f"{adverse_allowed} risky case(s) allowed"
        )
    elif human_overrides_matched > 0:
        tradeoff_parts.append(f"{human_overrides_matched} affected case(s) were previously overridden by a human")

    tradeoff_summary = (
        "; ".join(tradeoff_parts) + "."
        if tradeoff_parts
        else "Changing this setting didn't change any past customer decisions."
    )

    return {
        "read_only": True,
        "policy": {
            "id": policy_id,
            "name": policy_name,
            "category": policy.get("category"),
            "description": policy.get("description"),
        },
        "baseline_parameters": baseline_params,
        "modified_parameters": modified_parameters,
        "parameter_notes": param_notes,
        "impact_summary": {
            "total_tested": total_tested,
            "total_flipped": approved_to_rejected + rejected_to_approved + other_flips,
            "approved_to_rejected": approved_to_rejected,
            "rejected_to_approved": rejected_to_approved,
            "other_flips": other_flips,
            "unchanged": unchanged,
        },
        "tradeoff_metrics": {
            "outcomes_tracked_in_flips": outcomes_tracked_in_flips,
            "adverse_prevented": adverse_prevented,
            "clean_blocked": clean_blocked,
            "adverse_allowed": adverse_allowed,
            "clean_unlocked": clean_unlocked,
            "human_overrides_matched": human_overrides_matched,
            "summary": tradeoff_summary,
        },
        "flipped_cases": flipped_cases,
        "graph_data": {
            "nodes": list(graph_nodes_map.values()),
            "relationships": graph_rels,
        },
        "overlay": {
            "mode": "policy_backtest",
            "read_only": True,
            "label": f"POLICY SANDBOX: {policy_name}",
            "modified_policy_ids": [policy_id],
            "flipped_decision_states": flipped_decision_states,
            "flipped_edge_ids": flipped_edge_ids,
        },
    }


def explain_policy_backtest(
    policy_name: str,
    baseline_parameters: dict[str, Any],
    modified_parameters: dict[str, Any],
    impact_summary: dict[str, Any],
    tradeoff_metrics: dict[str, Any],
    selected_case: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Selective AI commentary on a Policy Backtest or individual flipped case.
    Falls back to a clear deterministic brief if rate-limited.
    """
    try:
        if selected_case:
            prompt = (
                f"You are analyzing a READ-ONLY policy backtest for '{policy_name}'.\n"
                f"Baseline params: {json.dumps(baseline_parameters)}\n"
                f"Modified params: {json.dumps(modified_parameters)}\n"
                f"Selected flipped case: {json.dumps(selected_case)}\n"
                "Explain in 2-3 clear sentences why this historical case flipped under the shadow rule and any risk tradeoff."
            )
        else:
            prompt = (
                f"You are analyzing a READ-ONLY policy backtest for '{policy_name}'.\n"
                f"Baseline params: {json.dumps(baseline_parameters)}\n"
                f"Modified params: {json.dumps(modified_parameters)}\n"
                f"Impact summary: {json.dumps(impact_summary)}\n"
                f"Outcome tradeoffs: {json.dumps(tradeoff_metrics)}\n"
                "Give a concise 3-sentence executive tradeoff assessment (approval velocity vs. fraud/credit risk exposure)."
            )

        text, provider = llm_client.generate_text(prompt, temperature=0.2)
        if text:
            return {"explanation": text, "source": provider}
    except Exception:
        pass

    if selected_case:
        fallback = (
            f"Case for {selected_case.get('entity_name', 'customer')} ({format_inr(selected_case.get('requested_amount', 0))}, "
            f"risk {selected_case.get('customer_risk_score', 0):.2f}) flipped {selected_case.get('flip_label', '')} "
            f"because of: {', '.join(selected_case.get('changed_rules') or ['updated threshold limits'])}."
        )
    else:
        fallback = (
            f"Testing {policy_name} across {impact_summary.get('total_tested', 0)} historical cases produced "
            f"{impact_summary.get('approved_to_rejected', 0)} newly blocked/escalated case(s) and "
            f"{impact_summary.get('rejected_to_approved', 0)} newly approved case(s). "
            f"{tradeoff_metrics.get('summary', '')}"
        )
    return {"explanation": fallback, "source": "deterministic_fallback"}
