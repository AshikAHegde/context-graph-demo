"""
FastAPI application for the Context Graph platform.
Provides REST API endpoints for the frontend and agent interactions.
"""

import asyncio
from datetime import datetime, timezone
import json
import logging
import re
import traceback
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from sse_starlette.sse import EventSourceResponse

from .agent import ContextGraphAgent, _format_graph_data, get_graph_data_for_entity
from .audit_pdf import build_audit_dossier_data, render_audit_pdf
from .config import config
from .context_compressor import context_compressor
from .gemini_pool import gemini_pool
from .llm_fallback import grok_pool


def _json_default(obj):
    """Fallback JSON serializer for Neo4j DateTime/Date and custom objects."""
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


def _sse_json(payload) -> str:
    """Serialize SSE event payloads safely to JSON."""
    return json.dumps(payload, default=_json_default)
from .context_graph_client import context_graph_client
from .crypto_merkle import CRYPTO_DISCLAIMER, key_manager
from .gds_client import gds_client
from .zk_prover import verify_cross_bank_zk_proof
from .models import (
    AuditPdfExportRequest,
    BacktestExplainRequest,
    CaseWhatIfRequest,
    ChatRequest,
    ChatResponse,
    DecisionRequest,
    GraphData,
    HumanReviewRequest,
    OutcomeUpdateRequest,
    PolicyBacktestRequest,
    TibPreviewRequest,
    TippingPointRequest,
)
from .simulator import (
    evaluate_case_what_if,
    explain_policy_backtest,
    find_tipping_points,
    get_case_simulation_context_payload,
    list_simulation_policies,
    run_policy_backtest,
)
from .vector_client import build_decision_embedding_text, vector_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting Context Graph API...")
    if context_graph_client.verify_connectivity():
        logger.info("Connected to Neo4j successfully!")

        # Ensure all required indexes exist
        logger.info("Checking database indexes...")
        index_results = context_graph_client.ensure_indexes()
        if index_results["created"]:
            logger.info(f"Created indexes: {index_results['created']}")
        if index_results["existing"]:
            logger.info(f"Existing indexes: {len(index_results['existing'])} already present")
        if index_results["errors"]:
            logger.warning(f"Index errors: {index_results['errors']}")

        gds_client.refresh_gds_analyses()

    else:
        logger.warning("Could not connect to Neo4j")
    yield
    # Shutdown
    logger.info("Shutting down Context Graph API...")
    context_graph_client.close()
    gds_client.close()
    vector_client.close()
    grok_pool.close()


app = FastAPI(
    title="Context Graph API",
    description="Decision traces for AI agents using Neo4j",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "https://context-graph.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Audit-SHA256", "X-Audit-Report-Id"],
)


# ============================================
# HEALTH CHECK
# ============================================


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    neo4j_connected = context_graph_client.verify_connectivity()
    return {
        "status": "healthy" if neo4j_connected else "degraded",
        "neo4j_connected": neo4j_connected,
        "llm_providers": {
            "primary": "gemini",
            "gemini_configured": gemini_pool.count > 0,
            "gemini_model": config.gemini.chat_model,
            "fallback": config.grok.provider_name,
            "fallback_configured": config.grok.enabled and grok_pool.count > 0,
            "fallback_model": config.grok.chat_model,
        },
    }


# ============================================
# CHAT / AGENT ENDPOINTS
# ============================================


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message to the Gemini agent.
    Agent has access to context graph tools.
    """
    session_id = request.session_id or str(uuid.uuid4())
    logger.info(f"Chat request received: {request.message[:100]}...")

    try:
        # Convert conversation history to list of dicts
        history = [
            {"role": msg.role, "content": msg.content} for msg in request.conversation_history
        ]

        logger.info("Creating ContextGraphAgent...")
        async with ContextGraphAgent() as agent:
            logger.info("Agent connected, sending query...")
            result = await agent.query(
                request.message,
                conversation_history=history,
                tib_enabled=request.tib_enabled,
                tib_beta=request.tib_beta,
                max_context_tokens=request.max_context_tokens,
            )
            logger.info("Query completed successfully")

            return ChatResponse(
                response=result["response"],
                session_id=session_id,
                tool_calls=result.get("tool_calls", []),
                decisions_made=result.get("decisions_made", []),
                tib_telemetry=result.get("tib_telemetry"),
            )
    except Exception as e:
        logger.error(f"Chat error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Send a message to the Gemini agent with streaming response.
    Returns Server-Sent Events (SSE) for real-time streaming.
    """
    import asyncio

    session_id = request.session_id or str(uuid.uuid4())
    logger.info(f"Stream chat request received: {request.message[:100]}...")

    async def event_generator():
        try:
            # Convert conversation history to list of dicts
            history = [
                {"role": msg.role, "content": msg.content} for msg in request.conversation_history
            ]

            logger.info("Creating ContextGraphAgent for streaming...")
            async with ContextGraphAgent() as agent:
                logger.info("Agent connected, starting stream...")

                # Use an async queue to enable keep-alive pings during long operations
                event_queue: asyncio.Queue = asyncio.Queue()
                stream_done = asyncio.Event()

                async def process_agent_stream():
                    """Process agent events and put them in the queue."""
                    try:
                        async for event in agent.query_stream(
                            request.message,
                            conversation_history=history,
                            tib_enabled=request.tib_enabled,
                            tib_beta=request.tib_beta,
                            max_context_tokens=request.max_context_tokens,
                        ):
                            await event_queue.put(event)
                        await event_queue.put(None)  # Signal completion
                    except Exception as e:
                        await event_queue.put({"type": "error", "error": str(e)})
                        await event_queue.put(None)
                    finally:
                        stream_done.set()

                # Start processing in background
                agent_task = asyncio.create_task(process_agent_stream())

                try:
                    while True:
                        try:
                            # Wait for event with timeout for keep-alive
                            event = await asyncio.wait_for(event_queue.get(), timeout=15.0)

                            if event is None:
                                # Stream completed
                                break

                            # Send different event types
                            if event["type"] == "agent_context":
                                yield {
                                    "event": "agent_context",
                                    "data": _sse_json(event["context"]),
                                }
                            elif event["type"] == "text":
                                yield {
                                    "event": "text",
                                    "data": _sse_json({"content": event["content"]}),
                                }
                            elif event["type"] == "tool_use":
                                logger.info(f"Tool use: {event['name']}")
                                yield {
                                    "event": "tool_use",
                                    "data": _sse_json(
                                        {
                                            "name": event["name"],
                                            "input": event.get("input", {}),
                                        }
                                    ),
                                }
                            elif event["type"] == "tool_result":
                                logger.info(f"Tool result: {event['name']}")
                                yield {
                                    "event": "tool_result",
                                    "data": _sse_json(
                                        {
                                            "name": event["name"],
                                            "output": event.get("output"),
                                        }
                                    ),
                                }
                            elif event["type"] == "review_context":
                                yield {
                                    "event": "review_context",
                                    "data": _sse_json({"review_context": event["review_context"]}),
                                }
                            elif event["type"] == "simulation_context":
                                yield {
                                    "event": "simulation_context",
                                    "data": _sse_json({"simulation_context": event["simulation_context"]}),
                                }
                            elif event["type"] == "tib_telemetry":
                                yield {
                                    "event": "tib_telemetry",
                                    "data": _sse_json(
                                        {
                                            "tib_telemetry": event["telemetry"],
                                            "tib_overlay": event.get("overlay"),
                                        }
                                    ),
                                }
                            elif event["type"] == "done":
                                logger.info("Stream completed successfully")
                                yield {
                                    "event": "done",
                                    "data": _sse_json(
                                        {
                                            "session_id": session_id,
                                            "tool_calls": event.get("tool_calls", []),
                                            "decisions_made": event.get("decisions_made", []),
                                            "tib_telemetry": event.get("tib_telemetry"),
                                            "tib_overlay": event.get("tib_overlay"),
                                        }
                                    ),
                                }
                            elif event["type"] == "error":
                                logger.error(f"Agent error: {event.get('error')}")
                                yield {
                                    "event": "error",
                                    "data": _sse_json({"error": event.get("error")}),
                                }

                        except asyncio.TimeoutError:
                            # Send keep-alive ping to prevent connection timeout
                            yield {
                                "event": "ping",
                                "data": _sse_json({"keepalive": True}),
                            }
                finally:
                    # Ensure the agent task is cleaned up
                    if not agent_task.done():
                        agent_task.cancel()
                        try:
                            await agent_task
                        except asyncio.CancelledError:
                            pass

        except Exception as e:
            logger.error(f"Stream error: {traceback.format_exc()}")
            yield {
                "event": "error",
                "data": _sse_json({"error": str(e)}),
            }

    return EventSourceResponse(event_generator(), ping=20)


# ============================================
# CUSTOMER ENDPOINTS
# ============================================


@app.get("/api/customers/search")
async def search_customers(query: str, limit: int = 10):
    """Search for customers by name, email, or account number."""
    try:
        results = context_graph_client.search_customers(query, limit)
        return {"customers": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/customers/{customer_id}")
async def get_customer(customer_id: str):
    """Get a customer by ID with related entities."""
    customer = context_graph_client.get_customer(customer_id)
    if not customer:
        raise HTTPException(status_code=404, detail="Customer not found")
    return customer


@app.get("/api/customers/{customer_id}/decisions")
async def get_customer_decisions(
    customer_id: str,
    decision_type: Optional[str] = None,
    limit: int = 20,
):
    """Get all decisions about a customer."""
    try:
        decisions = context_graph_client.get_customer_decisions(customer_id, decision_type, limit)
        return {"decisions": decisions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# DECISION ENDPOINTS
# ============================================


@app.get("/api/decisions")
async def list_decisions(
    category: Optional[str] = None,
    decision_type: Optional[str] = None,
    review_status: Optional[str] = None,
    outcome_status: Optional[str] = None,
    is_human_override: Optional[bool] = None,
    limit: int = 20,
):
    """List recent decisions with optional review and outcome filters."""
    try:
        decisions = context_graph_client.list_decisions(
            category=category,
            decision_type=decision_type,
            review_status=review_status,
            outcome_status=outcome_status,
            is_human_override=is_human_override,
            limit=limit,
        )
        return {"decisions": decisions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/decisions/backfill-seals")
async def backfill_legacy_seals(limit: int = 50):
    """Seal unsealed legacy Decision nodes and label them as `legacy-sealed`."""
    try:
        return context_graph_client.backfill_legacy_seals(limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/decisions/review")
async def submit_human_review(request: HumanReviewRequest):
    """
    Persist a human-in-the-loop decision (with automatic override detection),
    link entities/policies/precedents, and immediately index it into vector search.
    """
    try:
        is_human_override = (
            request.human_decision.strip().lower()
            != request.ai_recommendation.strip().lower()
        )
        embedding_payload = {
            "category": request.category,
            "decision_type": request.human_decision,
            "reasoning": request.reasoning,
            "risk_factors": request.risk_factors,
            "ai_recommendation": request.ai_recommendation,
            "human_decision": request.human_decision,
            "is_human_override": is_human_override,
            "reviewed_by": request.reviewed_by,
            "reviewer_role": request.reviewer_role,
            "review_rationale": request.review_rationale,
        }
        reasoning_embedding = None
        try:
            embedding_text = build_decision_embedding_text(embedding_payload)
            reasoning_embedding = vector_client.generate_embedding(embedding_text)
        except Exception as emb_err:
            logger.warning(f"Could not generate review embedding: {emb_err}")

        decision_id = context_graph_client.record_decision(
            decision_type=request.human_decision,
            category=request.category,
            reasoning=request.reasoning,
            reasoning_summary=request.reasoning_summary,
            customer_id=request.customer_id,
            account_id=request.account_id,
            transaction_id=request.transaction_id,
            risk_factors=request.risk_factors,
            precedent_ids=request.precedent_ids,
            policy_ids=request.policy_ids,
            confidence_score=request.confidence_score,
            session_id=request.session_id,
            reasoning_embedding=reasoning_embedding,
            source_system="human_review",
            ai_recommendation=request.ai_recommendation,
            human_decision=request.human_decision,
            is_human_override=is_human_override,
            reviewed_by=request.reviewed_by,
            reviewer_role=request.reviewer_role,
            review_rationale=request.review_rationale,
            review_status="reviewed",
            outcome_status="pending",
        )

        decision = context_graph_client.get_decision(decision_id)
        graph_data = get_graph_data_for_entity(decision_id, depth=2)
        return {
            "success": True,
            "decision_id": decision_id,
            "is_human_override": is_human_override,
            "decision": decision,
            "graph_data": graph_data,
        }
    except Exception as e:
        logger.error(f"Human review error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.patch("/api/decisions/{decision_id}/outcome")
async def record_decision_outcome(decision_id: str, request: OutcomeUpdateRequest):
    """Record or update a real-world outcome on a decision and refresh its vector embedding."""
    try:
        existing = context_graph_client.get_decision(decision_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Decision not found")

        embedding_payload = {
            **existing,
            "real_outcome": request.real_outcome,
            "outcome_notes": request.outcome_notes,
        }
        reasoning_embedding = None
        try:
            embedding_text = build_decision_embedding_text(embedding_payload)
            reasoning_embedding = vector_client.generate_embedding(embedding_text)
        except Exception as emb_err:
            logger.warning(f"Could not refresh outcome embedding: {emb_err}")

        updated = context_graph_client.record_outcome(
            decision_id=decision_id,
            real_outcome=request.real_outcome,
            outcome_notes=request.outcome_notes,
            outcome_recorded_by=request.outcome_recorded_by,
            reasoning_embedding=reasoning_embedding,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Decision not found")

        full_decision = context_graph_client.get_decision(decision_id)
        graph_data = get_graph_data_for_entity(decision_id, depth=2)
        return {
            "success": True,
            "decision": full_decision,
            "graph_data": graph_data,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Outcome update error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/decisions/{decision_id}")
async def get_decision(decision_id: str):
    """Get a decision by ID with full context."""
    decision = context_graph_client.get_decision(decision_id)
    if not decision:
        raise HTTPException(status_code=404, detail="Decision not found")
    return decision


class ZkProofGenerateRequest(BaseModel):
    verifier_nonce: Optional[str] = Field(
        default=None,
        description="Verifier-supplied challenge nonce bound into Fiat-Shamir proofs",
    )
    max_risk_bps: int = Field(default=8500, ge=0, le=65535)
    min_confidence_bps: int = Field(default=5000, ge=0, le=10000)
    min_credit_score: int = Field(default=500, ge=0, le=1000)


class ZkProofVerifyRequest(BaseModel):
    proof_bundle: dict
    expected_verifier_nonce: Optional[str] = None
    trusted_public_key_hex: Optional[str] = None


@app.get("/api/decisions/{decision_id}/verify")
async def verify_decision_integrity_endpoint(decision_id: str):
    """Verify Decision Merkle-DAG root hash, frozen snapshot, Ed25519 signature, and attestations."""
    try:
        res = context_graph_client.verify_decision_integrity(decision_id)
        if res is None:
            raise HTTPException(status_code=404, detail="Decision not found")
        return res
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/decisions/{decision_id}/zk-proof")
async def generate_decision_zk_proof_endpoint(
    decision_id: str,
    request: ZkProofGenerateRequest,
):
    """Generate a PII-free Zero-Knowledge Proof bound to sealed commitments in G_context."""
    try:
        bundle = context_graph_client.generate_decision_zk_proof(
            decision_id,
            verifier_nonce=request.verifier_nonce,
            max_risk_bps=request.max_risk_bps,
            min_confidence_bps=request.min_confidence_bps,
            min_credit_score=request.min_credit_score,
        )
        if bundle is None:
            raise HTTPException(status_code=404, detail="Decision not found")
        return bundle
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/zk/verify")
async def verify_zk_proof_endpoint(request: ZkProofVerifyRequest):
    """Statelessly verify a Cross-Bank Zero-Knowledge Proof Bundle without PII."""
    try:
        return verify_cross_bank_zk_proof(
            request.proof_bundle,
            expected_verifier_nonce=request.expected_verifier_nonce,
            trusted_public_key_hex=request.trusted_public_key_hex,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/crypto/public-key")
async def get_institution_public_key():
    """Return the institution Ed25519 public key and prototype crypto notice."""
    return {
        "key_id": key_manager.key_id,
        "public_key_hex": key_manager.public_key_hex(),
        "public_key_pem": key_manager.public_key_pem(),
        "algorithm": "Ed25519 + SHA-256 Merkle-DAG + secp256k1 Pedersen/NIZK",
        "disclaimer": CRYPTO_DISCLAIMER,
    }


@app.post("/api/decisions")
async def create_decision(request: DecisionRequest):
    """Record a new decision."""
    try:
        # Generate reasoning embedding
        reasoning_embedding = None
        try:
            reasoning_embedding = vector_client.generate_embedding(request.reasoning)
        except Exception:
            pass

        decision_id = context_graph_client.record_decision(
            decision_type=request.decision_type,
            category=request.category,
            reasoning=request.reasoning,
            customer_id=request.customer_id,
            account_id=request.account_id,
            transaction_id=request.transaction_id,
            risk_factors=request.risk_factors,
            precedent_ids=request.precedent_ids,
            confidence_score=request.confidence_score,
            reasoning_embedding=reasoning_embedding,
        )
        return {"decision_id": decision_id, "success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/decisions/{decision_id}/similar")
async def find_similar_decisions(
    decision_id: str,
    limit: int = 5,
    similarity_type: str = "hybrid",
):
    """Find similar decisions using hybrid or semantic similarity."""
    try:
        results: list[dict] = []
        sim_mode = similarity_type

        try:
            hybrid = vector_client.find_similar_decisions_hybrid(decision_id, limit=limit)
            for item in hybrid:
                if item.get("id") != decision_id:
                    results.append(
                        {
                            "decision": item,
                            "similarity_score": float(item.get("combined_score") or 0.0),
                            "similarity_type": "hybrid",
                        }
                    )
        except Exception:
            results = []

        if not results:
            decision = context_graph_client.get_decision(decision_id)
            if decision and decision.get("reasoning"):
                semantic = vector_client.search_decisions_semantic(
                    query=decision["reasoning"],
                    limit=limit + 1,
                    category=decision.get("category"),
                )
                sim_mode = "semantic"
                for item in semantic:
                    if item.get("id") != decision_id:
                        results.append(
                            {
                                "decision": item,
                                "similarity_score": float(
                                    item.get("semantic_similarity")
                                    or item.get("combined_score")
                                    or 0.0
                                ),
                                "similarity_type": sim_mode,
                            }
                        )

        return results[:limit]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/decisions/{decision_id}/causal-chain")
async def get_causal_chain(decision_id: str, depth: int = 3):
    """Get the causal chain for a decision."""
    try:
        chain = context_graph_client.get_causal_chain(decision_id, "both", depth)
        return chain
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/decisions/search/precedents")
async def find_precedents(scenario: str, category: Optional[str] = None, limit: int = 5):
    """Find precedent decisions using hybrid search."""
    try:
        precedents = vector_client.find_precedents_hybrid(scenario, category, limit=limit)
        return {"precedents": precedents}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# POLICY ENDPOINTS
# ============================================


@app.get("/api/policies")
async def list_policies(category: Optional[str] = None):
    """List all policies, optionally filtered by category."""
    try:
        policies = context_graph_client.get_policies(category)
        return {"policies": policies}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/policies/{policy_id}")
async def get_policy(policy_id: str):
    """Get a policy by ID."""
    policy = context_graph_client.get_policy(policy_id)
    if not policy:
        raise HTTPException(status_code=404, detail="Policy not found")
    return policy


# ============================================
# GRAPH VISUALIZATION ENDPOINTS
# ============================================


@app.get("/api/graph", response_model=GraphData)
async def get_graph(
    center_node_id: Optional[str] = None,
    center_node_type: Optional[str] = None,
    depth: int = 2,
    include_decisions: bool = True,
    limit: int = 100,
):
    """Get graph data for NVL visualization."""
    try:
        graph = context_graph_client.get_graph_data(
            center_node_id=center_node_id,
            center_node_type=center_node_type,
            depth=depth,
            include_decisions=include_decisions,
            limit=limit,
        )
        return graph
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/graph/statistics")
async def get_statistics():
    """Get graph statistics."""
    try:
        stats = context_graph_client.get_statistics()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/graph/expand/{node_id}", response_model=GraphData)
async def expand_node(node_id: str, limit: int = 50):
    """Get all nodes connected to a given node (for graph expansion on double-click)."""
    try:
        graph = context_graph_client.get_connected_nodes(node_id=node_id, limit=limit)
        return graph
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/graph/relationships")
async def get_relationships_between(node_ids: list[str]):
    """Get all relationships between a set of nodes."""
    try:
        relationships = context_graph_client.get_relationships_between_nodes(node_ids)
        return {
            "relationships": [
                {
                    "id": rel.id,
                    "type": rel.type,
                    "startNodeId": rel.start_node_id,
                    "endNodeId": rel.end_node_id,
                    "properties": rel.properties,
                }
                for rel in relationships
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/graph/schema")
async def get_graph_schema():
    """Get the graph schema for visualization."""
    try:
        schema = context_graph_client.get_schema()
        return schema
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# GDS / ANALYTICS ENDPOINTS
# ============================================


@app.post("/api/analytics/fastrp")
async def run_fastrp_embeddings():
    """Generate FastRP embeddings for all nodes."""
    try:
        # Create projection
        projection = gds_client.create_decision_graph_projection()

        # Generate embeddings
        result = gds_client.generate_fastrp_embeddings()

        # Write back to database
        write_result = gds_client.write_fastrp_embeddings()

        return {
            "projection": projection,
            "embeddings": result,
            "written": write_result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/analytics/communities")
async def get_decision_communities():
    """Get detected decision communities."""
    try:
        communities = gds_client.detect_decision_communities()
        return {"communities": communities}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/analytics/influence")
async def get_influence_scores():
    """Get influence scores for decisions using PageRank."""
    try:
        scores = gds_client.calculate_influence_scores()
        return {"influence_scores": scores}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/analytics/fraud-patterns")
async def detect_fraud_patterns(
    account_id: Optional[str] = None,
    similarity_threshold: float = 0.7,
):
    """Detect potential fraud patterns."""
    try:
        patterns = gds_client.detect_fraud_patterns(account_id, similarity_threshold)
        return {"fraud_patterns": patterns}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/analytics/entity-resolution")
async def find_entity_matches(similarity_threshold: float = 0.7):
    """Find potential duplicate entities."""
    try:
        matches = gds_client.find_potential_duplicates(similarity_threshold)
        return {"entity_matches": matches}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/analytics/projections")
async def list_graph_projections():
    """List all GDS graph projections."""
    try:
        projections = gds_client.list_graph_projections()
        return {"projections": projections}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# VECTOR SEARCH ENDPOINTS
# ============================================


@app.get("/api/search/decisions")
async def search_decisions_semantic(
    query: str,
    category: Optional[str] = None,
    limit: int = 10,
):
    """Search decisions by semantic similarity."""
    try:
        results = vector_client.search_decisions_semantic(query, limit, category)
        return {"decisions": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/search/policies")
async def search_policies_semantic(query: str, limit: int = 5):
    """Search policies by semantic similarity."""
    try:
        results = vector_client.search_policies_semantic(query, limit)
        return {"policies": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/embeddings/batch-update")
async def batch_update_embeddings(limit: int = 100):
    """Generate embeddings for decisions that don't have them."""
    try:
        count = vector_client.batch_update_decision_embeddings(limit)
        return {"updated_count": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# READ-ONLY WHAT-IF & POLICY IMPACT SIMULATOR
# ============================================


@app.get("/api/simulate/case/{decision_id}/context")
async def get_simulation_case_context(decision_id: str):
    """Get read-only baseline scenario inputs & policy parameters for a decision."""
    try:
        payload = await asyncio.to_thread(get_case_simulation_context_payload, decision_id)
        if not payload:
            raise HTTPException(status_code=404, detail="Decision not found")
        return payload
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/simulate/what-if")
async def simulate_case_what_if(request: CaseWhatIfRequest):
    """Run a zero-mutation counterfactual simulation for a single decision."""
    try:
        result = await asyncio.to_thread(
            evaluate_case_what_if,
            request.decision_id,
            request.modified_inputs.model_dump(),
            request.use_ai_reasoning,
        )
        if not result:
            raise HTTPException(status_code=404, detail="Decision not found")
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/simulate/tipping-point")
async def simulate_case_tipping_point(request: TippingPointRequest):
    """Discover minimal counterfactual adjustments that flip a rejection/escalation."""
    try:
        current_inputs = (
            request.current_inputs.model_dump() if request.current_inputs else None
        )
        result = await asyncio.to_thread(
            find_tipping_points, request.decision_id, current_inputs
        )
        if not result:
            raise HTTPException(status_code=404, detail="Decision not found")
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/simulate/policies")
async def get_simulator_policies():
    """List Neo4j policies enriched with parsed baseline sandbox parameters."""
    try:
        policies = await asyncio.to_thread(list_simulation_policies)
        return {"read_only": True, "policies": policies}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/simulate/policy-backtest")
async def simulate_policy_backtest(request: PolicyBacktestRequest):
    """Replay modified policy parameters across historical decisions in memory."""
    try:
        result = await asyncio.to_thread(
            run_policy_backtest,
            request.policy_id,
            request.modified_parameters.model_dump(),
            request.category,
            request.limit,
        )
        if not result:
            raise HTTPException(status_code=404, detail="Policy not found")
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/simulate/policy-backtest/explain")
async def explain_simulator_policy_backtest(request: BacktestExplainRequest):
    """Selective on-demand AI narrative for a policy backtest or selected flipped case."""
    try:
        result = await asyncio.to_thread(
            explain_policy_backtest,
            request.policy_name,
            request.baseline_parameters.model_dump(),
            request.modified_parameters.model_dump(),
            request.impact_summary,
            request.tradeoff_metrics,
            request.selected_case,
        )
        return {"read_only": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# REGULATOR-READY AUDIT DOSSIER PDF EXPORT
# ============================================


def _build_and_render_audit_pdf(
    decision_id: Optional[str] = None,
    live_evaluation: Optional[dict] = None,
    graph_image_base64: Optional[str] = None,
) -> Optional[tuple[bytes, str, dict]]:
    """Build audit dossier from Neo4j / live evaluation and render PDF bytes."""
    dossier = build_audit_dossier_data(
        decision_id=decision_id,
        live_evaluation=live_evaluation,
        graph_image_base64=graph_image_base64,
    )
    if not dossier:
        return None
    pdf_bytes = render_audit_pdf(dossier)
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "", dossier["decision_id"])[:24] or "Decision"
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    filename = f"Audit_Dossier_{safe_id}_{date_str}.pdf"
    return pdf_bytes, filename, dossier


@app.get("/api/decisions/{decision_id}/audit-pdf")
async def download_decision_audit_pdf_get(decision_id: str):
    """Download regulator-ready Audit Dossier PDF for a persisted Neo4j decision."""
    try:
        rendered = await asyncio.to_thread(_build_and_render_audit_pdf, decision_id)
        if not rendered:
            raise HTTPException(status_code=404, detail="Decision not found")
        pdf_bytes, filename, dossier = rendered
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Audit-SHA256": dossier["sha256"],
                "X-Audit-Report-Id": dossier["report_id"],
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Audit PDF generation error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/decisions/{decision_id}/audit-pdf")
async def download_decision_audit_pdf_post(
    decision_id: str,
    request: Optional[AuditPdfExportRequest] = None,
):
    """Export regulator-ready Audit Dossier PDF for a persisted decision with optional graph snapshot."""
    try:
        live_eval = (
            request.live_evaluation.model_dump()
            if request and request.live_evaluation
            else None
        )
        img_b64 = request.graph_image_base64 if request else None
        rendered = await asyncio.to_thread(
            _build_and_render_audit_pdf, decision_id, live_eval, img_b64
        )
        if not rendered:
            raise HTTPException(status_code=404, detail="Decision not found")
        pdf_bytes, filename, dossier = rendered
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Audit-SHA256": dossier["sha256"],
                "X-Audit-Report-Id": dossier["report_id"],
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Audit PDF generation error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/audit-pdf/export")
async def export_unified_audit_pdf(request: AuditPdfExportRequest):
    """Unified Audit Dossier PDF export supporting persisted decisions and live chat evaluations."""
    if not request.decision_id and not request.live_evaluation:
        raise HTTPException(
            status_code=400,
            detail="Either decision_id or live_evaluation must be provided.",
        )
    try:
        live_eval = request.live_evaluation.model_dump() if request.live_evaluation else None
        rendered = await asyncio.to_thread(
            _build_and_render_audit_pdf,
            request.decision_id,
            live_eval,
            request.graph_image_base64,
        )
        if not rendered:
            raise HTTPException(status_code=404, detail="Decision or evaluation context not found")
        pdf_bytes, filename, dossier = rendered
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Audit-SHA256": dossier["sha256"],
                "X-Audit-Report-Id": dossier["report_id"],
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Audit PDF generation error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# TIB COMPRESSION PREVIEW ENDPOINT (READ-ONLY)
# ============================================


@app.post("/api/tib/compress-preview")
async def preview_tib_compression(request: TibPreviewRequest):
    """
    Read-only debug & comparison endpoint for Topological Information Bottleneck (TIB).
    Returns exact before/after subgraph diff, telemetry, overlay, and prompt previews
    without mutating Neo4j or invoking any LLM.
    """
    try:
        def _run_preview():
            anchor_ids = context_graph_client.resolve_tib_preview_anchors(
                query=request.query,
                entity_id=request.entity_id,
                limit=4,
            )
            if not anchor_ids:
                return None

            graph_model, node_embs, anchor_eids = context_graph_client.get_candidate_subgraph_for_entities(
                ids=anchor_ids,
                depth=request.depth,
                primary_limit=25,
                total_limit=request.limit,
            )
            formatted_graph = _format_graph_data(graph_model)

            q_emb = None
            try:
                q_emb = vector_client.generate_embedding(request.query)
            except Exception:
                q_emb = None

            merged_anchors = list(dict.fromkeys([*anchor_eids, *anchor_ids]))
            compressed = context_compressor.compress_subgraph(
                graph_data=formatted_graph,
                query_text=request.query,
                query_embedding=q_emb,
                node_embeddings=node_embs,
                anchor_ids=merged_anchors,
                beta=request.tib_beta,
                max_context_tokens=request.max_context_tokens,
                tib_enabled=request.tib_enabled,
            )
            return {
                "read_only": True,
                "anchors_resolved": anchor_ids,
                "telemetry": compressed["telemetry"],
                "overlay": compressed["tib_overlay"],
                "candidate_graph": compressed["candidate_graph"],
                "compressed_graph": compressed["compressed_graph"],
                "raw_prompt_preview": compressed["raw_context_text"],
                "compressed_prompt_preview": compressed["compressed_context_text"],
            }

        payload = await asyncio.to_thread(_run_preview)
        if not payload:
            raise HTTPException(
                status_code=404,
                detail="No matching anchor entities or candidate subgraph found for query.",
            )
        return payload
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"TIB preview error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.host, port=config.port)
