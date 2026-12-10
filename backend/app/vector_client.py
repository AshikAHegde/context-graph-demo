"""
Neo4j vector search client.
Handles semantic similarity using text embeddings and hybrid search.
Uses Google Gemini text-embedding-004 for generating embeddings.
"""

from collections import OrderedDict
import hashlib
import logging
import threading
import time
from typing import Optional

from google import genai
from google.genai import types
from neo4j import GraphDatabase

from .config import config
from .context_graph_client import convert_neo4j_value
from .gemini_pool import gemini_embedding_pool, gemini_pool

logger = logging.getLogger(__name__)


NEGATIVE_OUTCOMES = {
    "loan_defaulted",
    "fraud_confirmed",
    "escalated_issue",
    "loss_incurred",
    "policy_breach",
    "defaulted",
    "fraud",
}

POSITIVE_OUTCOMES = {
    "loan_repaid",
    "false_positive",
    "compliant",
    "no_issue",
    "cleared",
    "repaid",
    "compliant_no_issue",
}


def classify_outcome_sentiment(real_outcome: Optional[str]) -> str:
    """Classify a recorded real-world outcome into positive/negative/neutral/unknown."""
    if not real_outcome:
        return "unknown"
    normalized = real_outcome.strip().lower().replace(" ", "_")
    if normalized in NEGATIVE_OUTCOMES or "default" in normalized or "fraud_confirmed" in normalized:
        return "negative"
    if normalized in POSITIVE_OUTCOMES or "repaid" in normalized or "false_positive" in normalized or "compliant" in normalized:
        return "positive"
    return "neutral"


def build_decision_embedding_text(decision: dict) -> str:
    """Build enriched text representation combining case reasoning, human review/override, and real outcome."""
    parts = [
        f"Category: {decision.get('category', 'unknown')}",
        f"Decision: {decision.get('human_decision') or decision.get('decision_type', 'unknown')}",
    ]
    risk_factors = decision.get("risk_factors") or []
    if risk_factors:
        parts.append(f"Risk factors: {', '.join(str(r) for r in risk_factors)}")

    reasoning = decision.get("reasoning") or decision.get("reasoning_summary") or ""
    if reasoning:
        parts.append(f"Case reasoning: {reasoning}")

    if decision.get("human_decision") or decision.get("review_rationale"):
        ai_rec = decision.get("ai_recommendation")
        human_dec = decision.get("human_decision")
        override_tag = " [HUMAN OVERRIDE]" if decision.get("is_human_override") else ""
        reviewer = decision.get("reviewed_by") or "Reviewer"
        role = decision.get("reviewer_role")
        reviewer_label = f"{reviewer} ({role})" if role else reviewer
        parts.append(
            f"Human review{override_tag}: {reviewer_label} chose {human_dec}"
            + (f" (AI recommended {ai_rec})" if ai_rec else "")
        )
        if decision.get("review_rationale"):
            parts.append(f"Human rationale: {decision['review_rationale']}")

    if decision.get("real_outcome"):
        sentiment = classify_outcome_sentiment(decision["real_outcome"])
        parts.append(f"Verified real-world outcome ({sentiment}): {decision['real_outcome']}")
        if decision.get("outcome_notes"):
            parts.append(f"Outcome notes: {decision['outcome_notes']}")

    return "\n".join(parts)


def _enrich_precedent_record(record_dict: dict) -> dict:
    """Attach outcome sentiment, learning signal, and outcome-aware score boost."""
    converted = convert_neo4j_value(record_dict)
    base_score = float(converted.get("semantic_similarity") or converted.get("combined_score") or 0.0)
    real_outcome = converted.get("real_outcome")
    sentiment = classify_outcome_sentiment(real_outcome)
    is_override = bool(converted.get("is_human_override"))

    signals: list[str] = []
    boost = 0.0

    if is_override:
        boost += 0.02
        signals.append(
            f"Human Override: {converted.get('reviewed_by') or 'Reviewer'} chose "
            f"{converted.get('human_decision')} instead of AI recommendation {converted.get('ai_recommendation')}"
        )

    if real_outcome:
        boost += 0.04
        if sentiment == "negative":
            signals.append(
                f"ADVERSE OUTCOME WARNING ({real_outcome}): exercise heightened caution if current case resembles this precedent"
            )
        elif sentiment == "positive":
            signals.append(f"VERIFIED POSITIVE OUTCOME ({real_outcome})")
        else:
            signals.append(f"VERIFIED OUTCOME ({real_outcome})")

    converted["outcome_sentiment"] = sentiment
    converted["learning_signal"] = " | ".join(signals) if signals else None
    converted["combined_score"] = min(1.0, round(base_score + boost, 6))
    return converted


class VectorClient:
    """Neo4j vector search client for semantic similarity with multi-key failover."""

    def __init__(self):
        self.driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.username, config.neo4j.password),
        )
        self.database = config.neo4j.database
        self.embedding_model = config.gemini.embedding_model
        self.embedding_dimensions = config.gemini.embedding_dimensions
        self._cache_lock = threading.Lock()
        self._embedding_cache: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()
        self._cache_maxsize = 512
        self._cache_ttl_seconds = 3600.0

    def _ensure_cache(self):
        if not hasattr(self, "_cache_lock"):
            self._cache_lock = threading.Lock()
            self._embedding_cache = OrderedDict()
            self._cache_maxsize = 512
            self._cache_ttl_seconds = 3600.0

    def _cache_key(self, text: str) -> str:
        model = getattr(self, "embedding_model", config.gemini.embedding_model)
        dims = getattr(self, "embedding_dimensions", config.gemini.embedding_dimensions)
        return hashlib.sha256(f"{model}:{dims}:{text}".encode("utf-8")).hexdigest()

    def _get_cached_embedding(self, text: str) -> Optional[list[float]]:
        self._ensure_cache()
        key = self._cache_key(text)
        now = time.monotonic()
        with self._cache_lock:
            entry = self._embedding_cache.get(key)
            if not entry:
                return None
            expires_at, vec = entry
            if expires_at <= now:
                self._embedding_cache.pop(key, None)
                return None
            self._embedding_cache.move_to_end(key)
            return list(vec)

    def _put_cached_embedding(self, text: str, vec: list[float]) -> None:
        self._ensure_cache()
        key = self._cache_key(text)
        expires_at = time.monotonic() + self._cache_ttl_seconds
        with self._cache_lock:
            self._embedding_cache[key] = (expires_at, list(vec))
            self._embedding_cache.move_to_end(key)
            while len(self._embedding_cache) > self._cache_maxsize:
                self._embedding_cache.popitem(last=False)

    def _embed_with_pool_fallback(
        self,
        contents,
        config_params: types.EmbedContentConfig,
    ):
        """Try dedicated embedding pool first, falling back to primary gemini_pool if distinct."""
        model = getattr(self, "embedding_model", config.gemini.embedding_model)
        if gemini_embedding_pool is not gemini_pool and gemini_embedding_pool.count > 0:
            try:
                return gemini_embedding_pool.embed_content(
                    model=model,
                    contents=contents,
                    config=config_params,
                )
            except Exception as emb_exc:
                if gemini_pool.count > 0:
                    logger.warning(
                        f"Dedicated embedding key pool failed ({emb_exc}); falling back to primary Gemini key pool."
                    )
                    return gemini_pool.embed_content(
                        model=model,
                        contents=contents,
                        config=config_params,
                    )
                raise
        return gemini_pool.embed_content(
            model=model,
            contents=contents,
            config=config_params,
        )

    def close(self):
        self.driver.close()

    # ============================================
    # EMBEDDING GENERATION
    # ============================================

    def generate_embedding(self, text: str) -> list[float]:
        """Generate an embedding for the given text using dedicated key pool + LRU cache."""
        normalized = text.strip() if isinstance(text, str) else str(text)
        cached = self._get_cached_embedding(normalized)
        if cached is not None:
            return cached

        dims = getattr(self, "embedding_dimensions", config.gemini.embedding_dimensions)
        config_params = types.EmbedContentConfig(output_dimensionality=dims)
        response = self._embed_with_pool_fallback(normalized, config_params)
        vec = list(response.embeddings[0].values)
        self._put_cached_embedding(normalized, vec)
        return vec

    def generate_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts using dedicated key pool + cache."""
        dims = getattr(self, "embedding_dimensions", config.gemini.embedding_dimensions)
        config_params = types.EmbedContentConfig(output_dimensionality=dims)
        results: list[Optional[list[float]]] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, raw_text in enumerate(texts):
            norm = raw_text.strip() if isinstance(raw_text, str) else str(raw_text)
            cached = self._get_cached_embedding(norm)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(norm)

        if missing_texts:
            response = self._embed_with_pool_fallback(missing_texts, config_params)
            for idx, norm_text, emb in zip(missing_indices, missing_texts, response.embeddings):
                vec = list(emb.values)
                self._put_cached_embedding(norm_text, vec)
                results[idx] = vec

        return [vec if vec is not None else [] for vec in results]

    # ============================================
    # SEMANTIC SEARCH
    # ============================================

    def _keyword_fallback_decisions(
        self,
        query: str,
        category: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict]:
        """Fallback Cypher keyword search when Gemini embeddings are unavailable."""
        tokens = [t.strip(".,!?;:\"'()").lower() for t in query.split() if len(t.strip(".,!?;:\"'()")) > 2]
        category_filter = "AND d.category = $category" if category else ""
        fetch_limit = max(limit * 4, 25)

        with self.driver.session(database=self.database) as session:
            result = session.run(
                f"""
                MATCH (d:Decision)
                WHERE true {category_filter}
                WITH d,
                     toLower(
                         coalesce(d.reasoning, '') + ' ' +
                         coalesce(d.reasoning_summary, '') + ' ' +
                         coalesce(d.decision_type, '') + ' ' +
                         coalesce(d.category, '')
                     ) AS haystack
                WITH d,
                     size([t IN $tokens WHERE haystack CONTAINS t]) AS matched_terms
                WHERE size($tokens) = 0 OR matched_terms > 0
                WITH d,
                     CASE
                         WHEN size($tokens) = 0 THEN 0.5
                         ELSE toFloat(matched_terms) / toFloat(size($tokens))
                     END AS fallback_score
                RETURN d.id AS id,
                       d.decision_type AS decision_type,
                       d.category AS category,
                       d.status AS status,
                       d.reasoning AS reasoning,
                       d.reasoning_summary AS reasoning_summary,
                       d.decision_timestamp AS decision_timestamp,
                       d.confidence_score AS confidence_score,
                       d.risk_factors AS risk_factors,
                       d.ai_recommendation AS ai_recommendation,
                       d.human_decision AS human_decision,
                       d.is_human_override AS is_human_override,
                       d.reviewed_by AS reviewed_by,
                       d.reviewer_role AS reviewer_role,
                       d.review_rationale AS review_rationale,
                       d.reviewed_at AS reviewed_at,
                       d.review_status AS review_status,
                       d.real_outcome AS real_outcome,
                       d.outcome_status AS outcome_status,
                       d.outcome_notes AS outcome_notes,
                       d.outcome_recorded_at AS outcome_recorded_at,
                       fallback_score AS semantic_similarity,
                       fallback_score AS combined_score,
                       null AS structural_similarity
                ORDER BY fallback_score DESC, d.decision_timestamp DESC
                LIMIT $fetch_limit
                """,
                {"tokens": tokens[:12], "category": category, "fetch_limit": fetch_limit},
            )
            enriched = [_enrich_precedent_record(dict(record)) for record in result]
            enriched.sort(key=lambda r: r.get("combined_score", 0.0), reverse=True)
            return enriched[:limit]

    def search_decisions_semantic(
        self,
        query: str,
        limit: int = 10,
        category: Optional[str] = None,
    ) -> list[dict]:
        """Search decisions by semantic similarity to query (with keyword fallback)."""
        try:
            query_embedding = self.generate_embedding(query)
        except Exception as exc:
            logger.warning(f"Gemini embedding failed in search_decisions_semantic ({exc}); using Cypher keyword fallback.")
            return self._keyword_fallback_decisions(query=query, category=category, limit=limit)

        category_filter = "AND d.category = $category" if category else ""
        fetch_limit = max(limit * 4, 25)

        with self.driver.session(database=self.database) as session:
            result = session.run(
                f"""
                CALL db.index.vector.queryNodes(
                    'decision_reasoning_idx',
                    $fetch_limit,
                    $query_embedding
                ) YIELD node AS d, score
                WHERE d:Decision {category_filter}
                RETURN d.id AS id,
                       d.decision_type AS decision_type,
                       d.category AS category,
                       d.status AS status,
                       d.reasoning AS reasoning,
                       d.reasoning_summary AS reasoning_summary,
                       d.decision_timestamp AS decision_timestamp,
                       d.confidence_score AS confidence_score,
                       d.risk_factors AS risk_factors,
                       d.ai_recommendation AS ai_recommendation,
                       d.human_decision AS human_decision,
                       d.is_human_override AS is_human_override,
                       d.reviewed_by AS reviewed_by,
                       d.reviewer_role AS reviewer_role,
                       d.review_rationale AS review_rationale,
                       d.reviewed_at AS reviewed_at,
                       d.review_status AS review_status,
                       d.real_outcome AS real_outcome,
                       d.outcome_status AS outcome_status,
                       d.outcome_notes AS outcome_notes,
                       d.outcome_recorded_at AS outcome_recorded_at,
                       score AS semantic_similarity
                ORDER BY score DESC
                """,
                {
                    "query_embedding": query_embedding,
                    "fetch_limit": fetch_limit,
                    "category": category,
                },
            )
            enriched = [_enrich_precedent_record(dict(record)) for record in result]
            enriched.sort(key=lambda r: r.get("combined_score", 0.0), reverse=True)
            return enriched[:limit]

    def search_policies_semantic(
        self,
        query: str,
        limit: int = 5,
    ) -> list[dict]:
        """Search policies by semantic similarity."""
        query_embedding = self.generate_embedding(query)

        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                CALL db.index.vector.queryNodes(
                    'policy_description_idx',
                    $limit,
                    $query_embedding
                ) YIELD node, score
                RETURN node.id AS id,
                       node.name AS name,
                       node.description AS description,
                       node.category AS category,
                       score AS semantic_similarity
                ORDER BY score DESC
                """,
                {"query_embedding": query_embedding, "limit": limit},
            )
            return [convert_neo4j_value(dict(record)) for record in result]

    # ============================================
    # HYBRID SEARCH (Semantic + Structural)
    # ============================================

    def find_precedents_hybrid(
        self,
        scenario: str,
        category: Optional[str] = None,
        semantic_weight: float = 0.6,
        structural_weight: float = 0.4,
        limit: int = 5,
    ) -> list[dict]:
        """
        Find precedent decisions using semantic similarity enriched with
        human overrides and verified real-world outcomes (falls back to keyword search
        if Gemini embeddings fail).
        """
        try:
            query_embedding = self.generate_embedding(scenario)
        except Exception as exc:
            logger.warning(f"Gemini embedding failed in find_precedents_hybrid ({exc}); using Cypher keyword fallback.")
            return self._keyword_fallback_decisions(query=scenario, category=category, limit=limit)

        category_filter = "AND d.category = $category" if category else ""
        fetch_limit = max(limit * 4, 25)

        with self.driver.session(database=self.database) as session:
            result = session.run(
                f"""
                CALL db.index.vector.queryNodes(
                    'decision_reasoning_idx',
                    $fetch_limit,
                    $query_embedding
                ) YIELD node AS d, score AS semantic_score
                WHERE d:Decision {category_filter}
                RETURN d.id AS id,
                       d.decision_type AS decision_type,
                       d.category AS category,
                       d.status AS status,
                       d.reasoning AS reasoning,
                       d.reasoning_summary AS reasoning_summary,
                       d.decision_timestamp AS decision_timestamp,
                       d.confidence_score AS confidence_score,
                       d.risk_factors AS risk_factors,
                       d.ai_recommendation AS ai_recommendation,
                       d.human_decision AS human_decision,
                       d.is_human_override AS is_human_override,
                       d.reviewed_by AS reviewed_by,
                       d.reviewer_role AS reviewer_role,
                       d.review_rationale AS review_rationale,
                       d.reviewed_at AS reviewed_at,
                       d.review_status AS review_status,
                       d.real_outcome AS real_outcome,
                       d.outcome_status AS outcome_status,
                       d.outcome_notes AS outcome_notes,
                       d.outcome_recorded_at AS outcome_recorded_at,
                       semantic_score AS combined_score,
                       semantic_score AS semantic_similarity,
                       null AS structural_similarity
                ORDER BY semantic_score DESC
                """,
                {
                    "query_embedding": query_embedding,
                    "category": category,
                    "fetch_limit": fetch_limit,
                },
            )
            enriched = [_enrich_precedent_record(dict(record)) for record in result]
            enriched.sort(key=lambda r: r.get("combined_score", 0.0), reverse=True)
            return enriched[:limit]

    def find_similar_decisions_hybrid(
        self,
        decision_id: str,
        semantic_weight: float = 0.5,
        structural_weight: float = 0.5,
        limit: int = 5,
    ) -> list[dict]:
        """
        Find decisions similar to a given decision using hybrid similarity.
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                // Get the source decision
                MATCH (source:Decision {id: $decision_id})
                // Ensure valid embeddings exist
                WHERE any(val in source.fastrp_embedding WHERE val <> 0.0)
                AND any(val in source.reasoning_embedding WHERE val <> 0.0)
                // Use union to find both most semantically and structurally similar
                CALL (source) {

                    // Find semantically similar
                    CALL db.index.vector.queryNodes(
                        'decision_reasoning_idx',
                        $limit * 2 + 1,
                        source.reasoning_embedding
                    ) YIELD node, score AS semantic_score
                    WHERE node <> source
                    AND any(val in node.fastrp_embedding WHERE val <> 0.0)
                    RETURN node, semantic_score, vector.similarity.cosine(source.fastrp_embedding, node.fastrp_embedding) AS structural_score

                    UNION

                    // Find structurally similar
                    CALL db.index.vector.queryNodes(
                        'decision_fastrp_idx',
                        $limit * 2 + 1,
                        source.fastrp_embedding
                    ) YIELD node, score AS structural_score
                    WHERE node <> source
                    AND any(val in node.reasoning_embedding WHERE val <> 0.0)
                    RETURN node, vector.similarity.cosine(source.reasoning_embedding, node.reasoning_embedding) AS semantic_score, structural_score
                }

                WITH node AS decision, semantic_score, structural_score,
                     (semantic_score * $semantic_weight + structural_score * $structural_weight) AS combined_score
                ORDER BY combined_score DESC
                LIMIT $limit
                
                RETURN decision.id AS id,
                       decision.decision_type AS decision_type,
                       decision.category AS category,
                       decision.reasoning_summary AS reasoning_summary,
                       decision.decision_timestamp AS decision_timestamp,
                       combined_score,
                       semantic_score AS semantic_similarity,
                       structural_score AS structural_similarity
                """,
                {
                    "decision_id": decision_id,
                    "semantic_weight": semantic_weight,
                    "structural_weight": structural_weight,
                    "limit": limit,
                },
            )
            return [convert_neo4j_value(dict(record)) for record in result]

    # ============================================
    # EMBEDDING STORAGE
    # ============================================

    def update_decision_reasoning_embedding(
        self,
        decision_id: str,
        reasoning: str,
    ) -> bool:
        """Generate and store reasoning embedding for a decision."""
        embedding = self.generate_embedding(reasoning)

        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (d:Decision {id: $decision_id})
                SET d.reasoning_embedding = $embedding
                RETURN d.id AS id
                """,
                {"decision_id": decision_id, "embedding": embedding},
            )
            return result.single() is not None

    def update_policy_description_embedding(
        self,
        policy_id: str,
        description: str,
    ) -> bool:
        """Generate and store description embedding for a policy."""
        embedding = self.generate_embedding(description)

        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (p:Policy {id: $policy_id})
                SET p.description_embedding = $embedding
                RETURN p.id AS id
                """,
                {"policy_id": policy_id, "embedding": embedding},
            )
            return result.single() is not None


# Singleton instance
vector_client = VectorClient()
