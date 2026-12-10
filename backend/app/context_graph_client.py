"""
Neo4j client for context graph operations.
Handles entities, decisions, and causal relationships.
"""

import uuid
from datetime import date, datetime
from typing import Any, Optional

from neo4j import AsyncGraphDatabase, GraphDatabase
from neo4j.exceptions import ServiceUnavailable
from neo4j.graph import Node as Neo4jNode
from neo4j.time import Date as Neo4jDate
from neo4j.time import DateTime as Neo4jDateTime
from neo4j.time import Duration as Neo4jDuration
from neo4j.time import Time as Neo4jTime

from .config import config
from .models import (
    Account,
    CausalChain,
    Decision,
    GraphData,
    GraphNode,
    GraphRelationship,
    Person,
    Transaction,
)


EMBEDDING_PROPERTY_KEYS = {
    "reasoning_embedding",
    "fastrp_embedding",
    "fast_rp_embedding",
    "description_embedding",
    "embedding",
}


def convert_neo4j_value(value: Any) -> Any:
    """Convert Neo4j types to JSON-serializable Python types."""
    if isinstance(value, (Neo4jDateTime, Neo4jDate, Neo4jTime, datetime, date)):
        return value.isoformat()
    elif isinstance(value, Neo4jDuration):
        return str(value)
    elif isinstance(value, Neo4jNode):
        return convert_node_properties(dict(value))
    elif isinstance(value, (list, tuple)):
        return [convert_neo4j_value(v) for v in value]
    elif isinstance(value, dict):
        return {
            k: convert_neo4j_value(v)
            for k, v in value.items()
            if k not in EMBEDDING_PROPERTY_KEYS
        }
    return value


def convert_node_properties(props: dict) -> dict:
    """Convert all properties in a node to JSON-serializable types, omitting large embeddings."""
    return {
        k: convert_neo4j_value(v)
        for k, v in props.items()
        if k not in EMBEDDING_PROPERTY_KEYS
    }


class ContextGraphClient:
    """Neo4j client for context graph operations."""

    def __init__(self):
        self.driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.username, config.neo4j.password),
        )
        self.database = config.neo4j.database

    def close(self):
        self.driver.close()

    def ensure_indexes(self) -> dict:
        """Ensure all required indexes exist, creating them if necessary."""
        results = {"created": [], "existing": [], "errors": []}

        # Define required indexes
        indexes = [
            # Constraints (unique IDs)
            (
                "constraint",
                "person_id_unique",
                "CREATE CONSTRAINT person_id_unique IF NOT EXISTS FOR (p:Person) REQUIRE p.id IS UNIQUE",
            ),
            (
                "constraint",
                "account_id_unique",
                "CREATE CONSTRAINT account_id_unique IF NOT EXISTS FOR (a:Account) REQUIRE a.id IS UNIQUE",
            ),
            (
                "constraint",
                "transaction_id_unique",
                "CREATE CONSTRAINT transaction_id_unique IF NOT EXISTS FOR (t:Transaction) REQUIRE t.id IS UNIQUE",
            ),
            (
                "constraint",
                "decision_id_unique",
                "CREATE CONSTRAINT decision_id_unique IF NOT EXISTS FOR (d:Decision) REQUIRE d.id IS UNIQUE",
            ),
            (
                "constraint",
                "policy_id_unique",
                "CREATE CONSTRAINT policy_id_unique IF NOT EXISTS FOR (p:Policy) REQUIRE p.id IS UNIQUE",
            ),
            (
                "constraint",
                "employee_id_unique",
                "CREATE CONSTRAINT employee_id_unique IF NOT EXISTS FOR (e:Employee) REQUIRE e.id IS UNIQUE",
            ),
            (
                "constraint",
                "organization_id_unique",
                "CREATE CONSTRAINT organization_id_unique IF NOT EXISTS FOR (o:Organization) REQUIRE o.id IS UNIQUE",
            ),
            # Text indexes for search
            (
                "index",
                "person_name_idx",
                "CREATE INDEX person_name_idx IF NOT EXISTS FOR (p:Person) ON (p.normalized_name)",
            ),
            (
                "index",
                "account_number_idx",
                "CREATE INDEX account_number_idx IF NOT EXISTS FOR (a:Account) ON (a.account_number)",
            ),
            (
                "index",
                "decision_type_category_idx",
                "CREATE INDEX decision_type_category_idx IF NOT EXISTS FOR (d:Decision) ON (d.decision_type, d.category)",
            ),
            (
                "index",
                "decision_timestamp_idx",
                "CREATE INDEX decision_timestamp_idx IF NOT EXISTS FOR (d:Decision) ON (d.decision_timestamp)",
            ),
            (
                "index",
                "decision_review_status_idx",
                "CREATE INDEX decision_review_status_idx IF NOT EXISTS FOR (d:Decision) ON (d.review_status)",
            ),
            (
                "index",
                "decision_outcome_status_idx",
                "CREATE INDEX decision_outcome_status_idx IF NOT EXISTS FOR (d:Decision) ON (d.outcome_status)",
            ),
            (
                "index",
                "decision_human_override_idx",
                "CREATE INDEX decision_human_override_idx IF NOT EXISTS FOR (d:Decision) ON (d.is_human_override)",
            ),
            (
                "index",
                "policy_category_idx",
                "CREATE INDEX policy_category_idx IF NOT EXISTS FOR (p:Policy) ON (p.category)",
            ),
            # Vector indexes for semantic search (768 dims for Gemini text-embedding-004)
            (
                "vector",
                "decision_reasoning_idx",
                """
                CREATE VECTOR INDEX decision_reasoning_idx IF NOT EXISTS
                FOR (d:Decision) ON (d.reasoning_embedding)
                OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}}
            """,
            ),
            (
                "vector",
                "policy_description_idx",
                """
                CREATE VECTOR INDEX policy_description_idx IF NOT EXISTS
                FOR (p:Policy) ON (p.description_embedding)
                OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}}
            """,
            ),
            # Vector indexes for FastRP structural embeddings (128 dims)
            (
                "vector",
                "decision_fastrp_idx",
                """
                CREATE VECTOR INDEX decision_fastrp_idx IF NOT EXISTS
                FOR (d:Decision) ON (d.fastrp_embedding)
                OPTIONS {indexConfig: {`vector.dimensions`: 128, `vector.similarity_function`: 'cosine'}}
            """,
            ),
            (
                "vector",
                "person_fastrp_idx",
                """
                CREATE VECTOR INDEX person_fastrp_idx IF NOT EXISTS
                FOR (p:Person) ON (p.fastrp_embedding)
                OPTIONS {indexConfig: {`vector.dimensions`: 128, `vector.similarity_function`: 'cosine'}}
            """,
            ),
            (
                "vector",
                "account_fastrp_idx",
                """
                CREATE VECTOR INDEX account_fastrp_idx IF NOT EXISTS
                FOR (a:Account) ON (a.fastrp_embedding)
                OPTIONS {indexConfig: {`vector.dimensions`: 128, `vector.similarity_function`: 'cosine'}}
            """,
            ),
        ]

        with self.driver.session(database=self.database) as session:
            for index_type, name, cypher in indexes:
                try:
                    session.run(cypher.strip())
                    results["created"].append(f"{index_type}:{name}")
                except Exception as e:
                    error_msg = str(e)
                    if "already exists" in error_msg.lower() or "equivalent" in error_msg.lower():
                        results["existing"].append(f"{index_type}:{name}")
                    else:
                        results["errors"].append(f"{index_type}:{name} - {error_msg}")

        return results

    def verify_connectivity(self) -> bool:
        """Verify connection to Neo4j."""
        try:
            self.driver.verify_connectivity()
            return True
        except ServiceUnavailable:
            return False

    # ============================================
    # CUSTOMER/PERSON OPERATIONS
    # ============================================

    def search_customers(self, query: str, limit: int = 10) -> list[dict]:
        """Search for customers by name, email, or account number."""
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (p:Person)
                WHERE toLower(p.name) CONTAINS toLower($query)
                   OR toLower(p.email) CONTAINS toLower($query)
                   OR EXISTS {
                       MATCH (p)-[:OWNS|OWNS_ACCOUNT]->(a:Account)
                       WHERE a.account_number CONTAINS $query
                   }
                OPTIONAL MATCH (p)-[:OWNS|OWNS_ACCOUNT]->(a:Account)
                OPTIONAL MATCH (d:Decision)-[:ABOUT]->(p)
                RETURN p.id AS id,
                       p.name AS name,
                       p.email AS email,
                       p.risk_score AS risk_score,
                       count(DISTINCT a) AS account_count,
                       count(DISTINCT d) AS decision_count
                ORDER BY p.risk_score DESC
                LIMIT $limit
                """,
                {"query": query, "limit": limit},
            )
            return [convert_neo4j_value(dict(record)) for record in result]

    def get_customer(self, customer_id: str) -> Optional[dict]:
        """Get a customer by ID with related entities."""
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (p:Person {id: $customer_id})
                OPTIONAL MATCH (p)-[:OWNS|OWNS_ACCOUNT]->(a:Account)
                OPTIONAL MATCH (p)-[:WORKS_FOR]->(o:Organization)
                WITH p, collect(DISTINCT a {.*}) AS accounts, collect(DISTINCT o {.*}) AS organizations
                RETURN p {
                    .*,
                    accounts: accounts,
                    organizations: organizations
                } AS customer
                """,
                {"customer_id": customer_id},
            )
            record = result.single()
            return convert_neo4j_value(record["customer"]) if record else None

    def get_customer_decisions(
        self,
        customer_id: str,
        decision_type: Optional[str] = None,
        limit: int = 20,
    ) -> list[dict]:
        """Get all decisions made about a customer."""
        type_filter = "AND d.decision_type = $decision_type" if decision_type else ""

        with self.driver.session(database=self.database) as session:
            result = session.run(
                f"""
                MATCH (d:Decision)-[:ABOUT]->(p:Person {{id: $customer_id}})
                WHERE true {type_filter}
                OPTIONAL MATCH (d)-[:MADE_BY]->(maker)
                OPTIONAL MATCH (d)-[:APPLIED_POLICY]->(policy:Policy)
                WITH d, maker, collect(DISTINCT policy.name) AS policies_applied
                RETURN d {{
                    .*,
                    made_by: COALESCE(d.reviewed_by, maker.name),
                    policies_applied: policies_applied
                }} AS decision
                ORDER BY decision.decision_timestamp DESC
                LIMIT $limit
                """,
                {
                    "customer_id": customer_id,
                    "decision_type": decision_type,
                    "limit": limit,
                },
            )
            return [convert_neo4j_value(record["decision"]) for record in result]

    # ============================================
    # DECISION OPERATIONS
    # ============================================

    def get_decision(self, decision_id: str) -> Optional[dict]:
        """Get a decision by ID with full context."""
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (d:Decision {id: $decision_id})
                OPTIONAL MATCH (d)-[:ABOUT]->(entity)
                OPTIONAL MATCH (d)-[:MADE_BY]->(maker)
                OPTIONAL MATCH (d)-[:APPLIED_POLICY]->(policy:Policy)
                OPTIONAL MATCH (d)-[:GRANTED_EXCEPTION]->(exception:Exception)
                OPTIONAL MATCH (d)-[:TRIGGERED]->(escalation:Escalation)
                OPTIONAL MATCH (d)-[:HAD_CONTEXT]->(context:DecisionContext)
                WITH d,
                     maker,
                     collect(DISTINCT {id: entity.id, labels: labels(entity), name: entity.name}) AS about_entities,
                     collect(DISTINCT policy {.*}) AS policies,
                     collect(DISTINCT exception {.*}) AS exceptions,
                     collect(DISTINCT escalation {.*}) AS escalations,
                     collect(DISTINCT context {.*}) AS contexts
                RETURN d {
                    .*,
                    about_entities: about_entities,
                    made_by: maker {.*},
                    policies: policies,
                    exceptions: exceptions,
                    escalations: escalations,
                    contexts: contexts
                } AS decision
                """,
                {"decision_id": decision_id},
            )
            record = result.single()
            return convert_neo4j_value(record["decision"]) if record else None

    def record_decision(
        self,
        decision_type: str,
        category: str,
        reasoning: str,
        customer_id: Optional[str] = None,
        account_id: Optional[str] = None,
        transaction_id: Optional[str] = None,
        risk_factors: list[str] = None,
        precedent_ids: list[str] = None,
        policy_ids: list[str] = None,
        confidence_score: float = 0.8,
        session_id: Optional[str] = None,
        reasoning_embedding: Optional[list[float]] = None,
        reasoning_summary: Optional[str] = None,
        status: Optional[str] = None,
        source_system: Optional[str] = None,
        ai_recommendation: Optional[str] = None,
        human_decision: Optional[str] = None,
        is_human_override: Optional[bool] = None,
        reviewed_by: Optional[str] = None,
        reviewer_role: Optional[str] = None,
        review_rationale: Optional[str] = None,
        review_status: Optional[str] = None,
        outcome_status: Optional[str] = None,
    ) -> str:
        """Record a new decision with full context and optional human review metadata."""
        decision_id = str(uuid.uuid4())
        risk_factors = risk_factors or []
        precedent_ids = precedent_ids or []
        policy_ids = policy_ids or []

        status_map = {
            "approval": "approved",
            "rejection": "rejected",
            "escalation": "escalated",
        }
        resolved_status = status or status_map.get(human_decision or decision_type, "completed")
        summary = reasoning_summary or (
            reasoning[:160] + "..." if len(reasoning) > 160 else reasoning
        )
        is_reviewed = bool(human_decision and reviewed_by)
        resolved_review_status = review_status or ("reviewed" if is_reviewed else None)
        resolved_outcome_status = outcome_status or ("pending" if is_reviewed else None)

        with self.driver.session(database=self.database) as session:
            # Create the decision
            session.run(
                """
                CREATE (d:Decision {
                    id: $decision_id,
                    decision_type: $decision_type,
                    category: $category,
                    status: $status,
                    decision_timestamp: datetime(),
                    reasoning: $reasoning,
                    reasoning_summary: $reasoning_summary,
                    confidence_score: $confidence_score,
                    risk_factors: $risk_factors,
                    source_system: $source_system,
                    session_id: $session_id,
                    reasoning_embedding: $reasoning_embedding,
                    ai_recommendation: $ai_recommendation,
                    human_decision: $human_decision,
                    is_human_override: $is_human_override,
                    reviewed_by: $reviewed_by,
                    reviewer_role: $reviewer_role,
                    review_rationale: $review_rationale,
                    reviewed_at: CASE WHEN $is_reviewed THEN datetime() ELSE null END,
                    review_status: $review_status,
                    outcome_status: $outcome_status,
                    created_at: datetime()
                })
                """,
                {
                    "decision_id": decision_id,
                    "decision_type": decision_type,
                    "category": category,
                    "status": resolved_status,
                    "reasoning": reasoning,
                    "reasoning_summary": summary,
                    "confidence_score": confidence_score,
                    "risk_factors": risk_factors,
                    "source_system": source_system or ("human_review" if is_reviewed else "ai_agent"),
                    "session_id": session_id,
                    "reasoning_embedding": reasoning_embedding,
                    "ai_recommendation": ai_recommendation,
                    "human_decision": human_decision,
                    "is_human_override": is_human_override,
                    "reviewed_by": reviewed_by,
                    "reviewer_role": reviewer_role,
                    "review_rationale": review_rationale,
                    "is_reviewed": is_reviewed,
                    "review_status": resolved_review_status,
                    "outcome_status": resolved_outcome_status,
                },
            )

            # Link to customer (accept UUID or elementId)
            if customer_id:
                session.run(
                    """
                    MATCH (d:Decision {id: $decision_id})
                    MATCH (p:Person)
                    WHERE p.id = $customer_id OR elementId(p) = $customer_id
                    MERGE (d)-[:ABOUT]->(p)
                    """,
                    {"decision_id": decision_id, "customer_id": customer_id},
                )

            # Link to account (accept UUID or elementId)
            if account_id:
                session.run(
                    """
                    MATCH (d:Decision {id: $decision_id})
                    MATCH (a:Account)
                    WHERE a.id = $account_id OR elementId(a) = $account_id
                    MERGE (d)-[:ABOUT]->(a)
                    """,
                    {"decision_id": decision_id, "account_id": account_id},
                )

            # Link to transaction (accept UUID or elementId)
            if transaction_id:
                session.run(
                    """
                    MATCH (d:Decision {id: $decision_id})
                    MATCH (t:Transaction)
                    WHERE t.id = $transaction_id OR elementId(t) = $transaction_id
                    MERGE (d)-[:ABOUT]->(t)
                    """,
                    {"decision_id": decision_id, "transaction_id": transaction_id},
                )

            # Link to applied policies
            for policy_id in policy_ids:
                if not policy_id:
                    continue
                session.run(
                    """
                    MATCH (d:Decision {id: $decision_id})
                    MATCH (p:Policy)
                    WHERE p.id = $policy_id OR elementId(p) = $policy_id
                    MERGE (d)-[:APPLIED_POLICY]->(p)
                    """,
                    {"decision_id": decision_id, "policy_id": policy_id},
                )

            # Link to precedents
            for precedent_id in precedent_ids:
                if not precedent_id:
                    continue
                session.run(
                    """
                    MATCH (d:Decision {id: $decision_id})
                    MATCH (p:Decision)
                    WHERE p.id = $precedent_id OR elementId(p) = $precedent_id
                    MERGE (d)-[:FOLLOWED_PRECEDENT]->(p)
                    """,
                    {"decision_id": decision_id, "precedent_id": precedent_id},
                )

        return decision_id

    def record_outcome(
        self,
        decision_id: str,
        real_outcome: str,
        outcome_notes: Optional[str] = None,
        outcome_recorded_by: Optional[str] = None,
        reasoning_embedding: Optional[list[float]] = None,
    ) -> Optional[dict]:
        """Record or update the real-world outcome of an existing decision."""
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (d:Decision {id: $decision_id})
                SET d.real_outcome = $real_outcome,
                    d.outcome_status = 'recorded',
                    d.outcome_notes = $outcome_notes,
                    d.outcome_recorded_by = $outcome_recorded_by,
                    d.outcome_recorded_at = datetime(),
                    d.reasoning_embedding = COALESCE($reasoning_embedding, d.reasoning_embedding)
                RETURN d {.*} AS decision
                """,
                {
                    "decision_id": decision_id,
                    "real_outcome": real_outcome,
                    "outcome_notes": outcome_notes,
                    "outcome_recorded_by": outcome_recorded_by,
                    "reasoning_embedding": reasoning_embedding,
                },
            )
            record = result.single()
            return convert_neo4j_value(record["decision"]) if record else None

    def update_decision_embedding(
        self,
        decision_id: str,
        reasoning_embedding: list[float],
    ) -> bool:
        """Update the reasoning_embedding on a Decision node."""
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (d:Decision {id: $decision_id})
                SET d.reasoning_embedding = $reasoning_embedding
                RETURN d.id AS id
                """,
                {
                    "decision_id": decision_id,
                    "reasoning_embedding": reasoning_embedding,
                },
            )
            return result.single() is not None

    def list_decisions(
        self,
        category: Optional[str] = None,
        decision_type: Optional[str] = None,
        review_status: Optional[str] = None,
        outcome_status: Optional[str] = None,
        is_human_override: Optional[bool] = None,
        limit: int = 20,
    ) -> list[dict]:
        """List recent decisions with optional review and outcome filters."""
        filters = []
        params: dict[str, Any] = {"limit": limit}

        if category:
            filters.append("d.category = $category")
            params["category"] = category
        if decision_type:
            filters.append("d.decision_type = $decision_type")
            params["decision_type"] = decision_type
        if review_status:
            if review_status == "unreviewed":
                filters.append("d.review_status IS NULL")
            else:
                filters.append("d.review_status = $review_status")
                params["review_status"] = review_status
        if outcome_status:
            if outcome_status == "pending":
                filters.append("(d.outcome_status = 'pending' OR d.outcome_status IS NULL)")
            else:
                filters.append("d.outcome_status = $outcome_status")
                params["outcome_status"] = outcome_status
        if is_human_override is not None:
            if is_human_override:
                filters.append("d.is_human_override = true")
            else:
                filters.append("(d.is_human_override = false OR d.is_human_override IS NULL)")

        where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""

        with self.driver.session(database=self.database) as session:
            result = session.run(
                f"""
                MATCH (d:Decision)
                {where_clause}
                OPTIONAL MATCH (d)-[:ABOUT]->(target)
                OPTIONAL MATCH (d)-[:MADE_BY]->(maker)
                OPTIONAL MATCH (d)-[:APPLIED_POLICY]->(policy:Policy)
                WITH d,
                     maker,
                     collect(DISTINCT labels(target)[0]) AS target_types,
                     collect(DISTINCT policy.name) AS policies_applied
                RETURN d {{
                    .*,
                    made_by: COALESCE(d.reviewed_by, maker.name),
                    policies_applied: policies_applied,
                    target_types: target_types
                }} AS decision
                ORDER BY COALESCE(d.reviewed_at, d.decision_timestamp) DESC
                LIMIT $limit
                """,
                params,
            )
            decisions = []
            for record in result:
                decision = dict(record["decision"])
                decision = convert_node_properties(decision)
                decisions.append(decision)
            return decisions

    def get_causal_chain(
        self,
        decision_id: str,
        direction: str = "both",
        depth: int = 3,
    ) -> dict:
        """Trace the causal chain of a decision."""
        with self.driver.session(database=self.database) as session:
            causes = []
            effects = []

            if direction in ("both", "causes"):
                result = session.run(
                    f"""
                    MATCH (d:Decision {{id: $decision_id}})
                    MATCH path = (cause:Decision)-[:CAUSED|INFLUENCED*1..{depth}]->(d)
                    WITH cause, length(path) AS distance
                    RETURN cause {{.*, distance: distance}} AS decision
                    ORDER BY distance
                    """,
                    {"decision_id": decision_id},
                )
                causes = [record["decision"] for record in result]

            if direction in ("both", "effects"):
                result = session.run(
                    f"""
                    MATCH (d:Decision {{id: $decision_id}})
                    MATCH path = (d)-[:CAUSED|INFLUENCED*1..{depth}]->(effect:Decision)
                    WITH effect, length(path) AS distance
                    RETURN effect {{.*, distance: distance}} AS decision
                    ORDER BY distance
                    """,
                    {"decision_id": decision_id},
                )
                effects = [record["decision"] for record in result]

            return {
                "decision_id": decision_id,
                "causes": causes,
                "effects": effects,
                "depth": depth,
            }

    # ============================================
    # POLICY OPERATIONS
    # ============================================

    def get_policies(self, category: Optional[str] = None) -> list[dict]:
        """Get policies, optionally filtered by category."""
        category_filter = "WHERE p.category = $category" if category else ""

        with self.driver.session(database=self.database) as session:
            result = session.run(
                f"""
                MATCH (p:Policy)
                {category_filter}
                RETURN p {{.*}} AS policy
                ORDER BY p.name
                """,
                {"category": category},
            )
            return [convert_neo4j_value(record["policy"]) for record in result]

    def get_policy(self, policy_id: str) -> Optional[dict]:
        """Get a policy by ID."""
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (p:Policy {id: $policy_id})
                OPTIONAL MATCH (d:Decision)-[:APPLIED_POLICY]->(p)
                WITH p, count(d) AS usage_count
                RETURN p {
                    .*,
                    usage_count: usage_count
                } AS policy
                """,
                {"policy_id": policy_id},
            )
            record = result.single()
            return convert_neo4j_value(record["policy"]) if record else None

    # ============================================
    # GRAPH VISUALIZATION
    # ============================================

    def get_graph_data(
        self,
        center_node_id: Optional[str] = None,
        center_node_type: Optional[str] = None,
        depth: int = 2,
        include_decisions: bool = True,
        limit: int = 100,
    ) -> GraphData:
        """Get graph data for NVL visualization."""
        with self.driver.session(database=self.database) as session:
            if center_node_id:
                if depth <= 1:
                    result = session.run(
                        """
                        MATCH (center)
                        WHERE center.id = $center_id OR elementId(center) = $center_id
                        OPTIONAL MATCH (center)-[r1:!HAS_SIMILAR_FACTORS&!BELONGS_TO_DECISION_COMMUNITY&!BELONGS_TO_ACCOUNT_COMMUNITY]-(n1)
                        WITH center,
                             collect(DISTINCT n1) AS connectedNodes,
                             collect(DISTINCT r1) AS allRels
                        WITH [center] + connectedNodes[0..$limit] AS nodes, allRels AS relationships
                        RETURN nodes, relationships
                        """,
                        {"center_id": center_node_id, "limit": limit},
                    )
                else:
                    # Get subgraph centered on a specific node using variable-length paths
                    # Support both UUID property and element ID
                    result = session.run(
                        """
                        MATCH (center)
                        WHERE center.id = $center_id OR elementId(center) = $center_id
                        OPTIONAL MATCH (center)-[r1:!HAS_SIMILAR_FACTORS&!BELONGS_TO_DECISION_COMMUNITY&!BELONGS_TO_ACCOUNT_COMMUNITY]-(n1)
                        OPTIONAL MATCH (n1)-[r2:!HAS_SIMILAR_FACTORS&!BELONGS_TO_DECISION_COMMUNITY&!BELONGS_TO_ACCOUNT_COMMUNITY]-(n2) WHERE n2 <> center
                        WITH center,
                             collect(DISTINCT n1) + collect(DISTINCT n2) AS connectedNodes,
                             collect(DISTINCT r1) + collect(DISTINCT r2) AS allRels
                        WITH [center] + connectedNodes[0..$limit] AS nodes, allRels AS relationships
                        RETURN nodes, relationships
                        """,
                        {"center_id": center_node_id, "limit": limit},
                    )
            else:
                # Get a sample of the graph - mix of different node types
                decision_filter = "" if include_decisions else "WHERE NOT 'Decision' IN labels(n)"
                result = session.run(
                    f"""
                    MATCH (n)
                    {decision_filter}
                    WITH n LIMIT $limit
                    OPTIONAL MATCH (n)-[r]-(m)
                    WITH collect(DISTINCT n) + collect(DISTINCT m) AS nodes,
                         collect(DISTINCT r) AS relationships
                    RETURN nodes[0..$limit] AS nodes, relationships
                    """,
                    {"limit": limit},
                )

            record = result.single()
            if not record:
                return GraphData(nodes=[], relationships=[])

            nodes = []
            seen_node_ids = set()
            for node in record["nodes"] or []:
                if node and node.element_id not in seen_node_ids:
                    seen_node_ids.add(node.element_id)
                    nodes.append(
                        GraphNode(
                            id=str(node.element_id),
                            labels=list(node.labels),
                            properties=convert_node_properties(dict(node)),
                        )
                    )

            relationships = []
            seen_rel_ids = set()
            for rel in record["relationships"] or []:
                if rel is not None and rel.element_id not in seen_rel_ids:
                    seen_rel_ids.add(rel.element_id)
                    relationships.append(
                        GraphRelationship(
                            id=str(rel.element_id),
                            type=rel.type,
                            start_node_id=str(rel.start_node.element_id),
                            end_node_id=str(rel.end_node.element_id),
                            properties=convert_node_properties(dict(rel)),
                        )
                    )

            return GraphData(nodes=nodes, relationships=relationships)

    def get_graph_data_for_entities(
        self,
        ids: Optional[list[str]] = None,
        names: Optional[list[str]] = None,
        emails: Optional[list[str]] = None,
        account_numbers: Optional[list[str]] = None,
        transaction_ids: Optional[list[str]] = None,
        primary_limit: int = 25,
        total_limit: int = 45,
    ) -> GraphData:
        """Build graph visualization data centered on a set of matched entities."""
        ids = [str(v) for v in (ids or []) if v]
        names = [str(v) for v in (names or []) if v]
        emails = [str(v) for v in (emails or []) if v]
        account_numbers = [str(v) for v in (account_numbers or []) if v]
        transaction_ids = [str(v) for v in (transaction_ids or []) if v]

        if not (ids or names or emails or account_numbers or transaction_ids):
            return GraphData(nodes=[], relationships=[])

        with self.driver.session(database=self.database) as session:
            # First collect all primary matched nodes so none are crowded out by neighbors
            primary_result = session.run(
                """
                MATCH (n)
                WHERE (size($ids) > 0 AND (n.id IN $ids OR elementId(n) IN $ids))
                   OR (size($names) > 0 AND n.name IN $names)
                   OR (size($emails) > 0 AND n.email IN $emails)
                   OR (size($account_numbers) > 0 AND n.account_number IN $account_numbers)
                   OR (size($transaction_ids) > 0 AND n.transaction_id IN $transaction_ids)
                RETURN DISTINCT n
                LIMIT $primary_limit
                """,
                {
                    "ids": ids,
                    "names": names,
                    "emails": emails,
                    "account_numbers": account_numbers,
                    "transaction_ids": transaction_ids,
                    "primary_limit": primary_limit,
                },
            )
            primary_nodes = [record["n"] for record in primary_result if record["n"] is not None]
            if not primary_nodes:
                return GraphData(nodes=[], relationships=[])

            primary_eids = [node.element_id for node in primary_nodes]
            node_map = {node.element_id: node for node in primary_nodes}
            rel_map = {}

            # Fetch direct relationships between the matched primary nodes
            between_result = session.run(
                """
                MATCH (a)-[r:!HAS_SIMILAR_FACTORS&!BELONGS_TO_DECISION_COMMUNITY&!BELONGS_TO_ACCOUNT_COMMUNITY]-(b)
                WHERE elementId(a) IN $eids AND elementId(b) IN $eids
                RETURN DISTINCT r
                """,
                {"eids": primary_eids},
            )
            for record in between_result:
                rel = record["r"]
                if rel is not None:
                    rel_map[rel.element_id] = rel

            # Add 1-hop context neighbors within remaining node budget
            remaining = max(0, total_limit - len(node_map))
            if remaining > 0:
                per_node_cap = 10 if len(primary_nodes) <= 5 else 2
                neighbor_result = session.run(
                    """
                    UNWIND $eids AS eid
                    MATCH (n) WHERE elementId(n) = eid
                    OPTIONAL MATCH (n)-[r:!HAS_SIMILAR_FACTORS&!BELONGS_TO_DECISION_COMMUNITY&!BELONGS_TO_ACCOUNT_COMMUNITY]-(m)
                    WITH n, collect(DISTINCT {rel: r, nbr: m})[0..$per_node_cap] AS pairs
                    UNWIND pairs AS pair
                    RETURN pair.rel AS r, pair.nbr AS m
                    LIMIT $remaining
                    """,
                    {
                        "eids": primary_eids,
                        "per_node_cap": per_node_cap,
                        "remaining": remaining,
                    },
                )
                for record in neighbor_result:
                    nbr = record["m"]
                    rel = record["r"]
                    if nbr is not None and len(node_map) < total_limit:
                        node_map.setdefault(nbr.element_id, nbr)
                    if rel is not None and rel.start_node.element_id in node_map and rel.end_node.element_id in node_map:
                        rel_map.setdefault(rel.element_id, rel)

            nodes = [
                GraphNode(
                    id=str(node.element_id),
                    labels=list(node.labels),
                    properties=convert_node_properties(dict(node)),
                )
                for node in node_map.values()
            ]
            node_id_set = {n.id for n in nodes}
            relationships = [
                GraphRelationship(
                    id=str(rel.element_id),
                    type=rel.type,
                    start_node_id=str(rel.start_node.element_id),
                    end_node_id=str(rel.end_node.element_id),
                    properties=convert_node_properties(dict(rel)),
                )
                for rel in rel_map.values()
                if str(rel.start_node.element_id) in node_id_set
                and str(rel.end_node.element_id) in node_id_set
            ]
            return GraphData(nodes=nodes, relationships=relationships)

    def get_connected_nodes(
        self,
        node_id: str,
        limit: int = 50,
    ) -> GraphData:
        """Get all nodes directly connected to a given node."""
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (center)
                WHERE center.id = $node_id OR elementId(center) = $node_id
                OPTIONAL MATCH (center)-[r]-(connected)
                WITH center, collect(DISTINCT connected)[0..$limit] AS connectedNodes,
                     collect(DISTINCT r) AS rels
                RETURN [center] + connectedNodes AS nodes, rels AS relationships
                """,
                {"node_id": node_id, "limit": limit},
            )

            record = result.single()
            if not record:
                return GraphData(nodes=[], relationships=[])

            nodes = []
            seen_node_ids = set()
            for node in record["nodes"] or []:
                if node and node.element_id not in seen_node_ids:
                    seen_node_ids.add(node.element_id)
                    nodes.append(
                        GraphNode(
                            id=str(node.element_id),
                            labels=list(node.labels),
                            properties=convert_node_properties(dict(node)),
                        )
                    )

            relationships = []
            seen_rel_ids = set()
            for rel in record["relationships"] or []:
                if rel is not None and rel.element_id not in seen_rel_ids:
                    seen_rel_ids.add(rel.element_id)
                    relationships.append(
                        GraphRelationship(
                            id=str(rel.element_id),
                            type=rel.type,
                            start_node_id=str(rel.start_node.element_id),
                            end_node_id=str(rel.end_node.element_id),
                            properties=convert_node_properties(dict(rel)),
                        )
                    )

            return GraphData(nodes=nodes, relationships=relationships)

    def get_relationships_between_nodes(
        self,
        node_ids: list[str],
    ) -> list[GraphRelationship]:
        """Get all relationships between a set of nodes."""
        if len(node_ids) < 2:
            return []

        with self.driver.session(database=self.database) as session:
            # Query for relationships where both endpoints are in our node list
            result = session.run(
                """
                MATCH (a)-[r]->(b)
                WHERE (a.id IN $node_ids OR elementId(a) IN $node_ids)
                  AND (b.id IN $node_ids OR elementId(b) IN $node_ids)
                RETURN DISTINCT r
                """,
                {"node_ids": node_ids},
            )

            relationships = []
            seen_rel_ids = set()
            for record in result:
                rel = record["r"]
                if rel is not None and rel.element_id not in seen_rel_ids:
                    seen_rel_ids.add(rel.element_id)
                    relationships.append(
                        GraphRelationship(
                            id=str(rel.element_id),
                            type=rel.type,
                            start_node_id=str(rel.start_node.element_id),
                            end_node_id=str(rel.end_node.element_id),
                            properties=convert_node_properties(dict(rel)),
                        )
                    )

            return relationships

    # ============================================
    # STATISTICS
    # ============================================

    def get_statistics(self) -> dict:
        """Get graph statistics."""
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (n)
                WITH labels(n) AS nodeLabels
                UNWIND nodeLabels AS label
                WITH label, count(*) AS count
                RETURN collect({label: label, count: count}) AS node_counts
                """
            )
            record = result.single()
            node_counts = {item["label"]: item["count"] for item in record["node_counts"]}

            result = session.run(
                """
                MATCH ()-[r]->()
                WITH type(r) AS relType
                WITH relType, count(*) AS count
                RETURN collect({type: relType, count: count}) AS rel_counts
                """
            )
            record = result.single()
            rel_counts = {item["type"]: item["count"] for item in record["rel_counts"]}

            return {
                "node_counts": node_counts,
                "relationship_counts": rel_counts,
                "total_nodes": sum(node_counts.values()),
                "total_relationships": sum(rel_counts.values()),
            }

    # ============================================
    # CYPHER EXECUTION (Read-only)
    # ============================================

    def execute_cypher(self, cypher: str, parameters: dict = None) -> list[dict]:
        """Execute a read-only Cypher query."""
        # Basic safety check - only allow read operations
        cypher_upper = cypher.upper().strip()
        if any(
            keyword in cypher_upper
            for keyword in ["CREATE", "MERGE", "DELETE", "SET", "REMOVE", "DROP"]
        ):
            raise ValueError("Only read operations are allowed")

        with self.driver.session(database=self.database) as session:
            result = session.run(cypher, parameters or {})
            return [convert_neo4j_value(dict(record)) for record in result]

    def get_schema(self) -> dict[str, Any]:
        """Get the graph database schema including node labels, relationship types, and properties."""
        with self.driver.session(database=self.database) as session:
            # Get node labels and their properties
            node_labels_result = session.run("""
                CALL db.labels() YIELD label
                RETURN label ORDER BY label
            """)
            node_labels = [record["label"] for record in node_labels_result]

            # Get relationship types
            rel_types_result = session.run("""
                CALL db.relationshipTypes() YIELD relationshipType
                RETURN relationshipType ORDER BY relationshipType
            """)
            relationship_types = [record["relationshipType"] for record in rel_types_result]

            # Get property keys
            prop_keys_result = session.run("""
                CALL db.propertyKeys() YIELD propertyKey
                RETURN propertyKey ORDER BY propertyKey
            """)
            property_keys = [record["propertyKey"] for record in prop_keys_result]

            # Get node counts by label
            node_counts = {}
            for label in node_labels:
                count_result = session.run(f"MATCH (n:`{label}`) RETURN count(n) as count")
                node_counts[label] = count_result.single()["count"]

            # Get relationship counts by type
            rel_counts = {}
            for rel_type in relationship_types:
                count_result = session.run(
                    f"MATCH ()-[r:`{rel_type}`]->() RETURN count(r) as count"
                )
                rel_counts[rel_type] = count_result.single()["count"]

            # Get relationship patterns (which labels connect via which relationship types)
            patterns_result = session.run("""
                MATCH (a)-[r]->(b)
                WITH labels(a) AS from_labels, type(r) AS rel_type, labels(b) AS to_labels, count(*) AS count
                UNWIND from_labels AS from_label
                UNWIND to_labels AS to_label
                RETURN DISTINCT from_label, rel_type, to_label, sum(count) AS count
                ORDER BY from_label, rel_type, to_label
            """)
            relationship_patterns = [
                {
                    "from_label": record["from_label"],
                    "rel_type": record["rel_type"],
                    "to_label": record["to_label"],
                    "count": record["count"],
                }
                for record in patterns_result
            ]

            # Get indexes
            indexes_result = session.run("""
                SHOW INDEXES YIELD name, type, labelsOrTypes, properties, state
                RETURN name, type, labelsOrTypes, properties, state
            """)
            indexes = [
                {
                    "name": record["name"],
                    "type": record["type"],
                    "labels_or_types": record["labelsOrTypes"],
                    "properties": record["properties"],
                    "state": record["state"],
                }
                for record in indexes_result
            ]

            # Get constraints
            constraints_result = session.run("""
                SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties
                RETURN name, type, labelsOrTypes, properties
            """)
            constraints = [
                {
                    "name": record["name"],
                    "type": record["type"],
                    "labels_or_types": record["labelsOrTypes"],
                    "properties": record["properties"],
                }
                for record in constraints_result
            ]

            return {
                "node_labels": node_labels,
                "node_counts": node_counts,
                "relationship_types": relationship_types,
                "relationship_counts": rel_counts,
                "relationship_patterns": relationship_patterns,
                "property_keys": property_keys,
                "indexes": indexes,
                "constraints": constraints,
            }


    # ============================================
    # READ-ONLY SIMULATION DATA QUERIES
    # ============================================

    def get_case_simulation_context(self, decision_id: str) -> Optional[dict]:
        """
        Read-only query fetching a decision with rich entity, alert, transaction,
        policy, and subgraph context for What-If simulation. Never mutates Neo4j.
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (d:Decision {id: $decision_id})
                OPTIONAL MATCH (d)-[:ABOUT]->(entity)
                OPTIONAL MATCH (d)-[:APPLIED_POLICY]->(applied_pol:Policy)
                OPTIONAL MATCH (d)-[:GRANTED_EXCEPTION]->(exc:Exception)
                OPTIONAL MATCH (cat_pol:Policy)
                  WHERE cat_pol.category = d.category
                OPTIONAL MATCH (d)-[:PRECEDENT_FOR|INFLUENCED|CAUSED]-(rel_dec:Decision)
                WITH d,
                     collect(DISTINCT entity) AS entities,
                     collect(DISTINCT applied_pol {.*, is_applied: true}) AS applied_policies,
                     collect(DISTINCT cat_pol {.*, is_applied: false}) AS category_policies,
                     collect(DISTINCT exc {.*}) AS exceptions,
                     collect(DISTINCT rel_dec {id: rel_dec.id, decision_type: rel_dec.decision_type, status: rel_dec.status}) AS related_decisions
                UNWIND (CASE WHEN size(entities) > 0 THEN entities ELSE [null] END) AS ent
                OPTIONAL MATCH (ent)-[:OWNS_ACCOUNT]->(owned_acc:Account)
                OPTIONAL MATCH (al:Alert)-[:ABOUT|TRIGGERED_BY|RELATED_TO]-(ent)
                OPTIONAL MATCH (tx:Transaction)-[:FROM_ACCOUNT|TO_ACCOUNT|ABOUT]-(ent)
                WITH d,
                     entities,
                     applied_policies,
                     category_policies,
                     exceptions,
                     related_decisions,
                     collect(DISTINCT owned_acc) AS owned_accounts,
                     collect(DISTINCT al) AS alerts,
                     collect(DISTINCT tx) AS transactions
                RETURN d {.*} AS decision,
                       [e IN entities WHERE e IS NOT NULL | {
                           id: e.id,
                           labels: labels(e),
                           properties: properties(e)
                       }] AS about_entities,
                       [a IN owned_accounts WHERE a IS NOT NULL | {
                           id: a.id,
                           labels: labels(a),
                           properties: properties(a)
                       }] AS owned_accounts,
                       [al IN alerts WHERE al IS NOT NULL | properties(al)] AS alerts,
                       [tx IN transactions WHERE tx IS NOT NULL | properties(tx)] AS transactions,
                       [p IN applied_policies WHERE p.id IS NOT NULL] AS applied_policies,
                       [p IN category_policies WHERE p.id IS NOT NULL] AS category_policies,
                       [ex IN exceptions WHERE ex.id IS NOT NULL] AS exceptions,
                       [rd IN related_decisions WHERE rd.id IS NOT NULL] AS related_decisions
                """,
                {"decision_id": decision_id},
            )
            record = result.single()
            if not record or not record["decision"]:
                return None

            payload = {
                "decision": convert_node_properties(dict(record["decision"])),
                "about_entities": [
                    {
                        "id": e["id"],
                        "labels": list(e["labels"] or []),
                        "properties": convert_node_properties(dict(e["properties"] or {})),
                    }
                    for e in (record["about_entities"] or [])
                ],
                "owned_accounts": [
                    {
                        "id": a["id"],
                        "labels": list(a["labels"] or []),
                        "properties": convert_node_properties(dict(a["properties"] or {})),
                    }
                    for a in (record["owned_accounts"] or [])
                ],
                "alerts": [
                    convert_node_properties(dict(al))
                    for al in (record["alerts"] or [])
                ],
                "transactions": [
                    convert_node_properties(dict(tx))
                    for tx in (record["transactions"] or [])
                ],
                "applied_policies": convert_neo4j_value(record["applied_policies"] or []),
                "category_policies": convert_neo4j_value(record["category_policies"] or []),
                "exceptions": convert_neo4j_value(record["exceptions"] or []),
                "related_decisions": convert_neo4j_value(record["related_decisions"] or []),
            }

        graph_obj = self.get_graph_data(
            center_node_id=decision_id, depth=1, limit=40
        )
        payload["graph_data"] = (
            graph_obj.model_dump(by_alias=True)
            if hasattr(graph_obj, "model_dump")
            else graph_obj
        )
        return payload

    def get_policy_backtest_corpus(
        self,
        policy_id: str,
        category: Optional[str] = None,
        limit: int = 200,
    ) -> Optional[dict]:
        """
        Read-only query fetching a target policy and historical decisions (linked
        directly via APPLIED_POLICY or matching category) for sandbox backtesting.
        """
        policy = self.get_policy(policy_id)
        if not policy:
            return None

        target_category = category or policy.get("category")

        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (p:Policy {id: $policy_id})
                MATCH (d:Decision)
                OPTIONAL MATCH (d)-[ap:APPLIED_POLICY]->(p)
                WITH p, d, (ap IS NOT NULL) AS directly_applied
                WHERE directly_applied
                   OR ($target_category IS NULL OR d.category = $target_category)
                WITH d, directly_applied
                ORDER BY directly_applied DESC, d.decision_timestamp DESC
                LIMIT $limit
                OPTIONAL MATCH (d)-[:ABOUT]->(ent)
                OPTIONAL MATCH (d)-[:GRANTED_EXCEPTION]->(exc:Exception)
                OPTIONAL MATCH (al:Alert)-[:ABOUT|TRIGGERED_BY|RELATED_TO]-(d)
                WITH d,
                     directly_applied,
                     collect(DISTINCT {
                         id: ent.id,
                         labels: labels(ent),
                         properties: properties(ent)
                     }) AS about_entities,
                     count(DISTINCT exc) AS exception_count,
                     count(DISTINCT al) AS direct_alert_count
                RETURN d {.*} AS decision,
                       directly_applied,
                       about_entities,
                       exception_count,
                       direct_alert_count
                """,
                {
                    "policy_id": policy_id,
                    "target_category": target_category,
                    "limit": limit,
                },
            )
            decisions = []
            for rec in result:
                dec = convert_node_properties(dict(rec["decision"]))
                entities = [
                    {
                        "id": e["id"],
                        "labels": list(e["labels"] or []),
                        "properties": convert_node_properties(dict(e["properties"] or {})),
                    }
                    for e in (rec["about_entities"] or [])
                    if e and e.get("id")
                ]
                decisions.append(
                    {
                        "decision": dec,
                        "directly_applied": bool(rec["directly_applied"]),
                        "about_entities": entities,
                        "exception_count": int(rec["exception_count"] or 0),
                        "direct_alert_count": int(rec["direct_alert_count"] or 0),
                    }
                )

        return {
            "policy": convert_node_properties(policy),
            "target_category": target_category,
            "corpus": decisions,
        }

    # ============================================
    # READ-ONLY AUDIT DOSSIER QUERIES
    # ============================================

    def get_decision_audit_bundle(self, decision_id: str) -> Optional[dict]:
        """
        Read-only Neo4j query gathering complete audit dossier evidence for a persisted decision:
        decision fields, maker, entities, alerts, applied/category policies, causal precedents, and subgraph.
        """
        base_ctx = self.get_case_simulation_context(decision_id)
        if not base_ctx:
            return None

        with self.driver.session(database=self.database) as session:
            result = session.run(
                """
                MATCH (d:Decision {id: $decision_id})
                OPTIONAL MATCH (d)-[:MADE_BY]->(maker)
                OPTIONAL MATCH (d)-[rel:PRECEDENT_FOR|INFLUENCED|CAUSED]-(prec:Decision)
                RETURN maker {.*} AS made_by,
                       collect(DISTINCT {
                           id: prec.id,
                           category: prec.category,
                           decision_type: prec.decision_type,
                           status: prec.status,
                           confidence_score: prec.confidence_score,
                           reasoning_summary: prec.reasoning_summary,
                           reasoning: prec.reasoning,
                           real_outcome: prec.real_outcome,
                           is_human_override: prec.is_human_override,
                           decision_timestamp: prec.decision_timestamp,
                           relation_type: type(rel)
                       }) AS causal_precedents
                """,
                {"decision_id": decision_id},
            )
            record = result.single()
            made_by = (
                convert_node_properties(dict(record["made_by"]))
                if record and record["made_by"]
                else None
            )
            causal_precedents = [
                convert_neo4j_value(dict(p))
                for p in (record["causal_precedents"] if record else [])
                if p and p.get("id")
            ]

        base_ctx["made_by"] = made_by
        base_ctx["causal_precedents"] = causal_precedents
        return base_ctx

    def get_live_audit_context(
        self,
        customer_id: Optional[str] = None,
        account_id: Optional[str] = None,
        policy_ids: Optional[list[str]] = None,
        precedent_ids: Optional[list[str]] = None,
        category: Optional[str] = None,
    ) -> dict:
        """
        Read-only Neo4j lookup enriching a live chat AI evaluation with customer,
        account, policy, and precedent records for Audit PDF export.
        """
        about_entities: list[dict] = []
        owned_accounts: list[dict] = []
        policies: list[dict] = []
        precedents: list[dict] = []
        alerts: list[dict] = []

        with self.driver.session(database=self.database) as session:
            if customer_id:
                cust_res = session.run(
                    """
                    MATCH (c {id: $cid})
                    OPTIONAL MATCH (c)-[:OWNS_ACCOUNT]->(a:Account)
                    OPTIONAL MATCH (al:Alert)-[:ABOUT|TRIGGERED_BY|RELATED_TO]-(c)
                    RETURN c, labels(c) AS clabels,
                           collect(DISTINCT {id: a.id, labels: labels(a), properties: properties(a)}) AS accounts,
                           collect(DISTINCT properties(al)) AS alerts
                    """,
                    {"cid": customer_id},
                ).single()
                if cust_res and cust_res["c"]:
                    about_entities.append(
                        {
                            "id": customer_id,
                            "labels": list(cust_res["clabels"] or ["Person"]),
                            "properties": convert_node_properties(dict(cust_res["c"])),
                        }
                    )
                    for acc in cust_res["accounts"] or []:
                        if acc and acc.get("id"):
                            owned_accounts.append(
                                {
                                    "id": acc["id"],
                                    "labels": list(acc["labels"] or ["Account"]),
                                    "properties": convert_node_properties(dict(acc["properties"] or {})),
                                }
                            )
                    for al in cust_res["alerts"] or []:
                        if al:
                            alerts.append(convert_node_properties(dict(al)))

            if account_id and not any(a["id"] == account_id for a in [*about_entities, *owned_accounts]):
                acc_res = session.run(
                    "MATCH (a:Account {id: $aid}) RETURN a, labels(a) AS alabels",
                    {"aid": account_id},
                ).single()
                if acc_res and acc_res["a"]:
                    owned_accounts.append(
                        {
                            "id": account_id,
                            "labels": list(acc_res["alabels"] or ["Account"]),
                            "properties": convert_node_properties(dict(acc_res["a"])),
                        }
                    )

            pids = [p for p in (policy_ids or []) if p]
            if pids or category:
                pol_res = session.run(
                    """
                    MATCH (p:Policy)
                    WHERE p.id IN $pids OR ($cat IS NOT NULL AND p.category = $cat)
                    WITH p, (p.id IN $pids) AS is_applied
                    ORDER BY is_applied DESC, p.name ASC
                    LIMIT 8
                    RETURN p {.*, is_applied: is_applied} AS policy
                    """,
                    {"pids": pids, "cat": category},
                )
                policies = [convert_neo4j_value(dict(r["policy"])) for r in pol_res if r["policy"]]

            pr_ids = [p for p in (precedent_ids or []) if p]
            if pr_ids:
                pr_res = session.run(
                    """
                    MATCH (d:Decision)
                    WHERE d.id IN $pr_ids
                    RETURN d {.*} AS decision
                    """,
                    {"pr_ids": pr_ids},
                )
                precedents = [convert_node_properties(dict(r["decision"])) for r in pr_res if r["decision"]]

        return {
            "about_entities": about_entities,
            "owned_accounts": owned_accounts,
            "alerts": alerts,
            "policies": policies,
            "precedents": precedents,
        }

    # ============================================
    # TIB READ-ONLY DEEP CANDIDATE SUBGRAPH RETRIEVAL
    # ============================================

    def resolve_tib_preview_anchors(
        self,
        query: str,
        entity_id: Optional[str] = None,
        limit: int = 4,
    ) -> list[str]:
        """Resolve starting entity/decision/policy IDs for TIB preview & benchmarks (read-only)."""
        if entity_id and entity_id.strip():
            return [entity_id.strip()]

        import re

        tokens = [
            t.strip().lower()
            for t in re.findall(r"[a-zA-Z0-9_-]{3,}", query or "")
            if t.lower()
            not in {
                "the", "and", "for", "with", "what", "should", "could", "would",
                "about", "approve", "reject", "check", "find", "loan", "inr",
                "decision", "decisions", "past", "records", "policies", "policy",
            }
        ]
        anchors: list[str] = []
        with self.driver.session(database=self.database) as session:
            if tokens:
                res = session.run(
                    """
                    MATCH (n)
                    WHERE any(t IN $tokens WHERE
                        toLower(coalesce(n.name, '')) CONTAINS t OR
                        toLower(coalesce(n.id, '')) = t OR
                        toLower(coalesce(n.account_number, '')) CONTAINS t OR
                        toLower(coalesce(n.email, '')) CONTAINS t OR
                        toLower(coalesce(n.reasoning_summary, '')) CONTAINS t OR
                        toLower(coalesce(n.category, '')) = t
                    )
                    WITH n,
                         CASE
                             WHEN 'Person' IN labels(n) THEN 0
                             WHEN 'Decision' IN labels(n) THEN 1
                             WHEN 'Account' IN labels(n) THEN 2
                             WHEN 'Policy' IN labels(n) THEN 3
                             ELSE 4
                         END AS prio
                    RETURN DISTINCT coalesce(n.id, elementId(n)) AS aid, prio
                    ORDER BY prio ASC
                    LIMIT $limit
                    """,
                    {"tokens": tokens[:8], "limit": limit},
                )
                anchors = [str(r["aid"]) for r in res if r["aid"]]

            if not anchors:
                fallback_res = session.run(
                    """
                    MATCH (d:Decision)
                    RETURN coalesce(d.id, elementId(d)) AS aid
                    ORDER BY d.decision_timestamp DESC
                    LIMIT $limit
                    """,
                    {"limit": limit},
                )
                anchors = [str(r["aid"]) for r in fallback_res if r["aid"]]
        return anchors

    def get_candidate_subgraph_for_entities(
        self,
        ids: Optional[list[str]] = None,
        names: Optional[list[str]] = None,
        emails: Optional[list[str]] = None,
        account_numbers: Optional[list[str]] = None,
        transaction_ids: Optional[list[str]] = None,
        depth: int = 2,
        primary_limit: int = 25,
        total_limit: int = 110,
    ) -> tuple[GraphData, dict[str, dict[str, list[float]]], list[str]]:
        """
        Read-only multi-hop candidate subgraph acquisition for TIB compression.
        Returns (GraphData without vectors, server-side node_embeddings lookup, anchor element IDs).
        """
        ids = [str(v) for v in (ids or []) if v]
        names = [str(v) for v in (names or []) if v]
        emails = [str(v) for v in (emails or []) if v]
        account_numbers = [str(v) for v in (account_numbers or []) if v]
        transaction_ids = [str(v) for v in (transaction_ids or []) if v]

        if not (ids or names or emails or account_numbers or transaction_ids):
            return GraphData(nodes=[], relationships=[]), {}, []

        depth = max(1, min(int(depth), 3))
        total_limit = max(10, min(int(total_limit), 200))

        with self.driver.session(database=self.database) as session:
            primary_result = session.run(
                """
                MATCH (n)
                WHERE (size($ids) > 0 AND (n.id IN $ids OR elementId(n) IN $ids))
                   OR (size($names) > 0 AND n.name IN $names)
                   OR (size($emails) > 0 AND n.email IN $emails)
                   OR (size($account_numbers) > 0 AND n.account_number IN $account_numbers)
                   OR (size($transaction_ids) > 0 AND n.transaction_id IN $transaction_ids)
                RETURN DISTINCT n
                LIMIT $primary_limit
                """,
                {
                    "ids": ids,
                    "names": names,
                    "emails": emails,
                    "account_numbers": account_numbers,
                    "transaction_ids": transaction_ids,
                    "primary_limit": primary_limit,
                },
            )
            primary_nodes = [r["n"] for r in primary_result if r["n"] is not None]
            if not primary_nodes:
                return GraphData(nodes=[], relationships=[]), {}, []

            node_map = {n.element_id: n for n in primary_nodes}
            anchor_eids = [str(n.element_id) for n in primary_nodes]
            frontier_eids = list(anchor_eids)

            # BFS frontier expansion in Cypher up to `depth` hops within candidate budget
            for hop in range(depth):
                remaining = total_limit - len(node_map)
                if remaining <= 0 or not frontier_eids:
                    break
                hop_res = session.run(
                    """
                    UNWIND $frontier AS eid
                    MATCH (n) WHERE elementId(n) = eid
                    OPTIONAL MATCH (n)-[r]-(m)
                    WHERE m IS NOT NULL AND NOT (elementId(m) IN $seen)
                      AND NOT type(r) IN ['HAS_SIMILAR_FACTORS', 'BELONGS_TO_DECISION_COMMUNITY', 'BELONGS_TO_ACCOUNT_COMMUNITY', 'SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH']
                    RETURN DISTINCT m
                    LIMIT $cap
                    """,
                    {
                        "frontier": frontier_eids,
                        "seen": list(node_map.keys()),
                        "cap": remaining,
                    },
                )
                next_frontier: list[str] = []
                for rec in hop_res:
                    nbr = rec["m"]
                    if nbr is not None and nbr.element_id not in node_map and len(node_map) < total_limit:
                        node_map[nbr.element_id] = nbr
                        next_frontier.append(nbr.element_id)
                frontier_eids = next_frontier

            # Fetch all valid relationships induced across collected candidate nodes
            all_eids = list(node_map.keys())
            rel_res = session.run(
                """
                MATCH (a)-[r]->(b)
                WHERE elementId(a) IN $eids AND elementId(b) IN $eids
                  AND NOT type(r) IN ['HAS_SIMILAR_FACTORS', 'BELONGS_TO_DECISION_COMMUNITY', 'BELONGS_TO_ACCOUNT_COMMUNITY', 'SHARES_HIGH_PERCENTAGE_OF_TRANSACTIONS_WITH']
                RETURN DISTINCT r
                """,
                {"eids": all_eids},
            )

            rel_map = {}
            for rec in rel_res:
                rel = rec["r"]
                if rel is not None:
                    rel_map[rel.element_id] = rel

            node_embeddings: dict[str, dict[str, list[float]]] = {}
            graph_nodes: list[GraphNode] = []
            for raw_node in node_map.values():
                raw_dict = dict(raw_node)
                eid = str(raw_node.element_id)
                domain_id = str(raw_dict.get("id") or "")

                sem_emb = (
                    raw_dict.get("reasoning_embedding")
                    or raw_dict.get("description_embedding")
                    or raw_dict.get("embedding")
                )
                str_emb = (
                    raw_dict.get("fastrp_embedding")
                    or raw_dict.get("fast_rp_embedding")
                )
                emb_payload: dict[str, list[float]] = {}
                if isinstance(sem_emb, (list, tuple)) and len(sem_emb) > 0:
                    emb_payload["semantic"] = [float(x) for x in sem_emb]
                if isinstance(str_emb, (list, tuple)) and len(str_emb) > 0:
                    emb_payload["structural"] = [float(x) for x in str_emb]
                if emb_payload:
                    node_embeddings[eid] = emb_payload
                    if domain_id:
                        node_embeddings[domain_id] = emb_payload

                graph_nodes.append(
                    GraphNode(
                        id=eid,
                        labels=list(raw_node.labels),
                        properties=convert_node_properties(raw_dict),
                    )
                )

            node_id_set = {gn.id for gn in graph_nodes}
            graph_rels = [
                GraphRelationship(
                    id=str(rel.element_id),
                    type=rel.type,
                    start_node_id=str(rel.start_node.element_id),
                    end_node_id=str(rel.end_node.element_id),
                    properties=convert_node_properties(dict(rel)),
                )
                for rel in rel_map.values()
                if str(rel.start_node.element_id) in node_id_set
                and str(rel.end_node.element_id) in node_id_set
            ]

            return GraphData(nodes=graph_nodes, relationships=graph_rels), node_embeddings, anchor_eids


# Singleton instance
context_graph_client = ContextGraphClient()
