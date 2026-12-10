"""
Pydantic models for API requests and responses.
"""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class ConversationMessage(BaseModel):
    """A message in the conversation history."""

    role: str  # 'user' or 'assistant'
    content: str


class ChatRequest(BaseModel):
    """Request to send a message to the AI agent."""

    message: str
    session_id: Optional[str] = None
    conversation_history: list[ConversationMessage] = Field(default_factory=list)
    tib_enabled: bool = True
    tib_beta: float = Field(default=0.5, ge=0.0, le=5.0)
    max_context_tokens: Optional[int] = Field(default=None, ge=50, le=32000)


class ToolCall(BaseModel):
    """Record of a tool call made by the agent."""

    name: str
    input: dict[str, Any] = Field(default_factory=dict)
    output: Optional[Any] = None


class ChatResponse(BaseModel):
    """Response from the AI agent."""

    response: str
    session_id: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    decisions_made: list[str] = Field(default_factory=list)  # Decision IDs
    tib_telemetry: Optional[dict[str, Any]] = None


class DecisionRequest(BaseModel):
    """Request to record a new decision."""

    decision_type: str
    category: str
    reasoning: str
    customer_id: Optional[str] = None
    account_id: Optional[str] = None
    transaction_id: Optional[str] = None
    risk_factors: list[str] = Field(default_factory=list)
    precedent_ids: list[str] = Field(default_factory=list)
    policy_ids: list[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.8, ge=0.0, le=1.0)


class HumanReviewRequest(BaseModel):
    """Request to submit a human review (with optional override) of an AI evaluation."""

    ai_recommendation: str  # 'approval', 'rejection', 'escalation'
    human_decision: str  # 'approval', 'rejection', 'escalation'
    category: str = "credit"
    reasoning: str  # AI case evaluation / reasoning
    reasoning_summary: Optional[str] = None
    reviewed_by: str
    reviewer_role: str = "Analyst"
    review_rationale: str
    customer_id: Optional[str] = None
    account_id: Optional[str] = None
    transaction_id: Optional[str] = None
    policy_ids: list[str] = Field(default_factory=list)
    precedent_ids: list[str] = Field(default_factory=list)
    risk_factors: list[str] = Field(default_factory=list)
    confidence_score: float = Field(default=0.8, ge=0.0, le=1.0)
    session_id: Optional[str] = None


class OutcomeUpdateRequest(BaseModel):
    """Request to record or update the real-world outcome of a decision."""

    real_outcome: str  # e.g. 'loan_repaid', 'loan_defaulted', 'fraud_confirmed', 'false_positive', 'compliant'
    outcome_notes: Optional[str] = None
    outcome_recorded_by: Optional[str] = None


class GraphNode(BaseModel):
    """A node in the graph for visualization."""

    id: str
    labels: list[str]
    properties: dict[str, Any]


class GraphRelationship(BaseModel):
    """A relationship in the graph for visualization."""

    id: str
    type: str
    start_node_id: str = Field(alias="startNodeId", serialization_alias="startNodeId")
    end_node_id: str = Field(alias="endNodeId", serialization_alias="endNodeId")
    properties: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class GraphData(BaseModel):
    """Graph data for NVL visualization."""

    nodes: list[GraphNode]
    relationships: list[GraphRelationship]

    model_config = {"by_alias": True}


class CustomerSearchResult(BaseModel):
    """Result from customer search."""

    id: str
    name: str
    email: Optional[str] = None
    risk_score: float
    account_count: int = 0
    decision_count: int = 0


class FraudPattern(BaseModel):
    """Detected fraud pattern."""

    account_id: str
    account_number: str
    similarity_to_fraud: float
    risk_indicators: list[str] = Field(default_factory=list)
    similar_fraud_cases: list[str] = Field(default_factory=list)


class EntityMatch(BaseModel):
    """Potential duplicate entity match."""

    entity1_id: str
    entity1_name: str
    entity2_id: str
    entity2_name: str
    similarity_score: float
    match_reasons: list[str] = Field(default_factory=list)


class CommunityInfo(BaseModel):
    """Information about a decision community."""

    community_id: int
    decision_count: int
    decision_types: list[str]
    categories: list[str]
    top_decisions: list[str] = Field(default_factory=list)


# ============================================
# WHAT-IF & POLICY SIMULATOR MODELS (READ-ONLY)
# ============================================


class CaseWhatIfInputs(BaseModel):
    """Tweakable shadow scenario inputs for a single decision case."""

    requested_amount: float = Field(default=0.0, ge=0.0)
    customer_risk_score: float = Field(default=0.25, ge=0.0, le=1.0)
    credit_score: Optional[int] = Field(default=None, ge=300, le=900)
    dti_percent: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    open_alerts_count: int = Field(default=0, ge=0, le=50)
    account_risk_tier: str = Field(default="low")
    risk_factors: list[str] = Field(default_factory=list)
    has_exception_approval: bool = False


class CaseWhatIfRequest(BaseModel):
    """Request to run a read-only counterfactual simulation on a decision."""

    decision_id: str
    modified_inputs: CaseWhatIfInputs
    use_ai_reasoning: bool = False


class TippingPointRequest(BaseModel):
    """Request to find minimal adjustments that flip a rejection/escalation."""

    decision_id: str
    current_inputs: Optional[CaseWhatIfInputs] = None


class PolicyParameters(BaseModel):
    """Editable in-memory threshold parameters for a policy node."""

    monetary_threshold: Optional[float] = Field(default=None, ge=0.0)
    max_risk_score: Optional[float] = Field(default=0.65, ge=0.0, le=1.0)
    max_open_alerts: Optional[int] = Field(default=1, ge=0, le=20)
    min_credit_score: Optional[int] = Field(default=None, ge=300, le=900)
    max_dti_percent: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    allow_exception: bool = True


class PolicyBacktestRequest(BaseModel):
    """Request to replay modified policy parameters over historical decisions."""

    policy_id: str
    modified_parameters: PolicyParameters
    category: Optional[str] = None
    limit: int = Field(default=200, ge=10, le=500)


class BacktestExplainRequest(BaseModel):
    """Request for selective AI narrative on a policy backtest or flipped case."""

    policy_id: str
    policy_name: str
    baseline_parameters: PolicyParameters
    modified_parameters: PolicyParameters
    impact_summary: dict[str, Any] = Field(default_factory=dict)
    tradeoff_metrics: dict[str, Any] = Field(default_factory=dict)
    selected_case: Optional[dict[str, Any]] = None


# ============================================
# AUDIT DOSSIER PDF EXPORT MODELS
# ============================================


class LiveAuditToolCall(BaseModel):
    """Tool invocation record from an active AI chat evaluation."""

    name: str
    input: dict[str, Any] = Field(default_factory=dict)
    output: Optional[Any] = None


class LiveAuditEvaluationPayload(BaseModel):
    """Live chat AI evaluation metadata exported before or after persistence."""

    user_prompt: Optional[str] = None
    ai_recommendation: str
    category: str = "general"
    confidence_score: Optional[float] = 0.8
    risk_factors: list[str] = Field(default_factory=list)
    reasoning: str = ""
    reasoning_summary: Optional[str] = None
    plain_summary: Optional[str] = None
    customer_id: Optional[str] = None
    customer_name: Optional[str] = None
    account_id: Optional[str] = None
    transaction_id: Optional[str] = None
    policy_ids: list[str] = Field(default_factory=list)
    precedent_ids: list[str] = Field(default_factory=list)
    tool_calls: list[LiveAuditToolCall] = Field(default_factory=list)
    graph_data: Optional[dict[str, Any]] = None


class AuditPdfExportRequest(BaseModel):
    """Request to render a regulator-ready Audit Dossier PDF."""

    decision_id: Optional[str] = None
    live_evaluation: Optional[LiveAuditEvaluationPayload] = None
    graph_image_base64: Optional[str] = None


class TibPreviewRequest(BaseModel):
    """Request to preview Topological Information Bottleneck compression on a subgraph."""

    query: str
    entity_id: Optional[str] = None
    depth: int = Field(default=2, ge=1, le=3)
    limit: int = Field(default=100, ge=10, le=200)
    tib_enabled: bool = True
    tib_beta: float = Field(default=0.5, ge=0.0, le=5.0)
    max_context_tokens: Optional[int] = Field(default=None, ge=50, le=32000)
