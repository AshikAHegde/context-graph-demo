import axios from "axios";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    "Content-Type": "application/json",
  },
});

// Types
export interface GraphNode {
  id: string;
  labels: string[];
  properties: Record<string, unknown>;
}

export interface GraphRelationship {
  id: string;
  type: string;
  startNodeId: string;
  endNodeId: string;
  properties: Record<string, unknown>;
}

export interface GraphData {
  nodes: GraphNode[];
  relationships: GraphRelationship[];
}

export interface Decision {
  id: string;
  decision_type: string;
  category: string;
  reasoning: string;
  reasoning_summary?: string;
  outcome?: string;
  confidence?: number;
  confidence_score?: number;
  risk_factors: string[];
  timestamp?: string;
  decision_timestamp?: string;
  made_by?: string;
  status: string;
  source_system?: string;
  target_types?: string[];
  policies_applied?: string[];
  // Human review & override fields (optional for legacy seeded nodes)
  ai_recommendation?: string;
  human_decision?: string;
  is_human_override?: boolean;
  reviewed_by?: string;
  reviewer_role?: string;
  review_rationale?: string;
  reviewed_at?: string;
  review_status?: string;
  // Real-world outcome tracking fields
  real_outcome?: string;
  outcome_status?: string;
  outcome_notes?: string;
  outcome_recorded_at?: string;
  outcome_recorded_by?: string;
  // Cryptographic Merkle-DAG seal metadata
  root_hash?: string;
  state_snapshot_hash?: string;
  policy_hash?: string;
  llm_version?: string;
  llm_version_hash?: string;
  prompt_hash?: string;
  context_merkle_root?: string;
  signature?: string;
  signer_key_id?: string;
  signer_public_key_hex?: string;
  parent_root_hashes?: string[];
  seal_status?: "live-sealed" | "legacy-sealed" | string;
  sealed_at?: string;
}

export interface ReviewContext {
  is_actionable: boolean;
  ai_recommendation: "approval" | "rejection" | "escalation";
  category: string;
  confidence_score: number;
  risk_factors: string[];
  reasoning: string;
  reasoning_summary?: string;
  plain_summary?: string;
  customer_id?: string | null;
  customer_name?: string | null;
  account_id?: string | null;
  transaction_id?: string | null;
  policy_ids: string[];
  precedent_ids: string[];
}

export interface HumanReviewRequest {
  ai_recommendation: string;
  human_decision: string;
  category: string;
  reasoning: string;
  reasoning_summary?: string;
  reviewed_by: string;
  reviewer_role: string;
  review_rationale: string;
  customer_id?: string | null;
  account_id?: string | null;
  transaction_id?: string | null;
  policy_ids?: string[];
  precedent_ids?: string[];
  risk_factors?: string[];
  confidence_score?: number;
  session_id?: string | null;
}

export interface HumanReviewResponse {
  success: boolean;
  decision_id: string;
  is_human_override: boolean;
  decision: Decision;
  graph_data: GraphData;
}

export interface OutcomeUpdateRequest {
  real_outcome: string;
  outcome_notes?: string;
  outcome_recorded_by?: string;
}

export interface OutcomeUpdateResponse {
  success: boolean;
  decision: Decision;
  graph_data: GraphData;
}

export interface Customer {
  id: string;
  first_name: string;
  last_name: string;
  email: string;
  risk_score: number;
  customer_since: string;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  tool_calls?: Array<{
    name: string;
    input: Record<string, unknown>;
    output?: unknown;
  }>;
}

export interface ChatResponse {
  response: string;
  session_id: string;
  tool_calls: Array<{
    name: string;
    input: Record<string, unknown>;
    output?: unknown;
  }>;
  decisions_made: string[];
  tib_telemetry?: TibTelemetry | null;
}

export interface TibNodeScore {
  id: string;
  domain_id: string;
  label: string;
  caption: string;
  status: "kept" | "bridge" | "pruned";
  role: string;
  relevance_score: number;
  marginal_gain: number;
  redundancy_score: number;
  token_cost: number;
  hop_distance: number;
  reason_code: string;
  reason: string;
}

export interface TibTelemetry {
  tib_enabled: boolean;
  beta: number;
  max_context_tokens?: number | null;
  raw_node_count: number;
  kept_node_count: number;
  bridge_node_count: number;
  pruned_node_count: number;
  raw_edge_count: number;
  kept_edge_count: number;
  pruned_edge_count: number;
  raw_tokens: number;
  compressed_tokens: number;
  tokens_saved: number;
  token_reduction_pct: number;
  objective_score: number;
  mutual_information_score: number;
  connectivity_preserved: boolean;
  anchor_reachability_pct: number;
  kept_components: number;
  compression_latency_ms: number;
  kept_nodes: TibNodeScore[];
  pruned_nodes: TibNodeScore[];
}

export interface TibOverlay {
  enabled: boolean;
  beta: number;
  raw_node_count: number;
  kept_node_count: number;
  pruned_node_count: number;
  token_reduction_pct: number;
  kept_node_ids: string[];
  bridge_node_ids: string[];
  pruned_node_ids: string[];
  pruned_edge_ids: string[];
  node_scores: Record<string, TibNodeScore>;
}

export interface TibPreviewResponse {
  read_only: boolean;
  anchors_resolved: string[];
  telemetry: TibTelemetry;
  overlay: TibOverlay;
  candidate_graph: GraphData;
  compressed_graph: GraphData;
  raw_prompt_preview: string;
  compressed_prompt_preview: string;
}

export interface TibOptions {
  tibEnabled?: boolean;
  tibBeta?: number;
  maxContextTokens?: number | null;
}

export const TIB_MODE_PRESETS = [
  { label: "Low", beta: 0.25 },
  { label: "Balanced", beta: 0.5 },
  { label: "Tight", beta: 1.0 },
] as const;

export function getTibModeLabel(beta: number): "Low" | "Balanced" | "Tight" {
  if (beta <= 0.35) return "Low";
  if (beta <= 0.75) return "Balanced";
  return "Tight";
}

export interface SimilarDecision {
  decision: Decision;
  similarity_score: number;
  similarity_type: string;
}

export interface CausalChain {
  decision_id: string;
  causes: Decision[];
  effects: Decision[];
  depth: number;
}

// API Functions

export interface BackendHealth {
  status: string;
  neo4j_connected: boolean;
}

export async function getBackendHealth(): Promise<BackendHealth> {
  const response = await api.get<BackendHealth>("/health");
  return response.data;
}

// Chat
export async function sendChatMessage(
  message: string,
  conversationHistory: ChatMessage[] = [],
  tibOptions?: TibOptions,
): Promise<ChatResponse> {
  const response = await api.post("/api/chat", {
    message,
    conversation_history: conversationHistory,
    tib_enabled: tibOptions?.tibEnabled ?? true,
    tib_beta: tibOptions?.tibBeta ?? 0.5,
    max_context_tokens: tibOptions?.maxContextTokens ?? null,
  });
  return response.data;
}

// Agent context for transparency/debugging
export interface AgentContext {
  system_prompt: string;
  model: string;
  available_tools: string[];
  mcp_server: string;
}

// Streaming chat event types
export interface StreamAgentContextEvent {
  type: "agent_context";
  context: AgentContext;
}

export interface StreamTextEvent {
  type: "text";
  content: string;
}

export interface StreamToolUseEvent {
  type: "tool_use";
  name: string;
  input: Record<string, unknown>;
}

export interface StreamToolResultEvent {
  type: "tool_result";
  name: string;
  output: unknown;
}

export interface StreamDoneEvent {
  type: "done";
  tool_calls: Array<{
    name: string;
    input: Record<string, unknown>;
    output?: unknown;
  }>;
  decisions_made: string[];
  tib_telemetry?: TibTelemetry | null;
  tib_overlay?: TibOverlay | null;
}

export interface StreamTibTelemetryEvent {
  type: "tib_telemetry";
  telemetry: TibTelemetry;
  overlay?: TibOverlay | null;
}

export interface StreamErrorEvent {
  type: "error";
  error: string;
}

export interface StreamReviewContextEvent {
  type: "review_context";
  review_context: ReviewContext;
}

export interface CaseWhatIfInputs {
  requested_amount: number;
  customer_risk_score: number;
  credit_score?: number | null;
  dti_percent?: number | null;
  open_alerts_count: number;
  account_risk_tier: string;
  risk_factors: string[];
  has_exception_approval: boolean;
}

export interface PolicyParameters {
  monetary_threshold?: number | null;
  max_risk_score?: number | null;
  max_open_alerts?: number | null;
  min_credit_score?: number | null;
  max_dti_percent?: number | null;
  allow_exception: boolean;
}

export interface SimulationOverlay {
  mode: "case_what_if" | "policy_backtest";
  read_only: boolean;
  label: string;
  focus_decision_id?: string;
  modified_policy_ids: string[];
  flipped_decision_states: Record<
    string,
    {
      original: string;
      simulated: string;
      direction: string;
    }
  >;
  flipped_edge_ids: string[];
}

export interface SimulationCheckDiff {
  rule_id: string;
  label: string;
  policy_name: string;
  threshold_display: string;
  original_status: string;
  simulated_status: string;
  changed: boolean;
  detail: string;
}

export interface CaseSimulationContext {
  read_only: boolean;
  decision_id: string;
  category: string;
  decision_type: string;
  original_verdict: string;
  original_confidence: number;
  original_risk_index: number;
  original_reasoning: string;
  entity_names: string[];
  primary_policy: {
    id: string;
    name: string;
    category?: string;
    parameters: PolicyParameters;
  };
  baseline_inputs: CaseWhatIfInputs;
  assumptions: string[];
  graph_data?: GraphData | null;
}

export interface CaseWhatIfResponse {
  read_only: boolean;
  decision_id: string;
  category: string;
  entity_names: string[];
  primary_policy: {
    id: string;
    name: string;
    category?: string;
    parameters: PolicyParameters;
  };
  original: {
    verdict: string;
    confidence: number;
    risk_index: number;
    inputs: CaseWhatIfInputs;
  };
  simulated: {
    verdict: string;
    confidence: number;
    risk_index: number;
    confidence_delta: number;
    risk_delta: number;
    inputs: CaseWhatIfInputs;
  };
  verdict_flipped: boolean;
  flip_direction: string;
  checks: SimulationCheckDiff[];
  newly_satisfied: string[];
  newly_violated: string[];
  causal_changes: string[];
  plain_language_summary: string;
  ai_narrative?: string | null;
  assumptions: string[];
  graph_data?: GraphData | null;
  overlay: SimulationOverlay;
}

export interface TippingPointOption {
  id: string;
  title: string;
  description: string;
  effort_score: number;
  modified_inputs: CaseWhatIfInputs;
}

export interface TippingPointResponse {
  read_only: boolean;
  decision_id: string;
  original_verdict: string;
  already_approved: boolean;
  tipping_points: TippingPointOption[];
  message: string;
}

export interface SimulationPolicy {
  id: string;
  name: string;
  category: string;
  description?: string;
  threshold_rules?: unknown;
  baseline_parameters: PolicyParameters;
  parameter_notes: string[];
}

export interface BacktestFlippedCase {
  decision_id: string;
  category: string;
  entity_name: string;
  stored_verdict: string;
  baseline_verdict: string;
  simulated_verdict: string;
  flip_type: string;
  flip_label: string;
  requested_amount: number;
  customer_risk_score: number;
  open_alerts_count: number;
  real_outcome?: string | null;
  is_human_override: boolean;
  changed_rules: string[];
  reasoning: string;
}

export interface PolicyBacktestResponse {
  read_only: boolean;
  policy: {
    id: string;
    name: string;
    category?: string;
    description?: string;
  };
  baseline_parameters: PolicyParameters;
  modified_parameters: PolicyParameters;
  parameter_notes: string[];
  impact_summary: {
    total_tested: number;
    total_flipped: number;
    approved_to_rejected: number;
    rejected_to_approved: number;
    other_flips: number;
    unchanged: number;
  };
  tradeoff_metrics: {
    outcomes_tracked_in_flips: number;
    adverse_prevented: number;
    clean_blocked: number;
    adverse_allowed: number;
    clean_unlocked: number;
    human_overrides_matched: number;
    summary: string;
  };
  flipped_cases: BacktestFlippedCase[];
  graph_data: GraphData;
  overlay: SimulationOverlay;
}

export interface ChatSimulationContext {
  mode: "case_what_if";
  decision_id: string;
  modified_inputs: CaseWhatIfInputs;
  what_if_result?: CaseWhatIfResponse;
  tipping_points?: TippingPointResponse | null;
  overlay?: SimulationOverlay;
}

export interface StreamSimulationContextEvent {
  type: "simulation_context";
  simulation_context: ChatSimulationContext;
}

export type StreamEvent =
  | StreamAgentContextEvent
  | StreamTextEvent
  | StreamToolUseEvent
  | StreamToolResultEvent
  | StreamReviewContextEvent
  | StreamSimulationContextEvent
  | StreamTibTelemetryEvent
  | StreamDoneEvent
  | StreamErrorEvent;

// Streaming chat with SSE
export async function* streamChatMessage(
  message: string,
  conversationHistory: ChatMessage[] = [],
  tibOptions?: TibOptions,
): AsyncGenerator<StreamEvent, void, unknown> {
  const response = await fetch(`${API_BASE_URL}/api/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      message,
      conversation_history: conversationHistory,
      tib_enabled: tibOptions?.tibEnabled ?? true,
      tib_beta: tibOptions?.tibBeta ?? 0.5,
      max_context_tokens: tibOptions?.maxContextTokens ?? null,
    }),
  });

  if (!response.ok) {
    const body = await response.text();
    let detail = body;
    try {
      const parsed = JSON.parse(body);
      detail = parsed.detail || parsed.error || body;
    } catch {
      // Keep the response body as the diagnostic when it is not JSON.
    }
    throw new Error(`Chat request failed (${response.status}): ${detail || response.statusText}`);
  }

  const reader = response.body?.getReader();
  if (!reader) {
    throw new Error("No response body");
  }

  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";

    for (const line of lines) {
      if (line.startsWith("event:")) {
        // Parse event type for next data line
        continue;
      }
      if (line.startsWith("data:")) {
        const data = line.slice(5).trim();
        if (data) {
          try {
            const parsed = JSON.parse(data);
            console.log("SSE parsed data:", parsed);
            // Determine event type from data content
            if ("keepalive" in parsed) {
              // Keep-alive ping - ignore silently
              continue;
            } else if (
              "system_prompt" in parsed &&
              "available_tools" in parsed
            ) {
              // Agent context event
              yield { type: "agent_context", context: parsed };
            } else if ("content" in parsed && !("type" in parsed)) {
              yield { type: "text", content: parsed.content };
            } else if ("error" in parsed) {
              yield { type: "error", error: parsed.error };
            } else if ("review_context" in parsed) {
              yield {
                type: "review_context",
                review_context: parsed.review_context,
              };
            } else if ("simulation_context" in parsed) {
              yield {
                type: "simulation_context",
                simulation_context: parsed.simulation_context,
              };
            } else if ("tib_telemetry" in parsed && parsed.tool_calls === undefined) {
              yield {
                type: "tib_telemetry",
                telemetry: parsed.tib_telemetry,
                overlay: parsed.tib_overlay ?? null,
              };
            } else if (parsed.tool_calls !== undefined) {
              yield {
                type: "done",
                tool_calls: parsed.tool_calls,
                decisions_made: parsed.decisions_made || [],
                tib_telemetry: parsed.tib_telemetry ?? null,
                tib_overlay: parsed.tib_overlay ?? null,
              };
            } else if (
              "name" in parsed &&
              Object.prototype.hasOwnProperty.call(parsed, "output")
            ) {
              // Tool result - check for "output" key existence (can be null)
              console.log("Yielding tool_result:", parsed.name, parsed.output);
              yield {
                type: "tool_result",
                name: parsed.name,
                output: parsed.output,
              };
            } else if ("name" in parsed && "input" in parsed) {
              yield {
                type: "tool_use",
                name: parsed.name,
                input: parsed.input,
              };
            } else {
              console.log("Unhandled SSE data:", parsed);
            }
          } catch (e) {
            console.error("Failed to parse SSE data:", data, e);
          }
        }
      }
    }
  }
}

// Customers
export async function searchCustomers(
  query: string,
  limit = 10,
): Promise<Customer[]> {
  const response = await api.get("/api/customers/search", {
    params: { query, limit },
  });
  return response.data;
}

export async function getCustomer(customerId: string): Promise<Customer> {
  const response = await api.get(`/api/customers/${customerId}`);
  return response.data;
}

export async function getCustomerDecisions(
  customerId: string,
): Promise<Decision[]> {
  const response = await api.get(`/api/customers/${customerId}/decisions`);
  return response.data;
}

// Decisions
export async function getDecision(decisionId: string): Promise<Decision> {
  const response = await api.get(`/api/decisions/${decisionId}`);
  return response.data;
}

export async function listDecisions(
  category?: string,
  decisionType?: string,
  limit = 20,
  filters?: {
    reviewStatus?: string;
    outcomeStatus?: string;
    isHumanOverride?: boolean;
  },
): Promise<Decision[]> {
  const response = await api.get("/api/decisions", {
    params: {
      category,
      decision_type: decisionType,
      review_status: filters?.reviewStatus,
      outcome_status: filters?.outcomeStatus,
      is_human_override: filters?.isHumanOverride,
      limit,
    },
  });
  return response.data.decisions;
}

export async function submitHumanReview(
  payload: HumanReviewRequest,
): Promise<HumanReviewResponse> {
  const response = await api.post<HumanReviewResponse>(
    "/api/decisions/review",
    payload,
  );
  return response.data;
}

export async function recordDecisionOutcome(
  decisionId: string,
  payload: OutcomeUpdateRequest,
): Promise<OutcomeUpdateResponse> {
  const response = await api.patch<OutcomeUpdateResponse>(
    `/api/decisions/${encodeURIComponent(decisionId)}/outcome`,
    payload,
  );
  return response.data;
}

export async function getSimilarDecisions(
  decisionId: string,
  limit = 5,
  similarityType: "structural" | "semantic" | "hybrid" = "hybrid",
): Promise<SimilarDecision[]> {
  const response = await api.get(`/api/decisions/${decisionId}/similar`, {
    params: { limit, similarity_type: similarityType },
  });
  return response.data;
}

export async function getCausalChain(
  decisionId: string,
  depth = 3,
): Promise<CausalChain> {
  const response = await api.get(`/api/decisions/${decisionId}/causal-chain`, {
    params: { depth },
  });
  return response.data;
}

export async function recordDecision(
  decision: Partial<Decision>,
): Promise<Decision> {
  const response = await api.post("/api/decisions", decision);
  return response.data;
}

// Policies
export async function getPolicies(): Promise<
  Array<{ id: string; name: string; rules: string[] }>
> {
  const response = await api.get("/api/policies");
  return response.data;
}

export async function getPolicy(
  policyId: string,
): Promise<{ id: string; name: string; rules: string[] }> {
  const response = await api.get(`/api/policies/${policyId}`);
  return response.data;
}

// Graph Visualization
export async function getGraphData(
  centerNodeId?: string,
  depth = 2,
  nodeTypes?: string[],
): Promise<GraphData> {
  const response = await api.get("/api/graph", {
    params: {
      center_node_id: centerNodeId,
      depth,
      node_types: nodeTypes?.join(","),
    },
  });
  return response.data;
}

export interface RelationshipPattern {
  from_label: string;
  rel_type: string;
  to_label: string;
  count: number;
}

export interface GraphSchema {
  node_labels: string[];
  node_counts: Record<string, number>;
  relationship_types: string[];
  relationship_counts: Record<string, number>;
  relationship_patterns: RelationshipPattern[];
  property_keys: string[];
  indexes: Array<{
    name: string;
    type: string;
    labels_or_types: string[];
    properties: string[];
    state: string;
  }>;
  constraints: Array<{
    name: string;
    type: string;
    labels_or_types: string[];
    properties: string[];
  }>;
}

export async function getGraphSchema(): Promise<GraphSchema> {
  const response = await api.get("/api/graph/schema");
  return response.data;
}

// Convert schema to GraphData for visualization
export function schemaToGraphData(schema: GraphSchema): GraphData {
  const nodes: GraphNode[] = [];
  const relationships: GraphRelationship[] = [];

  // Create nodes for each label
  schema.node_labels.forEach((label) => {
    nodes.push({
      id: `label_${label}`,
      labels: [label],
      properties: {
        name: label,
        count: schema.node_counts[label] || 0,
        isSchemaNode: true,
      },
    });
  });

  // Create relationships from patterns
  schema.relationship_patterns.forEach((pattern, index) => {
    relationships.push({
      id: `rel_${index}_${pattern.from_label}_${pattern.rel_type}_${pattern.to_label}`,
      type: pattern.rel_type,
      startNodeId: `label_${pattern.from_label}`,
      endNodeId: `label_${pattern.to_label}`,
      properties: {
        count: pattern.count,
        isSchemaRelationship: true,
      },
    });
  });

  return { nodes, relationships };
}

export async function getDecisionGraph(
  decisionId: string,
  depth = 2,
): Promise<GraphData> {
  const response = await api.get(`/api/graph/decision/${decisionId}`, {
    params: { depth },
  });
  return response.data;
}

// Expand a node to get all connected nodes
export async function expandNode(
  nodeId: string,
  limit = 50,
): Promise<GraphData> {
  const response = await api.get(
    `/api/graph/expand/${encodeURIComponent(nodeId)}`,
    {
      params: { limit },
    },
  );
  return response.data;
}

// Get relationships between a set of nodes
export async function getRelationshipsBetween(
  nodeIds: string[],
): Promise<GraphRelationship[]> {
  const response = await api.post("/api/graph/relationships", nodeIds);
  return response.data.relationships;
}

// GDS Analytics
export async function runFastRP(): Promise<{ nodes_updated: number }> {
  const response = await api.post("/api/gds/fastrp");
  return response.data;
}

export async function detectCommunities(): Promise<
  Array<{ community_id: number; members: string[] }>
> {
  const response = await api.get("/api/gds/communities");
  return response.data;
}

export async function getInfluenceScores(
  limit = 20,
): Promise<Array<{ id: string; score: number }>> {
  const response = await api.get("/api/gds/influence", {
    params: { limit },
  });
  return response.data;
}

export async function detectFraudPatterns(accountId: string): Promise<{
  risk_score: number;
  patterns: string[];
  similar_accounts: string[];
}> {
  const response = await api.get(`/api/gds/fraud-patterns/${accountId}`);
  return response.data;
}

// Vector Search
export async function semanticSearch(
  query: string,
  nodeType = "Decision",
  limit = 10,
): Promise<Array<{ id: string; score: number; content: string }>> {
  const response = await api.post("/api/vector/search", {
    query,
    node_type: nodeType,
    limit,
  });
  return response.data;
}

export async function hybridSearch(
  query: string,
  nodeType = "Decision",
  limit = 10,
): Promise<
  Array<{
    id: string;
    semantic_score: number;
    structural_score: number;
    combined_score: number;
  }>
> {
  const response = await api.post("/api/vector/hybrid-search", {
    query,
    node_type: nodeType,
    limit,
  });
  return response.data;
}

// ============================================
// READ-ONLY WHAT-IF & POLICY SIMULATOR APIs
// ============================================

export async function getCaseSimulationContext(
  decisionId: string,
): Promise<CaseSimulationContext> {
  const response = await api.get(`/api/simulate/case/${decisionId}/context`);
  return response.data;
}

export async function runCaseWhatIf(params: {
  decision_id: string;
  modified_inputs: CaseWhatIfInputs;
  use_ai_reasoning?: boolean;
}): Promise<CaseWhatIfResponse> {
  const response = await api.post("/api/simulate/what-if", params);
  return response.data;
}

export async function findTippingPoint(params: {
  decision_id: string;
  current_inputs?: CaseWhatIfInputs;
}): Promise<TippingPointResponse> {
  const response = await api.post("/api/simulate/tipping-point", params);
  return response.data;
}

export async function getSimulationPolicies(): Promise<SimulationPolicy[]> {
  const response = await api.get("/api/simulate/policies");
  return response.data.policies || [];
}

export async function runPolicyBacktest(params: {
  policy_id: string;
  modified_parameters: PolicyParameters;
  category?: string;
  limit?: number;
}): Promise<PolicyBacktestResponse> {
  const response = await api.post("/api/simulate/policy-backtest", params);
  return response.data;
}

export async function explainPolicyBacktest(params: {
  policy_id: string;
  policy_name: string;
  baseline_parameters: PolicyParameters;
  modified_parameters: PolicyParameters;
  impact_summary: PolicyBacktestResponse["impact_summary"];
  tradeoff_metrics: PolicyBacktestResponse["tradeoff_metrics"];
  selected_case?: BacktestFlippedCase;
}): Promise<{ read_only: boolean; explanation: string; source: string }> {
  const response = await api.post("/api/simulate/policy-backtest/explain", params);
  return response.data;
}

// ============================================
// REGULATOR-READY AUDIT DOSSIER PDF EXPORT APIs
// ============================================

export interface LiveAuditToolCall {
  name: string;
  input: Record<string, unknown>;
  output?: unknown;
}

export interface LiveAuditEvaluationPayload {
  user_prompt?: string | null;
  ai_recommendation: string;
  category: string;
  confidence_score?: number | null;
  risk_factors?: string[];
  reasoning: string;
  reasoning_summary?: string | null;
  plain_summary?: string | null;
  customer_id?: string | null;
  customer_name?: string | null;
  account_id?: string | null;
  transaction_id?: string | null;
  policy_ids?: string[];
  precedent_ids?: string[];
  tool_calls?: LiveAuditToolCall[];
  graph_data?: GraphData | null;
}

export interface AuditPdfDownloadResult {
  blob: Blob;
  filename: string;
  sha256?: string;
  reportId?: string;
}

function _extractAuditDownloadResult(
  data: Blob,
  headers: Record<string, unknown>,
  fallbackId: string,
): AuditPdfDownloadResult {
  const disposition = String(headers["content-disposition"] || "");
  const match = /filename\*?=(?:UTF-8''|")?([^";\n]+)"?/i.exec(disposition);
  const dateTag = new Date().toISOString().slice(0, 10);
  const safeFallback = `Audit_Dossier_${fallbackId.replace(/[^A-Za-z0-9_-]/g, "").slice(0, 24)}_${dateTag}.pdf`;
  return {
    blob: data,
    filename: match?.[1]?.replace(/"/g, "").trim() || safeFallback,
    sha256: headers["x-audit-sha256"] ? String(headers["x-audit-sha256"]) : undefined,
    reportId: headers["x-audit-report-id"] ? String(headers["x-audit-report-id"]) : undefined,
  };
}

export async function exportDecisionAuditPdf(
  decisionId: string,
  graphImageBase64?: string | null,
  liveEvaluation?: LiveAuditEvaluationPayload | null,
): Promise<AuditPdfDownloadResult> {
  const response = await api.post<Blob>(
    `/api/decisions/${encodeURIComponent(decisionId)}/audit-pdf`,
    {
      decision_id: decisionId,
      graph_image_base64: graphImageBase64 || null,
      live_evaluation: liveEvaluation || null,
    },
    { responseType: "blob" },
  );
  return _extractAuditDownloadResult(
    response.data,
    response.headers as Record<string, unknown>,
    decisionId,
  );
}

export async function exportLiveAuditPdf(
  liveEvaluation: LiveAuditEvaluationPayload,
  graphImageBase64?: string | null,
): Promise<AuditPdfDownloadResult> {
  const response = await api.post<Blob>(
    "/api/audit-pdf/export",
    {
      live_evaluation: liveEvaluation,
      graph_image_base64: graphImageBase64 || null,
    },
    { responseType: "blob" },
  );
  return _extractAuditDownloadResult(
    response.data,
    response.headers as Record<string, unknown>,
    liveEvaluation.customer_name || "LiveEvaluation",
  );
}

// TOPOLOGICAL INFORMATION BOTTLENECK (TIB) PREVIEW API
export async function previewTibCompression(params: {
  query: string;
  entityId?: string | null;
  depth?: number;
  limit?: number;
  tibEnabled?: boolean;
  tibBeta?: number;
  maxContextTokens?: number | null;
}): Promise<TibPreviewResponse> {
  const response = await api.post<TibPreviewResponse>("/api/tib/compress-preview", {
    query: params.query,
    entity_id: params.entityId ?? null,
    depth: params.depth ?? 2,
    limit: params.limit ?? 100,
    tib_enabled: params.tibEnabled ?? true,
    tib_beta: params.tibBeta ?? 0.5,
    max_context_tokens: params.maxContextTokens ?? null,
  });
  return response.data;
}

// CRYPTOGRAPHIC MERKLE-DAG & ZERO-KNOWLEDGE PROOF APIs
// (prototype, unaudited crypto)
export interface DecisionIntegrityResult {
  verified: boolean;
  seal_status: string;
  disclaimer: string;
  root_hash?: string;
  recomputed_root_hash?: string;
  context_merkle_root?: string;
  signer_key_id?: string;
  attestation_count?: number;
  checks: Record<string, boolean>;
  mismatches: string[];
}

export interface ZkProofBundle {
  protocol: string;
  disclaimer: string;
  generated_at: string;
  verifier_nonce: string;
  institution: {
    signer_key_id: string;
    public_key_hex: string;
    signature: string;
  };
  public_statement: Record<string, unknown>;
  sealed_zk_leaf: Record<string, unknown>;
  sealed_zk_merkle_proof: Record<string, unknown>;
  disclosed_policies: Array<Record<string, unknown>>;
  disclosed_precedents: Array<Record<string, unknown>>;
  zk_proofs: Record<string, unknown>;
  pii_redacted: string[];
}

export interface ZkVerifyResult {
  verified: boolean;
  disclaimer: string;
  checks: Record<string, boolean>;
  errors: string[];
  precedent_count: number;
  policy_count: number;
}

export interface InstitutionPublicKey {
  key_id: string;
  public_key_hex: string;
  public_key_pem: string;
  algorithm: string;
  disclaimer: string;
}

export async function verifyDecisionIntegrity(
  decisionId: string,
): Promise<DecisionIntegrityResult> {
  const response = await api.get<DecisionIntegrityResult>(
    `/api/decisions/${encodeURIComponent(decisionId)}/verify`,
  );
  return response.data;
}

export async function generateDecisionZkProof(
  decisionId: string,
  params?: {
    verifier_nonce?: string;
    max_risk_bps?: number;
    min_confidence_bps?: number;
    min_credit_score?: number;
  },
): Promise<ZkProofBundle> {
  const response = await api.post<ZkProofBundle>(
    `/api/decisions/${encodeURIComponent(decisionId)}/zk-proof`,
    params || {},
  );
  return response.data;
}

export async function verifyZkProof(params: {
  proof_bundle: Record<string, unknown>;
  expected_verifier_nonce?: string | null;
  trusted_public_key_hex?: string | null;
}): Promise<ZkVerifyResult> {
  const response = await api.post<ZkVerifyResult>("/api/zk/verify", params);
  return response.data;
}

export async function getInstitutionPublicKey(): Promise<InstitutionPublicKey> {
  const response = await api.get<InstitutionPublicKey>("/api/crypto/public-key");
  return response.data;
}

export async function backfillLegacySeals(
  limit = 50,
): Promise<{ sealed_count: number; sealed_ids: string[]; seal_status: string }> {
  const response = await api.post("/api/decisions/backfill-seals", null, {
    params: { limit },
  });
  return response.data;
}

export default api;
