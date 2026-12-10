"use client";

import { useState, useCallback, useEffect } from "react";
import Link from "next/link";
import { Box, Button, Menu, Portal } from "@chakra-ui/react";
import {
  LuBookOpen,
  LuChevronLeft,
  LuChevronRight,
  LuDatabase,
  LuFlaskConical,
  LuGitBranch,
  LuLandmark,
  LuMenu,
  LuMoon,
  LuNetwork,
  LuShieldCheck,
  LuSparkles,
  LuSun,
} from "react-icons/lu";
import { useTheme } from "next-themes";
import { ChatInterface } from "@/components/ChatInterface";
import { ContextGraphOverlay } from "@/components/ContextGraphOverlay";
import { DecisionTracePanel } from "@/components/DecisionTracePanel";
import { SchemaDrawer } from "@/components/SchemaDrawer";
import { SimulatorDrawer } from "@/components/SimulatorDrawer";
import { ZkProofModal } from "@/components/ZkProofModal";
import {
  getBackendHealth,
  getGraphData,
  previewTibCompression,
  type CaseWhatIfInputs,
  type CaseWhatIfResponse,
  type ChatMessage,
  type ChatSimulationContext,
  type Decision,
  type GraphData,
  type GraphNode,
  type SimulationOverlay,
  type TibOverlay,
  type TibTelemetry,
} from "@/lib/api";

type ConnectionStatus =
  | "checking"
  | "connected"
  | "database-unavailable"
  | "backend-unavailable";

function graphNodeToDecision(node: GraphNode): Decision {
  const props = node.properties;
  return {
    id: (props.id as string) || node.id,
    decision_type: (props.decision_type as string) || "unknown",
    category: (props.category as string) || "unknown",
    reasoning: (props.reasoning as string) || "",
    reasoning_summary: props.reasoning_summary as string | undefined,
    confidence_score: props.confidence_score as number | undefined,
    risk_factors: (props.risk_factors as string[]) || [],
    status: (props.status as string) || "unknown",
    decision_timestamp: props.decision_timestamp as string | undefined,
    timestamp: props.decision_timestamp as string | undefined,
    made_by:
      (props.reviewed_by as string | undefined) ||
      (props.made_by as string | undefined),
    source_system: props.source_system as string | undefined,
    ai_recommendation: props.ai_recommendation as string | undefined,
    human_decision: props.human_decision as string | undefined,
    is_human_override: props.is_human_override as boolean | undefined,
    reviewed_by: props.reviewed_by as string | undefined,
    reviewer_role: props.reviewer_role as string | undefined,
    review_rationale: props.review_rationale as string | undefined,
    reviewed_at: props.reviewed_at as string | undefined,
    review_status: props.review_status as string | undefined,
    real_outcome: props.real_outcome as string | undefined,
    outcome_status: props.outcome_status as string | undefined,
    outcome_notes: props.outcome_notes as string | undefined,
    outcome_recorded_at: props.outcome_recorded_at as string | undefined,
    outcome_recorded_by: props.outcome_recorded_by as string | undefined,
  };
}

export function WorkspaceView() {
  const { resolvedTheme, setTheme } = useTheme();
  const [themeMounted, setThemeMounted] = useState(false);
  const isLightTheme = themeMounted && resolvedTheme === "light";

  const [selectedDecision, setSelectedDecision] = useState<Decision | null>(
    null,
  );
  const [graphViewMode, setGraphViewMode] = useState<"2d" | "3d">("2d");
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [graphDecisions, setGraphDecisions] = useState<Decision[]>([]);
  const [graphOverlayOpen, setGraphOverlayOpen] = useState(false);
  const [loadingGraphOverlay, setLoadingGraphOverlay] = useState(false);

  const [leftPanelCollapsed, setLeftPanelCollapsed] = useState(false);
  const [rightPanelCollapsed, setRightPanelCollapsed] = useState(false);
  const [conversationHistory, setConversationHistory] = useState<ChatMessage[]>(
    [],
  );
  const [schemaDrawerOpen, setSchemaDrawerOpen] = useState(false);
  const [simDrawerOpen, setSimDrawerOpen] = useState(false);
  const [zkModalOpen, setZkModalOpen] = useState(false);
  const [zkModalMode, setZkModalMode] = useState<"prover" | "verifier">("verifier");
  const [zkTargetDecision, setZkTargetDecision] = useState<Decision | null>(null);
  const [simMode, setSimMode] = useState<"case" | "policy">("case");
  const [simDecisionId, setSimDecisionId] = useState<string | null>(null);
  const [simCaseInputs, setSimCaseInputs] = useState<CaseWhatIfInputs | null>(
    null,
  );
  const [simWhatIfResult, setSimWhatIfResult] =
    useState<CaseWhatIfResponse | null>(null);
  const [simulationOverlay, setSimulationOverlay] =
    useState<SimulationOverlay | null>(null);
  const [preSimulationGraph, setPreSimulationGraph] =
    useState<GraphData | null>(null);
  const [tibEnabled, setTibEnabled] = useState(true);
  const [tibBeta, setTibBeta] = useState(0.5);
  const [tibTelemetry, setTibTelemetry] = useState<TibTelemetry | null>(null);
  const [tibOverlay, setTibOverlay] = useState<TibOverlay | null>(null);
  const [showPrunedNodes, setShowPrunedNodes] = useState(true);
  const [previewingTib, setPreviewingTib] = useState(false);
  const [lastQueryText, setLastQueryText] = useState("");
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>("checking");
  const [checkingConnection, setCheckingConnection] = useState(false);

  useEffect(() => {
    setThemeMounted(true);
  }, []);

  const checkConnection = useCallback(async () => {
    setCheckingConnection(true);
    try {
      const health = await getBackendHealth();
      setConnectionStatus(
        health.neo4j_connected ? "connected" : "database-unavailable",
      );
    } catch (error) {
      console.error("Failed to check backend health:", error);
      setConnectionStatus("backend-unavailable");
    } finally {
      setCheckingConnection(false);
    }
  }, []);

  useEffect(() => {
    void checkConnection();
    const intervalId = window.setInterval(() => {
      void checkConnection();
    }, 15000);
    return () => window.clearInterval(intervalId);
  }, [checkConnection]);

  const handleDecisionSelect = useCallback((decision: Decision | null) => {
    setSelectedDecision(decision);
  }, []);

  const handleNewQuery = useCallback(() => {
    setGraphData(null);
    setGraphDecisions([]);
    setSelectedDecision(null);
    setSimulationOverlay(null);
    setPreSimulationGraph(null);
    setTibTelemetry(null);
    setTibOverlay(null);
  }, []);

  const handleConversationUpdate = useCallback((history: ChatMessage[]) => {
    setConversationHistory(history);
    const lastUser = [...history].reverse().find((m) => m.role === "user");
    if (lastUser?.content) {
      setLastQueryText(lastUser.content);
    }
  }, []);

  const handleTibTelemetry = useCallback(
    (telemetry: TibTelemetry | null, overlay?: TibOverlay | null) => {
      setTibTelemetry(telemetry);
      if (overlay !== undefined) {
        setTibOverlay(overlay);
      }
    },
    [],
  );

  const handlePreviewTib = useCallback(
    async (decisionId?: string) => {
      const targetEntity = decisionId || selectedDecision?.id || null;
      const anchorQuery =
        lastQueryText ||
        selectedDecision?.reasoning_summary ||
        selectedDecision?.reasoning ||
        "Check customer history, fraud alerts, and compliance policy limits";
      setPreviewingTib(true);
      try {
        const res = await previewTibCompression({
          query: anchorQuery,
          entityId: targetEntity,
          depth: 2,
          limit: 100,
          tibEnabled,
          tibBeta,
        });
        setTibTelemetry(res.telemetry);
        setTibOverlay(res.overlay);
        if (res.candidate_graph && res.candidate_graph.nodes.length > 0) {
          setGraphData(res.candidate_graph);
          const nextDecisions = res.candidate_graph.nodes
            .filter(
              (node) =>
                node.labels.includes("Decision") && !node.properties.isSchemaNode,
            )
            .map(graphNodeToDecision);
          setGraphDecisions(nextDecisions);
        }
      } catch (err) {
        console.error("Failed to preview TIB compression:", err);
      } finally {
        setPreviewingTib(false);
      }
    },
    [lastQueryText, selectedDecision, tibEnabled, tibBeta],
  );

  const handleOpenWhatIf = useCallback(
    (
      decisionId: string,
      inputs?: CaseWhatIfInputs | null,
      result?: CaseWhatIfResponse | null,
    ) => {
      setSimMode("case");
      setSimDecisionId(decisionId);
      setSimCaseInputs(inputs || null);
      setSimWhatIfResult(result || null);
      setSimDrawerOpen(true);
    },
    [],
  );

  const handleOpenPolicyLab = useCallback(() => {
    setSimMode("case");
    setSimDrawerOpen(true);
  }, []);

  const handleApplySimulationToGraph = useCallback(
    (simGraph: GraphData | null, overlay: SimulationOverlay | null) => {
      if (!simulationOverlay && graphData) {
        setPreSimulationGraph(graphData);
      }
      setSimulationOverlay(overlay);
      if (overlay && simGraph && simGraph.nodes.length > 0) {
        setGraphData(simGraph);
        const nextDecisions = simGraph.nodes
          .filter(
            (node) =>
              node.labels.includes("Decision") && !node.properties.isSchemaNode,
          )
          .map(graphNodeToDecision);
        setGraphDecisions(nextDecisions);
        setGraphOverlayOpen(true);
      }
    },
    [simulationOverlay, graphData],
  );

  const handleExitSimulation = useCallback(() => {
    setSimulationOverlay(null);
    if (preSimulationGraph) {
      setGraphData(preSimulationGraph);
      const restored = preSimulationGraph.nodes
        .filter(
          (node) =>
            node.labels.includes("Decision") && !node.properties.isSchemaNode,
        )
        .map(graphNodeToDecision);
      setGraphDecisions(restored);
      setPreSimulationGraph(null);
    }
  }, [preSimulationGraph]);

  const handleSimulationContext = useCallback(
    (simCtx: ChatSimulationContext) => {
      if (simCtx.overlay) {
        setSimulationOverlay(simCtx.overlay);
      }
    },
    [],
  );

  const handleFocusSimNode = useCallback(
    (nodeId: string) => {
      if (!graphData) return;
      const found = graphData.nodes.find((n) => n.id === nodeId);
      if (found && found.labels.includes("Decision")) {
        setSelectedDecision(graphNodeToDecision(found));
      }
    },
    [graphData],
  );

  const handleGraphUpdate = useCallback((data: GraphData) => {
    setGraphData(data);
    const nextDecisions = data.nodes
      .filter(
        (node) =>
          node.labels.includes("Decision") && !node.properties.isSchemaNode,
      )
      .map(graphNodeToDecision);
    setGraphDecisions(nextDecisions);
    setSelectedDecision((prev) =>
      prev && nextDecisions.some((d) => d.id === prev.id) ? prev : null,
    );
  }, []);

  const handleOpenGraphOverlay = useCallback(
    async (targetDecision?: Decision) => {
      setGraphOverlayOpen(true);
      const target = targetDecision || selectedDecision;
      if (!target) return;

      setSelectedDecision(target);
      const alreadyInGraph = Boolean(
        graphData?.nodes.some((n) => n.id === target.id || n.properties.id === target.id),
      );
      if (alreadyInGraph) return;

      setLoadingGraphOverlay(true);
      try {
        const fetched = await getGraphData(target.id, 2);
        if (fetched && fetched.nodes.length > 0) {
          setGraphData(fetched);
          const nextDecisions = fetched.nodes
            .filter(
              (node) =>
                node.labels.includes("Decision") && !node.properties.isSchemaNode,
            )
            .map(graphNodeToDecision);
          setGraphDecisions(nextDecisions);
        }
      } catch (err) {
        console.error("Failed to load decision context graph:", err);
      } finally {
        setLoadingGraphOverlay(false);
      }
    },
    [graphData, selectedDecision],
  );

  const handleNodeClick = useCallback((nodeId: string, labels: string[]) => {
    console.log("Node clicked:", nodeId, labels);
  }, []);

  const handleDecisionNodesChange = useCallback(
    (decisionNodes: GraphNode[]) => {
      setGraphDecisions(decisionNodes.map(graphNodeToDecision));
    },
    [],
  );

  const handleDecisionNodeClick = useCallback((node: GraphNode) => {
    setSelectedDecision(graphNodeToDecision(node));
  }, []);

  const handleDecisionCreated = useCallback((decision: Decision) => {
    setSelectedDecision(decision);
    setGraphDecisions((prev) => {
      const filtered = prev.filter((d) => d.id !== decision.id);
      return [decision, ...filtered];
    });
  }, []);

  const handleDecisionUpdated = useCallback(
    (updatedDecision: Decision, updatedGraph?: GraphData) => {
      setSelectedDecision(updatedDecision);
      setGraphDecisions((prev) =>
        prev.map((d) => (d.id === updatedDecision.id ? updatedDecision : d)),
      );
      if (updatedGraph && updatedGraph.nodes.length > 0) {
        setGraphData((prev) => {
          if (!prev) return updatedGraph;
          const nodeMap = new Map(prev.nodes.map((n) => [n.id, n]));
          for (const n of updatedGraph.nodes) {
            nodeMap.set(n.id, n);
          }
          const relMap = new Map(prev.relationships.map((r) => [r.id, r]));
          for (const r of updatedGraph.relationships) {
            relMap.set(r.id, r);
          }
          return {
            nodes: Array.from(nodeMap.values()),
            relationships: Array.from(relMap.values()),
          };
        });
      }
    },
    [],
  );

  const connectionLabel: Record<ConnectionStatus, string> = {
    checking: "Checking",
    connected: "Connected",
    "database-unavailable": "Database offline",
    "backend-unavailable": "Backend offline",
  };

  const graphNodeCount = graphData?.nodes.length ?? 0;

  return (
    <Box className="app-shell workspace-shell">
      <SchemaDrawer
        open={schemaDrawerOpen}
        onOpenChange={setSchemaDrawerOpen}
      />

      <SimulatorDrawer
        open={simDrawerOpen}
        onOpenChange={setSimDrawerOpen}
        initialMode={simMode}
        initialDecisionId={simDecisionId}
        initialCaseInputs={simCaseInputs}
        initialWhatIfResult={simWhatIfResult}
        onApplySimulationToGraph={handleApplySimulationToGraph}
        onClearSimulationOverlay={handleExitSimulation}
        onFocusNode={handleFocusSimNode}
        activeOverlay={simulationOverlay}
      />

      <ZkProofModal
        open={zkModalOpen}
        onClose={() => setZkModalOpen(false)}
        decision={zkTargetDecision || selectedDecision}
        initialMode={zkModalMode}
      />

      <ContextGraphOverlay
        open={graphOverlayOpen}
        onClose={() => setGraphOverlayOpen(false)}
        graphData={graphData}
        loadingGraph={loadingGraphOverlay}
        viewMode={graphViewMode}
        onViewModeChange={setGraphViewMode}
        theme={isLightTheme ? "light" : "dark"}
        selectedDecision={selectedDecision}
        onNodeClick={handleNodeClick}
        onDecisionNodesChange={handleDecisionNodesChange}
        onDecisionNodeClick={handleDecisionNodeClick}
        simulationOverlay={simulationOverlay}
        onExitSimulation={handleExitSimulation}
        tibOverlay={tibOverlay}
        showPrunedNodes={showPrunedNodes}
        onToggleShowPrunedNodes={() => setShowPrunedNodes((v) => !v)}
        connectionStatus={connectionStatus}
        onRetryConnection={() => void checkConnection()}
        checkingConnection={checkingConnection}
      />

      <header className="topbar">
        <div className="topbar-inner">
          <Link className="brand" href="/" aria-label="Context Graph home">
            <span className="brand-mark">
              <LuNetwork aria-hidden="true" />
            </span>
            <span className="brand-copy">
              <span className="brand-name">
                context<span>graph</span>
              </span>
              <span className="brand-caption">FINANCIAL DECISION AI</span>
            </span>
          </Link>

          <nav className="desktop-nav" aria-label="Main navigation">
            <Link href="/">
              <LuLandmark aria-hidden="true" /> Overview
            </Link>
            <button type="button" onClick={() => setSchemaDrawerOpen(true)}>
              <LuDatabase aria-hidden="true" /> Schema
            </button>
            <a
              href="https://neo4j.com/blog/genai/hands-on-with-context-graphs-and-neo4j/"
              target="_blank"
              rel="noopener noreferrer"
            >
              <LuBookOpen aria-hidden="true" /> Field notes
            </a>
          </nav>

          <div className="topbar-actions">
            <button
              type="button"
              className={`graph-overlay-trigger${graphNodeCount > 0 ? " has-graph" : ""}`}
              onClick={() => void handleOpenGraphOverlay()}
            >
              <LuNetwork aria-hidden="true" />
              <span>Context Graph</span>
              {graphNodeCount > 0 && (
                <span className="graph-trigger-count">{graphNodeCount}</span>
              )}
            </button>

            <button
              type="button"
              className={`whatif-trigger${simulationOverlay ? " active" : ""}`}
              onClick={handleOpenPolicyLab}
            >
              <LuFlaskConical aria-hidden="true" />
              <span>What-If</span>
            </button>

            <button
              type="button"
              className="whatif-trigger"
              onClick={() => {
                setZkTargetDecision(selectedDecision);
                setZkModalMode(selectedDecision ? "prover" : "verifier");
                setZkModalOpen(true);
              }}
              title="Zero-Knowledge Proof & Verifier (prototype, unaudited crypto)"
            >
              <LuShieldCheck aria-hidden="true" />
              <span>ZK Proof</span>
            </button>

            <button
              type="button"
              className="theme-toggle"
              aria-label={`Switch to ${isLightTheme ? "dark" : "light"} mode`}
              title={`Switch to ${isLightTheme ? "dark" : "light"} mode`}
              onClick={() => setTheme(isLightTheme ? "dark" : "light")}
            >
              {isLightTheme ? (
                <LuMoon aria-hidden="true" />
              ) : (
                <LuSun aria-hidden="true" />
              )}
            </button>

            <span
              className={`connection-pill connection-pill--${connectionStatus}`}
              aria-live="polite"
            >
              <span className="status-dot" />
              {connectionLabel[connectionStatus]}
            </span>

            <div className="mobile-nav">
              <Menu.Root>
                <Menu.Trigger asChild>
                  <Button
                    className="mobile-menu-button"
                    variant="ghost"
                    size="sm"
                    aria-label="Open menu"
                  >
                    <LuMenu />
                  </Button>
                </Menu.Trigger>
                <Portal>
                  <Menu.Positioner>
                    <Menu.Content>
                      <Menu.Item value="home" asChild>
                        <Link href="/">Overview</Link>
                      </Menu.Item>
                      <Menu.Item
                        value="graph"
                        onClick={() => void handleOpenGraphOverlay()}
                      >
                        Context Graph
                      </Menu.Item>
                      <Menu.Item
                        value="schema"
                        onClick={() => setSchemaDrawerOpen(true)}
                      >
                        Schema
                      </Menu.Item>
                    </Menu.Content>
                  </Menu.Positioner>
                </Portal>
              </Menu.Root>
            </div>
          </div>
        </div>
      </header>

      <main className="main-content workspace-main">
        <section
          className={`workspace workspace-two-col${leftPanelCollapsed ? " workspace-left-collapsed" : ""}${rightPanelCollapsed ? " workspace-right-collapsed" : ""}`}
          aria-label="Financial decision workspace"
        >
          <section
            className={`panel chat-panel${leftPanelCollapsed ? " panel-collapsed" : ""}`}
          >
            {leftPanelCollapsed && (
              <button
                type="button"
                className="panel-restore-button"
                aria-label="Expand AI assistant panel"
                aria-expanded={false}
                onClick={() => setLeftPanelCollapsed(false)}
              >
                <LuChevronRight aria-hidden="true" />
                <span>AI assistant</span>
              </button>
            )}
            <div
              id="chat-panel-content"
              className="panel-expanded-content"
              hidden={leftPanelCollapsed}
            >
              <PanelHeader
                icon={<LuSparkles aria-hidden="true" />}
                eyebrow="ASK & EVALUATE"
                title="AI assistant"
                detail="Credit, wire, fraud & policy analysis"
                accent="violet"
                trailing={
                  <button
                    type="button"
                    className="panel-collapse-button"
                    aria-label="Minimize AI assistant panel"
                    aria-expanded={!leftPanelCollapsed}
                    aria-controls="chat-panel-content"
                    title="Minimize AI assistant"
                    onClick={() => setLeftPanelCollapsed(true)}
                  >
                    <LuChevronLeft aria-hidden="true" />
                  </button>
                }
              />
              <div className="panel-content">
                <ChatInterface
                  conversationHistory={conversationHistory}
                  onConversationUpdate={handleConversationUpdate}
                  onDecisionSelect={handleDecisionSelect}
                  onGraphUpdate={handleGraphUpdate}
                  onNewQuery={handleNewQuery}
                  onDecisionCreated={handleDecisionCreated}
                  onSimulationContext={handleSimulationContext}
                  onOpenWhatIf={handleOpenWhatIf}
                  tibEnabled={tibEnabled}
                  tibBeta={tibBeta}
                  onTibEnabledChange={setTibEnabled}
                  onTibBetaChange={setTibBeta}
                  onTibTelemetry={handleTibTelemetry}
                  showPrunedNodes={showPrunedNodes}
                />
              </div>
            </div>
          </section>

          <section
            className={`panel trace-panel${rightPanelCollapsed ? " panel-collapsed" : ""}`}
          >
            {rightPanelCollapsed && (
              <button
                type="button"
                className="panel-restore-button"
                aria-label="Expand decision trace panel"
                aria-expanded={false}
                onClick={() => setRightPanelCollapsed(false)}
              >
                <LuChevronLeft aria-hidden="true" />
                <span>Decision trace</span>
              </button>
            )}
            <div
              id="trace-panel-content"
              className="panel-expanded-content"
              hidden={rightPanelCollapsed}
            >
              <PanelHeader
                icon={<LuGitBranch aria-hidden="true" />}
                eyebrow="FOLLOW THE WHY"
                title="Decision trace"
                detail="Reasoning, precedents & audit trail"
                accent="green"
                trailing={
                  <div className="panel-header-actions">
                    <span className="trace-badge">
                      <LuShieldCheck aria-hidden="true" /> AUDITABLE
                    </span>
                    <button
                      type="button"
                      className="panel-collapse-button"
                      aria-label="Minimize decision trace panel"
                      aria-expanded={!rightPanelCollapsed}
                      aria-controls="trace-panel-content"
                      title="Minimize decision trace"
                      onClick={() => setRightPanelCollapsed(true)}
                    >
                      <LuChevronRight aria-hidden="true" />
                    </button>
                  </div>
                }
              />
              <div className="panel-content trace-content-shell">
                <DecisionTracePanel
                  decision={selectedDecision}
                  onDecisionSelect={handleDecisionSelect}
                  onDecisionUpdated={handleDecisionUpdated}
                  onOpenWhatIf={(id) => handleOpenWhatIf(id)}
                  onOpenGraph={(d) => void handleOpenGraphOverlay(d)}
                  onOpenZkProof={(d) => {
                    setZkTargetDecision(d);
                    setZkModalMode("prover");
                    setZkModalOpen(true);
                  }}
                  graphDecisions={graphDecisions}
                  tibTelemetry={tibTelemetry}
                  tibBeta={tibBeta}
                  previewingTib={previewingTib}
                  onPreviewTib={(id) => void handlePreviewTib(id)}
                />
              </div>
            </div>
          </section>
        </section>
      </main>
    </Box>
  );
}

function PanelHeader({
  icon,
  eyebrow,
  title,
  detail,
  accent,
  trailing,
}: {
  icon: React.ReactNode;
  eyebrow: string;
  title: string;
  detail: string;
  accent: "violet" | "blue" | "green";
  trailing?: React.ReactNode;
}) {
  return (
    <div className="panel-header">
      <span className={`panel-icon ${accent}`}>{icon}</span>
      <div className="panel-heading">
        <span className="panel-eyebrow">{eyebrow}</span>
        <h2>{title}</h2>
        <p>{detail}</p>
      </div>
      {trailing && <div className="panel-trailing">{trailing}</div>}
    </div>
  );
}
