"use client";

import { useState, useCallback, useEffect } from "react";
import { Box, Button, Menu, Portal } from "@chakra-ui/react";
import {
  LuActivity,
  LuArrowUpRight,
  LuBox,
  LuBookOpen,
  LuChevronLeft,
  LuChevronRight,
  LuDatabase,
  LuFlaskConical,
  LuGithub,
  LuGitBranch,
  LuMenu,
  LuMoon,
  LuNetwork,
  LuSquare,
  LuShieldCheck,
  LuSparkles,
  LuSun,
} from "react-icons/lu";
import dynamic from "next/dynamic";
import { useTheme } from "next-themes";
import { ChatInterface } from "@/components/ChatInterface";
import { DecisionTracePanel } from "@/components/DecisionTracePanel";
import { SchemaDrawer } from "@/components/SchemaDrawer";
import { SimulatorDrawer } from "@/components/SimulatorDrawer";
import {
  getBackendHealth,
  type CaseWhatIfInputs,
  type CaseWhatIfResponse,
  type ChatSimulationContext,
  type Decision,
  type GraphData,
  type GraphNode,
  type ChatMessage,
  type SimulationOverlay,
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
    made_by: (props.reviewed_by as string | undefined) || (props.made_by as string | undefined),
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

const ContextGraphView = dynamic(
  () =>
    import("@/components/ContextGraphView").then((mod) => mod.ContextGraphView),
  { ssr: false },
);

export default function Home() {
  const { resolvedTheme, setTheme } = useTheme();
  const [themeMounted, setThemeMounted] = useState(false);
  const isLightTheme = themeMounted && resolvedTheme === "light";
  const [selectedDecision, setSelectedDecision] = useState<Decision | null>(
    null,
  );
  const [graphViewMode, setGraphViewMode] = useState<"2d" | "3d">("2d");
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [graphDecisions, setGraphDecisions] = useState<Decision[]>([]);
  const [leftPanelCollapsed, setLeftPanelCollapsed] = useState(false);
  const [rightPanelCollapsed, setRightPanelCollapsed] = useState(false);
  const [conversationHistory, setConversationHistory] = useState<ChatMessage[]>(
    [],
  );
  const [schemaDrawerOpen, setSchemaDrawerOpen] = useState(false);
  const [simDrawerOpen, setSimDrawerOpen] = useState(false);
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
  }, []);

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

  const graphEmptyState = {
    checking: {
      title: "Checking database connection",
      detail: "Looking for your backend and Neo4j database.",
    },
    connected: {
      title: "No graph loaded yet",
      detail: "Ask the assistant to search for a person, account, or decision.",
    },
    "database-unavailable": {
      title: "Neo4j is not connected",
      detail:
        "The backend is running, but it cannot reach Neo4j. Check NEO4J_URI, DNS/network access, credentials, and that the database is online.",
    },
    "backend-unavailable": {
      title: "Backend is unavailable",
      detail:
        "Start the backend from the repository root with `make dev-backend`, then check the connection again.",
    },
  } satisfies Record<ConnectionStatus, { title: string; detail: string }>;

  return (
    <Box className="app-shell">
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

      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="/" aria-label="Context Graph home">
            <span className="brand-mark">
              <LuNetwork aria-hidden="true" />
            </span>
            <span className="brand-copy">
              <span className="brand-name">context<span>graph</span></span>
              <span className="brand-caption">DECISION INTELLIGENCE</span>
            </span>
          </a>

          <nav className="desktop-nav" aria-label="Main navigation">
            <a
              href="https://neo4j.com/blog/genai/hands-on-with-context-graphs-and-neo4j/"
              target="_blank"
              rel="noopener noreferrer"
            >
              <LuBookOpen aria-hidden="true" /> Field notes
            </a>
            <a
              href="https://github.com/AshikAHegde/context-graph"
              target="_blank"
              rel="noopener noreferrer"
            >
              <LuGithub aria-hidden="true" /> GitHub
              <LuArrowUpRight className="external-icon" aria-hidden="true" />
            </a>
            <button type="button" onClick={() => setSchemaDrawerOpen(true)}>
              About & schema
            </button>
          </nav>

          <div className="topbar-actions">
            <button
              type="button"
              onClick={handleOpenPolicyLab}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "6px",
                padding: "6px 12px",
                borderRadius: "999px",
                fontSize: "12px",
                fontWeight: 700,
                background: simulationOverlay
                  ? "rgba(56, 189, 248, 0.22)"
                  : "rgba(56, 189, 248, 0.1)",
                color: "#38bdf8",
                border: "1px solid rgba(56, 189, 248, 0.4)",
                cursor: "pointer",
              }}
            >
              <LuFlaskConical aria-hidden="true" />
              What-If Explorer
            </button>
            <button
              type="button"
              className="theme-toggle"
              aria-label={`Switch to ${isLightTheme ? "dark" : "light"} mode`}
              title={`Switch to ${isLightTheme ? "dark" : "light"} mode`}
              onClick={() => setTheme(isLightTheme ? "dark" : "light")}
            >
              {isLightTheme ? <LuMoon aria-hidden="true" /> : <LuSun aria-hidden="true" />}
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
                  <Button className="mobile-menu-button" variant="ghost" size="sm" aria-label="Open menu">
                    <LuMenu />
                  </Button>
                </Menu.Trigger>
                <Portal>
                  <Menu.Positioner>
                    <Menu.Content>
                      <Menu.Item value="blog" asChild>
                        <a
                          href="https://neo4j.com/blog/genai/hands-on-with-context-graphs-and-neo4j/"
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          Field notes
                        </a>
                      </Menu.Item>
                      <Menu.Item value="github" asChild>
                        <a
                          href="https://github.com/AshikAHegde/context-graph"
                          target="_blank"
                          rel="noopener noreferrer"
                        >
                          GitHub
                        </a>
                      </Menu.Item>
                      <Menu.Item
                        value="schema"
                        onClick={() => setSchemaDrawerOpen(true)}
                      >
                        About & schema
                      </Menu.Item>
                    </Menu.Content>
                  </Menu.Positioner>
                </Portal>
              </Menu.Root>
            </div>
          </div>
        </div>
      </header>

      <main className="main-content">
        <section className="intro">
          <div className="intro-copy">
            <div className="eyebrow">
              <LuSparkles aria-hidden="true" />
              <span>THE CONTEXT LAYER FOR EVERY DECISION</span>
            </div>
            <h1>
              Better decisions.
              <span> Clearer context.</span>
            </h1>
            <p>
              Ask questions, follow the relationships, and see exactly why a
              decision happened.
            </p>
          </div>
          <div className="intro-meta">
            <div className="meta-item">
              <span className="meta-icon"><LuGitBranch aria-hidden="true" /></span>
              <span><strong>Connected thinking</strong><small>Every decision has a story</small></span>
            </div>
            <span className="meta-divider" />
            <div className="meta-item">
              <span className="meta-icon meta-icon-green"><LuShieldCheck aria-hidden="true" /></span>
              <span><strong>Built for trust</strong><small>Reasoning you can inspect</small></span>
            </div>
          </div>
        </section>

        <section
          className={`workspace${leftPanelCollapsed ? " workspace-left-collapsed" : ""}${rightPanelCollapsed ? " workspace-right-collapsed" : ""}`}
          aria-label="Decision intelligence workspace"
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
                eyebrow="ASK & DISCOVER"
                title="AI assistant"
                detail="Search your decision universe"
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
                  onConversationUpdate={setConversationHistory}
                  onDecisionSelect={handleDecisionSelect}
                  onGraphUpdate={handleGraphUpdate}
                  onNewQuery={handleNewQuery}
                  onDecisionCreated={handleDecisionCreated}
                  onSimulationContext={handleSimulationContext}
                  onOpenWhatIf={handleOpenWhatIf}
                />
              </div>
            </div>
          </section>

          <section className="panel graph-panel">
            <PanelHeader
              icon={<LuNetwork aria-hidden="true" />}
              eyebrow="EXPLORE RELATIONSHIPS"
              title="Context graph"
              detail="Entities, decisions & causal links"
              accent="blue"
              trailing={
                <div className="graph-panel-actions">
                  <span className="graph-count">
                    <LuActivity aria-hidden="true" />
                    {graphData
                      ? `${graphData.nodes.length} NODES`
                      : connectionStatus === "database-unavailable"
                        ? "DB OFFLINE"
                        : connectionStatus === "backend-unavailable"
                          ? "API OFFLINE"
                          : "INTERACTIVE"}
                  </span>
                  <div className="graph-view-toggle" role="group" aria-label="Graph view">
                    <button
                      type="button"
                      className={graphViewMode === "2d" ? "active" : ""}
                      aria-pressed={graphViewMode === "2d"}
                      onClick={() => setGraphViewMode("2d")}
                    >
                      <LuSquare aria-hidden="true" />
                      2D
                    </button>
                    <button
                      type="button"
                      className={graphViewMode === "3d" ? "active" : ""}
                      aria-pressed={graphViewMode === "3d"}
                      onClick={() => setGraphViewMode("3d")}
                    >
                      <LuBox aria-hidden="true" />
                      3D
                    </button>
                  </div>
                </div>
              }
            />
            <div className="panel-content graph-content">
              {graphData && graphData.nodes.length > 0 ? (
                <ContextGraphView
                  graphData={graphData}
                  onNodeClick={handleNodeClick}
                  onDecisionNodesChange={handleDecisionNodesChange}
                  onDecisionNodeClick={handleDecisionNodeClick}
                  selectedNodeId={selectedDecision?.id}
                  viewMode={graphViewMode}
                  theme={isLightTheme ? "light" : "dark"}
                  simulationOverlay={simulationOverlay}
                  onExitSimulation={handleExitSimulation}
                />
              ) : (
                <div
                  className="graph-empty-hint"
                  aria-live="polite"
                  aria-busy={connectionStatus === "checking"}
                >
                  <span className="hint-icon"><LuNetwork aria-hidden="true" /></span>
                  <strong>{graphEmptyState[connectionStatus].title}</strong>
                  <span>{graphEmptyState[connectionStatus].detail}</span>
                  {connectionStatus !== "connected" && (
                    <button
                      type="button"
                      className="graph-retry-button"
                      onClick={() => void checkConnection()}
                      disabled={checkingConnection}
                    >
                      {checkingConnection ? "Checking..." : "Check connection"}
                    </button>
                  )}
                </div>
              )}
              <div className="graph-legend">
                <span><i className="legend-dot person" />People</span>
                <span><i className="legend-dot decision" />Decisions</span>
                <span><i className="legend-dot account" />Accounts</span>
                <span><i className="legend-dot policy" />Policies</span>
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
                detail="Reasoning, precedents & impact"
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
              <div className="panel-content trace-content">
                <DecisionTracePanel
                  decision={selectedDecision}
                  onDecisionSelect={handleDecisionSelect}
                  onDecisionUpdated={handleDecisionUpdated}
                  onOpenWhatIf={(id) => handleOpenWhatIf(id)}
                  graphDecisions={graphDecisions}
                />
              </div>
            </div>
          </section>
        </section>

        <footer className="workspace-footer">
          <span><LuDatabase aria-hidden="true" /> Powered by Neo4j graph intelligence</span>
          <button type="button" onClick={() => setSchemaDrawerOpen(true)}>
            Explore the schema <LuArrowUpRight aria-hidden="true" />
          </button>
        </footer>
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
