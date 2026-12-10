"use client";

import { useEffect } from "react";
import dynamic from "next/dynamic";
import {
  LuActivity,
  LuBox,
  LuEye,
  LuEyeOff,
  LuNetwork,
  LuRefreshCw,
  LuSquare,
  LuX,
} from "react-icons/lu";
import {
  type Decision,
  type GraphData,
  type GraphNode,
  type SimulationOverlay,
  type TibOverlay,
  getTibModeLabel,
} from "@/lib/api";

const ContextGraphView = dynamic(
  () => import("@/components/ContextGraphView").then((mod) => mod.ContextGraphView),
  { ssr: false },
);

export type OverlayConnectionStatus =
  | "checking"
  | "connected"
  | "database-unavailable"
  | "backend-unavailable";

interface ContextGraphOverlayProps {
  open: boolean;
  onClose: () => void;
  graphData: GraphData | null;
  loadingGraph?: boolean;
  viewMode: "2d" | "3d";
  onViewModeChange: (mode: "2d" | "3d") => void;
  theme: "dark" | "light";
  selectedDecision: Decision | null;
  onNodeClick: (nodeId: string, labels: string[]) => void;
  onDecisionNodesChange: (decisionNodes: GraphNode[]) => void;
  onDecisionNodeClick: (node: GraphNode) => void;
  simulationOverlay: SimulationOverlay | null;
  onExitSimulation: () => void;
  tibOverlay?: TibOverlay | null;
  showPrunedNodes?: boolean;
  onToggleShowPrunedNodes?: () => void;
  connectionStatus: OverlayConnectionStatus;
  onRetryConnection: () => void;
  checkingConnection: boolean;
}

export function ContextGraphOverlay({
  open,
  onClose,
  graphData,
  loadingGraph = false,
  viewMode,
  onViewModeChange,
  theme,
  selectedDecision,
  onNodeClick,
  onDecisionNodesChange,
  onDecisionNodeClick,
  simulationOverlay,
  onExitSimulation,
  tibOverlay = null,
  showPrunedNodes = true,
  onToggleShowPrunedNodes,
  connectionStatus,
  onRetryConnection,
  checkingConnection,
}: ContextGraphOverlayProps) {
  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const nodeCount = graphData?.nodes.length ?? 0;
  const relCount = graphData?.relationships.length ?? 0;

  const emptyState = {
    checking: {
      title: "Checking database connection",
      detail: "Looking for your backend and Neo4j database.",
    },
    connected: {
      title: "No graph loaded yet",
      detail:
        "Ask the AI assistant about a customer or select any decision in Decision Trace to inspect its context graph.",
    },
    "database-unavailable": {
      title: "Neo4j is not connected",
      detail:
        "The backend is running, but it cannot reach Neo4j. Check NEO4J_URI and database status.",
    },
    "backend-unavailable": {
      title: "Backend is unavailable",
      detail: "Start the backend server on port 8000, then check the connection again.",
    },
  }[connectionStatus];

  return (
    <div
      className="glass-graph-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Context Graph Overlay"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div className="glass-graph-modal">
        <header className="glass-graph-header">
          <div className="glass-graph-title-group">
            <span className="panel-icon blue">
              <LuNetwork aria-hidden="true" />
            </span>
            <div>
              <div className="glass-graph-eyebrow">CONTEXT GRAPH EXPLORER</div>
              <h2>
                {selectedDecision
                  ? `${selectedDecision.category.replace(/_/g, " ").toUpperCase()} · ${selectedDecision.decision_type.replace(/_/g, " ")}`
                  : "Decision & Entity Topology"}
              </h2>
            </div>
          </div>

          <div className="glass-graph-controls">
            {tibOverlay && tibOverlay.raw_node_count > 0 && (
              <>
                <span
                  className="graph-count"
                  style={{
                    borderColor: tibOverlay.enabled
                      ? "rgba(196, 242, 107, 0.36)"
                      : "var(--border)",
                    color: tibOverlay.enabled ? "var(--lime)" : "var(--muted)",
                  }}
                  title="Topological Information Bottleneck pruning summary"
                >
                  {tibOverlay.enabled
                    ? `TIB ${getTibModeLabel(tibOverlay.beta)} · -${tibOverlay.token_reduction_pct}% tokens`
                    : "TIB OFF (Raw)"}
                </span>
                {tibOverlay.enabled &&
                  tibOverlay.pruned_node_count > 0 &&
                  onToggleShowPrunedNodes && (
                    <button
                      type="button"
                      className={`tib-pruned-toggle${showPrunedNodes ? " active" : ""}`}
                      onClick={onToggleShowPrunedNodes}
                      title={
                        showPrunedNodes
                          ? "Hide pruned candidate nodes to view minimal G_sub"
                          : "Show pruned candidate nodes as ghost overlay"
                      }
                    >
                      {showPrunedNodes ? (
                        <LuEye aria-hidden="true" />
                      ) : (
                        <LuEyeOff aria-hidden="true" />
                      )}
                      <span>
                        {showPrunedNodes ? "Ghosted" : "Show"} Pruned ({tibOverlay.pruned_node_count})
                      </span>
                    </button>
                  )}
              </>
            )}

            <span className="graph-count">
              <LuActivity aria-hidden="true" />
              {nodeCount > 0 ? `${nodeCount} NODES · ${relCount} LINKS` : "NO SUBGRAPH"}
            </span>

            <div className="graph-view-toggle" role="group" aria-label="Graph view mode">
              <button
                type="button"
                className={viewMode === "2d" ? "active" : ""}
                aria-pressed={viewMode === "2d"}
                onClick={() => onViewModeChange("2d")}
              >
                <LuSquare aria-hidden="true" />
                2D
              </button>
              <button
                type="button"
                className={viewMode === "3d" ? "active" : ""}
                aria-pressed={viewMode === "3d"}
                onClick={() => onViewModeChange("3d")}
              >
                <LuBox aria-hidden="true" />
                3D
              </button>
            </div>

            <button
              type="button"
              className="glass-graph-close"
              onClick={onClose}
              aria-label="Close context graph overlay"
              title="Close (Esc)"
            >
              <LuX aria-hidden="true" />
            </button>
          </div>
        </header>

        <div className="glass-graph-body graph-content">
          {loadingGraph ? (
            <div className="graph-empty-hint" aria-live="polite" aria-busy="true">
              <span className="hint-icon">
                <LuRefreshCw className="spin-icon" aria-hidden="true" />
              </span>
              <strong>Loading decision subgraph</strong>
              <span>Fetching connected entities, policies, and causal relationships from Neo4j...</span>
            </div>
          ) : graphData && graphData.nodes.length > 0 ? (
            <ContextGraphView
              graphData={graphData}
              onNodeClick={onNodeClick}
              onDecisionNodesChange={onDecisionNodesChange}
              onDecisionNodeClick={onDecisionNodeClick}
              selectedNodeId={selectedDecision?.id}
              viewMode={viewMode}
              theme={theme}
              simulationOverlay={simulationOverlay}
              onExitSimulation={onExitSimulation}
              tibOverlay={tibOverlay}
              showPrunedNodes={showPrunedNodes}
            />
          ) : (
            <div
              className="graph-empty-hint"
              aria-live="polite"
              aria-busy={connectionStatus === "checking"}
            >
              <span className="hint-icon">
                <LuNetwork aria-hidden="true" />
              </span>
              <strong>{emptyState.title}</strong>
              <span>{emptyState.detail}</span>
              {connectionStatus !== "connected" && (
                <button
                  type="button"
                  className="graph-retry-button"
                  onClick={onRetryConnection}
                  disabled={checkingConnection}
                >
                  {checkingConnection ? "Checking..." : "Check connection"}
                </button>
              )}
            </div>
          )}

          <div className="graph-legend glass-legend">
            <span>
              <i className="legend-dot person" />
              People
            </span>
            <span>
              <i className="legend-dot decision" />
              Decisions
            </span>
            <span>
              <i className="legend-dot account" />
              Accounts
            </span>
            <span>
              <i className="legend-dot policy" />
              Policies
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
