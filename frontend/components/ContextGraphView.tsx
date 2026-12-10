"use client";

import { useEffect, useCallback, useMemo, useState, useRef } from "react";
import {
  Box,
  Text,
  Flex,
  Badge,
  VStack,
  HStack,
  Heading,
  CloseButton,
  Spinner,
} from "@chakra-ui/react";
import type {
  GraphData,
  GraphNode,
  GraphRelationship,
  SimulationOverlay,
  TibOverlay,
} from "@/lib/api";
import { expandNode, getRelationshipsBetween } from "@/lib/api";
import dynamic from "next/dynamic";
import type {
  Graph3DNode,
  Graph3DRelationship,
  Graph3DViewProps,
} from "./Graph3DView";

const Graph3D = dynamic<Graph3DViewProps>(
  () => import("./Graph3DView").then((module) => module.Graph3DView),
  {
    ssr: false,
    loading: () => (
      <div className="graph-3d-loading" role="status">
        Preparing 3D graph...
      </div>
    ),
  },
);

// NVL types
type NvlNode = Graph3DNode;
type NvlRelationship = Graph3DRelationship;

// Node color mapping by label
const NODE_COLORS: Record<string, string> = {
  Person: "#4299E1",
  Account: "#48BB78",
  Transaction: "#ED8936",
  Decision: "#9F7AEA",
  Organization: "#F56565",
  Policy: "#38B2AC",
  Exception: "#D69E2E",
  Escalation: "#805AD5",
  Employee: "#63B3ED",
  DecisionContext: "#B794F4",
  Precedent: "#F687B3",
  RelationshipType: "#A0AEC0",
  Community: "#DD6B20",
  SupportTicket: "#3182CE",
  Alert: "#ECC94B",
};

// Node size by label
const NODE_SIZES: Record<string, number> = {
  Decision: 30,
  Person: 25,
  Account: 22,
  Transaction: 18,
  Organization: 25,
  Policy: 22,
  Exception: 20,
  Escalation: 20,
  Employee: 22,
  DecisionContext: 18,
  Precedent: 18,
  RelationshipType: 20,
  Community: 28,
  SupportTicket: 20,
  Alert: 22,
};

interface SelectedElement {
  type: "node" | "relationship";
  data: GraphNode | GraphRelationship;
}

interface ContextGraphViewProps {
  graphData: GraphData | null;
  onNodeClick?: (nodeId: string, labels: string[]) => void;
  onGraphDataChange?: (graphData: GraphData) => void;
  onDecisionNodesChange?: (decisions: GraphNode[]) => void;
  onDecisionNodeClick?: (node: GraphNode) => void;
  selectedNodeId?: string;
  viewMode?: "2d" | "3d";
  theme?: "light" | "dark";
  height?: string;
  showLegend?: boolean;
  simulationOverlay?: SimulationOverlay | null;
  onExitSimulation?: () => void;
  tibOverlay?: TibOverlay | null;
  showPrunedNodes?: boolean;
}

function getNodeCaption(node: GraphNode): string {
  const props = node.properties || {};
  const primaryLabel = node.labels[0] || "Node";
  const isSchemaNode = props.isSchemaNode as boolean;
  const count = props.count as number;

  let caption: string | undefined;

  if (typeof props.name === "string" && props.name.trim()) {
    caption = props.name;
  } else if (typeof props.first_name === "string" && props.first_name.trim()) {
    const last =
      typeof props.last_name === "string" && props.last_name.trim()
        ? ` ${props.last_name}`
        : "";
    caption = `${props.first_name}${last}`;
  } else if (node.labels.includes("Decision")) {
    const dtype =
      typeof props.decision_type === "string"
        ? props.decision_type.replace(/_/g, " ")
        : "Decision";
    const cat =
      typeof props.category === "string" && props.category.trim()
        ? ` (${props.category})`
        : "";
    const tag = props.real_outcome
      ? ` · ${String(props.real_outcome).replace(/_/g, " ")}`
      : props.is_human_override
        ? " · Override"
        : "";
    caption = `${dtype}${cat}${tag}`;
  } else if (node.labels.includes("Account")) {
    caption =
      (props.account_number as string) ||
      (props.account_type as string) ||
      "Account";
  } else if (node.labels.includes("Transaction")) {
    const txnType =
      typeof props.type === "string" && props.type.trim() ? props.type : "txn";
    if (typeof props.amount === "number") {
      const symbol = props.currency === "USD" ? "$" : "₹";
      const locale = props.currency === "USD" ? "en-US" : "en-IN";
      caption = `${txnType} ${symbol}${props.amount.toLocaleString(locale)}`;
    } else {
      caption = (props.transaction_id as string) || txnType;
    }
  } else if (node.labels.includes("Alert")) {
    caption =
      (props.alert_type as string) ||
      (props.alert_number as string) ||
      "Alert";
  } else if (node.labels.includes("SupportTicket")) {
    caption =
      (props.subject as string) ||
      (props.ticket_number as string) ||
      (props.ticket_type as string) ||
      "Ticket";
  } else if (typeof props.decision_type === "string" && props.decision_type.trim()) {
    caption = props.decision_type.replace(/_/g, " ");
  } else if (typeof props.title === "string" && props.title.trim()) {
    caption = props.title;
  } else if (typeof props.id === "string" && props.id.trim()) {
    caption = props.id.slice(0, 8);
  } else {
    caption = primaryLabel;
  }

  if (isSchemaNode && count !== undefined) {
    return `${caption} (${count})`;
  }
  return caption;
}

export function ContextGraphView({
  graphData,
  onNodeClick,
  onGraphDataChange,
  onDecisionNodesChange,
  onDecisionNodeClick,
  selectedNodeId,
  viewMode = "2d",
  theme = "dark",
  height = "100%",
  showLegend = true,
  simulationOverlay = null,
  onExitSimulation,
  tibOverlay = null,
  showPrunedNodes = true,
}: ContextGraphViewProps) {
  const [selectedElement, setSelectedElement] =
    useState<SelectedElement | null>(null);
  const [internalSelectedNodeId, setInternalSelectedNodeId] = useState<
    string | null
  >(selectedNodeId || null);
  const [internalSelectedRelId, setInternalSelectedRelId] = useState<
    string | null
  >(null);
  const [isExpanding, setIsExpanding] = useState(false);
  const [expandedNodeIds, setExpandedNodeIds] = useState<Set<string>>(
    new Set(),
  );

  // Track internal graph data for expansions
  const [internalGraphData, setInternalGraphData] = useState<GraphData | null>(
    graphData,
  );

  // Update internal graph data and clear stale selection when prop changes
  useEffect(() => {
    setInternalGraphData(graphData);
    setExpandedNodeIds(new Set());
    setSelectedElement(null);
    setInternalSelectedNodeId(null);
    setInternalSelectedRelId(null);
  }, [graphData]);

  // Keep selected node synced with external selection (supports both elementId and property id)
  useEffect(() => {
    if (!selectedNodeId) {
      setInternalSelectedNodeId(null);
      return;
    }
    const matched = internalGraphData?.nodes.find(
      (n) => n.id === selectedNodeId || n.properties?.id === selectedNodeId,
    );
    if (matched) {
      setInternalSelectedNodeId(matched.id);
    }
  }, [selectedNodeId, internalGraphData]);

  // Notify parent when decision nodes change (excluding schema nodes)
  useEffect(() => {
    if (onDecisionNodesChange) {
      if (!internalGraphData) {
        onDecisionNodesChange([]);
      } else {
        const decisionNodes = internalGraphData.nodes.filter(
          (node) =>
            node.labels.includes("Decision") && !node.properties.isSchemaNode,
        );
        onDecisionNodesChange(decisionNodes);
      }
    }
  }, [internalGraphData, onDecisionNodesChange]);

  // Transform graph data to NVL/3D format (with Read-Only Simulation & TIB Pruned-Node overlays)
  const nvlData = useMemo(() => {
    if (!internalGraphData) return { nodes: [], relationships: [] };

    const modifiedPolicies = new Set(simulationOverlay?.modified_policy_ids || []);
    const flippedDecisions = simulationOverlay?.flipped_decision_states || {};
    const flippedEdges = new Set(simulationOverlay?.flipped_edge_ids || []);

    const tibEnabled = Boolean(tibOverlay?.enabled);
    const prunedNodeSet = new Set(tibOverlay?.pruned_node_ids || []);
    const bridgeNodeSet = new Set(tibOverlay?.bridge_node_ids || []);
    const prunedEdgeSet = new Set(tibOverlay?.pruned_edge_ids || []);
    const nodeScores = tibOverlay?.node_scores || {};

    const visibleSourceNodes =
      tibEnabled && !showPrunedNodes
        ? internalGraphData.nodes.filter(
            (n) => !prunedNodeSet.has(n.id) && n.properties?.tib_status !== "pruned",
          )
        : internalGraphData.nodes;
    const visibleNodeIds = new Set(visibleSourceNodes.map((n) => n.id));

    const nodes: NvlNode[] = visibleSourceNodes.map((node) => {
      const primaryLabel = node.labels[0] || "Unknown";
      const isExpanded = expandedNodeIds.has(node.id);
      let caption = getNodeCaption(node);
      const isSelected = internalSelectedNodeId === node.id;

      const flipState = flippedDecisions[node.id];
      const isModPolicy = modifiedPolicies.has(node.id);
      const tibScore = nodeScores[node.id];
      const isPruned =
        tibEnabled &&
        (prunedNodeSet.has(node.id) ||
          node.properties?.tib_status === "pruned" ||
          tibScore?.status === "pruned");
      const isBridge =
        tibEnabled &&
        (bridgeNodeSet.has(node.id) ||
          node.properties?.tib_role === "bridge" ||
          tibScore?.role === "bridge");

      let color = isSelected
        ? "#E53E3E"
        : isExpanded
          ? "#38A169"
          : NODE_COLORS[primaryLabel] || "#718096";
      let size = isSelected
        ? (NODE_SIZES[primaryLabel] || 20) * 1.3
        : NODE_SIZES[primaryLabel] || 20;
      let pulsing = false;

      if (isModPolicy) {
        color = "#38bdf8";
        size = (NODE_SIZES[primaryLabel] || 26) * 1.45;
        pulsing = true;
      } else if (flipState) {
        color = flipState.direction === "to_approved" ? "#22c55e" : "#ef4444";
        size = (NODE_SIZES[primaryLabel] || 25) * 1.4;
        caption = `${flipState.original} → ${flipState.simulated}`;
        pulsing = true;
      } else if (isPruned) {
        color = isSelected ? "#f59e0b" : "#475569";
        size = (NODE_SIZES[primaryLabel] || 20) * 0.72;
        caption = `${caption} [Pruned]`;
      } else if (isBridge) {
        color = isSelected ? "#E53E3E" : "#f59e0b";
        size = (NODE_SIZES[primaryLabel] || 22) * 1.12;
        caption = `${caption} [Bridge]`;
      }

      return {
        id: node.id,
        caption,
        color,
        size,
        selected: isSelected || isModPolicy || Boolean(flipState),
        pulsing,
        disabled: isPruned,
        pruned: isPruned,
        tibRole: tibScore?.role || (node.properties?.tib_role as string | undefined),
      };
    });

    const relationships: NvlRelationship[] = internalGraphData.relationships
      .filter(
        (rel) =>
          visibleNodeIds.has(rel.startNodeId) && visibleNodeIds.has(rel.endNodeId),
      )
      .map((rel) => {
        const isSelected = internalSelectedRelId === rel.id;
        const isFlippedEdge = flippedEdges.has(rel.id);
        const isPrunedRel =
          tibEnabled &&
          (prunedEdgeSet.has(rel.id) ||
            prunedNodeSet.has(rel.startNodeId) ||
            prunedNodeSet.has(rel.endNodeId));
        return {
          id: rel.id,
          from: rel.startNodeId,
          to: rel.endNodeId,
          caption: isFlippedEdge ? `${rel.type} (FLIPPED)` : rel.type,
          color: isFlippedEdge
            ? "#38bdf8"
            : isPrunedRel
              ? "#334155"
              : isSelected
                ? "#E53E3E"
                : rel.type === "CAUSED"
                  ? "#E53E3E"
                  : rel.type === "INFLUENCED"
                    ? "#D69E2E"
                    : "#A0AEC0",
          selected: isSelected || isFlippedEdge,
          disabled: isPrunedRel,
          pruned: isPrunedRel,
        };
      });

    return { nodes, relationships };
  }, [
    internalGraphData,
    internalSelectedNodeId,
    internalSelectedRelId,
    expandedNodeIds,
    simulationOverlay,
    tibOverlay,
    showPrunedNodes,
  ]);

  const handleNodeClick = useCallback(
    (node: NvlNode) => {
      if (internalGraphData) {
        const originalNode = internalGraphData.nodes.find(
          (n) => n.id === node.id,
        );
        if (originalNode) {
          setSelectedElement({ type: "node", data: originalNode });
          setInternalSelectedNodeId(node.id);
          setInternalSelectedRelId(null);
          if (onNodeClick) {
            onNodeClick(node.id, originalNode.labels);
          }
          // If it's a Decision node, notify the parent
          if (originalNode.labels.includes("Decision") && onDecisionNodeClick) {
            onDecisionNodeClick(originalNode);
          }
        }
      }
    },
    [internalGraphData, onNodeClick, onDecisionNodeClick],
  );

  // Handle double-click to expand node
  const handleNodeDoubleClick = useCallback(
    async (node: NvlNode) => {
      if (!internalGraphData || isExpanding) return;

      // Don't expand if already expanded
      if (expandedNodeIds.has(node.id)) return;

      setIsExpanding(true);

      try {
        // Fetch connected nodes
        const expandedData = await expandNode(node.id);

        if (expandedData.nodes.length === 0) {
          setIsExpanding(false);
          return;
        }

        // Merge new nodes with existing ones (avoid duplicates)
        const existingNodeIds = new Set(
          internalGraphData.nodes.map((n) => n.id),
        );
        const newNodes = expandedData.nodes.filter(
          (n) => !existingNodeIds.has(n.id),
        );

        // Merge new relationships (avoid duplicates)
        const existingRelIds = new Set(
          internalGraphData.relationships.map((r) => r.id),
        );
        const newRels = expandedData.relationships.filter(
          (r) => !existingRelIds.has(r.id),
        );

        // Create updated graph data
        const updatedNodes = [...internalGraphData.nodes, ...newNodes];
        const updatedRels = [...internalGraphData.relationships, ...newRels];

        // Fetch any missing relationships between all nodes
        const allNodeIds = updatedNodes.map((n) => n.id);
        const additionalRels = await getRelationshipsBetween(allNodeIds);

        // Filter out already existing relationships
        const allExistingRelIds = new Set(updatedRels.map((r) => r.id));
        const trulyNewRels = additionalRels.filter(
          (r) => !allExistingRelIds.has(r.id),
        );

        const finalGraphData: GraphData = {
          nodes: updatedNodes,
          relationships: [...updatedRels, ...trulyNewRels],
        };

        // Update internal state
        setInternalGraphData(finalGraphData);
        setExpandedNodeIds((prev) => {
          const newSet = new Set(prev);
          newSet.add(node.id);
          return newSet;
        });

        // Notify parent if callback provided
        if (onGraphDataChange) {
          onGraphDataChange(finalGraphData);
        }
      } catch (error) {
        console.error("Error expanding node:", error);
      } finally {
        setIsExpanding(false);
      }
    },
    [internalGraphData, isExpanding, expandedNodeIds, onGraphDataChange],
  );

  const handleRelationshipClick = useCallback(
    (rel: NvlRelationship) => {
      if (internalGraphData) {
        const originalRel = internalGraphData.relationships.find(
          (r) => r.id === rel.id,
        );
        if (originalRel) {
          setSelectedElement({ type: "relationship", data: originalRel });
          setInternalSelectedRelId(rel.id);
          setInternalSelectedNodeId(null);
        }
      }
    },
    [internalGraphData],
  );

  const handleCanvasClick = useCallback(() => {
    // Deselect when clicking on empty canvas
    setSelectedElement(null);
    setInternalSelectedNodeId(null);
    setInternalSelectedRelId(null);
  }, []);

  const handleClosePanel = useCallback(() => {
    setSelectedElement(null);
    setInternalSelectedNodeId(null);
    setInternalSelectedRelId(null);
  }, []);

  if (!internalGraphData || internalGraphData.nodes.length === 0) {
    return (
      <Flex
        h={height}
        align="center"
        justify="center"
        direction="column"
        gap={4}
        p={8}
      >
        <Text color="fg.muted" textAlign="center">
          No graph data to display.
        </Text>
        <Text color="fg.subtle" fontSize="sm" textAlign="center">
          Use the AI assistant to search for customers or decisions to visualize
          the context graph.
        </Text>
      </Flex>
    );
  }

  return (
    <Box h={height} position="relative">
      {/* Simulation Overlay Indicator Pill */}
      {simulationOverlay && (
        <Flex
          position="absolute"
          top={2}
          left={showLegend ? "216px" : 2}
          zIndex={12}
          bg="rgba(12, 25, 42, 0.92)"
          border="1px solid rgba(56, 189, 248, 0.55)"
          borderRadius="full"
          px={3}
          py={1}
          align="center"
          gap={2.5}
          boxShadow="0 4px 18px rgba(56, 189, 248, 0.18)"
        >
          <Box
            w="7px"
            h="7px"
            borderRadius="full"
            bg="#38bdf8"
            style={{ boxShadow: "0 0 8px #38bdf8" }}
          />
          <Text fontSize="11px" fontWeight="800" color="#38bdf8" letterSpacing="0.04em">
            SIMULATION MODE (READ-ONLY) · {simulationOverlay.label}
          </Text>
          {onExitSimulation && (
            <button
              type="button"
              onClick={onExitSimulation}
              style={{
                fontSize: "11px",
                fontWeight: 700,
                color: "#e2e8f0",
                background: "rgba(255,255,255,0.08)",
                border: "1px solid rgba(255,255,255,0.18)",
                borderRadius: "999px",
                padding: "1px 8px",
                cursor: "pointer",
              }}
            >
              Exit
            </button>
          )}
        </Flex>
      )}

      {/* Legend */}
      {showLegend && (
        <Flex
          position="absolute"
          top={2}
          left={2}
          zIndex={10}
          bg="bg.surface"
          borderRadius="md"
          p={2}
          gap={2}
          flexWrap="wrap"
          maxW="200px"
          boxShadow="sm"
          borderWidth="1px"
          borderColor="border.default"
        >
          {Object.entries(NODE_COLORS)
            .slice(0, 6)
            .map(([label, color]) => (
              <Badge
                key={label}
                size="sm"
                style={{ backgroundColor: color, color: "white" }}
              >
                {label}
              </Badge>
            ))}
        </Flex>
      )}

      {/* Properties Panel */}
      {selectedElement && (
        <Box
          position="absolute"
          top={2}
          right={2}
          zIndex={10}
          bg="bg.surface"
          className="graph-properties-panel"
          borderRadius="lg"
          p={3.5}
          maxW="300px"
          maxH="420px"
          overflow="auto"
          boxShadow="xl"
          borderWidth="1px"
          borderColor="border.default"
        >
          <Flex justify="space-between" align="center" mb={2.5}>
            <Heading size="xs" color="fg.default" fontWeight="bold">
              {selectedElement.type === "node" ? "Node" : "Relationship"}{" "}
              Properties
            </Heading>
            <CloseButton
              size="xs"
              color="fg.subtle"
              _hover={{ color: "fg.default", bg: "bg.subtle" }}
              onClick={handleClosePanel}
            />
          </Flex>

          {selectedElement.type === "node" && (
            <VStack align="stretch" gap={2.5}>
              <HStack>
                <Text fontSize="xs" fontWeight="semibold" color="fg.muted">
                  Labels:
                </Text>
                <Flex gap={1} flexWrap="wrap">
                  {(selectedElement.data as GraphNode).labels.map((label) => (
                    <Badge
                      key={label}
                      size="sm"
                      style={{
                        backgroundColor: NODE_COLORS[label] || "#718096",
                        color: "white",
                      }}
                    >
                      {label}
                    </Badge>
                  ))}
                </Flex>
              </HStack>
              {Boolean(
                tibOverlay?.node_scores?.[(selectedElement.data as GraphNode).id] ||
                  (selectedElement.data as GraphNode).properties?.tib_status,
              ) && (() => {
                const gn = selectedElement.data as GraphNode;
                const sc = tibOverlay?.node_scores?.[gn.id];
                const status = String(sc?.status || gn.properties?.tib_status || "kept");
                const role = String(sc?.role || gn.properties?.tib_role || status);
                const relScore = sc?.relevance_score ?? (gn.properties?.tib_relevance as number | undefined);
                const mgScore = sc?.marginal_gain ?? (gn.properties?.tib_marginal_gain as number | undefined);
                const tokCost = sc?.token_cost ?? (gn.properties?.tib_token_cost as number | undefined);
                const reason = String(sc?.reason || gn.properties?.tib_reason || "");
                return (
                  <Box
                    p={2}
                    borderRadius="md"
                    borderWidth="1px"
                    borderColor={
                      status === "pruned"
                        ? "rgba(251, 113, 133, 0.35)"
                        : status === "bridge"
                          ? "rgba(245, 158, 11, 0.4)"
                          : "rgba(196, 242, 107, 0.35)"
                    }
                    bg={
                      status === "pruned"
                        ? "rgba(251, 113, 133, 0.08)"
                        : status === "bridge"
                          ? "rgba(245, 158, 11, 0.08)"
                          : "rgba(196, 242, 107, 0.08)"
                    }
                  >
                    <Flex justify="space-between" align="center" mb={1}>
                      <Text fontSize="2xs" fontWeight="700" textTransform="uppercase" letterSpacing="wider">
                        TIB Pruning Decision
                      </Text>
                      <Badge
                        size="xs"
                        colorPalette={status === "pruned" ? "red" : status === "bridge" ? "orange" : "green"}
                        variant="solid"
                      >
                        {role.toUpperCase()}
                      </Badge>
                    </Flex>
                    <Text fontSize="2xs" color="fg.muted">
                      {relScore !== undefined ? `Rel: ${Number(relScore).toFixed(2)}` : ""}
                      {mgScore !== undefined ? ` · ΔI: ${Number(mgScore).toFixed(2)}` : ""}
                      {tokCost !== undefined ? ` · ${tokCost} tok` : ""}
                    </Text>
                    {reason && (
                      <Text fontSize="2xs" color="fg.default" mt={1}>
                        {reason}
                      </Text>
                    )}
                  </Box>
                );
              })()}
              <Box>
                <Text fontSize="xs" fontWeight="semibold" color="fg.muted" mb={1.5}>
                  Properties:
                </Text>
                <VStack align="stretch" gap={1.5}>
                  {Object.entries(
                    (selectedElement.data as GraphNode).properties,
                  )
                    .filter(
                      ([key, val]) =>
                        val !== null &&
                        val !== undefined &&
                        !key.startsWith("tib_") &&
                        key !== "fast_rp_embedding" &&
                        key !== "fastrp_embedding" &&
                        key !== "reasoning_embedding",
                    )
                    .map(([key, value]) => (
                    <Box
                      key={key}
                      bg="bg.subtle"
                      p={2}
                      borderRadius="md"
                      borderWidth="1px"
                      borderColor="border.default"
                    >
                      <Text fontWeight="semibold" color="purple.300" fontSize="2xs" textTransform="uppercase" letterSpacing="wider">
                        {key}
                      </Text>
                      <Text
                        color="fg.default"
                        fontSize="xs"
                        wordBreak="break-word"
                        whiteSpace="pre-wrap"
                        mt={0.5}
                        fontFamily={typeof value === "object" ? "mono" : "inherit"}
                      >
                        {typeof value === "object"
                          ? JSON.stringify(value, null, 2)
                          : String(value)}
                      </Text>
                    </Box>
                  ))}
                </VStack>
              </Box>
            </VStack>
          )}

          {selectedElement.type === "relationship" && (
            <VStack align="stretch" gap={2.5}>
              <HStack>
                <Text fontSize="xs" fontWeight="semibold" color="fg.muted">
                  Type:
                </Text>
                <Badge size="sm" colorPalette="purple" variant="solid">
                  {(selectedElement.data as GraphRelationship).type}
                </Badge>
              </HStack>
              <Box bg="bg.subtle" p={2} borderRadius="md" borderWidth="1px" borderColor="border.default">
                <Text fontSize="2xs" fontWeight="semibold" color="fg.subtle" textTransform="uppercase">
                  From:
                </Text>
                <Text fontSize="xs" color="fg.default" wordBreak="break-all" mt={0.5}>
                  {(selectedElement.data as GraphRelationship).startNodeId}
                </Text>
              </Box>
              <Box bg="bg.subtle" p={2} borderRadius="md" borderWidth="1px" borderColor="border.default">
                <Text fontSize="2xs" fontWeight="semibold" color="fg.subtle" textTransform="uppercase">
                  To:
                </Text>
                <Text fontSize="xs" color="fg.default" wordBreak="break-all" mt={0.5}>
                  {(selectedElement.data as GraphRelationship).endNodeId}
                </Text>
              </Box>
              {Object.keys(
                (selectedElement.data as GraphRelationship).properties,
              ).length > 0 && (
                <Box>
                  <Text fontSize="xs" fontWeight="semibold" color="fg.muted" mb={1.5}>
                    Properties:
                  </Text>
                  <VStack align="stretch" gap={1.5}>
                    {Object.entries(
                      (selectedElement.data as GraphRelationship).properties,
                    ).map(([key, value]) => (
                      <Box
                        key={key}
                        bg="bg.subtle"
                        p={2}
                        borderRadius="md"
                        borderWidth="1px"
                        borderColor="border.default"
                      >
                        <Text fontWeight="semibold" color="purple.300" fontSize="2xs" textTransform="uppercase" letterSpacing="wider">
                          {key}
                        </Text>
                        <Text color="fg.default" fontSize="xs" wordBreak="break-word" mt={0.5}>
                          {typeof value === "object"
                            ? JSON.stringify(value, null, 2)
                            : String(value)}
                        </Text>
                      </Box>
                    ))}
                  </VStack>
                </Box>
              )}
            </VStack>
          )}
        </Box>
      )}

      {/* Instructions */}
      <Box
        className="graph-instructions"
        position="absolute"
        bottom={2}
        left={2}
        zIndex={10}
      >
        <Text fontSize="xs" color="fg.muted">
          {viewMode === "3d"
            ? "Drag to orbit | Scroll to zoom | Click to inspect | Double-click to expand"
            : "Scroll to zoom | Drag canvas to pan | Drag nodes to move | Click to inspect | Double-click to expand"}
        </Text>
      </Box>

      {/* Loading indicator for expansion */}
      {isExpanding && (
        <Flex
          position="absolute"
          top="50%"
          left="50%"
          transform="translate(-50%, -50%)"
          zIndex={20}
          bg="bg.surface"
          borderRadius="md"
          p={3}
          boxShadow="md"
          borderWidth="1px"
          borderColor="border.default"
          align="center"
          gap={2}
        >
          <Spinner size="sm" />
          <Text fontSize="sm">Expanding node...</Text>
        </Flex>
      )}

      {/* Graph Container */}
      <Box h="100%" w="100%">
        {viewMode === "3d" ? (
          <Graph3D
            nodes={nvlData.nodes}
            relationships={nvlData.relationships}
            theme={theme}
            onNodeClick={handleNodeClick}
            onNodeDoubleClick={handleNodeDoubleClick}
            onRelationshipClick={handleRelationshipClick}
            onCanvasClick={handleCanvasClick}
          />
        ) : (
          <NvlGraph
            nodes={nvlData.nodes}
            relationships={nvlData.relationships}
            onNodeClick={handleNodeClick}
            onNodeDoubleClick={handleNodeDoubleClick}
            onRelationshipClick={handleRelationshipClick}
            onCanvasClick={handleCanvasClick}
          />
        )}
      </Box>
    </Box>
  );
}

// Separate component for NVL to handle dynamic import properly
function NvlGraph({
  nodes,
  relationships,
  onNodeClick,
  onNodeDoubleClick,
  onRelationshipClick,
  onCanvasClick,
}: {
  nodes: NvlNode[];
  relationships: NvlRelationship[];
  onNodeClick: (node: NvlNode) => void;
  onNodeDoubleClick: (node: NvlNode) => void;
  onRelationshipClick: (rel: NvlRelationship) => void;
  onCanvasClick: () => void;
}) {
  const [NvlComponent, setNvlComponent] =
    useState<React.ComponentType<any> | null>(null);
  const [isReady, setIsReady] = useState(false);
  const nvlRef = useRef<any>(null);

  useEffect(() => {
    import("@neo4j-nvl/react").then((mod) => {
      setNvlComponent(() => mod.InteractiveNvlWrapper);
    });
  }, []);

  // Mark as ready after a short delay to allow NVL instance to fully initialize
  useEffect(() => {
    if (NvlComponent && nodes.length > 0) {
      const timer = setTimeout(() => {
        setIsReady(true);
      }, 100);
      return () => clearTimeout(timer);
    }
  }, [NvlComponent, nodes.length]);

  if (!NvlComponent) {
    return (
      <Flex h="100%" align="center" justify="center">
        <Text color="fg.muted">Loading graph visualization...</Text>
      </Flex>
    );
  }

  return (
    <NvlComponent
      ref={nvlRef}
      nodes={nodes}
      rels={relationships}
      nvlOptions={{
        layout: "d3Force",
        initialZoom: 1,
        minZoom: 0.1,
        maxZoom: 5,
        relationshipThickness: 2,
        disableTelemetry: true,
      }}
      mouseEventCallbacks={{
        onNodeClick: (node: NvlNode) => onNodeClick(node),
        onNodeDoubleClick: (node: NvlNode) => onNodeDoubleClick(node),
        onRelationshipClick: (rel: NvlRelationship) => onRelationshipClick(rel),
        onCanvasClick: () => onCanvasClick(),
        onZoom: isReady,
        onPan: isReady,
        onDrag: isReady,
      }}
      style={{ width: "100%", height: "100%" }}
    />
  );
}

// Compact inline graph for chat messages
interface InlineGraphProps {
  graphData: GraphData;
  height?: string;
  onNodeClick?: (nodeId: string, labels: string[]) => void;
  tibOverlay?: TibOverlay | null;
  showPrunedNodes?: boolean;
}

export function InlineGraph({
  graphData,
  height = "200px",
  onNodeClick,
  tibOverlay = null,
  showPrunedNodes = true,
}: InlineGraphProps) {
  return (
    <Box
      borderRadius="md"
      borderWidth="1px"
      borderColor="border.default"
      overflow="hidden"
      h={height}
      my={2}
    >
      <ContextGraphView
        graphData={graphData}
        onNodeClick={onNodeClick}
        showLegend={false}
        height={height}
        tibOverlay={tibOverlay}
        showPrunedNodes={showPrunedNodes}
      />
    </Box>
  );
}
