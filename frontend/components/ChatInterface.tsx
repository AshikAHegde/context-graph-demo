"use client";

import { useState, useRef, useEffect, useCallback } from "react";
import {
  Box,
  Flex,
  Text,
  VStack,
  HStack,
  Badge,
  Spinner,
  Textarea,
  IconButton,
  Code,
  Accordion,
  Button,
  Input,
} from "@chakra-ui/react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { LuFileText } from "react-icons/lu";
import { InlineGraph } from "./ContextGraphView";
import {
  streamChatMessage,
  getGraphData,
  submitHumanReview,
  exportDecisionAuditPdf,
  exportLiveAuditPdf,
  type ChatMessage,
  type StreamEvent,
  type Decision,
  type GraphData,
  type AgentContext,
  type ReviewContext,
  type ChatSimulationContext,
  type CaseWhatIfInputs,
  type CaseWhatIfResponse,
  type LiveAuditEvaluationPayload,
  type TibTelemetry,
  type TibOverlay,
  TIB_MODE_PRESETS,
  getTibModeLabel,
} from "@/lib/api";
import { captureGraphCanvasPng, savePdfBlob } from "@/lib/auditExport";

interface ChatInterfaceProps {
  conversationHistory: ChatMessage[];
  onConversationUpdate: (messages: ChatMessage[]) => void;
  onDecisionSelect: (decision: Decision) => void;
  onGraphUpdate: (data: GraphData) => void;
  onNewQuery?: () => void;
  onDecisionCreated?: (decision: Decision) => void;
  onSimulationContext?: (simContext: ChatSimulationContext) => void;
  onOpenWhatIf?: (
    decisionId: string,
    inputs?: CaseWhatIfInputs | null,
    result?: CaseWhatIfResponse | null,
  ) => void;
  tibEnabled?: boolean;
  tibBeta?: number;
  onTibEnabledChange?: (enabled: boolean) => void;
  onTibBetaChange?: (beta: number) => void;
  onTibTelemetry?: (telemetry: TibTelemetry | null, overlay?: TibOverlay | null) => void;
  showPrunedNodes?: boolean;
}

interface ToolCall {
  name: string;
  input: Record<string, unknown>;
  output?: unknown;
}

interface SubmittedReviewState {
  decisionId: string;
  decision: Decision;
  isOverride: boolean;
}

interface MessageWithGraph extends ChatMessage {
  userPrompt?: string;
  graphData?: GraphData;
  toolCalls?: ToolCall[];
  agentContext?: AgentContext;
  reviewContext?: ReviewContext;
  submittedReview?: SubmittedReviewState;
  simulationContext?: ChatSimulationContext;
  tibTelemetry?: TibTelemetry | null;
  tibOverlay?: TibOverlay | null;
}

// Merge graph data from multiple tool calls within the same query
function mergeGraphData(
  existing: GraphData | undefined,
  incoming: GraphData,
  maxNodes = 60,
  maxRels = 100,
): GraphData {
  if (!existing) return incoming;

  const nodeMap = new Map(existing.nodes.map((n) => [n.id, n]));
  for (const node of incoming.nodes) {
    if (nodeMap.size < maxNodes && !nodeMap.has(node.id)) {
      nodeMap.set(node.id, node);
    }
  }

  const relMap = new Map(existing.relationships.map((r) => [r.id, r]));
  for (const rel of incoming.relationships) {
    if (
      relMap.size < maxRels &&
      !relMap.has(rel.id) &&
      nodeMap.has(rel.startNodeId) &&
      nodeMap.has(rel.endNodeId)
    ) {
      relMap.set(rel.id, rel);
    }
  }

  return {
    nodes: Array.from(nodeMap.values()),
    relationships: Array.from(relMap.values()),
  };
}

// Helper function to extract entity IDs from tool results
function extractEntityIds(
  toolName: string,
  input: Record<string, unknown>,
  output: unknown,
): string[] {
  const ids: string[] = [];

  // Extract from input parameters
  if (input.customer_id) ids.push(String(input.customer_id));
  if (input.account_id) ids.push(String(input.account_id));
  if (input.decision_id) ids.push(String(input.decision_id));

  // Handle top-level array outputs (e.g., execute_cypher or get_policy)
  if (Array.isArray(output)) {
    output.slice(0, 5).forEach((item) => {
      if (item && typeof item === "object") {
        const rec = item as Record<string, unknown>;
        if (rec.id) ids.push(String(rec.id));
      }
    });
    return Array.from(new Set(ids));
  }

  // Extract from output based on tool type
  if (output && typeof output === "object") {
    const result = output as Record<string, unknown>;

    for (const key of [
      "customers",
      "decisions",
      "similar_decisions",
      "precedents",
      "rows",
      "policies",
      "matching_policies",
      "all_policies_in_category",
      "related_accounts",
    ]) {
      const arr = result[key];
      if (Array.isArray(arr)) {
        arr.slice(0, 5).forEach((item: Record<string, unknown>) => {
          if (item && typeof item === "object" && item.id) {
            ids.push(String(item.id));
          }
        });
      }
    }

    // Handle causal_chain
    if (result.causal_chain && typeof result.causal_chain === "object") {
      const chain = result.causal_chain as Record<string, unknown>;
      if (chain.decision_id) ids.push(String(chain.decision_id));
    }
  }

  return Array.from(new Set(ids)); // Remove duplicates
}

export function ChatInterface({
  conversationHistory,
  onConversationUpdate,
  onDecisionSelect,
  onGraphUpdate,
  onNewQuery,
  onDecisionCreated,
  onSimulationContext,
  onOpenWhatIf,
  tibEnabled: controlledTibEnabled,
  tibBeta: controlledTibBeta,
  onTibEnabledChange,
  onTibBetaChange,
  onTibTelemetry,
  showPrunedNodes = true,
}: ChatInterfaceProps) {
  const [internalTibEnabled, setInternalTibEnabled] = useState(true);
  const [internalTibBeta, setInternalTibBeta] = useState(0.5);
  const tibEnabled = controlledTibEnabled ?? internalTibEnabled;
  const tibBeta = controlledTibBeta ?? internalTibBeta;

  const setTibEnabledState = useCallback(
    (next: boolean) => {
      if (onTibEnabledChange) onTibEnabledChange(next);
      else setInternalTibEnabled(next);
    },
    [onTibEnabledChange],
  );

  const setTibBetaState = useCallback(
    (next: number) => {
      if (onTibBetaChange) onTibBetaChange(next);
      else setInternalTibBeta(next);
    },
    [onTibBetaChange],
  );

  const [messages, setMessages] = useState<MessageWithGraph[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const activeQueryIdRef = useRef(0);

  // Scroll to bottom only when user sends a new message (not during streaming updates)
  const scrollToBottom = useCallback(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, []);

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 150)}px`;
    }
  }, [input]);

  const handleSend = useCallback(async () => {
    if (!input.trim() || isLoading) return;

    const queryId = ++activeQueryIdRef.current;
    onNewQuery?.();

    const userMessage: MessageWithGraph = {
      role: "user",
      content: input.trim(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setIsLoading(true);
    scrollToBottom();

    // Create a placeholder for the streaming assistant message
    const assistantMessageIndex = messages.length + 1;
    const assistantMessage: MessageWithGraph = {
      role: "assistant",
      content: "",
      userPrompt: userMessage.content,
      toolCalls: [],
    };
    setMessages((prev) => [...prev, assistantMessage]);

    try {
      const toolCalls: ToolCall[] = [];
      let fullContent = "";
      let graphData: GraphData | undefined;
      let agentContext: AgentContext | undefined;
      let reviewContext: ReviewContext | undefined;
      let latestTibTelemetry: TibTelemetry | null = null;
      let latestTibOverlay: TibOverlay | null = null;

      for await (const event of streamChatMessage(
        userMessage.content,
        messages.map((m) => ({ role: m.role, content: m.content })),
        { tibEnabled, tibBeta },
      )) {
        switch (event.type) {
          case "agent_context":
            agentContext = event.context;
            setMessages((prev) => {
              const updated = [...prev];
              updated[assistantMessageIndex] = {
                ...updated[assistantMessageIndex],
                agentContext,
              };
              return updated;
            });
            break;

          case "text":
            fullContent += event.content + "\n\n";
            setMessages((prev) => {
              const updated = [...prev];
              updated[assistantMessageIndex] = {
                ...updated[assistantMessageIndex],
                content: fullContent,
              };
              return updated;
            });
            break;

          case "tool_use":
            toolCalls.push({ name: event.name, input: event.input });
            setMessages((prev) => {
              const updated = [...prev];
              updated[assistantMessageIndex] = {
                ...updated[assistantMessageIndex],
                toolCalls: [...toolCalls],
              };
              return updated;
            });
            break;

          case "tool_result":
            // Update the matching tool call with its output
            console.log("tool_result event:", event);
            console.log("Looking for tool with name:", event.name);
            console.log(
              "Current toolCalls:",
              JSON.stringify(toolCalls, null, 2),
            );
            const toolIndex = toolCalls.findIndex(
              (t) => t.name === event.name && t.output === undefined,
            );
            console.log("Found toolIndex:", toolIndex);
            if (toolIndex !== -1) {
              const currentTool = toolCalls[toolIndex];
              toolCalls[toolIndex].output = event.output;
              console.log("Updated toolCall output:", toolCalls[toolIndex]);

              // Check if this tool returned graph data directly
              let foundGraphData = false;
              if (event.output && typeof event.output === "object" && !Array.isArray(event.output)) {
                const result = event.output as Record<string, unknown>;
                // Check for graph_data field (new format from agent tools)
                if (
                  result.graph_data &&
                  typeof result.graph_data === "object"
                ) {
                  const gd = result.graph_data as unknown as GraphData;
                  if (gd.nodes && gd.relationships && gd.nodes.length > 0) {
                    graphData = mergeGraphData(graphData, gd);
                    onGraphUpdate(graphData);
                    foundGraphData = true;
                  }
                }
                if (result.tib_telemetry && typeof result.tib_telemetry === "object") {
                  latestTibTelemetry = result.tib_telemetry as TibTelemetry;
                  latestTibOverlay = (result.tib_overlay as TibOverlay | undefined) ?? latestTibOverlay;
                  onTibTelemetry?.(latestTibTelemetry, latestTibOverlay);
                }
                // Also check for direct nodes/relationships (legacy format)
                else if (result.nodes && result.relationships) {
                  const gd = result as unknown as GraphData;
                  if (gd.nodes.length > 0) {
                    graphData = mergeGraphData(graphData, gd);
                    onGraphUpdate(graphData);
                    foundGraphData = true;
                  }
                }
              }

              // If no graph data was returned, try to fetch it based on entity IDs
              if (!foundGraphData && event.output) {
                const entityIds = extractEntityIds(
                  currentTool.name,
                  currentTool.input,
                  event.output,
                );
                if (entityIds.length > 0) {
                  // Fetch graph data for the first entity ID found
                  getGraphData(entityIds[0], 2)
                    .then((fetchedGraphData) => {
                      if (activeQueryIdRef.current !== queryId) return;
                      if (fetchedGraphData.nodes.length > 0) {
                        graphData = mergeGraphData(graphData, fetchedGraphData);
                        onGraphUpdate(graphData);
                        // Update message with graph data
                        setMessages((prev) => {
                          const updated = [...prev];
                          if (updated[assistantMessageIndex]) {
                            updated[assistantMessageIndex] = {
                              ...updated[assistantMessageIndex],
                              graphData,
                            };
                          }
                          return updated;
                        });
                      }
                    })
                    .catch((err) => {
                      console.error("Failed to fetch graph data:", err);
                    });
                }
              }

              setMessages((prev) => {
                const updated = [...prev];
                updated[assistantMessageIndex] = {
                  ...updated[assistantMessageIndex],
                  toolCalls: [...toolCalls],
                  graphData,
                };
                return updated;
              });
            }
            break;

          case "review_context":
            reviewContext = event.review_context;
            setMessages((prev) => {
              const updated = [...prev];
              updated[assistantMessageIndex] = {
                ...updated[assistantMessageIndex],
                reviewContext,
              };
              return updated;
            });
            break;

          case "simulation_context":
            onSimulationContext?.(event.simulation_context);
            setMessages((prev) => {
              const updated = [...prev];
              updated[assistantMessageIndex] = {
                ...updated[assistantMessageIndex],
                simulationContext: event.simulation_context,
              };
              return updated;
            });
            break;

          case "tib_telemetry":
            latestTibTelemetry = event.telemetry;
            latestTibOverlay = event.overlay ?? latestTibOverlay;
            onTibTelemetry?.(latestTibTelemetry, latestTibOverlay);
            setMessages((prev) => {
              const updated = [...prev];
              if (updated[assistantMessageIndex]) {
                updated[assistantMessageIndex] = {
                  ...updated[assistantMessageIndex],
                  tibTelemetry: latestTibTelemetry,
                  tibOverlay: latestTibOverlay,
                };
              }
              return updated;
            });
            break;

          case "done":
            if (event.tib_telemetry) {
              latestTibTelemetry = event.tib_telemetry;
              latestTibOverlay = event.tib_overlay ?? latestTibOverlay;
              onTibTelemetry?.(latestTibTelemetry, latestTibOverlay);
            }
            // Final update with complete data
            // Use local toolCalls array which has outputs populated from tool_result events
            setMessages((prev) => {
              const updated = [...prev];
              updated[assistantMessageIndex] = {
                ...updated[assistantMessageIndex],
                content: fullContent,
                toolCalls: toolCalls,
                graphData,
                agentContext,
                reviewContext,
                tibTelemetry: latestTibTelemetry,
                tibOverlay: latestTibOverlay,
              };
              return updated;
            });
            break;

          case "error":
            setMessages((prev) => {
              const updated = [...prev];
              updated[assistantMessageIndex] = {
                ...updated[assistantMessageIndex],
                content: `Error: ${event.error}`,
              };
              return updated;
            });
            break;
        }
      }

      // Update conversation history
      const finalMessage: MessageWithGraph = {
        role: "assistant",
        content: fullContent,
        toolCalls,
        graphData,
        agentContext,
      };
      onConversationUpdate([...messages, userMessage, finalMessage]);
    } catch (error) {
      console.error("Failed to send message:", error);
      const errorMessage = error instanceof Error ? error.message : String(error);
      setMessages((prev) => {
        const updated = [...prev];
        updated[assistantMessageIndex] = {
          role: "assistant",
          content: `Sorry, I couldn't process that request. ${errorMessage}`,
        };
        return updated;
      });
    } finally {
      setIsLoading(false);
    }
  }, [
    input,
    isLoading,
    messages,
    tibEnabled,
    tibBeta,
    onConversationUpdate,
    onGraphUpdate,
    onNewQuery,
    onSimulationContext,
    onTibTelemetry,
    scrollToBottom,
  ]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <Flex direction="column" h="100%">
      {/* Messages Area */}
      <Box flex={1} overflow="auto" p={4} pb={{ base: "100px", md: 4 }}>
        <VStack gap={4} align="stretch">
          {/* Welcome message */}
          {messages.length === 0 && (
            <Box
              className="chat-welcome"
              bg="brand.50"
              _dark={{ bg: "brand.900", borderColor: "brand.700" }}
              p={4}
              borderRadius="lg"
              borderWidth="1px"
              borderColor="brand.200"
            >
              <Text fontWeight="medium" mb={2}>
                Welcome to Context Graph
              </Text>
              <Text
                fontSize="sm"
                color="fg.muted"
              >
                I can help you search for customers, analyze decisions, find
                similar precedents, and trace causal relationships. Try asking:
              </Text>
              <VStack className="chat-suggestions" align="start" mt={3} gap={1}>
                <SuggestionChip
                  text="Should we approve a ₹4,50,000 personal loan for Aarav Sharma? What do his past records say?"
                  onClick={() =>
                    setInput(
                      "Should we approve a ₹4,50,000 personal loan for Aarav Sharma? What do his past records say?",
                    )
                  }
                />
                <SuggestionChip
                  text="Show me Ashik Hegde's profile, bank accounts, and past decisions"
                  onClick={() =>
                    setInput(
                      "Show me Ashik Hegde's profile, bank accounts, and past decisions",
                    )
                  }
                />
                <SuggestionChip
                  text="Priya Nair wants to send ₹1,65,000 via UPI late at night. Should we allow or hold it?"
                  onClick={() =>
                    setInput(
                      "Priya Nair wants to send ₹1,65,000 via UPI late at night. Should we allow or hold it?",
                    )
                  }
                />
                <SuggestionChip
                  text="Vikram Patel applied for a ₹12,50,000 business loan. Check if any rules block it and what precedents exist."
                  onClick={() =>
                    setInput(
                      "Vikram Patel applied for a ₹12,50,000 business loan. Check if any rules block it and what precedents exist.",
                    )
                  }
                />
              </VStack>
            </Box>
          )}

          {/* Chat messages */}
          {messages.map((message, idx) => (
            <Box key={idx} mb={message.role === "assistant" ? 4 : 0}>
              <ChatMessageBubble
                message={message}
                messageIndex={idx}
                isStreaming={
                  isLoading &&
                  idx === messages.length - 1 &&
                  message.role === "assistant"
                }
                showPrunedNodes={showPrunedNodes}
                onDecisionClick={onDecisionSelect}
                onOpenWhatIf={onOpenWhatIf}
                onNodeClick={(nodeId, labels) => {
                  console.log("Node clicked in chat:", nodeId, labels);
                }}
                onReviewSubmitted={(submitted, newGraphData) => {
                  let nextGraph = message.graphData;
                  if (newGraphData && newGraphData.nodes.length > 0) {
                    nextGraph = mergeGraphData(message.graphData, newGraphData);
                    onGraphUpdate(nextGraph);
                  }
                  setMessages((prev) => {
                    const updated = [...prev];
                    if (updated[idx]) {
                      updated[idx] = {
                        ...updated[idx],
                        submittedReview: submitted,
                        graphData: nextGraph,
                      };
                    }
                    return updated;
                  });
                  onDecisionCreated?.(submitted.decision);
                }}
              />
            </Box>
          ))}

          {/* Loading indicator - only show when waiting for first response */}
          {isLoading &&
            messages.length > 0 &&
            messages[messages.length - 1].role === "user" && (
              <Flex align="center" gap={2} p={3}>
                <Spinner size="sm" color="brand.500" />
                <Text fontSize="sm" color="fg.muted">
                  Thinking...
                </Text>
              </Flex>
            )}

          <div ref={messagesEndRef} />
        </VStack>
      </Box>

      {/* Input Area */}
      <Box
        className="chat-composer"
        p={{ base: 3, md: 4 }}
        borderTopWidth="1px"
        borderColor="border.default"
        position={{ base: "fixed", md: "relative" }}
        bottom={{ base: 0, md: "auto" }}
        left={{ base: 0, md: "auto" }}
        right={{ base: 0, md: "auto" }}
        bg="bg.surface"
        zIndex={10}
      >
        {/* Compact TIB Compression Control Bar */}
        <div className="tib-control-bar" aria-label="TIB context compression controls">
          <div className="tib-control-left">
            <button
              type="button"
              className={`tib-toggle-pill${tibEnabled ? " active" : ""}`}
              onClick={() => setTibEnabledState(!tibEnabled)}
              title="Toggle Topological Information Bottleneck (TIB) subgraph pruning"
            >
              <span className="tib-dot" />
              TIB Compression: {tibEnabled ? "ON" : "OFF"}
            </button>
            <div className="tib-presets" role="group" aria-label="TIB compression level">
              {TIB_MODE_PRESETS.map((preset) => (
                <button
                  key={preset.label}
                  type="button"
                  disabled={!tibEnabled}
                  className={`tib-preset-btn${tibEnabled && getTibModeLabel(tibBeta) === preset.label ? " active" : ""}`}
                  onClick={() => setTibBetaState(preset.beta)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <Flex gap={2}>
          <Textarea
            ref={textareaRef}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about customers, decisions, or policies..."
            rows={1}
            resize="none"
            flex={1}
          />
          <IconButton
            aria-label="Send message"
            onClick={handleSend}
            colorPalette="brand"
          >
            <SendIcon />
          </IconButton>
        </Flex>
      </Box>
    </Flex>
  );
}

// Helper to format JSON for display
function formatJSON(obj: unknown): string {
  try {
    return JSON.stringify(obj, null, 2);
  } catch {
    return String(obj);
  }
}

// Tool call display component
function ToolCallDisplay({
  toolCall,
  index,
}: {
  toolCall: ToolCall;
  index: number;
}) {
  return (
    <Box
      key={index}
      mt={1}
      borderLeft="3px solid"
      borderColor="purple.400"
      pl={3}
    >
      <HStack mb={2} gap={2}>
        <Badge colorPalette="purple" variant="solid" fontSize="xs">
          Tool Call
        </Badge>
        <Text fontWeight="semibold" fontSize="xs" color="purple.200" fontFamily="mono">
          {toolCall.name.replace("mcp__graph__", "")}
        </Text>
      </HStack>

      <Box mb={2}>
        <Text fontSize="xs" color="fg.muted" fontWeight="semibold" mb={1}>
          Arguments:
        </Text>
        <Code
          display="block"
          whiteSpace="pre-wrap"
          p={2.5}
          borderRadius="md"
          fontSize="xs"
          bg="bg.canvas"
          color="fg.default"
          borderWidth="1px"
          borderColor="border.default"
          maxH="200px"
          overflowY="auto"
          fontFamily="mono"
        >
          {formatJSON(toolCall.input)}
        </Code>
      </Box>

      {toolCall.output !== undefined && (
        <Box>
          <Text fontSize="xs" color="fg.muted" fontWeight="semibold" mb={1}>
            Output:
          </Text>
          <Code
            display="block"
            whiteSpace="pre-wrap"
            p={2.5}
            borderRadius="md"
            fontSize="xs"
            bg="bg.canvas"
            color="fg.default"
            borderWidth="1px"
            borderColor="border.default"
            maxH="300px"
            overflowY="auto"
            fontFamily="mono"
          >
            {formatJSON(toolCall.output)}
          </Code>
        </Box>
      )}
    </Box>
  );
}

// Agent context disclosure component
function AgentContextDisclosure({
  agentContext,
}: {
  agentContext: AgentContext;
}) {
  return (
    <Box mb={3} pb={3} borderBottom="1px solid" borderColor="border.default">
      <Accordion.Root collapsible defaultValue={[]}>
        <Accordion.Item value="agent-context" border="none">
          <Accordion.ItemTrigger px={0} py={2} _hover={{ bg: "transparent" }}>
            <Box flex="1" textAlign="left">
              <HStack gap={2}>
                <Badge colorPalette="teal" variant="subtle" fontSize="xs">
                  Agent Context
                </Badge>
                <Text fontSize="xs" color="fg.muted">
                  View system prompt and configuration
                </Text>
              </HStack>
            </Box>
            <Accordion.ItemIndicator color="fg.subtle" />
          </Accordion.ItemTrigger>
          <Accordion.ItemContent>
            <Accordion.ItemBody px={0} pb={2}>
              <VStack align="stretch" gap={3}>
                <Box
                  p={3}
                  bg="bg.canvas"
                  borderRadius="md"
                  border="1px solid"
                  borderColor="teal.800/60"
                >
                  <VStack align="stretch" gap={3}>
                    {/* Model */}
                    <Box>
                      <Text
                        fontSize="xs"
                        color="fg.muted"
                        fontWeight="semibold"
                        mb={1}
                      >
                        Model:
                      </Text>
                      <Badge colorPalette="teal" fontSize="xs">
                        {agentContext.model}
                      </Badge>
                    </Box>

                    {/* MCP Server */}
                    <Box>
                      <Text
                        fontSize="xs"
                        color="fg.muted"
                        fontWeight="semibold"
                        mb={1}
                      >
                        MCP Server:
                      </Text>
                      <Badge colorPalette="purple" fontSize="xs">
                        {agentContext.mcp_server}
                      </Badge>
                    </Box>

                    {/* Available Tools */}
                    <Box>
                      <Text
                        fontSize="xs"
                        color="fg.muted"
                        fontWeight="semibold"
                        mb={1}
                      >
                        Available Tools:
                      </Text>
                      <Flex gap={1} flexWrap="wrap">
                        {agentContext.available_tools.map((tool, idx) => (
                          <Badge key={idx} colorPalette="blue" fontSize="xs">
                            {tool}
                          </Badge>
                        ))}
                      </Flex>
                    </Box>

                    {/* System Prompt */}
                    <Box>
                      <Text
                        fontSize="xs"
                        color="fg.muted"
                        fontWeight="semibold"
                        mb={1}
                      >
                        System Prompt:
                      </Text>
                      <Code
                        display="block"
                        whiteSpace="pre-wrap"
                        p={2.5}
                        borderRadius="md"
                        fontSize="xs"
                        bg="bg.canvas"
                        color="fg.default"
                        borderWidth="1px"
                        borderColor="border.default"
                        maxH="300px"
                        overflowY="auto"
                        fontFamily="mono"
                      >
                        {agentContext.system_prompt}
                      </Code>
                    </Box>
                  </VStack>
                </Box>
              </VStack>
            </Accordion.ItemBody>
          </Accordion.ItemContent>
        </Accordion.Item>
      </Accordion.Root>
    </Box>
  );
}

// Tool calls disclosure component
function ToolCallsDisclosure({ toolCalls }: { toolCalls: ToolCall[] }) {
  if (!toolCalls || toolCalls.length === 0) return null;

  return (
    <Box mb={3} pb={3} borderBottom="1px solid" borderColor="border.default">
      <Accordion.Root collapsible defaultValue={[]}>
        <Accordion.Item value="tool-calls" border="none">
          <Accordion.ItemTrigger px={0} py={2} _hover={{ bg: "transparent" }}>
            <Box flex="1" textAlign="left">
              <HStack gap={2}>
                <Badge colorPalette="purple" variant="subtle" fontSize="xs">
                  Tool Calls ({toolCalls.length})
                </Badge>
                <Text fontSize="xs" color="fg.muted">
                  View tool parameters and results
                </Text>
              </HStack>
            </Box>
            <Accordion.ItemIndicator color="fg.subtle" />
          </Accordion.ItemTrigger>
          <Accordion.ItemContent>
            <Accordion.ItemBody px={0} pb={2}>
              <VStack align="stretch" gap={3}>
                {toolCalls.map((toolCall, index) => (
                  <Box
                    key={index}
                    p={3}
                    bg="bg.canvas"
                    borderRadius="md"
                    border="1px solid"
                    borderColor="purple.800/60"
                  >
                    <ToolCallDisplay toolCall={toolCall} index={index} />
                  </Box>
                ))}
              </VStack>
            </Accordion.ItemBody>
          </Accordion.ItemContent>
        </Accordion.Item>
      </Accordion.Root>
    </Box>
  );
}

// Chat message bubble component
function ChatMessageBubble({
  message,
  messageIndex,
  isStreaming,
  showPrunedNodes = true,
  onDecisionClick,
  onOpenWhatIf,
  onNodeClick,
  onReviewSubmitted,
}: {
  message: MessageWithGraph;
  messageIndex: number;
  isStreaming?: boolean;
  showPrunedNodes?: boolean;
  onDecisionClick: (decision: Decision) => void;
  onOpenWhatIf?: (
    decisionId: string,
    inputs?: CaseWhatIfInputs | null,
    result?: CaseWhatIfResponse | null,
  ) => void;
  onNodeClick: (nodeId: string, labels: string[]) => void;
  onReviewSubmitted?: (
    submitted: SubmittedReviewState,
    graphData?: GraphData,
  ) => void;
}) {
  const isUser = message.role === "user";

  return (
    <Box
      alignSelf={isUser ? "flex-end" : "flex-start"}
      maxW={isUser ? "88%" : "100%"}
      w={
        message.graphData ||
        (!isUser && (message.agentContext || message.toolCalls?.length))
          ? "100%"
          : "auto"
      }
      minW={
        !isUser && (message.agentContext || message.toolCalls?.length)
          ? "60%"
          : "auto"
      }
    >
      <Box
        className={isUser ? "chat-bubble-user" : "chat-bubble-assistant"}
        bg={isUser ? "brand.500" : "var(--surface-raised)"}
        color={isUser ? "white" : "var(--text)"}
        borderWidth={isUser ? "0" : "1px"}
        borderColor="var(--border)"
        px={4}
        py={3.5}
        borderRadius="xl"
        borderBottomRightRadius={isUser ? "sm" : "xl"}
        borderBottomLeftRadius={isUser ? "xl" : "sm"}
      >
        {/* Agent context disclosure (for assistant messages) */}
        {!isUser && message.agentContext && (
          <AgentContextDisclosure agentContext={message.agentContext} />
        )}

        {/* Tool calls disclosure (for assistant messages) */}
        {!isUser && message.toolCalls && message.toolCalls.length > 0 && (
          <ToolCallsDisclosure toolCalls={message.toolCalls} />
        )}

        {/* Compact TIB telemetry bar */}
        {!isUser && message.tibTelemetry && message.tibTelemetry.raw_node_count > 0 && (
          <Flex
            mb={2.5}
            px={2.5}
            py={1.5}
            borderRadius="md"
            border="1px solid"
            borderColor={
              message.tibTelemetry.tib_enabled
                ? "rgba(196, 242, 107, 0.28)"
                : "var(--border)"
            }
            bg={
              message.tibTelemetry.tib_enabled
                ? "rgba(196, 242, 107, 0.06)"
                : "rgba(148, 163, 184, 0.06)"
            }
            justify="space-between"
            align="center"
            gap={2}
            flexWrap="wrap"
            fontSize="11px"
          >
            <HStack gap={1.5}>
              <Badge
                size="xs"
                colorPalette={message.tibTelemetry.tib_enabled ? "green" : "gray"}
                variant="subtle"
              >
                {message.tibTelemetry.tib_enabled
                  ? `TIB ${getTibModeLabel(message.tibTelemetry.beta)}`
                  : "TIB Bypassed"}
              </Badge>
              <Text color="var(--heading)" fontWeight="600">
                {message.tibTelemetry.tib_enabled
                  ? `${message.tibTelemetry.token_reduction_pct}% tokens saved`
                  : `${message.tibTelemetry.raw_tokens} raw tokens`}
              </Text>
            </HStack>
            <Text color="var(--muted)" fontSize="11px">
              {message.tibTelemetry.kept_node_count}/{message.tibTelemetry.raw_node_count} nodes ·{" "}
              {message.tibTelemetry.compressed_tokens}/{message.tibTelemetry.raw_tokens} tok ·{" "}
              {message.tibTelemetry.compression_latency_ms}ms
            </Text>
          </Flex>
        )}

        {/* Message content */}
        <Flex align="flex-start" gap={2} minW={0}>
          {isUser ? (
            <Text whiteSpace="pre-wrap" fontSize="sm" flex={1} lineHeight="1.55">
              {message.content}
            </Text>
          ) : (
            <Box
              flex={1}
              minW={0}
              fontSize="sm"
              className="markdown-content"
              color="var(--text)"
            >
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  p: ({ children }) => (
                    <Text mb={2.5} lineHeight="1.65" _last={{ mb: 0 }}>
                      {children}
                    </Text>
                  ),
                  strong: ({ children }) => (
                    <Text as="strong" fontWeight="600" color="var(--heading)">
                      {children}
                    </Text>
                  ),
                  em: ({ children }) => (
                    <Text as="em" fontStyle="italic" color="var(--muted)">
                      {children}
                    </Text>
                  ),
                  a: ({ href, children }) => (
                    <a
                      href={href}
                      target={href?.startsWith("http") ? "_blank" : undefined}
                      rel={href?.startsWith("http") ? "noopener noreferrer" : undefined}
                    >
                      {children}
                    </a>
                  ),
                  ul: ({ children }) => (
                    <Box as="ul" pl={4} mb={2.5}>
                      {children}
                    </Box>
                  ),
                  ol: ({ children }) => (
                    <Box as="ol" pl={4} mb={2.5}>
                      {children}
                    </Box>
                  ),
                  li: ({ children }) => (
                    <Box as="li" mb={1.5} lineHeight="1.6">
                      {children}
                    </Box>
                  ),
                  hr: () => <Box as="hr" className="markdown-hr" />,
                  table: ({ children }) => (
                    <div className="markdown-table-wrap">
                      <table>{children}</table>
                    </div>
                  ),
                  thead: ({ children }) => <thead>{children}</thead>,
                  tbody: ({ children }) => <tbody>{children}</tbody>,
                  tr: ({ children }) => <tr>{children}</tr>,
                  th: ({ children }) => <th>{children}</th>,
                  td: ({ children }) => <td>{children}</td>,
                  code: ({ children, className }) => {
                    const isInline = !className;
                    return isInline ? (
                      <code className="inline-code">{children}</code>
                    ) : (
                      <Box
                        as="pre"
                        className="markdown-pre"
                        p={3}
                        borderRadius="md"
                        overflow="auto"
                        mb={2.5}
                        fontSize="xs"
                      >
                        <code>{children}</code>
                      </Box>
                    );
                  },
                  h1: ({ children }) => (
                    <Text
                      fontSize="md"
                      fontWeight="600"
                      letterSpacing="-0.01em"
                      mb={2}
                      mt={3.5}
                      _first={{ mt: 0 }}
                      color="var(--heading)"
                    >
                      {children}
                    </Text>
                  ),
                  h2: ({ children }) => (
                    <Text
                      fontSize="sm"
                      fontWeight="600"
                      letterSpacing="-0.005em"
                      mb={2}
                      mt={3.5}
                      _first={{ mt: 0 }}
                      color="var(--heading)"
                    >
                      {children}
                    </Text>
                  ),
                  h3: ({ children }) => (
                    <Text
                      fontSize="xs"
                      fontWeight="600"
                      textTransform="uppercase"
                      letterSpacing="0.04em"
                      mb={1.5}
                      mt={3}
                      _first={{ mt: 0 }}
                      color="var(--muted)"
                    >
                      {children}
                    </Text>
                  ),
                  blockquote: ({ children }) => (
                    <Box className="markdown-blockquote" my={2.5}>
                      {children}
                    </Box>
                  ),
                }}
              >
                {message.content}
              </ReactMarkdown>
            </Box>
          )}
          {isStreaming && <Spinner size="xs" color="brand.500" />}
        </Flex>
      </Box>

      {/* Simulation Sandbox Context Card (when agent ran simulate_what_if) */}
      {!isUser && !isStreaming && message.simulationContext && onOpenWhatIf && (
        <Box
          mt={2.5}
          p={3}
          borderRadius="lg"
          bg="rgba(56, 189, 248, 0.08)"
          border="1px solid rgba(56, 189, 248, 0.35)"
        >
          <Flex justify="space-between" align="center" gap={2} flexWrap="wrap">
            <Box>
              <Text fontSize="11px" fontWeight="800" color="#38bdf8" letterSpacing="0.04em">
                SIMULATION MODE (READ-ONLY)
              </Text>
              <Text fontSize="xs" color="var(--text)" mt={0.5}>
                {message.simulationContext.what_if_result?.flip_direction ||
                  "Counterfactual scenario ready in sandbox"}
              </Text>
            </Box>
            <Button
              size="xs"
              bg="#38bdf8"
              color="#06121e"
              fontWeight="700"
              onClick={() =>
                onOpenWhatIf(
                  message.simulationContext!.decision_id,
                  message.simulationContext!.modified_inputs,
                  message.simulationContext!.what_if_result || null,
                )
              }
            >
              Open What-If Explorer
            </Button>
          </Flex>
        </Box>
      )}

      {/* Human-in-the-Loop Review Card */}
      {!isUser && !isStreaming && message.reviewContext && onReviewSubmitted && (
        <HumanReviewCard
          reviewContext={message.reviewContext}
          submittedReview={message.submittedReview}
          userPrompt={message.userPrompt}
          toolCalls={message.toolCalls}
          graphData={message.graphData}
          messageIndex={messageIndex}
          onDecisionClick={onDecisionClick}
          onReviewSubmitted={onReviewSubmitted}
        />
      )}

      {/* Inline graph visualization */}
      {message.graphData && message.graphData.nodes.length > 0 && (
        <Box mt={2} data-audit-inline-graph={`msg-${messageIndex}`}>
          <InlineGraph
            graphData={message.graphData}
            height="250px"
            onNodeClick={onNodeClick}
            tibOverlay={message.tibOverlay}
            showPrunedNodes={showPrunedNodes}
          />
          <Text fontSize="xs" color="fg.muted" mt={1}>
            {message.tibOverlay?.enabled && !showPrunedNodes
              ? `${message.tibOverlay.kept_node_count} kept nodes (${message.tibOverlay.pruned_node_count} pruned hidden)`
              : `${message.graphData.nodes.length} nodes, ${message.graphData.relationships.length} relationships`}
          </Text>
        </Box>
      )}
    </Box>
  );
}

const REVIEW_ACTION_META: Record<
  "approval" | "rejection" | "escalation",
  { label: string; verb: string; palette: string }
> = {
  approval: { label: "Approve", verb: "Approved", palette: "green" },
  rejection: { label: "Reject", verb: "Rejected", palette: "red" },
  escalation: { label: "Escalate", verb: "Escalated", palette: "purple" },
};

function HumanReviewCard({
  reviewContext,
  submittedReview,
  userPrompt,
  toolCalls,
  graphData,
  messageIndex,
  onDecisionClick,
  onReviewSubmitted,
}: {
  reviewContext: ReviewContext;
  submittedReview?: SubmittedReviewState;
  userPrompt?: string;
  toolCalls?: ToolCall[];
  graphData?: GraphData;
  messageIndex?: number;
  onDecisionClick: (decision: Decision) => void;
  onReviewSubmitted: (
    submitted: SubmittedReviewState,
    graphData?: GraphData,
  ) => void;
}) {
  const [selectedAction, setSelectedAction] = useState<
    "approval" | "rejection" | "escalation"
  >(reviewContext.ai_recommendation || "escalation");
  const [reviewerName, setReviewerName] = useState("");
  const [reviewerRole, setReviewerRole] = useState("Senior Risk Officer");
  const [rationale, setRationale] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [exportingPdf, setExportingPdf] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const isOverride = selectedAction !== reviewContext.ai_recommendation;
  const aiMeta =
    REVIEW_ACTION_META[reviewContext.ai_recommendation] ||
    REVIEW_ACTION_META.escalation;

  const handleDownloadAuditPdf = async () => {
    setErrorMsg(null);
    setExportingPdf(true);
    try {
      const inlineSelector =
        messageIndex !== undefined
          ? `[data-audit-inline-graph="msg-${messageIndex}"]`
          : null;
      const graphPng =
        (inlineSelector ? captureGraphCanvasPng(inlineSelector) : null) ||
        captureGraphCanvasPng(".graph-content");

      const livePayload: LiveAuditEvaluationPayload = {
        user_prompt: userPrompt,
        ai_recommendation: reviewContext.ai_recommendation,
        category: reviewContext.category,
        confidence_score: reviewContext.confidence_score,
        risk_factors: reviewContext.risk_factors,
        reasoning: reviewContext.reasoning,
        reasoning_summary: reviewContext.reasoning_summary,
        plain_summary: reviewContext.plain_summary,
        customer_id: reviewContext.customer_id,
        customer_name: reviewContext.customer_name,
        account_id: reviewContext.account_id,
        transaction_id: reviewContext.transaction_id,
        policy_ids: reviewContext.policy_ids,
        precedent_ids: reviewContext.precedent_ids,
        tool_calls: (toolCalls || []).map((tc) => ({
          name: tc.name,
          input: tc.input,
          output: tc.output,
        })),
        graph_data: graphData || null,
      };

      const res = submittedReview?.decisionId
        ? await exportDecisionAuditPdf(
            submittedReview.decisionId,
            graphPng,
            livePayload,
          )
        : await exportLiveAuditPdf(livePayload, graphPng);
      savePdfBlob(res.blob, res.filename);
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Failed to download Audit Dossier PDF.",
      );
    } finally {
      setExportingPdf(false);
    }
  };

  if (submittedReview) {
    const humanMeta =
      REVIEW_ACTION_META[
        (submittedReview.decision.human_decision as
          | "approval"
          | "rejection"
          | "escalation") || "approval"
      ] || REVIEW_ACTION_META.approval;

    return (
      <Box className="human-review-card human-review-card--submitted" mt={2.5}>
        <Flex justify="space-between" align="center" gap={2} flexWrap="wrap" mb={2}>
          <HStack gap={1.5} flexWrap="wrap">
            <Badge colorPalette={humanMeta.palette} variant="solid" size="sm">
              Human Decision: {humanMeta.verb}
            </Badge>
            {submittedReview.isOverride ? (
              <Badge colorPalette="orange" variant="solid" size="sm">
                Human Override
              </Badge>
            ) : (
              <Badge colorPalette="teal" variant="subtle" size="sm">
                Confirmed AI
              </Badge>
            )}
          </HStack>
          <HStack gap={1.5}>
            <Button
              size="xs"
              variant="outline"
              borderColor="rgba(196, 242, 107, 0.5)"
              color="var(--lime)"
              bg="rgba(196, 242, 107, 0.08)"
              loading={exportingPdf}
              loadingText="PDF..."
              onClick={() => void handleDownloadAuditPdf()}
            >
              <LuFileText />
              Download Audit PDF
            </Button>
            <Button
              size="xs"
              variant="ghost"
              onClick={() => onDecisionClick(submittedReview.decision)}
            >
              Inspect trace →
            </Button>
          </HStack>
        </Flex>
        <Text fontSize="xs" color="var(--muted)" mb={1}>
          Reviewed by{" "}
          <Text as="span" fontWeight="600" color="var(--heading)">
            {submittedReview.decision.reviewed_by}
          </Text>
          {submittedReview.decision.reviewer_role
            ? ` (${submittedReview.decision.reviewer_role})`
            : ""}{" "}
          · Indexed into graph & vector search
        </Text>
        {submittedReview.decision.review_rationale && (
          <Text fontSize="xs" color="var(--text)" mt={1}>
            “{submittedReview.decision.review_rationale}”
          </Text>
        )}
      </Box>
    );
  }

  const handleSubmit = async () => {
    if (!reviewerName.trim()) {
      setErrorMsg("Please enter your name.");
      return;
    }
    if (!rationale.trim()) {
      setErrorMsg(
        isOverride
          ? "Please explain why you are overriding the AI recommendation."
          : "Please enter a brief review rationale.",
      );
      return;
    }
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const res = await submitHumanReview({
        ai_recommendation: reviewContext.ai_recommendation,
        human_decision: selectedAction,
        category: reviewContext.category,
        reasoning: reviewContext.reasoning,
        reasoning_summary: reviewContext.reasoning_summary,
        reviewed_by: reviewerName.trim(),
        reviewer_role: reviewerRole.trim() || "Analyst",
        review_rationale: rationale.trim(),
        customer_id: reviewContext.customer_id,
        account_id: reviewContext.account_id,
        transaction_id: reviewContext.transaction_id,
        policy_ids: reviewContext.policy_ids,
        precedent_ids: reviewContext.precedent_ids,
        risk_factors: reviewContext.risk_factors,
        confidence_score: reviewContext.confidence_score,
      });
      onReviewSubmitted(
        {
          decisionId: res.decision_id,
          decision: res.decision,
          isOverride: res.is_human_override,
        },
        res.graph_data,
      );
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to submit human review.",
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Box
      className={`human-review-card${isOverride ? " human-review-card--override" : ""}`}
      mt={2.5}
    >
      <Flex justify="space-between" align="center" gap={2} flexWrap="wrap" mb={2.5}>
        <HStack gap={2} flexWrap="wrap">
          <Text fontSize="xs" fontWeight="600" color="var(--heading)">
            Human Review
          </Text>
          <Badge colorPalette={aiMeta.palette} variant="subtle" size="sm">
            AI Recommends: {aiMeta.label}
          </Badge>
        </HStack>
        {isOverride && (
          <Badge colorPalette="orange" variant="solid" size="sm">
            Human Override
          </Badge>
        )}
      </Flex>

      {(reviewContext.plain_summary || reviewContext.reasoning_summary) && (
        <Box className="chat-simple-summary" mb={2.5}>
          <Text fontSize="2xs" fontWeight="600" textTransform="uppercase" letterSpacing="0.05em" color="var(--blue)" mb={1}>
            In Simple Words
          </Text>
          <Text fontSize="xs" color="var(--text)" lineHeight="1.55">
            {reviewContext.plain_summary || reviewContext.reasoning_summary}
          </Text>
        </Box>
      )}

      <HStack gap={2} mb={2.5} flexWrap="wrap">
        {(["approval", "rejection", "escalation"] as const).map((action) => {
          const meta = REVIEW_ACTION_META[action];
          const active = selectedAction === action;
          return (
            <Button
              key={action}
              size="xs"
              variant={active ? "solid" : "outline"}
              colorPalette={meta.palette}
              onClick={() => setSelectedAction(action)}
              aria-pressed={active}
            >
              {meta.label}
            </Button>
          );
        })}
      </HStack>

      {isOverride && (
        <Box className="human-override-banner" mb={2.5}>
          <Text fontSize="xs">
            Override detected: your selection ({REVIEW_ACTION_META[selectedAction].label}) differs from the AI recommendation ({aiMeta.label}). This rationale will be stored in the graph as a precedent.
          </Text>
        </Box>
      )}

      <Flex gap={2} mb={2} direction={{ base: "column", sm: "row" }}>
        <Input
          size="xs"
          placeholder="Reviewer name (e.g. Priya Sharma)"
          value={reviewerName}
          onChange={(e) => setReviewerName(e.target.value)}
          bg="var(--field-bg)"
          borderColor="var(--border)"
          color="var(--text)"
        />
        <Input
          size="xs"
          placeholder="Role (e.g. Senior Credit Officer)"
          value={reviewerRole}
          onChange={(e) => setReviewerRole(e.target.value)}
          bg="var(--field-bg)"
          borderColor="var(--border)"
          color="var(--text)"
        />
      </Flex>

      <Textarea
        size="xs"
        rows={2}
        placeholder={
          isOverride
            ? "Why are you overriding the AI recommendation?"
            : "Review rationale and decision notes..."
        }
        value={rationale}
        onChange={(e) => setRationale(e.target.value)}
        mb={2}
      />

      {errorMsg && (
        <Text fontSize="xs" color="red.400" mb={2}>
          {errorMsg}
        </Text>
      )}

      <Flex justify="space-between" align="center" gap={2} flexWrap="wrap">
        <Button
          size="xs"
          variant="outline"
          borderColor="rgba(196, 242, 107, 0.5)"
          color="var(--lime)"
          bg="rgba(196, 242, 107, 0.08)"
          _hover={{ bg: "rgba(196, 242, 107, 0.16)" }}
          loading={exportingPdf}
          loadingText="Generating PDF..."
          onClick={() => void handleDownloadAuditPdf()}
        >
          <LuFileText />
          Download Audit PDF
        </Button>
        <Button
          size="xs"
          colorPalette={isOverride ? "orange" : "brand"}
          onClick={handleSubmit}
          loading={submitting}
          loadingText="Saving..."
        >
          {isOverride ? "Record Override Decision" : "Submit Human Review"}
        </Button>
      </Flex>
    </Box>
  );
}

// Suggestion chip component
function SuggestionChip({
  text,
  onClick,
}: {
  text: string;
  onClick: () => void;
}) {
  return (
    <Text
      fontSize="sm"
      color="brand.300"
      cursor="pointer"
      _hover={{ color: "brand.200", textDecoration: "underline" }}
      onClick={onClick}
    >
      → {text}
    </Text>
  );
}

// Send icon component
function SendIcon() {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <line x1="22" y1="2" x2="11" y2="13" />
      <polygon points="22 2 15 22 11 13 2 9 22 2" />
    </svg>
  );
}
