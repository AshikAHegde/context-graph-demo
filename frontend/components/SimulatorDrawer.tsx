"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Badge,
  Box,
  Button,
  CloseButton,
  Drawer,
  Heading,
  HStack,
  Portal,
  Separator,
  Spinner,
  Text,
  VStack,
} from "@chakra-ui/react";
import {
  LuArrowRight,
  LuCheck,
  LuChevronDown,
  LuChevronRight,
  LuCircleCheck,
  LuCircleX,
  LuFlaskConical,
  LuLightbulb,
  LuRotateCcw,
  LuShieldCheck,
  LuSlidersHorizontal,
  LuSparkles,
  LuTriangleAlert,
} from "react-icons/lu";
import {
  explainPolicyBacktest,
  findTippingPoint,
  getCaseSimulationContext,
  getSimulationPolicies,
  listDecisions,
  runCaseWhatIf,
  runPolicyBacktest,
  type BacktestFlippedCase,
  type CaseSimulationContext,
  type CaseWhatIfInputs,
  type CaseWhatIfResponse,
  type Decision,
  type GraphData,
  type PolicyBacktestResponse,
  type PolicyParameters,
  type SimulationOverlay,
  type SimulationPolicy,
  type TippingPointOption,
  type TippingPointResponse,
} from "@/lib/api";

interface SimulatorDrawerProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialMode?: "case" | "policy";
  initialDecisionId?: string | null;
  initialCaseInputs?: CaseWhatIfInputs | null;
  initialWhatIfResult?: CaseWhatIfResponse | null;
  onApplySimulationToGraph: (
    graphData: GraphData | null,
    overlay: SimulationOverlay | null,
  ) => void;
  onClearSimulationOverlay: () => void;
  onFocusNode?: (nodeId: string) => void;
  activeOverlay: SimulationOverlay | null;
}

const VERDICT_META: Record<
  string,
  { label: string; bg: string; border: string; text: string }
> = {
  APPROVED: {
    label: "Approved",
    bg: "rgba(34, 197, 94, 0.14)",
    border: "rgba(34, 197, 94, 0.45)",
    text: "#4ade80",
  },
  ESCALATED: {
    label: "Needs Review",
    bg: "rgba(245, 158, 11, 0.14)",
    border: "rgba(245, 158, 11, 0.45)",
    text: "#fbbf24",
  },
  REJECTED: {
    label: "Denied",
    bg: "rgba(239, 68, 68, 0.14)",
    border: "rgba(239, 68, 68, 0.45)",
    text: "#f87171",
  },
};

const FRIENDLY_FLAG_NAMES: Record<string, string> = {
  high_amount: "Unusually large amount",
  velocity_trigger: "Many rapid transfers",
  new_account: "Brand-new account",
  unusual_pattern: "Unusual activity pattern",
  high_risk_country: "High-risk location",
  new_device: "New / unrecognized device",
  round_amount: "Exact round-dollar amount",
  after_hours: "Late-night / after-hours activity",
};

const QUICK_RISK_FLAGS = [
  "high_amount",
  "velocity_trigger",
  "new_account",
  "unusual_pattern",
  "high_risk_country",
  "new_device",
];

function friendlyVerdictLabel(raw?: string): string {
  const key = (raw || "ESCALATED").toUpperCase();
  if (key === "APPROVAL" || key === "APPROVED" || key === "EXCEPTION") return "Approved";
  if (key === "REJECTION" || key === "REJECTED" || key === "DENIED") return "Denied";
  return "Needs Review";
}

function friendlyFlagLabel(flag: string): string {
  return (
    FRIENDLY_FLAG_NAMES[flag.toLowerCase()] ||
    flag.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())
  );
}

function friendlyCategory(cat?: string): string {
  if (!cat) return "General";
  return cat.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function riskMeterInfo(score: number): {
  label: string;
  pct: number;
  color: string;
} {
  const pct = Math.round(Math.max(0, Math.min(1, score)) * 100);
  if (pct <= 35) return { label: `Low Risk (${pct}%)`, pct, color: "#4ade80" };
  if (pct <= 64) return { label: `Medium Risk (${pct}%)`, pct, color: "#fbbf24" };
  return { label: `High Risk (${pct}%)`, pct, color: "#f87171" };
}

function VerdictBadge({ verdict }: { verdict: string }) {
  const key = (verdict || "ESCALATED").toUpperCase();
  const s = VERDICT_META[key] || VERDICT_META.ESCALATED;
  return (
    <Box
      px={3}
      py={1}
      borderRadius="full"
      bg={s.bg}
      border="1px solid"
      borderColor={s.border}
      color={s.text}
      fontSize="xs"
      fontWeight="800"
      display="inline-flex"
      alignItems="center"
      gap={1.5}
    >
      {key === "APPROVED" ? (
        <LuCircleCheck size={13} />
      ) : key === "REJECTED" ? (
        <LuCircleX size={13} />
      ) : (
        <LuTriangleAlert size={13} />
      )}
      {s.label}
    </Box>
  );
}

export function SimulatorDrawer({
  open,
  onOpenChange,
  initialMode = "case",
  initialDecisionId,
  initialCaseInputs,
  initialWhatIfResult,
  onApplySimulationToGraph,
  onClearSimulationOverlay,
  onFocusNode,
  activeOverlay,
}: SimulatorDrawerProps) {
  const [activeTab, setActiveTab] = useState<"case" | "policy">(initialMode);

  // ============================================
  // MODE 1: TEST ONE DECISION
  // ============================================
  const [decisionList, setDecisionList] = useState<Decision[]>([]);
  const [selectedDecisionId, setSelectedDecisionId] = useState<string>("");
  const [caseContext, setCaseContext] = useState<CaseSimulationContext | null>(null);
  const [caseInputs, setCaseInputs] = useState<CaseWhatIfInputs | null>(null);
  const [whatIfResult, setWhatIfResult] = useState<CaseWhatIfResponse | null>(null);
  const [tippingResult, setTippingResult] = useState<TippingPointResponse | null>(null);
  const [caseLoading, setCaseLoading] = useState(false);
  const [simRunning, setSimRunning] = useState(false);
  const [tippingRunning, setTippingRunning] = useState(false);
  const [showTechnicalDetails, setShowTechnicalDetails] = useState(false);
  const [aiExplainingCase, setAiExplainingCase] = useState(false);
  const [caseError, setCaseError] = useState<string | null>(null);
  const skipNextAutoRunRef = useRef(true);

  // ============================================
  // MODE 2: TEST A COMPANY RULE
  // ============================================
  const [policies, setPolicies] = useState<SimulationPolicy[]>([]);
  const [selectedPolicyId, setSelectedPolicyId] = useState<string>("");
  const [policyParams, setPolicyParams] = useState<PolicyParameters | null>(null);
  const [backtestResult, setBacktestResult] = useState<PolicyBacktestResponse | null>(null);
  const [backtestRunning, setBacktestRunning] = useState(false);
  const [policiesLoading, setPoliciesLoading] = useState(false);
  const [flipFilter, setFlipFilter] = useState<
    "all" | "approved_to_rejected" | "rejected_to_approved"
  >("all");
  const [selectedFlippedCase, setSelectedFlippedCase] = useState<BacktestFlippedCase | null>(
    null,
  );
  const [aiBacktestSummary, setAiBacktestSummary] = useState<string | null>(null);
  const [aiCaseExplanation, setAiCaseExplanation] = useState<string | null>(null);
  const [explainingAi, setExplainingAi] = useState(false);
  const [policyError, setPolicyError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setActiveTab(initialMode);
  }, [open, initialMode]);

  useEffect(() => {
    if (!open) return;
    if (decisionList.length === 0) {
      listDecisions(undefined, undefined, 60)
        .then((items) => {
          setDecisionList(items);
          if (!selectedDecisionId && !initialDecisionId && items.length > 0) {
            const preferred =
              items.find(
                (d) =>
                  d.decision_type === "rejection" ||
                  d.decision_type === "escalation",
              ) || items[0];
            setSelectedDecisionId(preferred.id);
          }
        })
        .catch((err) =>
          console.error("Failed loading decisions for simulator:", err),
        );
    }

    if (policies.length === 0) {
      setPoliciesLoading(true);
      getSimulationPolicies()
        .then((items) => {
          setPolicies(items);
          if (items.length > 0 && !selectedPolicyId) {
            const preferred =
              items.find((p) => p.name.toLowerCase().includes("high-value")) ||
              items.find((p) => p.baseline_parameters?.monetary_threshold) ||
              items[0];
            setSelectedPolicyId(preferred.id);
            setPolicyParams({ ...preferred.baseline_parameters });
          }
        })
        .catch((err) =>
          console.error("Failed loading policies for simulator:", err),
        )
        .finally(() => setPoliciesLoading(false));
    }
  }, [
    open,
    decisionList.length,
    policies.length,
    selectedDecisionId,
    initialDecisionId,
    selectedPolicyId,
  ]);

  const loadCaseContext = useCallback(
    async (
      decisionId: string,
      overrideInputs?: CaseWhatIfInputs | null,
      presetResult?: CaseWhatIfResponse | null,
    ) => {
      if (!decisionId) return;
      setCaseLoading(true);
      setCaseError(null);
      setTippingResult(null);
      skipNextAutoRunRef.current = true;
      try {
        const ctx = await getCaseSimulationContext(decisionId);
        setCaseContext(ctx);
        const startInputs = overrideInputs
          ? { ...overrideInputs }
          : { ...ctx.baseline_inputs };
        setCaseInputs(startInputs);
        if (presetResult && presetResult.decision_id === decisionId) {
          setWhatIfResult(presetResult);
          onApplySimulationToGraph(
            presetResult.graph_data || ctx.graph_data || null,
            presetResult.overlay,
          );
        } else {
          const initialEval = await runCaseWhatIf({
            decision_id: decisionId,
            modified_inputs: startInputs,
            use_ai_reasoning: false,
          });
          setWhatIfResult(initialEval);
          onApplySimulationToGraph(
            initialEval.graph_data || ctx.graph_data || null,
            initialEval.overlay,
          );
        }
      } catch (err: unknown) {
        const msg =
          err instanceof Error ? err.message : "Could not load this decision";
        setCaseError(msg);
      } finally {
        setCaseLoading(false);
      }
    },
    [onApplySimulationToGraph],
  );

  useEffect(() => {
    if (!open || !initialDecisionId) return;
    setSelectedDecisionId(initialDecisionId);
    void loadCaseContext(
      initialDecisionId,
      initialCaseInputs || null,
      initialWhatIfResult || null,
    );
  }, [open, initialDecisionId, initialCaseInputs, initialWhatIfResult, loadCaseContext]);

  useEffect(() => {
    if (!open || activeTab !== "case" || !selectedDecisionId) return;
    if (caseContext?.decision_id === selectedDecisionId) return;
    void loadCaseContext(selectedDecisionId);
  }, [open, activeTab, selectedDecisionId, caseContext?.decision_id, loadCaseContext]);

  const executeWhatIf = useCallback(
    async (inputsToTest: CaseWhatIfInputs, withAi = false) => {
      if (!selectedDecisionId) return;
      if (withAi) setAiExplainingCase(true);
      else setSimRunning(true);
      setCaseError(null);
      try {
        const res = await runCaseWhatIf({
          decision_id: selectedDecisionId,
          modified_inputs: inputsToTest,
          use_ai_reasoning: withAi,
        });
        setWhatIfResult(res);
        onApplySimulationToGraph(
          res.graph_data || caseContext?.graph_data || null,
          res.overlay,
        );
      } catch (err: unknown) {
        setCaseError(err instanceof Error ? err.message : "Simulation failed");
      } finally {
        setSimRunning(false);
        setAiExplainingCase(false);
      }
    },
    [selectedDecisionId, onApplySimulationToGraph, caseContext?.graph_data],
  );

  // Live auto-simulation when user tweaks sliders/toggles (debounced 180ms)
  useEffect(() => {
    if (!open || activeTab !== "case" || !caseInputs || !selectedDecisionId) return;
    if (skipNextAutoRunRef.current) {
      skipNextAutoRunRef.current = false;
      return;
    }
    const timer = window.setTimeout(() => {
      void executeWhatIf(caseInputs, false);
    }, 180);
    return () => window.clearTimeout(timer);
  }, [open, activeTab, caseInputs, selectedDecisionId, executeWhatIf]);

  const handleFindTippingPoint = async () => {
    if (!selectedDecisionId) return;
    setTippingRunning(true);
    setCaseError(null);
    try {
      const res = await findTippingPoint({
        decision_id: selectedDecisionId,
        current_inputs: caseInputs || undefined,
      });
      setTippingResult(res);
    } catch (err: unknown) {
      setCaseError(
        err instanceof Error ? err.message : "Could not find approval steps",
      );
    } finally {
      setTippingRunning(false);
    }
  };

  const handleApplyTippingOption = (opt: TippingPointOption) => {
    skipNextAutoRunRef.current = true;
    const next = { ...opt.modified_inputs };
    setCaseInputs(next);
    void executeWhatIf(next, false);
  };

  const handleResetCase = () => {
    if (!caseContext) return;
    skipNextAutoRunRef.current = true;
    const base = { ...caseContext.baseline_inputs };
    setCaseInputs(base);
    setTippingResult(null);
    void executeWhatIf(base, false);
  };

  const selectedPolicy = useMemo(
    () => policies.find((p) => p.id === selectedPolicyId) || null,
    [policies, selectedPolicyId],
  );

  const handleSelectPolicy = (pid: string) => {
    setSelectedPolicyId(pid);
    const found = policies.find((p) => p.id === pid);
    if (found) {
      setPolicyParams({ ...found.baseline_parameters });
      setBacktestResult(null);
      setSelectedFlippedCase(null);
      setAiBacktestSummary(null);
      setAiCaseExplanation(null);
    }
  };

  const handleRunBacktest = async (paramsOverride?: PolicyParameters) => {
    const pToUse = paramsOverride || policyParams;
    if (!selectedPolicyId || !pToUse) return;
    setBacktestRunning(true);
    setPolicyError(null);
    setSelectedFlippedCase(null);
    setAiBacktestSummary(null);
    setAiCaseExplanation(null);
    try {
      const res = await runPolicyBacktest({
        policy_id: selectedPolicyId,
        modified_parameters: pToUse,
        limit: 200,
      });
      setBacktestResult(res);
      onApplySimulationToGraph(res.graph_data, res.overlay);
    } catch (err: unknown) {
      setPolicyError(
        err instanceof Error ? err.message : "Rule check failed",
      );
    } finally {
      setBacktestRunning(false);
    }
  };

  const handleExplainBacktest = async (singleCase?: BacktestFlippedCase) => {
    if (!backtestResult) return;
    setExplainingAi(true);
    try {
      const res = await explainPolicyBacktest({
        policy_id: backtestResult.policy.id,
        policy_name: backtestResult.policy.name,
        baseline_parameters: backtestResult.baseline_parameters,
        modified_parameters: backtestResult.modified_parameters,
        impact_summary: backtestResult.impact_summary,
        tradeoff_metrics: backtestResult.tradeoff_metrics,
        selected_case: singleCase,
      });
      if (singleCase) {
        setAiCaseExplanation(res.explanation);
      } else {
        setAiBacktestSummary(res.explanation);
      }
    } catch (err) {
      console.error("Failed to explain policy backtest:", err);
    } finally {
      setExplainingAi(false);
    }
  };

  const filteredFlippedCases = useMemo(() => {
    const items = backtestResult?.flipped_cases || [];
    if (flipFilter === "all") return items;
    return items.filter((c) => c.flip_type === flipFilter);
  }, [backtestResult, flipFilter]);

  const maxSliderAmount = useMemo(() => {
    const base = caseContext?.baseline_inputs.requested_amount || 100000;
    const polLimit =
      caseContext?.primary_policy.parameters.monetary_threshold || 250000;
    return Math.max(500000, Math.round(Math.max(base, polLimit) * 2.5));
  }, [caseContext]);

  const currentRiskInfo = useMemo(
    () => riskMeterInfo(caseInputs?.customer_risk_score ?? 0.25),
    [caseInputs?.customer_risk_score],
  );

  return (
    <Drawer.Root
      open={open}
      onOpenChange={(e) => onOpenChange(e.open)}
      placement="end"
      size="xl"
    >
      <Portal>
        <Drawer.Backdrop bg="blackAlpha.700" backdropFilter="blur(4px)" />
        <Drawer.Positioner>
          <Drawer.Content
            bg="var(--surface)"
            color="var(--text)"
            borderLeft="1px solid"
            borderColor="var(--border)"
            maxW="820px"
            w="100%"
          >
            {/* Friendly Read-Only Reassurance Bar */}
            <Box
              px={5}
              py={2.5}
              bg="rgba(56, 189, 248, 0.12)"
              borderBottom="1px solid rgba(56, 189, 248, 0.28)"
              display="flex"
              alignItems="center"
              justifyContent="space-between"
              gap={3}
              flexWrap="wrap"
            >
              <HStack gap={2}>
                <LuShieldCheck size={16} color="#38bdf8" />
                <Text fontSize="xs" fontWeight="800" color="#38bdf8">
                  SAFE TEST MODE (READ-ONLY)
                </Text>
                <Text fontSize="xs" color="var(--text)">
                  Try any scenario freely — nothing real is changed or saved.
                </Text>
              </HStack>
              {activeOverlay && (
                <Button
                  size="xs"
                  variant="outline"
                  borderColor="rgba(56, 189, 248, 0.45)"
                  color="#38bdf8"
                  onClick={onClearSimulationOverlay}
                >
                  Reset Map View
                </Button>
              )}
            </Box>

            <Drawer.Header
              borderBottom="1px solid"
              borderColor="var(--border)"
              py={3.5}
              px={5}
            >
              <HStack justify="space-between" align="center" w="100%" gap={3} flexWrap="wrap">
                <VStack align="start" gap={0.5}>
                  <Heading size="md" color="var(--heading)">
                    What-If Explorer
                  </Heading>
                  <Text fontSize="xs" color="var(--muted)">
                    See what would change a decision or what happens if we adjust a company rule.
                  </Text>
                </VStack>

                <HStack gap={2}>
                  <HStack
                    bg="var(--field-bg)"
                    p="3px"
                    borderRadius="lg"
                    border="1px solid"
                    borderColor="var(--border)"
                  >
                    <Button
                      size="xs"
                      variant={activeTab === "case" ? "solid" : "ghost"}
                      bg={
                        activeTab === "case"
                          ? "rgba(56, 189, 248, 0.22)"
                          : "transparent"
                      }
                      color={activeTab === "case" ? "#38bdf8" : "var(--muted)"}
                      onClick={() => setActiveTab("case")}
                    >
                      <LuSlidersHorizontal size={13} />
                      1. Test One Decision
                    </Button>
                    <Button
                      size="xs"
                      variant={activeTab === "policy" ? "solid" : "ghost"}
                      bg={
                        activeTab === "policy"
                          ? "rgba(196, 242, 107, 0.22)"
                          : "transparent"
                      }
                      color={
                        activeTab === "policy" ? "var(--lime)" : "var(--muted)"
                      }
                      onClick={() => setActiveTab("policy")}
                    >
                      <LuFlaskConical size={13} />
                      2. Test a Company Rule
                    </Button>
                  </HStack>
                  <Drawer.CloseTrigger asChild>
                    <CloseButton size="sm" color="var(--muted)" />
                  </Drawer.CloseTrigger>
                </HStack>
              </HStack>
            </Drawer.Header>

            <Drawer.Body p={5} overflowY="auto">
              {/* ============================================ */}
              {/* TAB 1: TEST ONE DECISION */}
              {/* ============================================ */}
              {activeTab === "case" && (
                <VStack align="stretch" gap={4}>
                  {/* Step 1: Pick a Decision */}
                  <Box
                    p={3.5}
                    borderRadius="lg"
                    bg="var(--surface-raised)"
                    border="1px solid"
                    borderColor="var(--border)"
                  >
                    <HStack justify="space-between" mb={2} flexWrap="wrap" gap={2}>
                      <Text fontSize="xs" fontWeight="700" color="var(--heading)">
                        Step 1 · Choose a customer decision to test
                      </Text>
                      {caseContext && (
                        <Badge size="sm" variant="subtle" colorPalette="purple">
                          {friendlyCategory(caseContext.category)} ·{" "}
                          {caseContext.primary_policy.name}
                        </Badge>
                      )}
                    </HStack>
                    <select
                      value={selectedDecisionId}
                      onChange={(e) => setSelectedDecisionId(e.target.value)}
                      style={{
                        width: "100%",
                        padding: "9px 10px",
                        borderRadius: "8px",
                        background: "var(--field-bg)",
                        color: "var(--text)",
                        border: "1px solid var(--control-border)",
                        fontSize: "13px",
                      }}
                    >
                      {decisionList.map((d) => {
                        const dt = friendlyVerdictLabel(d.decision_type);
                        const cat = friendlyCategory(d.category);
                        const dateStr = (d.decision_timestamp || d.timestamp || "")
                          .slice(0, 10);
                        return (
                          <option key={d.id} value={d.id}>
                            {dt} · {cat}
                            {dateStr ? ` (${dateStr})` : ""} —{" "}
                            {(d.reasoning || "Customer case").slice(0, 60)}...
                          </option>
                        );
                      })}
                    </select>

                    {caseContext && (
                      <HStack justify="space-between" mt={2.5} flexWrap="wrap" gap={2}>
                        <Text fontSize="xs" color="var(--muted)">
                          Person / Account:{" "}
                          <strong style={{ color: "var(--text)" }}>
                            {caseContext.entity_names.length > 0
                              ? caseContext.entity_names.join(", ")
                              : "Customer on file"}
                          </strong>
                        </Text>
                        {caseContext.primary_policy.parameters.monetary_threshold ? (
                          <Text fontSize="xs" color="var(--muted)">
                            Standard company limit:{" "}
                            <strong style={{ color: "var(--text)" }}>
                              ₹
                              {caseContext.primary_policy.parameters.monetary_threshold.toLocaleString(
                                "en-IN",
                              )}
                            </strong>
                          </Text>
                        ) : null}
                      </HStack>
                    )}
                  </Box>

                  {caseError && (
                    <Box
                      p={3}
                      borderRadius="md"
                      bg="rgba(239, 68, 68, 0.12)"
                      border="1px solid rgba(239, 68, 68, 0.4)"
                      color="#f87171"
                      fontSize="xs"
                    >
                      {caseError}
                    </Box>
                  )}

                  {caseLoading || !caseInputs ? (
                    <HStack justify="center" py={10}>
                      <Spinner size="sm" color="#38bdf8" />
                      <Text fontSize="sm" color="var(--muted)">
                        Loading decision story...
                      </Text>
                    </HStack>
                  ) : (
                    <>
                      {/* Live Answer Box (Updates Automatically!) */}
                      {whatIfResult && (
                        <Box
                          p={4}
                          borderRadius="lg"
                          bg="var(--surface-raised)"
                          border="2px solid"
                          borderColor={
                            whatIfResult.verdict_flipped
                              ? whatIfResult.simulated.verdict === "APPROVED"
                                ? "rgba(34, 197, 94, 0.55)"
                                : "rgba(239, 68, 68, 0.55)"
                              : "var(--border)"
                          }
                        >
                          <HStack justify="space-between" mb={3} flexWrap="wrap" gap={2}>
                            <HStack gap={2}>
                              <Text fontSize="xs" fontWeight="700" color="var(--heading)">
                                Live Answer
                              </Text>
                              {simRunning && <Spinner size="xs" color="#38bdf8" />}
                              {whatIfResult.verdict_flipped && (
                                <Badge
                                  colorPalette={
                                    whatIfResult.simulated.verdict === "APPROVED"
                                      ? "green"
                                      : "red"
                                  }
                                  size="sm"
                                >
                                  Decision Changed!
                                </Badge>
                              )}
                            </HStack>

                            {whatIfResult.simulated.verdict !== "APPROVED" && (
                              <Button
                                size="xs"
                                bg="var(--lime)"
                                color="#0b1206"
                                fontWeight="700"
                                loading={tippingRunning}
                                loadingText="Checking..."
                                onClick={handleFindTippingPoint}
                              >
                                <LuLightbulb size={13} />
                                Show Me How This Gets Approved
                              </Button>
                            )}
                          </HStack>

                          <HStack
                            align="stretch"
                            gap={3}
                            flexDir={{ base: "column", md: "row" }}
                          >
                            <Box
                              flex={1}
                              p={3}
                              borderRadius="md"
                              bg="var(--field-bg)"
                              border="1px solid"
                              borderColor="var(--border)"
                            >
                              <Text fontSize="11px" color="var(--muted)" mb={1.5}>
                                REAL DECISION IN SYSTEM
                              </Text>
                              <VerdictBadge verdict={whatIfResult.original.verdict} />
                            </Box>

                            <Box
                              display="flex"
                              alignItems="center"
                              justifyContent="center"
                              px={1}
                            >
                              <LuArrowRight size={20} color="#38bdf8" />
                            </Box>

                            <Box
                              flex={1}
                              p={3}
                              borderRadius="md"
                              bg="var(--field-bg)"
                              border="1px solid"
                              borderColor={
                                whatIfResult.verdict_flipped
                                  ? "rgba(56, 189, 248, 0.55)"
                                  : "var(--border)"
                              }
                            >
                              <Text fontSize="11px" color="#38bdf8" mb={1.5}>
                                WHAT WOULD HAPPEN NOW
                              </Text>
                              <VerdictBadge verdict={whatIfResult.simulated.verdict} />
                            </Box>
                          </HStack>

                          {/* Simple Words Summary */}
                          <Box
                            mt={3}
                            p={3}
                            borderRadius="md"
                            bg="rgba(56, 189, 248, 0.08)"
                            border="1px solid rgba(56, 189, 248, 0.22)"
                          >
                            <HStack justify="space-between" mb={1} flexWrap="wrap" gap={2}>
                              <Text fontSize="xs" fontWeight="700" color="#38bdf8">
                                In Simple Words
                              </Text>
                              <Button
                                size="2xs"
                                variant="ghost"
                                color="var(--lime)"
                                loading={aiExplainingCase}
                                loadingText="Writing..."
                                onClick={() => void executeWhatIf(caseInputs, true)}
                              >
                                <LuSparkles size={11} />
                                Ask AI to Explain More
                              </Button>
                            </HStack>
                            <Text fontSize="xs" color="var(--text)" lineHeight="1.6">
                              {whatIfResult.plain_language_summary}
                            </Text>
                            {whatIfResult.ai_narrative && (
                              <Text
                                fontSize="xs"
                                color="var(--lime)"
                                mt={2}
                                pt={2}
                                borderTop="1px solid var(--border)"
                                lineHeight="1.55"
                              >
                                AI Explanation: {whatIfResult.ai_narrative}
                              </Text>
                            )}
                          </Box>
                        </Box>
                      )}

                      {/* Guided "How This Gets Approved" Recipes */}
                      {tippingResult && (
                        <Box
                          p={4}
                          borderRadius="lg"
                          bg="rgba(196, 242, 107, 0.07)"
                          border="1px solid rgba(196, 242, 107, 0.4)"
                        >
                          <HStack gap={2} mb={1.5}>
                            <LuLightbulb size={16} color="#c4f26b" />
                            <Text fontSize="xs" fontWeight="800" color="var(--lime)">
                              Easiest Ways to Get This Approved
                            </Text>
                          </HStack>
                          <Text fontSize="xs" color="var(--muted)" mb={3}>
                            {tippingResult.message} Click any option below to test it right away:
                          </Text>
                          <VStack align="stretch" gap={2}>
                            {tippingResult.tipping_points.map((opt) => (
                              <HStack
                                key={opt.id}
                                justify="space-between"
                                p={3}
                                borderRadius="md"
                                bg="var(--field-bg)"
                                border="1px solid"
                                borderColor="var(--border)"
                                gap={3}
                              >
                                <Box>
                                  <Text fontSize="xs" fontWeight="700" color="var(--text)">
                                    {opt.title}
                                  </Text>
                                  <Text fontSize="11px" color="var(--muted)" mt={0.5}>
                                    {opt.description}
                                  </Text>
                                </Box>
                                <Button
                                  size="xs"
                                  bg="var(--lime)"
                                  color="#0b1206"
                                  fontWeight="700"
                                  flexShrink={0}
                                  onClick={() => handleApplyTippingOption(opt)}
                                >
                                  Try This
                                </Button>
                              </HStack>
                            ))}
                          </VStack>
                        </Box>
                      )}

                      {/* Step 2: Plain-Language Controls (Updates Live!) */}
                      <Box
                        p={4}
                        borderRadius="lg"
                        bg="var(--surface-raised)"
                        border="1px solid"
                        borderColor="var(--border)"
                      >
                        <HStack justify="space-between" mb={2} flexWrap="wrap" gap={2}>
                          <VStack align="start" gap={0}>
                            <Text fontSize="xs" fontWeight="700" color="var(--heading)">
                              Step 2 · Change any detail to test &ldquo;What if...&rdquo;
                            </Text>
                            <Text fontSize="11px" color="var(--muted)">
                              Results above update automatically as you move anything here.
                            </Text>
                          </VStack>
                          <Button
                            size="xs"
                            variant="outline"
                            borderColor="var(--control-border)"
                            color="var(--muted)"
                            onClick={handleResetCase}
                          >
                            <LuRotateCcw size={12} />
                            Start Over
                          </Button>
                        </HStack>

                        {/* 1-Click Everyday Examples */}
                        <HStack gap={1.5} mb={4} pt={1} flexWrap="wrap">
                          <Text fontSize="11px" color="var(--muted)" mr={1}>
                            Quick examples:
                          </Text>
                          <Button
                            size="2xs"
                            variant="outline"
                            borderColor="rgba(56, 189, 248, 0.4)"
                            color="#38bdf8"
                            onClick={() =>
                              setCaseInputs({
                                ...caseInputs,
                                requested_amount: Math.round(
                                  (caseContext?.baseline_inputs.requested_amount || 100000) * 0.5,
                                ),
                              })
                            }
                          >
                            Cut amount in half
                          </Button>
                          {caseInputs.open_alerts_count > 0 && (
                            <Button
                              size="2xs"
                              variant="outline"
                              borderColor="rgba(56, 189, 248, 0.4)"
                              color="#38bdf8"
                              onClick={() =>
                                setCaseInputs({ ...caseInputs, open_alerts_count: 0 })
                              }
                            >
                              Clear warning alerts
                            </Button>
                          )}
                          {caseInputs.risk_factors.length > 0 && (
                            <Button
                              size="2xs"
                              variant="outline"
                              borderColor="rgba(56, 189, 248, 0.4)"
                              color="#38bdf8"
                              onClick={() =>
                                setCaseInputs({ ...caseInputs, risk_factors: [] })
                              }
                            >
                              Remove all flags
                            </Button>
                          )}
                          {!caseInputs.has_exception_approval && (
                            <Button
                              size="2xs"
                              variant="outline"
                              borderColor="rgba(196, 242, 107, 0.45)"
                              color="var(--lime)"
                              onClick={() =>
                                setCaseInputs({
                                  ...caseInputs,
                                  has_exception_approval: true,
                                })
                              }
                            >
                              Add manager approval
                            </Button>
                          )}
                        </HStack>

                        <VStack align="stretch" gap={4}>
                          {/* Requested Amount */}
                          <Box
                            p={3}
                            borderRadius="md"
                            bg="var(--field-bg)"
                            border="1px solid"
                            borderColor="var(--border)"
                          >
                            <HStack justify="space-between" mb={1} flexWrap="wrap" gap={2}>
                              <Box>
                                <Text fontSize="xs" fontWeight="700">
                                  Money Involved
                                </Text>
                                <Text fontSize="11px" color="var(--muted)">
                                  How much money the customer asked to send or borrow
                                </Text>
                              </Box>
                              <HStack gap={1.5}>
                                <Text fontSize="xs" color="var(--muted)">
                                  ₹
                                </Text>
                                <input
                                  type="number"
                                  value={caseInputs.requested_amount}
                                  min={0}
                                  step={5000}
                                  onChange={(e) =>
                                    setCaseInputs({
                                      ...caseInputs,
                                      requested_amount: Math.max(
                                        0,
                                        Number(e.target.value) || 0,
                                      ),
                                    })
                                  }
                                  style={{
                                    width: "110px",
                                    padding: "4px 8px",
                                    borderRadius: "6px",
                                    background: "var(--surface)",
                                    color: "var(--text)",
                                    border: "1px solid var(--control-border)",
                                    fontSize: "13px",
                                    fontWeight: 700,
                                  }}
                                />
                              </HStack>
                            </HStack>
                            <input
                              type="range"
                              min={0}
                              max={maxSliderAmount}
                              step={5000}
                              value={Math.min(maxSliderAmount, caseInputs.requested_amount)}
                              onChange={(e) =>
                                setCaseInputs({
                                  ...caseInputs,
                                  requested_amount: Number(e.target.value),
                                })
                              }
                              style={{ width: "100%", accentColor: "#38bdf8" }}
                            />
                          </Box>

                          {/* Customer Risk Level & Open Warning Alerts */}
                          <HStack
                            gap={3}
                            align="stretch"
                            flexDir={{ base: "column", md: "row" }}
                          >
                            <Box
                              flex={1}
                              p={3}
                              borderRadius="md"
                              bg="var(--field-bg)"
                              border="1px solid"
                              borderColor="var(--border)"
                            >
                              <HStack justify="space-between" mb={1}>
                                <Text fontSize="xs" fontWeight="700">
                                  How Risky Is the Customer?
                                </Text>
                                <Text
                                  fontSize="xs"
                                  fontWeight="800"
                                  color={currentRiskInfo.color}
                                >
                                  {currentRiskInfo.label}
                                </Text>
                              </HStack>
                              <Text fontSize="11px" color="var(--muted)" mb={2}>
                                Lower percentage means safer and more trusted.
                              </Text>
                              <input
                                type="range"
                                min={0}
                                max={1}
                                step={0.01}
                                value={caseInputs.customer_risk_score}
                                onChange={(e) =>
                                  setCaseInputs({
                                    ...caseInputs,
                                    customer_risk_score: Number(e.target.value),
                                  })
                                }
                                style={{
                                  width: "100%",
                                  accentColor: currentRiskInfo.color,
                                }}
                              />
                            </Box>

                            <Box
                              minW="200px"
                              p={3}
                              borderRadius="md"
                              bg="var(--field-bg)"
                              border="1px solid"
                              borderColor="var(--border)"
                            >
                              <Text fontSize="xs" fontWeight="700" mb={0.5}>
                                Active Warning Alerts
                              </Text>
                              <Text fontSize="11px" color="var(--muted)" mb={2}>
                                Unchecked alerts on account
                              </Text>
                              <HStack>
                                <Button
                                  size="xs"
                                  variant="outline"
                                  borderColor="var(--control-border)"
                                  onClick={() =>
                                    setCaseInputs({
                                      ...caseInputs,
                                      open_alerts_count: Math.max(
                                        0,
                                        caseInputs.open_alerts_count - 1,
                                      ),
                                    })
                                  }
                                >
                                  -
                                </Button>
                                <Text
                                  fontSize="sm"
                                  fontWeight="800"
                                  minW="32px"
                                  textAlign="center"
                                >
                                  {caseInputs.open_alerts_count}
                                </Text>
                                <Button
                                  size="xs"
                                  variant="outline"
                                  borderColor="var(--control-border)"
                                  onClick={() =>
                                    setCaseInputs({
                                      ...caseInputs,
                                      open_alerts_count: Math.min(
                                        15,
                                        caseInputs.open_alerts_count + 1,
                                      ),
                                    })
                                  }
                                >
                                  +
                                </Button>
                              </HStack>
                            </Box>
                          </HStack>

                          {/* Credit Score & Monthly Debt Ratio when applicable */}
                          {(caseInputs.credit_score !== null &&
                            caseInputs.credit_score !== undefined) ||
                          (caseInputs.dti_percent !== null &&
                            caseInputs.dti_percent !== undefined) ? (
                            <HStack
                              gap={3}
                              flexDir={{ base: "column", md: "row" }}
                            >
                              {caseInputs.credit_score !== null &&
                                caseInputs.credit_score !== undefined && (
                                  <Box
                                    flex={1}
                                    p={3}
                                    borderRadius="md"
                                    bg="var(--field-bg)"
                                    border="1px solid"
                                    borderColor="var(--border)"
                                  >
                                    <HStack justify="space-between" mb={1}>
                                      <Text fontSize="xs" fontWeight="700">
                                        Credit Score
                                      </Text>
                                      <Badge size="sm">{caseInputs.credit_score}</Badge>
                                    </HStack>
                                    <Text fontSize="11px" color="var(--muted)" mb={1.5}>
                                      Higher credit score makes borrowing easier.
                                    </Text>
                                    <input
                                      type="range"
                                      min={350}
                                      max={850}
                                      step={5}
                                      value={caseInputs.credit_score}
                                      onChange={(e) =>
                                        setCaseInputs({
                                          ...caseInputs,
                                          credit_score: Number(e.target.value),
                                        })
                                      }
                                      style={{ width: "100%", accentColor: "#38bdf8" }}
                                    />
                                  </Box>
                                )}
                              {caseInputs.dti_percent !== null &&
                                caseInputs.dti_percent !== undefined && (
                                  <Box
                                    flex={1}
                                    p={3}
                                    borderRadius="md"
                                    bg="var(--field-bg)"
                                    border="1px solid"
                                    borderColor="var(--border)"
                                  >
                                    <HStack justify="space-between" mb={1}>
                                      <Text fontSize="xs" fontWeight="700">
                                        Monthly Debt Load
                                      </Text>
                                      <Badge size="sm">
                                        {caseInputs.dti_percent}% of income
                                      </Badge>
                                    </HStack>
                                    <Text fontSize="11px" color="var(--muted)" mb={1.5}>
                                      How much monthly income already goes to debts.
                                    </Text>
                                    <input
                                      type="range"
                                      min={5}
                                      max={85}
                                      step={1}
                                      value={caseInputs.dti_percent}
                                      onChange={(e) =>
                                        setCaseInputs({
                                          ...caseInputs,
                                          dti_percent: Number(e.target.value),
                                        })
                                      }
                                      style={{ width: "100%", accentColor: "#38bdf8" }}
                                    />
                                  </Box>
                                )}
                            </HStack>
                          ) : null}

                          {/* Human-readable Warning Flags */}
                          <Box
                            p={3}
                            borderRadius="md"
                            bg="var(--field-bg)"
                            border="1px solid"
                            borderColor="var(--border)"
                          >
                            <HStack justify="space-between" mb={1}>
                              <Text fontSize="xs" fontWeight="700">
                                Warning Signs on This Case
                              </Text>
                              {caseInputs.risk_factors.length > 0 && (
                                <Button
                                  size="2xs"
                                  variant="ghost"
                                  color="#38bdf8"
                                  onClick={() =>
                                    setCaseInputs({ ...caseInputs, risk_factors: [] })
                                  }
                                >
                                  Turn Off All ({caseInputs.risk_factors.length})
                                </Button>
                              )}
                            </HStack>
                            <Text fontSize="11px" color="var(--muted)" mb={2}>
                              Click any red tag to pretend it wasn&apos;t an issue, or click a gray tag to add it:
                            </Text>
                            <HStack gap={1.5} flexWrap="wrap">
                              {Array.from(
                                new Set([...caseInputs.risk_factors, ...QUICK_RISK_FLAGS]),
                              ).map((flag) => {
                                const active = caseInputs.risk_factors.includes(flag);
                                return (
                                  <Button
                                    key={flag}
                                    size="2xs"
                                    variant="outline"
                                    borderColor={
                                      active
                                        ? "rgba(248, 113, 113, 0.65)"
                                        : "var(--control-border)"
                                    }
                                    bg={active ? "rgba(239, 68, 68, 0.14)" : "transparent"}
                                    color={active ? "#f87171" : "var(--muted)"}
                                    onClick={() => {
                                      const nextFlags = active
                                        ? caseInputs.risk_factors.filter((f) => f !== flag)
                                        : [...caseInputs.risk_factors, flag];
                                      setCaseInputs({
                                        ...caseInputs,
                                        risk_factors: nextFlags,
                                      });
                                    }}
                                  >
                                    {active ? "Active: " : "+ "}
                                    {friendlyFlagLabel(flag)}
                                  </Button>
                                );
                              })}
                            </HStack>
                          </Box>

                          {/* Manager Special Approval Toggle */}
                          <label
                            style={{
                              display: "flex",
                              alignItems: "center",
                              gap: "10px",
                              padding: "10px 12px",
                              borderRadius: "8px",
                              background: caseInputs.has_exception_approval
                                ? "rgba(196, 242, 107, 0.1)"
                                : "var(--field-bg)",
                              border: caseInputs.has_exception_approval
                                ? "1px solid rgba(196, 242, 107, 0.45)"
                                : "1px solid var(--border)",
                              cursor: "pointer",
                            }}
                          >
                            <input
                              type="checkbox"
                              checked={caseInputs.has_exception_approval}
                              onChange={(e) =>
                                setCaseInputs({
                                  ...caseInputs,
                                  has_exception_approval: e.target.checked,
                                })
                              }
                            />
                            <Box>
                              <Text fontSize="xs" fontWeight="700">
                                Pretend a Manager Gave Special Approval
                              </Text>
                              <Text fontSize="11px" color="var(--muted)">
                                A manager can step in to approve borderline cases if risk isn&apos;t extreme.
                              </Text>
                            </Box>
                          </label>
                        </VStack>
                      </Box>

                      {/* Collapsible Simple Rule Checkup */}
                      {whatIfResult && (
                        <Box
                          borderRadius="lg"
                          bg="var(--surface-raised)"
                          border="1px solid"
                          borderColor="var(--border)"
                          overflow="hidden"
                        >
                          <button
                            type="button"
                            onClick={() => setShowTechnicalDetails((v) => !v)}
                            style={{
                              width: "100%",
                              padding: "11px 14px",
                              display: "flex",
                              alignItems: "center",
                              justifyContent: "space-between",
                              background: "transparent",
                              color: "var(--heading)",
                              fontSize: "12px",
                              fontWeight: 700,
                              cursor: "pointer",
                            }}
                          >
                            <HStack gap={2}>
                              {showTechnicalDetails ? (
                                <LuChevronDown size={15} />
                              ) : (
                                <LuChevronRight size={15} />
                              )}
                              <span>
                                Rule-by-Rule Checkup ({whatIfResult.checks.length} checks)
                              </span>
                            </HStack>
                            <HStack gap={2}>
                              <Badge size="xs" colorPalette="green" variant="subtle">
                                {
                                  whatIfResult.checks.filter(
                                    (c) => c.simulated_status === "pass",
                                  ).length
                                }{" "}
                                Passed
                              </Badge>
                              {whatIfResult.checks.some(
                                (c) => c.simulated_status !== "pass",
                              ) && (
                                <Badge size="xs" colorPalette="orange" variant="subtle">
                                  {
                                    whatIfResult.checks.filter(
                                      (c) => c.simulated_status !== "pass",
                                    ).length
                                  }{" "}
                                  Flagged
                                </Badge>
                              )}
                            </HStack>
                          </button>

                          {showTechnicalDetails && (
                            <VStack align="stretch" gap={2} px={4} pb={4}>
                              {whatIfResult.checks.map((chk) => {
                                const passed = chk.simulated_status === "pass";
                                const warn = chk.simulated_status === "warn";
                                return (
                                  <HStack
                                    key={chk.rule_id}
                                    p={2.5}
                                    borderRadius="md"
                                    bg="var(--field-bg)"
                                    border="1px solid"
                                    borderColor={
                                      chk.changed
                                        ? "rgba(56, 189, 248, 0.5)"
                                        : "var(--border)"
                                    }
                                    justify="space-between"
                                    align="start"
                                    gap={3}
                                  >
                                    <HStack align="start" gap={2.5}>
                                      <Box mt={0.5}>
                                        {passed ? (
                                          <LuCheck size={14} color="#4ade80" />
                                        ) : warn ? (
                                          <LuTriangleAlert size={14} color="#fbbf24" />
                                        ) : (
                                          <LuCircleX size={14} color="#f87171" />
                                        )}
                                      </Box>
                                      <Box>
                                        <HStack gap={2} flexWrap="wrap">
                                          <Text fontSize="xs" fontWeight="700">
                                            {chk.label}
                                          </Text>
                                          {chk.changed && (
                                            <Badge size="xs" colorPalette="cyan">
                                              Updated by your edit
                                            </Badge>
                                          )}
                                        </HStack>
                                        <Text fontSize="11px" color="var(--muted)" mt={0.5}>
                                          {chk.detail}
                                        </Text>
                                      </Box>
                                    </HStack>
                                    <Badge
                                      size="xs"
                                      colorPalette={
                                        passed ? "green" : warn ? "orange" : "red"
                                      }
                                    >
                                      {passed
                                        ? "Passed"
                                        : warn
                                          ? "Needs Review"
                                          : "Failed"}
                                    </Badge>
                                  </HStack>
                                );
                              })}

                              {whatIfResult.assumptions.length > 0 && (
                                <Box pt={2} borderTop="1px solid var(--border)">
                                  <Text fontSize="11px" fontWeight="700" color="var(--muted)">
                                    Estimated baseline notes:
                                  </Text>
                                  {whatIfResult.assumptions.map((a, idx) => (
                                    <Text key={idx} fontSize="11px" color="var(--subtle)">
                                      • {a}
                                    </Text>
                                  ))}
                                </Box>
                              )}
                            </VStack>
                          )}
                        </Box>
                      )}
                    </>
                  )}
                </VStack>
              )}

              {/* ============================================ */}
              {/* TAB 2: TEST A COMPANY RULE */}
              {/* ============================================ */}
              {activeTab === "policy" && (
                <VStack align="stretch" gap={4}>
                  <Box
                    p={4}
                    borderRadius="lg"
                    bg="var(--surface-raised)"
                    border="1px solid"
                    borderColor="var(--border)"
                  >
                    <HStack justify="space-between" mb={2} flexWrap="wrap" gap={2}>
                      <Text fontSize="xs" fontWeight="700" color="var(--heading)">
                        Step 1 · Pick a company rule to test
                      </Text>
                      {selectedPolicy && (
                        <Badge size="sm" colorPalette="green" variant="subtle">
                          {friendlyCategory(selectedPolicy.category)}
                        </Badge>
                      )}
                    </HStack>

                    {policiesLoading ? (
                      <Spinner size="sm" />
                    ) : (
                      <select
                        value={selectedPolicyId}
                        onChange={(e) => handleSelectPolicy(e.target.value)}
                        style={{
                          width: "100%",
                          padding: "9px 10px",
                          borderRadius: "8px",
                          background: "var(--field-bg)",
                          color: "var(--text)",
                          border: "1px solid var(--control-border)",
                          fontSize: "13px",
                        }}
                      >
                        {policies.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.name} ({friendlyCategory(p.category)})
                          </option>
                        ))}
                      </select>
                    )}

                    {selectedPolicy && (
                      <Text fontSize="xs" color="var(--muted)" mt={2}>
                        What this rule does:{" "}
                        <span style={{ color: "var(--text)" }}>
                          {selectedPolicy.description}
                        </span>
                      </Text>
                    )}

                    {policyParams && selectedPolicy && (
                      <VStack
                        align="stretch"
                        gap={3.5}
                        mt={4}
                        pt={3.5}
                        borderTop="1px solid var(--border)"
                      >
                        <HStack justify="space-between" flexWrap="wrap" gap={2}>
                          <Text fontSize="xs" fontWeight="700" color="var(--lime)">
                            Step 2 · Try adjusting this rule
                          </Text>
                          <Button
                            size="xs"
                            variant="ghost"
                            color="var(--muted)"
                            onClick={() =>
                              setPolicyParams({
                                ...selectedPolicy.baseline_parameters,
                              })
                            }
                          >
                            <LuRotateCcw size={12} />
                            Back to Original Rule
                          </Button>
                        </HStack>

                        {/* Quick Rule Presets */}
                        <HStack gap={1.5} flexWrap="wrap">
                          <Text fontSize="11px" color="var(--muted)" mr={1}>
                            Quick tests:
                          </Text>
                          <Button
                            size="2xs"
                            variant="outline"
                            borderColor="var(--control-border)"
                            onClick={() => {
                              const next: PolicyParameters = {
                                ...policyParams,
                                monetary_threshold: Math.max(
                                  5000,
                                  Math.round(
                                    (selectedPolicy.baseline_parameters
                                      .monetary_threshold || 100000) * 0.5,
                                  ),
                                ),
                                max_risk_score: Math.max(
                                  0.2,
                                  Number(
                                    (
                                      (selectedPolicy.baseline_parameters
                                        .max_risk_score ?? 0.65) - 0.15
                                    ).toFixed(2),
                                  ),
                                ),
                              };
                              setPolicyParams(next);
                              void handleRunBacktest(next);
                            }}
                          >
                            Make It Stricter
                          </Button>
                          <Button
                            size="2xs"
                            variant="outline"
                            borderColor="var(--control-border)"
                            onClick={() => {
                              const next: PolicyParameters = {
                                ...policyParams,
                                monetary_threshold: Math.round(
                                  (selectedPolicy.baseline_parameters
                                    .monetary_threshold || 100000) * 2,
                                ),
                                max_risk_score: Math.min(
                                  0.95,
                                  Number(
                                    (
                                      (selectedPolicy.baseline_parameters
                                        .max_risk_score ?? 0.65) + 0.15
                                    ).toFixed(2),
                                  ),
                                ),
                              };
                              setPolicyParams(next);
                              void handleRunBacktest(next);
                            }}
                          >
                            Make It More Flexible
                          </Button>
                        </HStack>

                        {/* Dollar Limit Slider */}
                        <Box
                          p={3}
                          borderRadius="md"
                          bg="var(--field-bg)"
                          border="1px solid"
                          borderColor="var(--border)"
                        >
                          <HStack justify="space-between" mb={1} flexWrap="wrap" gap={2}>
                            <Box>
                              <Text fontSize="xs" fontWeight="700">
                                Maximum Amount Allowed (₹)
                              </Text>
                              <Text fontSize="11px" color="var(--muted)">
                                Currently: ₹
                                {(
                                  selectedPolicy.baseline_parameters
                                    .monetary_threshold || 0
                                ).toLocaleString("en-IN")}
                              </Text>
                            </Box>
                            <input
                              type="number"
                              value={policyParams.monetary_threshold ?? 0}
                              min={0}
                              step={5000}
                              onChange={(e) =>
                                setPolicyParams({
                                  ...policyParams,
                                  monetary_threshold: Math.max(
                                    0,
                                    Number(e.target.value) || 0,
                                  ),
                                })
                              }
                              style={{
                                width: "125px",
                                padding: "4px 8px",
                                borderRadius: "6px",
                                background: "var(--surface)",
                                color: "var(--text)",
                                border: "1px solid var(--control-border)",
                                fontSize: "13px",
                                fontWeight: 700,
                              }}
                            />
                          </HStack>
                          <input
                            type="range"
                            min={5000}
                            max={Math.max(
                              1000000,
                              Math.round(
                                (selectedPolicy.baseline_parameters
                                  .monetary_threshold || 250000) * 2.5,
                              ),
                            )}
                            step={5000}
                            value={policyParams.monetary_threshold ?? 100000}
                            onChange={(e) =>
                              setPolicyParams({
                                ...policyParams,
                                monetary_threshold: Number(e.target.value),
                              })
                            }
                            style={{ width: "100%", accentColor: "#c4f26b" }}
                          />
                        </Box>

                        <HStack
                          gap={3}
                          align="stretch"
                          flexDir={{ base: "column", md: "row" }}
                        >
                          <Box
                            flex={1}
                            p={3}
                            borderRadius="md"
                            bg="var(--field-bg)"
                            border="1px solid"
                            borderColor="var(--border)"
                          >
                            <HStack justify="space-between" mb={1}>
                              <Text fontSize="xs" fontWeight="700">
                                Highest Customer Risk Allowed
                              </Text>
                              <Badge size="sm">
                                {Math.round(
                                  (policyParams.max_risk_score ?? 0.65) * 100,
                                )}
                                %
                              </Badge>
                            </HStack>
                            <Text fontSize="11px" color="var(--muted)" mb={1.5}>
                              Customers riskier than this get flagged or denied.
                            </Text>
                            <input
                              type="range"
                              min={0.1}
                              max={0.95}
                              step={0.05}
                              value={policyParams.max_risk_score ?? 0.65}
                              onChange={(e) =>
                                setPolicyParams({
                                  ...policyParams,
                                  max_risk_score: Number(e.target.value),
                                })
                              }
                              style={{ width: "100%", accentColor: "#c4f26b" }}
                            />
                          </Box>

                          <Box
                            minW="190px"
                            p={3}
                            borderRadius="md"
                            bg="var(--field-bg)"
                            border="1px solid"
                            borderColor="var(--border)"
                          >
                            <Text fontSize="xs" fontWeight="700" mb={0.5}>
                              Max Open Alerts Allowed
                            </Text>
                            <Text fontSize="11px" color="var(--muted)" mb={2}>
                              Before blocking or reviewing
                            </Text>
                            <HStack>
                              <Button
                                size="xs"
                                variant="outline"
                                borderColor="var(--control-border)"
                                onClick={() =>
                                  setPolicyParams({
                                    ...policyParams,
                                    max_open_alerts: Math.max(
                                      0,
                                      (policyParams.max_open_alerts ?? 1) - 1,
                                    ),
                                  })
                                }
                              >
                                -
                              </Button>
                              <Text
                                fontSize="sm"
                                fontWeight="800"
                                minW="28px"
                                textAlign="center"
                              >
                                {policyParams.max_open_alerts ?? 1}
                              </Text>
                              <Button
                                size="xs"
                                variant="outline"
                                borderColor="var(--control-border)"
                                onClick={() =>
                                  setPolicyParams({
                                    ...policyParams,
                                    max_open_alerts: Math.min(
                                      5,
                                      (policyParams.max_open_alerts ?? 1) + 1,
                                    ),
                                  })
                                }
                              >
                                +
                              </Button>
                            </HStack>
                          </Box>
                        </HStack>

                        <HStack justify="space-between" flexWrap="wrap" gap={2} pt={1}>
                          <label
                            style={{
                              display: "flex",
                              alignItems: "center",
                              gap: "8px",
                              fontSize: "12px",
                              cursor: "pointer",
                            }}
                          >
                            <input
                              type="checkbox"
                              checked={policyParams.allow_exception}
                              onChange={(e) =>
                                setPolicyParams({
                                  ...policyParams,
                                  allow_exception: e.target.checked,
                                })
                              }
                            />
                            <span>Let managers override borderline cases</span>
                          </label>

                          <Button
                            size="sm"
                            bg="var(--lime)"
                            color="#0b1206"
                            fontWeight="700"
                            loading={backtestRunning}
                            loadingText="Checking past cases..."
                            onClick={() => void handleRunBacktest()}
                          >
                            <LuFlaskConical size={14} />
                            See Impact on Past Customers
                          </Button>
                        </HStack>
                      </VStack>
                    )}
                  </Box>

                  {policyError && (
                    <Box
                      p={3}
                      borderRadius="md"
                      bg="rgba(239, 68, 68, 0.12)"
                      border="1px solid rgba(239, 68, 68, 0.4)"
                      color="#f87171"
                      fontSize="xs"
                    >
                      {policyError}
                    </Box>
                  )}

                  {backtestResult && (
                    <>
                      {/* 4 Simple Outcome Cards */}
                      <HStack gap={2.5} align="stretch" flexWrap="wrap">
                        <Box
                          flex="1 1 130px"
                          p={3}
                          borderRadius="md"
                          bg="var(--surface-raised)"
                          border="1px solid var(--border)"
                        >
                          <Text fontSize="11px" color="var(--muted)">
                            PAST CASES CHECKED
                          </Text>
                          <Text fontSize="xl" fontWeight="800">
                            {backtestResult.impact_summary.total_tested}
                          </Text>
                        </Box>
                        <Box
                          flex="1 1 155px"
                          p={3}
                          borderRadius="md"
                          bg="rgba(239, 68, 68, 0.08)"
                          border="1px solid rgba(239, 68, 68, 0.35)"
                        >
                          <Text fontSize="11px" fontWeight="700" color="#f87171">
                            WOULD NOW BE BLOCKED
                          </Text>
                          <Text fontSize="xl" fontWeight="800" color="#f87171">
                            {backtestResult.impact_summary.approved_to_rejected}
                          </Text>
                          <Text fontSize="10px" color="var(--muted)">
                            Were approved before
                          </Text>
                        </Box>
                        <Box
                          flex="1 1 155px"
                          p={3}
                          borderRadius="md"
                          bg="rgba(34, 197, 94, 0.08)"
                          border="1px solid rgba(34, 197, 94, 0.35)"
                        >
                          <Text fontSize="11px" fontWeight="700" color="#4ade80">
                            WOULD NOW PASS
                          </Text>
                          <Text fontSize="xl" fontWeight="800" color="#4ade80">
                            {backtestResult.impact_summary.rejected_to_approved}
                          </Text>
                          <Text fontSize="10px" color="var(--muted)">
                            Were blocked before
                          </Text>
                        </Box>
                        <Box
                          flex="1 1 120px"
                          p={3}
                          borderRadius="md"
                          bg="var(--surface-raised)"
                          border="1px solid var(--border)"
                        >
                          <Text fontSize="11px" color="var(--muted)">
                            STAY THE SAME
                          </Text>
                          <Text fontSize="xl" fontWeight="800" color="var(--muted)">
                            {backtestResult.impact_summary.unchanged}
                          </Text>
                        </Box>
                      </HStack>

                      {/* Plain Summary Card */}
                      <Box
                        p={4}
                        borderRadius="lg"
                        bg="rgba(196, 242, 107, 0.06)"
                        border="1px solid rgba(196, 242, 107, 0.3)"
                      >
                        <HStack justify="space-between" mb={2} flexWrap="wrap" gap={2}>
                          <Text fontSize="xs" fontWeight="800" color="var(--lime)">
                            What This Rule Change Means in Plain Words
                          </Text>
                          <Button
                            size="xs"
                            variant="outline"
                            borderColor="rgba(196, 242, 107, 0.45)"
                            color="var(--lime)"
                            loading={explainingAi}
                            onClick={() => void handleExplainBacktest()}
                          >
                            <LuSparkles size={12} />
                            Ask AI for Full Takeaway
                          </Button>
                        </HStack>

                        <Text fontSize="xs" color="var(--text)" lineHeight="1.6">
                          {backtestResult.tradeoff_metrics.summary}
                        </Text>

                        {aiBacktestSummary && (
                          <Box
                            mt={3}
                            p={2.5}
                            borderRadius="md"
                            bg="var(--field-bg)"
                            border="1px solid var(--border)"
                          >
                            <Text fontSize="xs" color="var(--lime)" lineHeight="1.55">
                              {aiBacktestSummary}
                            </Text>
                          </Box>
                        )}
                      </Box>

                      {/* Affected Customers List */}
                      <Box
                        p={4}
                        borderRadius="lg"
                        bg="var(--surface-raised)"
                        border="1px solid"
                        borderColor="var(--border)"
                      >
                        <HStack justify="space-between" mb={3} flexWrap="wrap" gap={2}>
                          <Text fontSize="xs" fontWeight="700" color="var(--heading)">
                            Customers Whose Result Would Change ({filteredFlippedCases.length})
                          </Text>
                          <HStack gap={1.5}>
                            {[
                              { id: "all", label: "All Changed" },
                              { id: "approved_to_rejected", label: "Now Blocked" },
                              { id: "rejected_to_approved", label: "Now Approved" },
                            ].map((tab) => (
                              <Button
                                key={tab.id}
                                size="2xs"
                                variant={flipFilter === tab.id ? "solid" : "outline"}
                                bg={
                                  flipFilter === tab.id
                                    ? "rgba(56, 189, 248, 0.2)"
                                    : "transparent"
                                }
                                borderColor="var(--control-border)"
                                color={flipFilter === tab.id ? "#38bdf8" : "var(--muted)"}
                                onClick={() =>
                                  setFlipFilter(
                                    tab.id as
                                      | "all"
                                      | "approved_to_rejected"
                                      | "rejected_to_approved",
                                  )
                                }
                              >
                                {tab.label}
                              </Button>
                            ))}
                          </HStack>
                        </HStack>

                        {filteredFlippedCases.length === 0 ? (
                          <Text fontSize="xs" color="var(--muted)" py={4} textAlign="center">
                            No customers changed here. Try clicking &ldquo;Make It Stricter&rdquo; or &ldquo;Make It More Flexible&rdquo; above!
                          </Text>
                        ) : (
                          <VStack align="stretch" gap={2} maxH="280px" overflowY="auto">
                            {filteredFlippedCases.map((fc) => {
                              const isSelected =
                                selectedFlippedCase?.decision_id === fc.decision_id;
                              const fromLbl = friendlyVerdictLabel(fc.baseline_verdict);
                              const toLbl = friendlyVerdictLabel(fc.simulated_verdict);
                              return (
                                <Box
                                  key={fc.decision_id}
                                  p={2.5}
                                  borderRadius="md"
                                  bg="var(--field-bg)"
                                  border="1px solid"
                                  borderColor={isSelected ? "#38bdf8" : "var(--border)"}
                                  cursor="pointer"
                                  onClick={() => {
                                    setSelectedFlippedCase(fc);
                                    setAiCaseExplanation(null);
                                    onFocusNode?.(fc.decision_id);
                                  }}
                                >
                                  <HStack justify="space-between" flexWrap="wrap" gap={2}>
                                    <HStack gap={2}>
                                      <Text fontSize="xs" fontWeight="700">
                                        {fc.entity_name}
                                      </Text>
                                      <Badge
                                        size="xs"
                                        colorPalette={
                                          fc.flip_type === "approved_to_rejected"
                                            ? "red"
                                            : "green"
                                        }
                                      >
                                        Was {fromLbl} → Now {toLbl}
                                      </Badge>
                                    </HStack>
                                    <Text fontSize="11px" color="var(--muted)">
                                      ₹{fc.requested_amount.toLocaleString("en-IN")} · Risk{" "}
                                      {Math.round(fc.customer_risk_score * 100)}%
                                    </Text>
                                  </HStack>
                                </Box>
                              );
                            })}
                          </VStack>
                        )}

                        {selectedFlippedCase && (
                          <Box
                            mt={3}
                            p={3}
                            borderRadius="md"
                            bg="rgba(56, 189, 248, 0.08)"
                            border="1px solid rgba(56, 189, 248, 0.35)"
                          >
                            <HStack justify="space-between" mb={1.5} flexWrap="wrap" gap={2}>
                              <Text fontSize="xs" fontWeight="700" color="#38bdf8">
                                {selectedFlippedCase.entity_name} — Why it changed
                              </Text>
                              <HStack gap={2}>
                                <Button
                                  size="2xs"
                                  variant="outline"
                                  borderColor="rgba(56, 189, 248, 0.5)"
                                  color="#38bdf8"
                                  loading={explainingAi}
                                  onClick={() =>
                                    void handleExplainBacktest(selectedFlippedCase)
                                  }
                                >
                                  <LuSparkles size={11} />
                                  Explain Simply
                                </Button>
                                <Button
                                  size="2xs"
                                  bg="#38bdf8"
                                  color="#06121e"
                                  fontWeight="700"
                                  onClick={() => {
                                    setActiveTab("case");
                                    setSelectedDecisionId(
                                      selectedFlippedCase.decision_id,
                                    );
                                  }}
                                >
                                  Test This Customer
                                </Button>
                              </HStack>
                            </HStack>
                            <Text fontSize="xs" color="var(--text)">
                              {selectedFlippedCase.reasoning ||
                                "No extra case notes saved."}
                            </Text>
                            {aiCaseExplanation && (
                              <Text
                                fontSize="xs"
                                color="var(--lime)"
                                mt={2}
                                pt={2}
                                borderTop="1px solid var(--border)"
                              >
                                {aiCaseExplanation}
                              </Text>
                            )}
                          </Box>
                        )}
                      </Box>
                    </>
                  )}
                </VStack>
              )}
            </Drawer.Body>

            <Separator borderColor="var(--border)" />
            <Drawer.Footer py={2.5} px={5} justifyContent="space-between">
              <Text fontSize="11px" color="var(--muted)">
                Everything here is a harmless preview — live customer records are never touched.
              </Text>
              <Button
                size="xs"
                variant="outline"
                borderColor="var(--control-border)"
                onClick={() => onOpenChange(false)}
              >
                Done
              </Button>
            </Drawer.Footer>
          </Drawer.Content>
        </Drawer.Positioner>
      </Portal>
    </Drawer.Root>
  );
}
