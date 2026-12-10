"use client";

import { useState, useEffect, useCallback } from "react";
import {
  Box,
  Text,
  Flex,
  Badge,
  VStack,
  HStack,
  Heading,
  Separator,
  Spinner,
  Button,
  Textarea,
  Input,
} from "@chakra-ui/react";
import { LuDownload, LuFileText } from "react-icons/lu";
import {
  exportDecisionAuditPdf,
  getSimilarDecisions,
  getCausalChain,
  listDecisions,
  recordDecisionOutcome,
  type Decision,
  type SimilarDecision,
  type CausalChain,
  type GraphData,
} from "@/lib/api";
import { captureGraphCanvasPng, savePdfBlob } from "@/lib/auditExport";

interface DecisionTracePanelProps {
  decision: Decision | null;
  onDecisionSelect: (decision: Decision) => void;
  onDecisionUpdated?: (decision: Decision, graphData?: GraphData) => void;
  onOpenWhatIf?: (decisionId: string) => void;
  graphDecisions?: Decision[]; // Decisions from the graph visualization
}

const OUTCOME_PRESETS: Array<{ value: string; label: string; palette: string }> = [
  { value: "loan_repaid", label: "Loan Repaid", palette: "green" },
  { value: "loan_defaulted", label: "Loan Defaulted", palette: "red" },
  { value: "fraud_confirmed", label: "Fraud Confirmed", palette: "red" },
  { value: "false_positive", label: "False Positive", palette: "blue" },
  { value: "compliant", label: "Compliant / No Issue", palette: "teal" },
  { value: "escalated_issue", label: "Escalated Issue", palette: "orange" },
];

function getOutcomeBadge(outcome?: string | null, outcomeStatus?: string | null) {
  if (outcome) {
    const preset = OUTCOME_PRESETS.find((p) => p.value === outcome);
    if (preset) return preset;
    const normalized = outcome.toLowerCase();
    const palette =
      normalized.includes("default") || normalized.includes("fraud")
        ? "red"
        : normalized.includes("repaid") ||
            normalized.includes("compliant") ||
            normalized.includes("false_positive")
          ? "green"
          : "purple";
    return {
      value: outcome,
      label: outcome.replace(/_/g, " "),
      palette,
    };
  }
  if (outcomeStatus === "pending") {
    return { value: "pending", label: "Pending Outcome", palette: "yellow" };
  }
  return null;
}

const ACTION_PAST_TENSE: Record<string, string> = {
  approval: "approved",
  credit_approval: "approved",
  trading_approval: "approved",
  fraud_cleared: "cleared as safe",
  rejection: "rejected",
  credit_denial: "denied",
  fraud_alert: "flagged and blocked",
  escalation: "escalated for deeper review",
  exception: "granted an exception",
  exception_granted: "granted an exception",
  exception_denied: "denied an exception",
  override: "overridden",
  trading_halt: "halted",
  review: "marked for manual review",
};

const RISK_FACTOR_LABELS: Record<string, string> = {
  high_amount: "a large dollar amount",
  after_hours: "activity outside normal hours",
  new_account: "a newly opened account",
  unusual_pattern: "an unusual activity pattern",
  velocity_spike: "a sudden spike in transactions",
  offshore_collateral: "offshore collateral",
  multiple_locations: "activity from multiple locations",
  high_dti: "a high debt-to-income ratio",
  low_credit_score: "a low credit score",
  borderline_score: "a borderline credit score",
  sanctions_match: "a sanctions watchlist match",
  geographic_anomaly: "an unusual location mismatch",
};

function stripMarkdownForSummary(text: string): string {
  return text
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/\*\*([^*]+)\*\*|__([^_]+)__/g, "$1$2")
    .replace(/\*([^*]+)\*|_([^_]+)_/g, "$1$2")
    .replace(/\|/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function buildSimpleExplanation(
  decision: Decision,
  causalChain: CausalChain | null,
): { headline: string; why: string; aftermath?: string } {
  const categoryLabel = (decision.category || "general").replace(/_/g, " ");
  const finalAction =
    ACTION_PAST_TENSE[decision.human_decision || decision.decision_type] ||
    (decision.human_decision || decision.decision_type || "processed").replace(/_/g, " ");
  const rawConfidence = decision.confidence ?? decision.confidence_score;
  const confText =
    typeof rawConfidence === "number" && rawConfidence > 0
      ? ` (${Math.round(rawConfidence * 100)}% confidence)`
      : "";

  let headline = `This ${categoryLabel} case was ${finalAction}${confText}.`;
  if (decision.is_human_override && decision.ai_recommendation && decision.human_decision) {
    const aiVerb = ACTION_PAST_TENSE[decision.ai_recommendation] || decision.ai_recommendation;
    const humanVerb = ACTION_PAST_TENSE[decision.human_decision] || decision.human_decision;
    const who = decision.reviewed_by
      ? `${decision.reviewed_by}${decision.reviewer_role ? ` (${decision.reviewer_role})` : ""}`
      : "A human reviewer";
    headline = `The AI suggested this ${categoryLabel} case be ${aiVerb}, but ${who} stepped in and ${humanVerb} it instead.`;
  } else if (decision.reviewed_by && decision.human_decision) {
    const who = `${decision.reviewed_by}${decision.reviewer_role ? ` (${decision.reviewer_role})` : ""}`;
    headline = `${who} reviewed this ${categoryLabel} case and confirmed it should be ${finalAction}${confText}.`;
  }

  const whyParts: string[] = [];
  if (decision.review_rationale) {
    whyParts.push(`Reviewer's reason: ${stripMarkdownForSummary(decision.review_rationale)}`);
  }

  const baseText = stripMarkdownForSummary(
    decision.reasoning || decision.reasoning_summary || "",
  );
  if (baseText) {
    const sentences = baseText
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 12);
    const concise = (sentences.length > 0 ? sentences.slice(0, 2).join(" ") : baseText).slice(
      0,
      260,
    );
    whyParts.push(concise.length === 260 ? `${concise}...` : concise);
  }

  if (Array.isArray(decision.risk_factors) && decision.risk_factors.length > 0) {
    const friendlyRisks = decision.risk_factors
      .slice(0, 4)
      .map((r) => RISK_FACTOR_LABELS[r] || String(r).replace(/_/g, " "));
    whyParts.push(`Key factors noted: ${friendlyRisks.join(", ")}.`);
  }

  if (Array.isArray(decision.policies_applied) && decision.policies_applied.length > 0) {
    whyParts.push(`Policies checked: ${decision.policies_applied.join(", ")}.`);
  }

  if (causalChain) {
    const causeCount = causalChain.causes?.length || 0;
    const effectCount = causalChain.effects?.length || 0;
    if (causeCount > 0 || effectCount > 0) {
      const linkBits: string[] = [];
      if (causeCount > 0) {
        linkBits.push(`influenced by ${causeCount} earlier decision${causeCount > 1 ? "s" : ""}`);
      }
      if (effectCount > 0) {
        linkBits.push(`led to ${effectCount} follow-up decision${effectCount > 1 ? "s" : ""}`);
      }
      whyParts.push(`In the history chain, this was ${linkBits.join(" and ")}.`);
    }
  }

  let aftermath: string | undefined;
  if (decision.real_outcome) {
    const badge = getOutcomeBadge(decision.real_outcome, decision.outcome_status);
    const label = badge?.label || decision.real_outcome.replace(/_/g, " ");
    const norm = decision.real_outcome.toLowerCase();
    const isNegative = norm.includes("default") || norm.includes("fraud_confirmed");
    const isPositive =
      norm.includes("repaid") || norm.includes("compliant") || norm.includes("false_positive");
    aftermath = isNegative
      ? `Real-world result: ${label} — a caution signal for similar future cases.`
      : isPositive
        ? `Real-world result: ${label} — confirming this decision worked out well.`
        : `Real-world result recorded: ${label}.`;
    if (decision.outcome_notes) {
      aftermath += ` ${stripMarkdownForSummary(decision.outcome_notes)}`;
    }
  } else if (decision.outcome_status === "pending") {
    aftermath = "Real-world result: Still waiting to record what happened afterward.";
  }

  return {
    headline,
    why: whyParts.join(" ") || "No detailed explanation was saved for this decision.",
    aftermath,
  };
}

const DECISION_TYPE_COLORS: Record<string, string> = {
  approval: "green",
  rejection: "red",
  escalation: "purple",
  exception: "yellow",
  override: "orange",
  credit_approval: "green",
  credit_denial: "red",
  fraud_alert: "red",
  fraud_cleared: "green",
  trading_approval: "blue",
  trading_halt: "orange",
  exception_granted: "yellow",
  exception_denied: "red",
};

const CATEGORY_COLORS: Record<string, string> = {
  fraud: "red",
  credit: "blue",
  compliance: "purple",
  trading: "cyan",
  account_management: "green",
  support: "orange",
};

type BrowseFilter = "all" | "reviewed" | "overrides" | "pending" | "recorded";

export function DecisionTracePanel({
  decision,
  onDecisionSelect,
  onDecisionUpdated,
  onOpenWhatIf,
  graphDecisions = [],
}: DecisionTracePanelProps) {
  const [similarDecisions, setSimilarDecisions] = useState<SimilarDecision[]>(
    [],
  );
  const [causalChain, setCausalChain] = useState<CausalChain | null>(null);
  const [loading, setLoading] = useState(false);

  // Decision browser & outcome tracking state
  const [listMode, setListMode] = useState<"graph" | "browse">("graph");
  const [browseFilter, setBrowseFilter] = useState<BrowseFilter>("all");
  const [browsedDecisions, setBrowsedDecisions] = useState<Decision[]>([]);
  const [loadingBrowse, setLoadingBrowse] = useState(false);

  // Outcome recording form state
  const [selectedOutcome, setSelectedOutcome] = useState<string>("loan_repaid");
  const [customOutcome, setCustomOutcome] = useState<string>("");
  const [outcomeNotes, setOutcomeNotes] = useState<string>("");
  const [savingOutcome, setSavingOutcome] = useState(false);
  const [outcomeError, setOutcomeError] = useState<string | null>(null);
  const [outcomeSuccess, setOutcomeSuccess] = useState(false);
  const [exportingPdfId, setExportingPdfId] = useState<string | null>(null);
  const [pdfError, setPdfError] = useState<string | null>(null);

  const handleExportAuditPdf = useCallback(
    async (targetDecision: Decision) => {
      setPdfError(null);
      setExportingPdfId(targetDecision.id);
      try {
        const isInActiveGraph = graphDecisions.some(
          (gd) => gd.id === targetDecision.id,
        );
        const graphPng = isInActiveGraph
          ? captureGraphCanvasPng(".graph-content")
          : null;
        const result = await exportDecisionAuditPdf(
          targetDecision.id,
          graphPng,
        );
        savePdfBlob(result.blob, result.filename);
      } catch (err) {
        setPdfError(
          err instanceof Error
            ? err.message
            : "Failed to generate Audit Dossier PDF.",
        );
      } finally {
        setExportingPdfId(null);
      }
    },
    [graphDecisions],
  );

  const fetchBrowsedDecisions = useCallback(async (filter: BrowseFilter) => {
    setLoadingBrowse(true);
    try {
      const filters =
        filter === "reviewed"
          ? { reviewStatus: "reviewed" }
          : filter === "overrides"
            ? { isHumanOverride: true }
            : filter === "pending"
              ? { reviewStatus: "reviewed", outcomeStatus: "pending" }
              : filter === "recorded"
                ? { outcomeStatus: "recorded" }
                : undefined;
      const items = await listDecisions(undefined, undefined, 25, filters);
      setBrowsedDecisions(items);
    } catch (err) {
      console.error("Failed to list decisions:", err);
    } finally {
      setLoadingBrowse(false);
    }
  }, []);

  useEffect(() => {
    if (!decision && listMode === "browse") {
      void fetchBrowsedDecisions(browseFilter);
    }
  }, [decision, listMode, browseFilter, fetchBrowsedDecisions]);

  useEffect(() => {
    if (!decision) {
      setSimilarDecisions([]);
      setCausalChain(null);
      return;
    }

    // Initialize outcome form from current decision
    if (decision.real_outcome) {
      const isPreset = OUTCOME_PRESETS.some((p) => p.value === decision.real_outcome);
      if (isPreset) {
        setSelectedOutcome(decision.real_outcome);
        setCustomOutcome("");
      } else {
        setSelectedOutcome("__custom__");
        setCustomOutcome(decision.real_outcome);
      }
    } else {
      setSelectedOutcome(
        decision.category === "fraud" ? "fraud_confirmed" : "loan_repaid",
      );
      setCustomOutcome("");
    }
    setOutcomeNotes(decision.outcome_notes || "");
    setOutcomeError(null);
    setOutcomeSuccess(false);

    const fetchData = async () => {
      setLoading(true);
      try {
        const [similar, chain] = await Promise.all([
          getSimilarDecisions(decision.id, 5, "hybrid"),
          getCausalChain(decision.id, 2),
        ]);
        setSimilarDecisions(similar);
        setCausalChain(chain);
      } catch (error) {
        console.error("Failed to fetch decision data:", error);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, [decision]);

  const handleSaveOutcome = async () => {
    if (!decision) return;
    const outcomeValue =
      selectedOutcome === "__custom__" ? customOutcome.trim() : selectedOutcome;
    if (!outcomeValue) {
      setOutcomeError("Please select or enter an outcome.");
      return;
    }
    setOutcomeError(null);
    setOutcomeSuccess(false);
    setSavingOutcome(true);
    try {
      const res = await recordDecisionOutcome(decision.id, {
        real_outcome: outcomeValue,
        outcome_notes: outcomeNotes.trim() || undefined,
      });
      setOutcomeSuccess(true);
      setBrowsedDecisions((prev) =>
        prev.map((d) => (d.id === res.decision.id ? res.decision : d)),
      );
      onDecisionUpdated?.(res.decision, res.graph_data);
    } catch (err) {
      setOutcomeError(
        err instanceof Error ? err.message : "Failed to save outcome.",
      );
    } finally {
      setSavingOutcome(false);
    }
  };

  const decisionsToShow = listMode === "graph" ? graphDecisions : browsedDecisions;
  const listTitle =
    listMode === "graph" ? "Decisions in Graph" : "Review & Outcomes";
  const listDescription =
    listMode === "graph"
      ? graphDecisions.length > 0
        ? "Decisions visible in the Context Graph. Click to inspect or record a real-world outcome."
        : "Ask the AI assistant to evaluate a case, or switch to All Decisions to review past cases and record outcomes."
      : "Browse recent, overridden, and pending-outcome decisions to record what actually happened.";

  // Show decisions list when no decision is selected
  if (!decision) {
    return (
      <Box p={4}>
        <VStack gap={3.5} align="stretch">
          <HStack gap={1.5} className="trace-filter-tabs">
            <Button
              size="xs"
              variant={listMode === "graph" ? "solid" : "ghost"}
              colorPalette={listMode === "graph" ? "brand" : "gray"}
              onClick={() => setListMode("graph")}
              flex={1}
            >
              In Graph ({graphDecisions.length})
            </Button>
            <Button
              size="xs"
              variant={listMode === "browse" ? "solid" : "ghost"}
              colorPalette={listMode === "browse" ? "brand" : "gray"}
              onClick={() => setListMode("browse")}
              flex={1}
            >
              All Decisions
            </Button>
          </HStack>

          <Box>
            <Heading size="sm" mb={1}>
              {listTitle}
            </Heading>
            <Text fontSize="xs" color="fg.muted">
              {listDescription}
            </Text>
          </Box>

          {listMode === "browse" && (
            <Flex gap={1.5} flexWrap="wrap">
              {(
                [
                  ["all", "All"],
                  ["reviewed", "Reviewed"],
                  ["overrides", "Overrides"],
                  ["pending", "Pending Outcome"],
                  ["recorded", "Outcome Recorded"],
                ] as const
              ).map(([key, label]) => (
                <Button
                  key={key}
                  size="2xs"
                  variant={browseFilter === key ? "solid" : "outline"}
                  colorPalette={browseFilter === key ? "purple" : "gray"}
                  onClick={() => setBrowseFilter(key)}
                >
                  {label}
                </Button>
              ))}
            </Flex>
          )}

          {listMode === "browse" && loadingBrowse ? (
            <Flex justify="center" py={6}>
              <Spinner size="sm" />
            </Flex>
          ) : decisionsToShow.length > 0 ? (
            <VStack gap={2} align="stretch">
              {decisionsToShow.map((d) => (
                <RecentDecisionCard
                  key={d.id}
                  decision={d}
                  onClick={() => onDecisionSelect(d)}
                  onExportPdf={() => void handleExportAuditPdf(d)}
                  exportingPdf={exportingPdfId === d.id}
                />
              ))}
            </VStack>
          ) : (
            <Text color="fg.muted" fontSize="sm" textAlign="center" py={4}>
              {listMode === "graph"
                ? "No decisions in graph yet."
                : "No decisions match this filter."}
            </Text>
          )}
        </VStack>
      </Box>
    );
  }

  const typeColor = DECISION_TYPE_COLORS[decision.decision_type] || "gray";
  const categoryColor = CATEGORY_COLORS[decision.category] || "gray";
  const displayTimestamp = decision.timestamp ?? decision.decision_timestamp;
  const outcomeBadge = getOutcomeBadge(
    decision.real_outcome,
    decision.outcome_status,
  );
  const hasReviewData = Boolean(
    decision.human_decision ||
      decision.reviewed_by ||
      decision.is_human_override ||
      decision.ai_recommendation,
  );
  const simpleExplanation = buildSimpleExplanation(decision, causalChain);

  return (
    <Box p={4}>
      <VStack gap={4} align="stretch">
        {/* Back button + What-If & Audit PDF Triggers */}
        <HStack justify="space-between" gap={2} flexWrap="wrap">
          <Button
            size="sm"
            variant="outline"
            colorPalette="gray"
            onClick={() => onDecisionSelect(null as unknown as Decision)}
          >
            ← Back to list
          </Button>
          <HStack gap={2} flexWrap="wrap">
            {onOpenWhatIf && (
              <Button
                size="sm"
                variant="outline"
                borderColor="rgba(56, 189, 248, 0.5)"
                color="#38bdf8"
                bg="rgba(56, 189, 248, 0.08)"
                _hover={{ bg: "rgba(56, 189, 248, 0.16)" }}
                onClick={() => onOpenWhatIf(decision.id)}
              >
                Try What-If
              </Button>
            )}
            <Button
              size="sm"
              variant="outline"
              borderColor="rgba(196, 242, 107, 0.5)"
              color="var(--lime)"
              bg="rgba(196, 242, 107, 0.08)"
              _hover={{ bg: "rgba(196, 242, 107, 0.18)" }}
              loading={exportingPdfId === decision.id}
              loadingText="PDF..."
              onClick={() => void handleExportAuditPdf(decision)}
            >
              <LuFileText />
              Download Audit PDF
            </Button>
          </HStack>
        </HStack>
        {pdfError && (
          <Text fontSize="xs" color="red.400">
            {pdfError}
          </Text>
        )}

        {/* Decision Header */}
        <Box>
          <HStack gap={2} mb={2} flexWrap="wrap">
            <Badge colorPalette={typeColor} size="lg">
              {decision.decision_type.replace(/_/g, " ")}
            </Badge>
            <Badge colorPalette={categoryColor} variant="outline">
              {decision.category}
            </Badge>
            <Badge
              colorPalette={
                decision.status === "approved"
                  ? "green"
                  : decision.status === "rejected"
                    ? "red"
                    : "yellow"
              }
            >
              {decision.status}
            </Badge>
            {decision.is_human_override && (
              <Badge colorPalette="orange" variant="solid">
                Human Override
              </Badge>
            )}
            {outcomeBadge && (
              <Badge colorPalette={outcomeBadge.palette} variant="subtle">
                {outcomeBadge.label}
              </Badge>
            )}
          </HStack>
          <Text fontSize="sm" color="fg.muted">
            {displayTimestamp
              ? new Date(displayTimestamp).toLocaleString()
              : "Unknown date"}
          </Text>
          <Text fontSize="xs" color="fg.subtle" mt={1}>
            ID: {decision.id.slice(0, 8)}...
          </Text>
        </Box>

        {/* Plain-Language Summary Section */}
        <Box className="trace-simple-summary-box">
          <Flex justify="space-between" align="center" gap={2} mb={2} flexWrap="wrap">
            <Heading size="xs" color="var(--heading)">
              In Simple Words
            </Heading>
            <Badge size="xs" colorPalette="blue" variant="subtle">
              Plain Summary
            </Badge>
          </Flex>
          <VStack align="stretch" gap={1.5} fontSize="xs">
            <Text color="var(--heading)" fontWeight="600" lineHeight="1.55">
              {simpleExplanation.headline}
            </Text>
            <Text color="var(--text)" lineHeight="1.6">
              {simpleExplanation.why}
            </Text>
            {simpleExplanation.aftermath && (
              <Text color="var(--muted)" lineHeight="1.55" pt={0.5}>
                {simpleExplanation.aftermath}
              </Text>
            )}
          </VStack>
        </Box>

        {/* Human Review & Override Audit Block */}
        {hasReviewData && (
          <Box className="trace-audit-box">
            <Flex justify="space-between" align="center" gap={2} mb={1.5} flexWrap="wrap">
              <Heading size="xs" color="var(--heading)">
                Human Review
              </Heading>
              {decision.is_human_override && (
                <Badge size="xs" colorPalette="orange" variant="solid">
                  Override
                </Badge>
              )}
            </Flex>
            <VStack align="stretch" gap={1.5} fontSize="xs">
              {decision.ai_recommendation && (
                <Text color="var(--muted)">
                  AI Recommended:{" "}
                  <Text as="span" fontWeight="600" color="var(--heading)">
                    {decision.ai_recommendation}
                  </Text>
                  {decision.human_decision && (
                    <>
                      {" "}
                      → Human Decided:{" "}
                      <Text as="span" fontWeight="600" color="var(--heading)">
                        {decision.human_decision}
                      </Text>
                    </>
                  )}
                </Text>
              )}
              {decision.reviewed_by && (
                <Text color="var(--muted)">
                  Reviewer:{" "}
                  <Text as="span" fontWeight="600" color="var(--heading)">
                    {decision.reviewed_by}
                  </Text>
                  {decision.reviewer_role ? ` (${decision.reviewer_role})` : ""}
                </Text>
              )}
              {decision.review_rationale && (
                <Text color="var(--text)" whiteSpace="pre-wrap" mt={0.5}>
                  “{decision.review_rationale}”
                </Text>
              )}
            </VStack>
          </Box>
        )}

        {/* Real-World Outcome Tracking Block */}
        <Box className="trace-outcome-box">
          <Flex justify="space-between" align="center" gap={2} mb={2} flexWrap="wrap">
            <Heading size="xs" color="var(--heading)">
              Real-World Outcome
            </Heading>
            {outcomeBadge ? (
              <Badge size="xs" colorPalette={outcomeBadge.palette} variant="solid">
                {outcomeBadge.label}
              </Badge>
            ) : (
              <Badge size="xs" colorPalette="gray" variant="outline">
                Not Recorded
              </Badge>
            )}
          </Flex>

          {decision.outcome_recorded_at && (
            <Text fontSize="xs" color="var(--muted)" mb={2}>
              Recorded {new Date(decision.outcome_recorded_at).toLocaleString()}
              {decision.outcome_recorded_by
                ? ` by ${decision.outcome_recorded_by}`
                : ""}
            </Text>
          )}

          <VStack align="stretch" gap={2}>
            <Flex gap={1.5} flexWrap="wrap">
              {OUTCOME_PRESETS.map((preset) => {
                const active = selectedOutcome === preset.value;
                return (
                  <Button
                    key={preset.value}
                    size="2xs"
                    variant={active ? "solid" : "outline"}
                    colorPalette={active ? preset.palette : "gray"}
                    onClick={() => setSelectedOutcome(preset.value)}
                  >
                    {preset.label}
                  </Button>
                );
              })}
              <Button
                size="2xs"
                variant={selectedOutcome === "__custom__" ? "solid" : "outline"}
                colorPalette={selectedOutcome === "__custom__" ? "purple" : "gray"}
                onClick={() => setSelectedOutcome("__custom__")}
              >
                Custom...
              </Button>
            </Flex>

            {selectedOutcome === "__custom__" && (
              <Input
                size="xs"
                placeholder="Enter custom outcome (e.g. settled_in_full)"
                value={customOutcome}
                onChange={(e) => setCustomOutcome(e.target.value)}
                bg="var(--field-bg)"
                borderColor="var(--border)"
                color="var(--text)"
              />
            )}

            <Textarea
              size="xs"
              rows={2}
              placeholder="Optional real-world outcome notes..."
              value={outcomeNotes}
              onChange={(e) => setOutcomeNotes(e.target.value)}
            />

            {outcomeError && (
              <Text fontSize="xs" color="red.400">
                {outcomeError}
              </Text>
            )}
            {outcomeSuccess && (
              <Text fontSize="xs" color="green.400">
                Outcome saved and indexed into vector memory.
              </Text>
            )}

            <Flex justify="flex-end">
              <Button
                size="xs"
                colorPalette="brand"
                onClick={handleSaveOutcome}
                loading={savingOutcome}
                loadingText="Saving..."
              >
                {decision.real_outcome ? "Update Outcome" : "Record Outcome"}
              </Button>
            </Flex>
          </VStack>
        </Box>

        <Separator />

        {/* Reasoning */}
        <Box>
          <Heading size="sm" mb={2}>
            Reasoning
          </Heading>
          <Box
            bg="bg.subtle"
            p={3}
            borderRadius="md"
            fontSize="sm"
            whiteSpace="pre-wrap"
          >
            {decision.reasoning || "No reasoning provided."}
          </Box>
        </Box>

        {/* Confidence */}
        <HStack gap={4}>
          <Box>
            <Text fontSize="xs" color="fg.muted" mb={1}>
              Confidence Score
            </Text>
            <Text fontWeight="medium">
              {(decision.confidence ?? decision.confidence_score)
                ? `${((decision.confidence ?? decision.confidence_score ?? 0) * 100).toFixed(0)}%`
                : "N/A"}
            </Text>
          </Box>
        </HStack>

        {/* Risk Factors */}
        {Array.isArray(decision.risk_factors) &&
          decision.risk_factors.length > 0 && (
            <Box>
              <Heading size="sm" mb={2}>
                Risk Factors
              </Heading>
              <Flex gap={2} flexWrap="wrap">
                {decision.risk_factors.map((factor, idx) => (
                  <Badge key={idx} colorPalette="orange" variant="subtle">
                    {String(factor).replace(/_/g, " ")}
                  </Badge>
                ))}
              </Flex>
            </Box>
          )}

        <Separator />

        {/* Causal Chain */}
        <Box>
          <Heading size="sm" mb={2}>
            Causal Chain
          </Heading>
          {loading ? (
            <Flex justify="center" py={4}>
              <Spinner size="sm" />
            </Flex>
          ) : causalChain ? (
            <VStack gap={2} align="stretch">
              {/* Causes */}
              {causalChain.causes && causalChain.causes.length > 0 && (
                <Box>
                  <Text fontSize="xs" color="fg.muted" mb={1}>
                    Caused by ({causalChain.causes.length})
                  </Text>
                  {causalChain.causes.map((cause) => (
                    <DecisionCard
                      key={cause.id}
                      decision={cause}
                      onClick={() => onDecisionSelect(cause)}
                      direction="cause"
                    />
                  ))}
                </Box>
              )}

              {/* Effects */}
              {causalChain.effects && causalChain.effects.length > 0 && (
                <Box>
                  <Text fontSize="xs" color="fg.muted" mb={1}>
                    Led to ({causalChain.effects.length})
                  </Text>
                  {causalChain.effects.map((effect) => (
                    <DecisionCard
                      key={effect.id}
                      decision={effect}
                      onClick={() => onDecisionSelect(effect)}
                      direction="effect"
                    />
                  ))}
                </Box>
              )}

              {(!causalChain.causes || causalChain.causes.length === 0) &&
                (!causalChain.effects || causalChain.effects.length === 0) && (
                  <Text fontSize="sm" color="fg.muted">
                    No causal relationships found.
                  </Text>
                )}
            </VStack>
          ) : (
            <Text fontSize="sm" color="fg.muted">
              No causal chain data.
            </Text>
          )}
        </Box>

        <Separator />

        {/* Similar Decisions */}
        <Box>
          <Heading size="sm" mb={2}>
            Similar Decisions
          </Heading>
          {loading ? (
            <Flex justify="center" py={4}>
              <Spinner size="sm" />
            </Flex>
          ) : similarDecisions.length > 0 ? (
            <VStack gap={2} align="stretch">
              {similarDecisions.map((similar) => (
                <SimilarDecisionCard
                  key={similar.decision.id}
                  similarDecision={similar}
                  onClick={() => onDecisionSelect(similar.decision)}
                />
              ))}
            </VStack>
          ) : (
            <Text fontSize="sm" color="fg.muted">
              No similar decisions found.
            </Text>
          )}
        </Box>
      </VStack>
    </Box>
  );
}

// Recent decision card for the list view
function RecentDecisionCard({
  decision,
  onClick,
  onExportPdf,
  exportingPdf = false,
}: {
  decision: Decision;
  onClick: () => void;
  onExportPdf?: () => void;
  exportingPdf?: boolean;
}) {
  const typeColor = DECISION_TYPE_COLORS[decision.decision_type] || "gray";
  const categoryColor = CATEGORY_COLORS[decision.category] || "gray";
  const outcomeBadge = getOutcomeBadge(
    decision.real_outcome,
    decision.outcome_status,
  );
  const displayDate = decision.timestamp ?? decision.decision_timestamp;

  return (
    <Box
      bg="bg.subtle"
      p={3}
      borderRadius="md"
      cursor="pointer"
      _hover={{ bg: "bg.emphasized", borderColor: "border.default" }}
      onClick={onClick}
      borderLeftWidth="3px"
      borderLeftColor={`${typeColor}.400`}
      borderWidth="1px"
      borderColor="border.default"
      transition="all 0.15s ease"
    >
      <HStack justify="space-between" mb={1.5} flexWrap="wrap" gap={1}>
        <HStack gap={1.5} flexWrap="wrap">
          <Badge size="sm" colorPalette={typeColor} variant="solid">
            {decision.decision_type.replace(/_/g, " ")}
          </Badge>
          <Badge size="sm" colorPalette={categoryColor} variant="outline">
            {decision.category}
          </Badge>
          {decision.is_human_override && (
            <Badge size="xs" colorPalette="orange" variant="solid">
              Override
            </Badge>
          )}
          {outcomeBadge && (
            <Badge size="xs" colorPalette={outcomeBadge.palette} variant="subtle">
              {outcomeBadge.label}
            </Badge>
          )}
        </HStack>
        <HStack gap={2}>
          {(decision.confidence ?? decision.confidence_score) && (
            <Text fontSize="xs" color="fg.muted" fontWeight="medium">
              {(
                (decision.confidence ?? decision.confidence_score ?? 0) * 100
              ).toFixed(0)}
              % conf
            </Text>
          )}
          {onExportPdf && (
            <Button
              size="2xs"
              variant="outline"
              borderColor="var(--control-border)"
              color="var(--muted)"
              _hover={{ color: "var(--lime)", borderColor: "rgba(196, 242, 107, 0.5)" }}
              loading={exportingPdf}
              title="Download Audit Dossier PDF"
              onClick={(e) => {
                e.stopPropagation();
                onExportPdf();
              }}
            >
              <LuDownload size={11} />
              PDF
            </Button>
          )}
        </HStack>
      </HStack>
      <Text fontSize="xs" color="fg.default" lineHeight="1.5" lineClamp={2} my={1}>
        {decision.reasoning?.slice(0, 140) || "No reasoning"}
        {decision.reasoning && decision.reasoning.length > 140 ? "..." : ""}
      </Text>
      <HStack justify="space-between" mt={2} flexWrap="wrap" gap={1}>
        <Text fontSize="xs" color="fg.subtle">
          {displayDate ? new Date(displayDate).toLocaleDateString() : ""}
          {decision.reviewed_by ? ` · ${decision.reviewed_by}` : ""}
        </Text>
        {Array.isArray(decision.risk_factors) &&
          decision.risk_factors.length > 0 && (
            <Badge size="sm" colorPalette="orange" variant="subtle">
              {decision.risk_factors.length} risk factor{decision.risk_factors.length !== 1 ? "s" : ""}
            </Badge>
          )}
      </HStack>
    </Box>
  );
}

// Decision card for causal chain
function DecisionCard({
  decision,
  onClick,
  direction,
}: {
  decision: Decision;
  onClick: () => void;
  direction: "cause" | "effect";
}) {
  const typeColor = DECISION_TYPE_COLORS[decision.decision_type] || "gray";
  const arrow = direction === "cause" ? "▲" : "▼";

  return (
    <Box
      bg="bg.subtle"
      p={2.5}
      borderRadius="md"
      cursor="pointer"
      _hover={{ bg: "bg.emphasized" }}
      onClick={onClick}
      borderWidth="1px"
      borderColor="border.default"
      mb={1}
    >
      <HStack gap={2}>
        <Text color={direction === "cause" ? "blue.400" : "green.400"} fontSize="xs" fontWeight="bold">
          {arrow}
        </Text>
        <Badge size="sm" colorPalette={typeColor}>
          {decision.decision_type.replace(/_/g, " ")}
        </Badge>
        <Text fontSize="xs" color="fg.muted" flex={1} truncate>
          {decision.category}
        </Text>
      </HStack>
    </Box>
  );
}

// Similar decision card with similarity score
function SimilarDecisionCard({
  similarDecision,
  onClick,
}: {
  similarDecision: SimilarDecision;
  onClick: () => void;
}) {
  const { decision, similarity_score, similarity_type } = similarDecision;
  const typeColor = DECISION_TYPE_COLORS[decision.decision_type] || "gray";

  return (
    <Box
      bg="bg.subtle"
      p={3}
      borderRadius="md"
      cursor="pointer"
      _hover={{ bg: "bg.emphasized" }}
      onClick={onClick}
      borderWidth="1px"
      borderColor="border.default"
    >
      <HStack justify="space-between" mb={1}>
        <Badge size="sm" colorPalette={typeColor}>
          {decision.decision_type.replace(/_/g, " ")}
        </Badge>
        <HStack gap={1}>
          <Badge size="sm" variant="outline">
            {similarity_type}
          </Badge>
          <Text
            fontSize="xs"
            fontWeight="bold"
            color="brand.600"
            _dark={{ color: "brand.300" }}
          >
            {(similarity_score * 100).toFixed(0)}%
          </Text>
        </HStack>
      </HStack>
      <Text fontSize="xs" color="fg.default" lineHeight="1.5" lineClamp={2} my={1}>
        {decision.reasoning?.slice(0, 150) || "No reasoning"}...
      </Text>
      <Text fontSize="xs" color="fg.subtle" mt={1}>
        {(decision.timestamp ?? decision.decision_timestamp)
          ? new Date(
              decision.timestamp ?? decision.decision_timestamp ?? "",
            ).toLocaleDateString()
          : ""}
      </Text>
    </Box>
  );
}
