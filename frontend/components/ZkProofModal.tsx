"use client";

import { useState, useEffect } from "react";
import {
  Badge,
  Box,
  Button,
  Flex,
  Heading,
  HStack,
  Input,
  Text,
  Textarea,
  VStack,
} from "@chakra-ui/react";
import {
  LuCheck,
  LuCopy,
  LuDownload,
  LuShieldAlert,
  LuShieldCheck,
  LuX,
} from "react-icons/lu";
import {
  generateDecisionZkProof,
  verifyZkProof,
  type Decision,
  type ZkProofBundle,
  type ZkVerifyResult,
} from "@/lib/api";

interface ZkProofModalProps {
  open: boolean;
  onClose: () => void;
  decision: Decision | null;
  initialMode?: "prover" | "verifier";
}

export function ZkProofModal({
  open,
  onClose,
  decision,
  initialMode = "prover",
}: ZkProofModalProps) {
  const [mode, setMode] = useState<"prover" | "verifier">(initialMode);
  const [verifierNonce, setVerifierNonce] = useState("bank-b-audit-nonce-01");
  const [maxRiskBps, setMaxRiskBps] = useState("8500");
  const [minConfidenceBps, setMinConfidenceBps] = useState("5000");
  const [minCreditScore, setMinCreditScore] = useState("500");

  const [generating, setGenerating] = useState(false);
  const [proofBundle, setProofBundle] = useState<ZkProofBundle | null>(null);
  const [proverError, setProverError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const [proofJsonInput, setProofJsonInput] = useState("");
  const [expectedNonce, setExpectedNonce] = useState("");
  const [verifying, setVerifying] = useState(false);
  const [verifyResult, setVerifyResult] = useState<ZkVerifyResult | null>(null);
  const [verifyError, setVerifyError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setMode(initialMode);
    setProverError(null);
    setVerifyError(null);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, initialMode, onClose]);

  if (!open) return null;

  const handleGenerate = async () => {
    if (!decision) {
      setProverError("Select a sealed decision in Decision Trace first.");
      return;
    }
    setProverError(null);
    setGenerating(true);
    try {
      const bundle = await generateDecisionZkProof(decision.id, {
        verifier_nonce: verifierNonce.trim() || undefined,
        max_risk_bps: Number(maxRiskBps) || 8500,
        min_confidence_bps: Number(minConfidenceBps) || 5000,
        min_credit_score: Number(minCreditScore) || 500,
      });
      setProofBundle(bundle);
      setProofJsonInput(JSON.stringify(bundle, null, 2));
      setExpectedNonce(bundle.verifier_nonce);
    } catch (err) {
      setProverError(
        err instanceof Error ? err.message : "Failed to generate ZK proof.",
      );
    } finally {
      setGenerating(false);
    }
  };

  const handleVerify = async () => {
    setVerifyError(null);
    setVerifyResult(null);
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(proofJsonInput);
    } catch {
      setVerifyError("Invalid JSON in proof bundle.");
      return;
    }
    setVerifying(true);
    try {
      const res = await verifyZkProof({
        proof_bundle: parsed,
        expected_verifier_nonce: expectedNonce.trim() || null,
      });
      setVerifyResult(res);
    } catch (err) {
      setVerifyError(
        err instanceof Error ? err.message : "ZK verification failed.",
      );
    } finally {
      setVerifying(false);
    }
  };

  const handleCopy = () => {
    if (!proofBundle) return;
    void navigator.clipboard.writeText(JSON.stringify(proofBundle, null, 2));
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    if (!proofBundle) return;
    const blob = new Blob([JSON.stringify(proofBundle, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `zk_proof_${decision?.id?.slice(0, 8) || "bundle"}.zkproof.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="glass-graph-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Cross-Bank Zero-Knowledge Verifier"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="glass-graph-modal" style={{ maxWidth: "960px", height: "min(86dvh, 780px)" }}>
        <header className="glass-graph-header">
          <div className="glass-graph-title-group">
            <span className="panel-icon green">
              <LuShieldCheck aria-hidden="true" />
            </span>
            <div>
              <div className="glass-graph-eyebrow">
                CROSS-BANK ZK PRECEDENT PROTOCOL · PROTOTYPE, UNAUDITED CRYPTO
              </div>
              <h2>Zero-Knowledge Compliance & Precedent Verifier</h2>
            </div>
          </div>

          <div className="glass-graph-controls">
            <div className="graph-view-toggle" role="tablist">
              <button
                type="button"
                className={mode === "prover" ? "active" : ""}
                onClick={() => setMode("prover")}
              >
                Bank A (Prove)
              </button>
              <button
                type="button"
                className={mode === "verifier" ? "active" : ""}
                onClick={() => setMode("verifier")}
              >
                Bank B (Verify)
              </button>
            </div>
            <button
              type="button"
              className="glass-graph-close"
              onClick={onClose}
              aria-label="Close ZK modal"
            >
              <LuX aria-hidden="true" />
            </button>
          </div>
        </header>

        <Box flex={1} minH={0} overflowY="auto" p={5} className="trace-scroll-body">
          <Box
            mb={4}
            px={3}
            py={2}
            borderRadius="md"
            borderWidth="1px"
            borderColor="rgba(251, 191, 36, 0.35)"
            bg="rgba(251, 191, 36, 0.08)"
          >
            <Text fontSize="xs" color="var(--text)">
              <strong>Notice:</strong> Prototype, unaudited crypto (secp256k1 Pedersen commitments +
              Fiat-Shamir 16-bit NIZK range proofs + Ed25519 + salted SHA-256 Merkle-DAG). Reuses
              sealed commitments inside G_context; zero customer PII is included in exported bundles.
            </Text>
          </Box>

          {mode === "prover" ? (
            <VStack gap={4} align="stretch">
              <Flex gap={3} flexWrap="wrap" align="flex-end">
                <Box flex={2} minW="200px">
                  <Text fontSize="xs" color="var(--muted)" mb={1}>
                    Verifier Challenge Nonce
                  </Text>
                  <Input
                    size="sm"
                    value={verifierNonce}
                    onChange={(e) => setVerifierNonce(e.target.value)}
                    bg="var(--field-bg)"
                    borderColor="var(--border)"
                  />
                </Box>
                <Box flex={1} minW="120px">
                  <Text fontSize="xs" color="var(--muted)" mb={1}>
                    Max Risk (bps)
                  </Text>
                  <Input
                    size="sm"
                    type="number"
                    value={maxRiskBps}
                    onChange={(e) => setMaxRiskBps(e.target.value)}
                    bg="var(--field-bg)"
                    borderColor="var(--border)"
                  />
                </Box>
                <Box flex={1} minW="120px">
                  <Text fontSize="xs" color="var(--muted)" mb={1}>
                    Min Conf (bps)
                  </Text>
                  <Input
                    size="sm"
                    type="number"
                    value={minConfidenceBps}
                    onChange={(e) => setMinConfidenceBps(e.target.value)}
                    bg="var(--field-bg)"
                    borderColor="var(--border)"
                  />
                </Box>
                <Box flex={1} minW="120px">
                  <Text fontSize="xs" color="var(--muted)" mb={1}>
                    Min Credit Score
                  </Text>
                  <Input
                    size="sm"
                    type="number"
                    value={minCreditScore}
                    onChange={(e) => setMinCreditScore(e.target.value)}
                    bg="var(--field-bg)"
                    borderColor="var(--border)"
                  />
                </Box>
                <Button
                  size="sm"
                  colorPalette="brand"
                  onClick={() => void handleGenerate()}
                  loading={generating}
                  loadingText="Proving..."
                >
                  Generate ZK Proof
                </Button>
              </Flex>

              {proverError && (
                <Text fontSize="xs" color="red.400">
                  {proverError}
                </Text>
              )}

              {proofBundle && (
                <VStack gap={3} align="stretch">
                  <Flex justify="space-between" align="center" flexWrap="wrap" gap={2}>
                    <HStack gap={2} flexWrap="wrap">
                      <Badge colorPalette="green" variant="solid">
                        PII Redacted ({proofBundle.pii_redacted.length} fields hidden)
                      </Badge>
                      <Badge colorPalette="blue" variant="outline">
                        {proofBundle.disclosed_precedents.length} Precedent Merkle Proofs
                      </Badge>
                      <Badge colorPalette="purple" variant="outline">
                        {proofBundle.disclosed_policies.length} Policy Merkle Proofs
                      </Badge>
                    </HStack>
                    <HStack gap={2}>
                      <Button size="xs" variant="outline" onClick={handleCopy}>
                        {copied ? <LuCheck /> : <LuCopy />}
                        {copied ? "Copied" : "Copy JSON"}
                      </Button>
                      <Button size="xs" variant="outline" onClick={handleDownload}>
                        <LuDownload />
                        Download
                      </Button>
                      <Button
                        size="xs"
                        colorPalette="teal"
                        onClick={() => setMode("verifier")}
                      >
                        Test in Bank B Verifier →
                      </Button>
                    </HStack>
                  </Flex>

                  <Textarea
                    rows={12}
                    readOnly
                    value={JSON.stringify(proofBundle, null, 2)}
                    fontFamily="mono"
                    fontSize="xs"
                    bg="var(--code-bg)"
                    color="var(--code-text)"
                    borderColor="var(--border)"
                  />
                </VStack>
              )}
            </VStack>
          ) : (
            <VStack gap={4} align="stretch">
              <Flex gap={3} flexWrap="wrap" align="flex-end">
                <Box flex={1} minW="220px">
                  <Text fontSize="xs" color="var(--muted)" mb={1}>
                    Expected Verifier Nonce (optional anti-replay check)
                  </Text>
                  <Input
                    size="sm"
                    placeholder="Leave blank or enter expected nonce"
                    value={expectedNonce}
                    onChange={(e) => setExpectedNonce(e.target.value)}
                    bg="var(--field-bg)"
                    borderColor="var(--border)"
                  />
                </Box>
                <Button
                  size="sm"
                  colorPalette="brand"
                  onClick={() => void handleVerify()}
                  loading={verifying}
                  loadingText="Verifying..."
                >
                  Verify Proof Statelesly
                </Button>
              </Flex>

              <Box>
                <Text fontSize="xs" color="var(--muted)" mb={1}>
                  Paste PII-Free Proof Bundle JSON
                </Text>
                <Textarea
                  rows={10}
                  placeholder="Paste .zkproof.json bundle here..."
                  value={proofJsonInput}
                  onChange={(e) => setProofJsonInput(e.target.value)}
                  fontFamily="mono"
                  fontSize="xs"
                  bg="var(--code-bg)"
                  color="var(--code-text)"
                  borderColor="var(--border)"
                />
              </Box>

              {verifyError && (
                <Text fontSize="xs" color="red.400">
                  {verifyError}
                </Text>
              )}

              {verifyResult && (
                <Box
                  p={3.5}
                  borderRadius="lg"
                  borderWidth="1px"
                  borderColor={
                    verifyResult.verified
                      ? "rgba(134, 215, 125, 0.5)"
                      : "rgba(251, 113, 133, 0.5)"
                  }
                  bg={
                    verifyResult.verified
                      ? "rgba(134, 215, 125, 0.08)"
                      : "rgba(251, 113, 133, 0.08)"
                  }
                >
                  <HStack justify="space-between" mb={2} flexWrap="wrap">
                    <HStack gap={2}>
                      {verifyResult.verified ? (
                        <LuShieldCheck color="#86d77d" />
                      ) : (
                        <LuShieldAlert color="#fb7185" />
                      )}
                      <Heading size="xs">
                        {verifyResult.verified
                          ? "MATHEMATICALLY VERIFIED (ZERO PII EXPOSED)"
                          : "VERIFICATION FAILED"}
                      </Heading>
                    </HStack>
                    <Badge size="xs" variant="outline">
                      {verifyResult.disclaimer}
                    </Badge>
                  </HStack>

                  <Flex gap={2} flexWrap="wrap" mb={2}>
                    {Object.entries(verifyResult.checks).map(([k, ok]) => (
                      <Badge
                        key={k}
                        size="xs"
                        colorPalette={ok ? "green" : "red"}
                        variant="subtle"
                      >
                        {ok ? "✓" : "✗"} {k}
                      </Badge>
                    ))}
                  </Flex>

                  {verifyResult.errors.length > 0 && (
                    <VStack align="stretch" gap={1}>
                      {verifyResult.errors.map((err, i) => (
                        <Text key={i} fontSize="xs" color="red.300">
                          • {err}
                        </Text>
                      ))}
                    </VStack>
                  )}
                </Box>
              )}
            </VStack>
          )}
        </Box>
      </div>
    </div>
  );
}
