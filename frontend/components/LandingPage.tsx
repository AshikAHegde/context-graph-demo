"use client";

import { useState, useEffect, useCallback } from "react";
import Link from "next/link";
import { useTheme } from "next-themes";
import {
  LuArrowRight,
  LuDatabase,
  LuFileCheck2,
  LuFlaskConical,
  LuGitBranch,
  LuLandmark,
  LuMoon,
  LuNetwork,
  LuShieldAlert,
  LuShieldCheck,
  LuSun,
} from "react-icons/lu";
import { SchemaDrawer } from "@/components/SchemaDrawer";
import { getBackendHealth, getGraphSchema } from "@/lib/api";

type DossierKey = "credit" | "wire";

const SAMPLE_DOSSIERS: Record<
  DossierKey,
  {
    caseId: string;
    category: string;
    verdictLabel: string;
    verdictTone: "approved" | "escalated";
    exposure: string;
    confidence: string;
    precedentMatch: string;
    policyRule: string;
    reviewer: string;
    rationale: string;
    outcome: string;
  }
> = {
  credit: {
    caseId: "CASE #IN-4821",
    category: "HOME & PERSONAL LOAN",
    verdictLabel: "APPROVED · EXCEPTION",
    verdictTone: "approved",
    exposure: "₹4,50,000 → ₹7,50,000",
    confidence: "89%",
    precedentMatch: "94% structural match (3 repaid precedents)",
    policyRule: "LN-204 · Senior Manager Sign-Off",
    reviewer: "Rajesh Khanna (Branch Loan Manager)",
    rationale:
      "CIBIL score is 790 with steady monthly salary at Infosys and zero late EMIs over 36 months. Three similar Indian loan approvals repaid cleanly on time.",
    outcome: "VERIFIED POSITIVE · LOAN REPAID ON TIME",
  },
  wire: {
    caseId: "CASE #IN-9104",
    category: "LATE-NIGHT UPI SAFETY HOLD",
    verdictLabel: "NEEDS REVIEW · HOLD",
    verdictTone: "escalated",
    exposure: "₹1,85,000 UPI Transfer",
    confidence: "91%",
    precedentMatch: "88% match to new-device UPI alerts",
    policyRule: "UPI-101 · Large Transfer & New Device Check",
    reviewer: "Sunita Deshpande (Fraud Safety Lead)",
    rationale:
      "Customer attempted an unusually large 2:10 AM UPI transfer above ₹1,00,000 from an unrecognized phone. Paused safely pending quick phone OTP verification.",
    outcome: "PROTECTED · OTP CHECK PENDING",
  },
};

export function LandingPage() {
  const { resolvedTheme, setTheme } = useTheme();
  const [mounted, setMounted] = useState(false);
  const isLightTheme = mounted && resolvedTheme === "light";

  const [activeCase, setActiveCase] = useState<DossierKey>("credit");
  const [schemaOpen, setSchemaOpen] = useState(false);
  const [connected, setConnected] = useState<boolean | null>(null);
  const [graphCounts, setGraphCounts] = useState<{
    decisions: number | null;
    nodes: number | null;
  }>({ decisions: null, nodes: null });

  const loadStatus = useCallback(async () => {
    try {
      const health = await getBackendHealth();
      setConnected(health.neo4j_connected);
      if (health.neo4j_connected) {
        const schema = await getGraphSchema();
        const totalNodes = Object.values(schema.node_counts || {}).reduce(
          (acc, n) => acc + n,
          0,
        );
        setGraphCounts({
          decisions: schema.node_counts?.Decision ?? null,
          nodes: totalNodes || null,
        });
      }
    } catch {
      setConnected(false);
    }
  }, []);

  useEffect(() => {
    setMounted(true);
    void loadStatus();
  }, [loadStatus]);

  const dossier = SAMPLE_DOSSIERS[activeCase];

  return (
    <div className="landing-shell">
      <SchemaDrawer open={schemaOpen} onOpenChange={setSchemaOpen} />

      <header className="landing-topbar">
        <div className="landing-container landing-topbar-inner">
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

          <nav className="landing-nav" aria-label="Landing navigation">
            <a href="#capabilities">Capabilities</a>
            <a href="#pipeline">Audit Pipeline</a>
            <a
              href="#schema"
              onClick={(e) => {
                e.preventDefault();
                setSchemaOpen(true);
              }}
            >
              Graph Schema
            </a>
          </nav>

          <div className="topbar-actions">
            <span
              className={`connection-pill connection-pill--${
                connected === null
                  ? "checking"
                  : connected
                    ? "connected"
                    : "database-unavailable"
              }`}
            >
              <span className="status-dot" />
              {connected === null
                ? "Checking"
                : connected
                  ? "Graph Online"
                  : "Offline"}
            </span>

            <button
              type="button"
              className="theme-toggle"
              aria-label={`Switch to ${isLightTheme ? "dark" : "light"} mode`}
              onClick={() => setTheme(isLightTheme ? "dark" : "light")}
            >
              {isLightTheme ? (
                <LuMoon aria-hidden="true" />
              ) : (
                <LuSun aria-hidden="true" />
              )}
            </button>

            <Link href="/workspace" className="landing-cta-btn">
              <span>Open Workspace</span>
              <LuArrowRight aria-hidden="true" />
            </Link>
          </div>
        </div>
      </header>

      <main className="landing-container">
        {/* Editorial Financial Hero */}
        <section className="landing-hero">
          <div>
            <div className="landing-kicker">
              <LuLandmark aria-hidden="true" />
              <span>INSTITUTIONAL DECISION GOVERNANCE</span>
            </div>

            <h1>
              Every credit, wire, and override backed by{" "}
              <em>verifiable context</em>.
            </h1>

            <p className="landing-hero-copy">
              Built for risk committees, underwriting desks, and compliance
              officers. Interrogate Neo4j precedent lineages, inspect human
              overrides, run read-only counterfactual policy simulations, and
              export SHA-256 audit dossiers from one desk.
            </p>

            <div className="landing-hero-actions">
              <Link
                href="/workspace"
                className="landing-cta-btn landing-primary-hero-btn"
              >
                <span>Launch Decision Desk</span>
                <LuArrowRight aria-hidden="true" />
              </Link>
              <button
                type="button"
                className="landing-secondary-btn"
                onClick={() => setSchemaOpen(true)}
              >
                <LuDatabase aria-hidden="true" />
                <span>Inspect Graph Schema</span>
              </button>
            </div>

            <div className="landing-ticker-strip">
              <div>
                <div className="landing-metric-value">
                  {graphCounts.decisions !== null
                    ? graphCounts.decisions.toLocaleString()
                    : "Hybrid"}
                </div>
                <div className="landing-metric-label">
                  {graphCounts.decisions !== null
                    ? "TRACED DECISIONS IN NEO4J"
                    : "SEMANTIC + FASTRP RECALL"}
                </div>
              </div>
              <div>
                <div className="landing-metric-value">
                  {graphCounts.nodes !== null
                    ? graphCounts.nodes.toLocaleString()
                    : "0-Write"}
                </div>
                <div className="landing-metric-label">
                  {graphCounts.nodes !== null
                    ? "CONNECTED ENTITIES & POLICIES"
                    : "READ-ONLY WHAT-IF SANDBOX"}
                </div>
              </div>
              <div>
                <div className="landing-metric-value">SHA-256</div>
                <div className="landing-metric-label">
                  CRYPTOGRAPHIC AUDIT DOSSIERS
                </div>
              </div>
            </div>
          </div>

          {/* Interactive Dossier Card */}
          <aside
            className="landing-dossier"
            aria-label="Interactive decision trace preview"
          >
            <div className="landing-dossier-head">
              <div>
                <div className="dossier-label">{dossier.caseId}</div>
                <div className="dossier-val">{dossier.category}</div>
              </div>
              <div className="landing-dossier-tabs" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeCase === "credit"}
                  className={activeCase === "credit" ? "active" : ""}
                  onClick={() => setActiveCase("credit")}
                >
                  Credit
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeCase === "wire"}
                  className={activeCase === "wire" ? "active" : ""}
                  onClick={() => setActiveCase("wire")}
                >
                  Wire AML
                </button>
              </div>
            </div>

            <div className="landing-dossier-body">
              <div className="dossier-row">
                <span className="dossier-label">Final Verdict</span>
                <span className={`dossier-verdict ${dossier.verdictTone}`}>
                  {dossier.verdictLabel}
                </span>
              </div>
              <div className="dossier-row">
                <span className="dossier-label">Exposure / Request</span>
                <span className="dossier-val">{dossier.exposure}</span>
              </div>
              <div className="dossier-row">
                <span className="dossier-label">Policy Rule</span>
                <span className="dossier-val">{dossier.policyRule}</span>
              </div>
              <div className="dossier-row">
                <span className="dossier-label">Graph Precedent</span>
                <span className="dossier-val">{dossier.precedentMatch}</span>
              </div>
              <div className="dossier-row">
                <span className="dossier-label">Sign-Off Authority</span>
                <span className="dossier-val">
                  {dossier.reviewer} · {dossier.confidence} conf
                </span>
              </div>

              <div className="dossier-rationale">{dossier.rationale}</div>

              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: "12px",
                  flexWrap: "wrap",
                }}
              >
                <span className="dossier-label">{dossier.outcome}</span>
                <Link
                  href="/workspace"
                  style={{
                    color: "var(--lime)",
                    fontSize: "12px",
                    fontWeight: 650,
                    textDecoration: "none",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "5px",
                  }}
                >
                  <span>Inspect live desk</span>
                  <LuArrowRight aria-hidden="true" />
                </Link>
              </div>
            </div>
          </aside>
        </section>

        {/* Ruled 2x2 Financial Capabilities Grid */}
        <section id="capabilities" className="landing-section">
          <div className="landing-section-head">
            <div>
              <div className="landing-section-eyebrow">
                CORE RISK CAPABILITIES
              </div>
              <h2>Built for high-stakes financial judgment</h2>
            </div>
            <p className="landing-section-sub">
              Combine vector similarity over reasoning text with structural
              FastRP graph topology—so AI recommendations never stand isolated
              from precedent or outcome history.
            </p>
          </div>

          <div className="finance-ledger-grid">
            <article className="finance-ledger-cell">
              <div className="finance-cell-index">
                <span>01 // UNDERWRITING</span>
                <LuGitBranch aria-hidden="true" />
              </div>
              <h3>Credit & Limit Exception Recall</h3>
              <p>
                Match incoming credit line and limit increase requests against
                structurally identical historical exceptions, weighted by
                verified loan repayment or default outcomes.
              </p>
              <span className="finance-cell-tag">
                Hybrid Vector + FastRP Topology
              </span>
            </article>

            <article className="finance-ledger-cell">
              <div className="finance-cell-index">
                <span>02 // COMPLIANCE & AML</span>
                <LuShieldAlert aria-hidden="true" />
              </div>
              <h3>Wire & Fraud Community Tracing</h3>
              <p>
                Trace shared transaction networks, beneficiary overlaps, and
                proximity to flagged accounts in real time before clearing
                cross-border wires or trading limit overrides.
              </p>
              <span className="finance-cell-tag">
                Multi-Hop Causal & Community Graph
              </span>
            </article>

            <article className="finance-ledger-cell">
              <div className="finance-cell-index">
                <span>03 // GOVERNANCE</span>
                <LuShieldCheck aria-hidden="true" />
              </div>
              <h3>Human Override & Outcome Ledger</h3>
              <p>
                Capture reviewer rationales whenever a risk officer overrides an
                AI verdict, then record real-world outcomes so future precedent
                scoring learns from actual financial performance.
              </p>
              <span className="finance-cell-tag">
                Closed-Loop Outcome Calibration
              </span>
            </article>

            <article className="finance-ledger-cell">
              <div className="finance-cell-index">
                <span>04 // SIMULATION</span>
                <LuFlaskConical aria-hidden="true" />
              </div>
              <h3>Counterfactual What-If & Policy Backtest</h3>
              <p>
                Stress-test policy threshold changes across historical cases or
                find exact tipping points for individual rejections in an
                in-memory sandbox that never mutates production data.
              </p>
              <span className="finance-cell-tag">
                Strict Zero-Mutation Sandbox
              </span>
            </article>
          </div>
        </section>

        {/* 4-Stage Institutional Audit Pipeline */}
        <section id="pipeline" className="landing-section">
          <div className="landing-section-head">
            <div>
              <div className="landing-section-eyebrow">AUDIT ARCHITECTURE</div>
              <h2>From query to regulator-ready dossier</h2>
            </div>
            <p className="landing-section-sub">
              Every step executed by the AI desk and human reviewer stays
              linked in Neo4j and inspectable on demand inside the glassmorphic
              Context Graph overlay.
            </p>
          </div>

          <div className="pipeline-grid">
            <div className="pipeline-step">
              <span className="pipeline-num">STAGE 01</span>
              <h4>Policy & Entity Lookup</h4>
              <p>
                Resolves customer exposure, active alerts, credit profile, and
                applicable institutional rules.
              </p>
            </div>
            <div className="pipeline-step">
              <span className="pipeline-num">STAGE 02</span>
              <h4>Precedent & Graph Recall</h4>
              <p>
                Surfaces adverse outcome warnings and structurally similar past
                cases with causal chains.
              </p>
            </div>
            <div className="pipeline-step">
              <span className="pipeline-num">STAGE 03</span>
              <h4>Human Sign-Off & Trace</h4>
              <p>
                Risk officer confirms or overrides the AI recommendation with
                an auditable written rationale.
              </p>
            </div>
            <div className="pipeline-step">
              <span className="pipeline-num">STAGE 04</span>
              <h4><LuFileCheck2 style={{ display: "inline", marginRight: 6 }} />SHA-256 PDF Export</h4>
              <p>
                Exports a tamper-evident audit dossier complete with embedded
                context graph snapshot.
              </p>
            </div>
          </div>
        </section>

        <section className="landing-bottom-cta">
          <div>
            <h2>Ready to inspect live financial decisions?</h2>
            <p>
              Open the 2-column Decision Desk with side-by-side AI evaluation,
              compact Decision Trace, and glassmorphic Context Graph overlay.
            </p>
          </div>
          <Link
            href="/workspace"
            className="landing-cta-btn landing-primary-hero-btn"
          >
            <span>Enter Decision Workspace</span>
            <LuArrowRight aria-hidden="true" />
          </Link>
        </section>
      </main>
    </div>
  );
}
