# Complete Guide to Installing & Running Context Graph

Everything needed to configure, install, seed Indian INR data, launch, test, benchmark, and troubleshoot **Context Graph** natively (without Docker) on Windows PowerShell or macOS/Linux.

---

## 1. Prerequisites

Verify Python and Node.js are installed:

```powershell
python --version   # Needs Python 3.11+ (tested on Python 3.13)
node -v            # Needs Node.js 18+
npm -v             # Comes with Node.js
```

You also need:
- A **Neo4j AuraDB / AuraDS** instance (connection URI such as `neo4j+s://xxxx.databases.neo4j.io`) or local Neo4j 5+ database.
- A **Google Gemini API Key** (from Google AI Studio) for chat & `768d` text embeddings.
- Optional automatic fallback LLM key (used seamlessly if Gemini hits quota limits or times out):
  - **Groq Cloud API Key** (`GROQ_API_KEY`, auto-configures `openai/gpt-oss-120b`), or
  - **xAI Grok API Key** (`GROK_API_KEY`, defaults to `grok-3-mini`).

---

## 2. Create the `.env` Configuration File

Copy `.env.example` or create a `.env` file in the **project root folder** (`context-graph-demo-ui-change/.env`):

```env
# Neo4j AuraDB Connection
NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

# Google Gemini API Key(s) — comma-separated or numbered keys auto-rotate on quota/errors
GOOGLE_API_KEY=your_google_api_key
# GOOGLE_API_KEYS=key_1,key_2

# Optional Gemini model overrides
# GEMINI_CHAT_MODEL=gemini-2.5-flash
# GEMINI_EMBEDDING_MODEL=gemini-embedding-001
# GEMINI_EMBEDDING_DIMENSIONS=768
# GEMINI_TIMEOUT=30.0

# Optional Fallback LLM (automatically takes over if Gemini fails or hits rate limits)
# Option A: Groq Cloud (auto-detected when GROQ_API_KEY is set or key starts with gsk_)
# GROQ_API_KEY=your_groq_api_key
# GROQ_CHAT_MODEL=openai/gpt-oss-120b
# GROQ_BASE_URL=https://api.groq.com/openai/v1
#
# Option B: xAI Grok
# GROK_API_KEY=your_xai_grok_api_key
# GROK_CHAT_MODEL=grok-3-mini
# GROK_BASE_URL=https://api.x.ai/v1

# Frontend API URL (defaults cleanly to http://localhost:8000 in local dev)
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## 3. First-Time Installation

### Option A: Windows (PowerShell)

Run from the **project root** (`context-graph-demo-ui-change`):

```powershell
# 1. Create virtualenv & install Backend dependencies (includes numpy, reportlab, pillow & truststore)
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -e . truststore

# 2. Install Frontend dependencies
cd ..\frontend
npm install
cd ..
```

### Option B: macOS / Linux (Bash)

Run from the **project root**:

```bash
# 1. Create virtualenv & install Backend dependencies
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .

# 2. Install Frontend dependencies
cd ../frontend
npm install
cd ..
```

---

## 4. Seed Clean Indian INR (`₹`) Data (Recommended for Fresh / Reset Databases)

`generate_indian_data.py` clears existing demo nodes cleanly, verifies vector/uniqueness indexes, and seeds **283 nodes** and **599 relationships** with plain-English Indian banking workflows (`25` People including *Ashik Hegde*, *Aarav Sharma*, *Priya Nair*, *Vikram Patel*; `45` INR accounts; `105` INR transactions; `8` Indian compliance/RBI/SEBI/UPI rules; `60` decisions with embeddings, human reviews & outcomes).

**Windows (PowerShell):**
```powershell
backend\.venv\Scripts\python.exe backend\scripts\generate_indian_data.py
```

**macOS / Linux:**
```bash
cd backend && source .venv/bin/activate && python scripts/generate_indian_data.py && cd ..
```

*(Note: Skip this step if you already have live production/demo records you wish to keep.)*

---

## 5. Run the Project (Native — No Docker)

Open **two terminal windows** in the project root directory.

### Terminal 1 — Start the FastAPI Backend (`http://localhost:8000`)

**Windows (PowerShell):**
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

**macOS / Linux:**
```bash
cd backend
source .venv/bin/activate
uvicorn app.main:app --port 8000
```

Wait until you see:
```text
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Terminal 2 — Start the Next.js Frontend (`http://localhost:3000`)

**Windows (PowerShell) or macOS / Linux:**
```powershell
cd frontend
npm run dev
```

Open **http://localhost:3000** (or jump straight to **http://localhost:3000/workspace**).

---

### Quick Windows One-Liner (Starts Backend in New Window + Frontend Here)

From the **project root** in PowerShell:

```powershell
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PWD\backend'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000"
cd frontend; npm run dev
```

*(Optionally run `cd frontend; npm run build; npm run start` instead of `npm run dev` for an optimized production bundle.)*

---

## 6. Automated Tests, TIB Benchmark & Health Checks

### 1. Run Backend Unit Tests (`14` tests)
Tests Gemini → Groq/Grok failover, Cypher keyword fallback, TIB `beta` monotonicity, duplicate pruning, multi-hop bridge preservation, missing-embedding fallback, and bypass mode:
```powershell
backend\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```

### 2. Run Reproducible TIB Compression Benchmark
Evaluates 5 representative multi-hop financial queries across `Low (0.25)`, `Balanced (0.50)`, and `Tight (1.00)` vs. uncompressed baseline (`0.00`):
```powershell
# Against live Neo4j AuraDB (automatically falls back to deterministic fixture if offline)
backend\.venv\Scripts\python.exe backend\scripts\benchmark_tib.py

# Or explicitly force deterministic offline mock fixture:
backend\.venv\Scripts\python.exe backend\scripts\benchmark_tib.py --mock
```

### 3. Verify Live Endpoints & Frontend Build
```powershell
# Verify Backend, Neo4j connectivity & configured LLM providers
Invoke-RestMethod -Uri "http://localhost:8000/health"

# Verify Frontend routes return HTTP 200
(Invoke-WebRequest -UseBasicParsing -Uri "http://localhost:3000").StatusCode
(Invoke-WebRequest -UseBasicParsing -Uri "http://localhost:3000/workspace").StatusCode

# Test read-only TIB compression preview directly (0 Neo4j writes, 0 LLM calls)
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/api/tib/compress-preview" -ContentType "application/json" -Body '{"query":"Approve Aarav Sharma personal loan?","tib_enabled":true,"tib_beta":0.5}'

# TypeScript & production build check
cd frontend
npx tsc --noEmit
npm run build
cd ..
```

---

## 7. Quick Walkthrough of Implemented Features

1. **Overview Landing & Workspace (`/`, `/workspace`):**
   - Start at **http://localhost:3000** for a clean executive overview and sample Indian INR dossiers, then click into `/workspace`.
2. **AI Assistant + TIB Compression (`Low` / `Balanced` / `Tight`):**
   - Above the chat box, toggle **TIB Compression: ON / OFF** and pick **Low**, **Balanced**, or **Tight** (or leave `Balanced` active by default).
   - Click any Indian INR starter prompt (e.g., *Aarav Sharma ₹4,50,000 personal loan*, *Ashik Hegde profile & history*, *Priya Nair ₹1,65,000 late-night UPI*, or *Vikram Patel ₹12,50,000 business loan*).
   - Watch the **Compression Telemetry** bar and **Decision Trace → TIB Card** show raw vs. compressed tokens, `% Tokens Saved`, kept/bridge/pruned node counts, and expandable keep/drop reasons.
3. **2D & 3D Context Graph with Ghosted Pruned Overlay:**
   - Click **Context Graph** (topbar) or **View Graph** (Decision Trace). Switch smoothly between **2D** and **3D**.
   - Use **Ghosted / Show Pruned (N)** in the modal header to toggle semi-transparent pruned candidate nodes, and click any node to inspect its properties and TIB marginal-gain score (`ΔI`).
4. **Human Review + Real-World Outcome Learning Loop:**
   - Submit **Approve**, **Reject**, or **Escalate** directly from the chat review card with your reviewer name and rationale; overrides are highlighted automatically and saved back to Neo4j + vector memory.
   - Later, open **Decision Trace → All Decisions**, pick any decision, and record its **Real-World Outcome** (*Loan Repaid*, *Loan Defaulted*, *Fraud Confirmed*, *False Positive*, *Compliant / No Issue*).
5. **What-If Explorer (Read-Only Sandbox in INR `₹`):**
   - Click **What-If** in the topbar or inside any Decision Trace. Test individual customer amounts/risks with **Show Me How This Gets Approved**, or backtest modified company policy limits across past decisions with zero DB writes.
6. **One-Click Regulator-Ready Audit Dossier PDF:**
   - Click **Audit PDF** on any evaluated chat card or Decision Trace to download `Audit_Dossier_<DecisionID>_<Date>.pdf` with a visual proof graph, compliance rules, cited precedents, chronological AI reasoning trace, and SHA-256 checksum footer.

---

## 8. Troubleshooting

- **Windows Neo4j Aura TLS / DNS issues**:
  - Ensure `truststore` is installed inside `backend\.venv`:
    ```powershell
    backend\.venv\Scripts\pip.exe install truststore
    ```
  - Confirm the AuraDB instance is **Running** (not Paused) in Neo4j Console and `NEO4J_URI` matches `.env`.
- **Gemini quota or rate-limit errors (`429 RESOURCE_EXHAUSTED`)**:
  - Add multiple keys under `GOOGLE_API_KEYS=key1,key2` or configure `GROQ_API_KEY` / `GROK_API_KEY` in `.env` so `LLMFallbackClient` automatically fails over without interrupting chat.
  - Keeping **TIB Compression: ON** (`Balanced` or `Tight`) significantly reduces prompt tokens per turn, helping stay within tighter free-tier TPM limits (e.g., Groq's 8,000 TPM cap).
- **Port `8000` or `3000` already in use (Windows PowerShell)**:
  ```powershell
  Get-NetTCPConnection -LocalPort 8000,3000 -State Listen | Select-Object LocalPort, OwningProcess
  Stop-Process -Id <PID> -Force
  ```
- **Stop both running servers**:
  - Press `Ctrl + C` in each terminal window.
