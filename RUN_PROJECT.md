# Complete Guide to Installing & Running Context Graph

Everything needed to configure, install, seed, launch, verify, and troubleshoot the **Context Graph** project natively (without Docker) on Windows PowerShell or macOS/Linux.

---

## 1. Prerequisites

Check that the required tools are installed before starting:

```powershell
python --version   # Needs Python 3.11+ (tested on 3.13)
node -v            # Needs Node.js 18+
npm -v             # Comes with Node.js
```

You also need:
- A **Neo4j AuraDB / AuraDS** instance (connection URI like `neo4j+s://xxxx.databases.neo4j.io`) or local Neo4j 5+ database.
- A **Google Gemini API Key** (from Google AI Studio).

---

## 2. Create the `.env` Configuration File

Create a file named `.env` in the **project root folder** (`context-graph-demo-ui-change/.env`) with your credentials:

```env
# Neo4j Connection
NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j

# Google Gemini API Key (comma-separate multiple keys in GEMINI_API_KEYS for automatic rotation)
GEMINI_API_KEY=your_gemini_api_key
# GEMINI_API_KEYS=key1,key2

# Optional model defaults
GEMINI_CHAT_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIMENSIONS=768
```

> **Note:** Keep `NEXT_PUBLIC_API_URL` unset for local development; the Next.js frontend uses its local proxy configuration cleanly on `localhost`.

---

## 3. First-Time Installation

### Option A: Windows (PowerShell)

Run from the **project root** (`context-graph-demo-ui-change`):

```powershell
# 1. Install Backend dependencies (includes reportlab, pillow for Audit PDFs & truststore for Windows Neo4j Aura TLS)
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -e . truststore

# 2. Return to root and install Frontend dependencies
cd ..\frontend
npm install
cd ..
```

### Option B: macOS / Linux (Bash)

Run from the **project root**:

```bash
# 1. Install Backend dependencies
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

## 4. Seed Sample Data (Only Needed for a Fresh / Empty Neo4j Database)

Skip this section if your Neo4j instance already contains customers, policies, and decisions.

When the backend starts for the first time, `app.main` automatically creates required constraints and vector/property indexes via `context_graph_client.ensure_indexes()`. To populate sample financial data:

**Windows (PowerShell):**
```powershell
cd backend
.\.venv\Scripts\python.exe scripts\generate_sample_data.py
# Optional domain dataset (RBI/SEBI/NPCI/Ashik entities & policies):
.\.venv\Scripts\python.exe scripts\seed_ashik_data.py
cd ..
```

**macOS / Linux:**
```bash
cd backend
source .venv/bin/activate
python scripts/generate_sample_data.py
# Optional domain dataset:
python scripts/seed_ashik_data.py
cd ..
```

---

## 5. Run the Project (No Docker Required)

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

Open **http://localhost:3000** in your browser.

---

### Quick Windows One-Liner (Launches Backend in New Window + Frontend Here)

From the **project root** in PowerShell:

```powershell
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PWD\backend'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000"
cd frontend; npm run dev
```

*(Optionally run `cd frontend; npm run build; npm run start` instead of `npm run dev` if you want the optimized production server.)*

---

## 6. Verify Everything Is Working

Run these checks in a separate PowerShell terminal while both servers are running:

```powershell
# 1. Verify Backend & Neo4j connectivity
Invoke-RestMethod -Uri "http://localhost:8000/health"
# Expected output: status = healthy, neo4j_connected = True

# 2. Verify Frontend responds HTTP 200
(Invoke-WebRequest -UseBasicParsing -Uri "http://localhost:3000").StatusCode
# Expected output: 200

# 3. Verify TypeScript & Next.js production build
cd frontend
npx tsc --noEmit
npm run build
cd ..
```

If any existing historical decisions are missing text embeddings, backfill them once:

```powershell
Invoke-RestMethod -Method POST -Uri "http://localhost:8000/api/embeddings/batch-update?limit=100"
```

---

## 7. Quick Walkthrough of Implemented Features

1. **AI Assistant & Dynamic Context Graph**:
   - Ask a question (e.g., *"A customer wants to make a $15,000 wire transfer. What policies apply and are there similar past decisions?"*).
   - Watch the middle **Context Graph** (switchable between **2D** and **3D**) and right **Decision Trace** update cleanly per query, alongside the plain-language **"In Simple Words"** summary.
2. **Human Review + Real-World Outcome Learning Loop**:
   - In chat, choose **Approve**, **Reject**, or **Escalate**, enter your reviewer name/role + rationale, and submit (overrides are highlighted automatically and saved into Neo4j + vector search).
   - Open **Decision Trace → All Decisions**, pick any decision, and record its **Real-World Outcome** (*Loan Repaid*, *Loan Defaulted*, *Fraud Confirmed*, *False Positive*, *Compliant*). Future AI evaluations automatically learn from those outcomes.
3. **What-If Explorer (Safe Read-Only Sandbox)**:
   - Click **What-If Explorer** in the top navigation bar (or **Try What-If** inside a Decision Trace).
   - **1. Test One Decision**: Move sliders, toggle warning signs, or click **Show Me How This Gets Approved** for instant live counterfactual answers without modifying the database.
   - **2. Test a Company Rule**: Adjust a policy's maximum dollar limit or risk tolerance and check historical impact across past cases.
4. **One-Click Audit Dossier PDF**:
   - Click **Download Audit PDF** on any evaluated chat card, Decision Trace detail view, or decision list card to download `Audit_Dossier_<DecisionID>_<Date>.pdf` complete with proof graph snapshot, compliance checks, cited precedents, chronological AI reasoning steps, and a SHA-256 tamper-evident footer.

---

## 8. Troubleshooting

- **`Failed to DNS resolve` / Neo4j SSL certificate verification failure on Windows**:
  - Make sure `truststore` is installed inside `backend\.venv`:
    ```powershell
    backend\.venv\Scripts\pip.exe install truststore
    ```
  - Check that `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD` in `.env` match your active Neo4j AuraDB instance (and confirm the AuraDB instance is **Running**, not Paused, in Neo4j Console).
- **Port `8000` or `3000` already in use (Windows PowerShell)**:
  ```powershell
  Get-NetTCPConnection -LocalPort 8000,3000 | Select-Object LocalPort, OwningProcess
  Stop-Process -Id <PID> -Force
  ```
- **API quota / rate-limit errors from Gemini**:
  - Add multiple comma-separated keys under `GEMINI_API_KEYS=key1,key2` in `.env` so `backend/app/gemini_pool.py` automatically rotates keys.
- **Stop both running servers**:
  - Press `Ctrl + C` in each terminal window.
