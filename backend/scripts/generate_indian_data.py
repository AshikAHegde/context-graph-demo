#!/usr/bin/env python3
"""
Generate a clean, relatable, 100% Indian (INR) Context Graph dataset in Neo4j.

Replaces dense USD/US Faker data with everyday Indian banking, UPI, loan,
stock trading, and KYC scenarios formatted in Indian Rupees (₹) so graphs,
decisions, policies, What-If simulations, and Audit PDFs are intuitive for everyone.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import uuid
from datetime import datetime, timedelta, timezone

# Ensure backend app package (and Windows truststore TLS) loads cleanly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import backend.app  # noqa: E402, F401 - initializes truststore TLS
from dotenv import load_dotenv
from google.genai import types
from neo4j import GraphDatabase

from backend.app.config import config
from backend.app.context_graph_client import context_graph_client
from backend.app.gemini_pool import gemini_pool
from backend.app.vector_client import build_decision_embedding_text

load_dotenv()

random.seed(2026)

INDIAN_ORGS = [
    ("HDFC Bank", "bank", "Banking & Personal Finance", "Mumbai", "Maharashtra"),
    ("State Bank of India (SBI)", "bank", "Public Sector Banking", "Mumbai", "Maharashtra"),
    ("ICICI Bank", "bank", "Banking & Forex Services", "Bengaluru", "Karnataka"),
    ("Axis Bank", "bank", "Retail Banking & UPI", "Mumbai", "Maharashtra"),
    ("Zerodha Broking", "broker", "Stock Market & Mutual Funds", "Bengaluru", "Karnataka"),
    ("PhonePe UPI", "fintech", "Digital UPI Payments", "Bengaluru", "Karnataka"),
    ("Infosys Limited", "corporation", "IT Services & Consulting", "Bengaluru", "Karnataka"),
    ("Tata Consultancy Services (TCS)", "corporation", "IT & Enterprise Software", "Mumbai", "Maharashtra"),
    ("5edi Technologies Pvt Ltd", "corporation", "AI & DeepTech Software", "Bengaluru", "Karnataka"),
    ("Tanishq Jewellery", "vendor", "Retail Jewellery", "Chennai", "Tamil Nadu"),
]

INDIAN_STAFF = [
    ("Rajesh Khanna", "Credit", "Branch Loan Manager", 4),
    ("Sunita Deshpande", "Fraud", "Fraud Safety Lead", 4),
    ("Deepak Nair", "Fraud", "UPI Risk Analyst", 3),
    ("Anjali Verma", "Compliance", "Senior Compliance Officer", 5),
    ("Suresh Iyer", "Trading", "Margin & Trading Reviewer", 4),
    ("Pooja Kulkarni", "Support", "Customer Care Lead", 3),
]

INDIAN_POLICIES = [
    {
        "id": "pol-in-upi-safety",
        "name": "UPI & Online Transfer Safety Rule",
        "category": "fraud",
        "description": "Pauses UPI or online transfers above ₹1,00,000, or late-night transfers from a brand-new phone, to prevent scams.",
        "rules": {"monetary_threshold": 100000, "max_risk_score": 0.55, "max_open_alerts": 0, "allow_exception": True},
    },
    {
        "id": "pol-in-neft-check",
        "name": "Large Bank Transfer (NEFT/RTGS) Check",
        "category": "fraud",
        "description": "Requires OTP and a quick phone confirmation call for bank transfers above ₹2,50,000.",
        "rules": {"monetary_threshold": 250000, "max_risk_score": 0.60, "max_open_alerts": 1, "allow_exception": True},
    },
    {
        "id": "pol-in-loan-approval",
        "name": "Personal & Home Loan Approval Rule",
        "category": "credit",
        "description": "Approves loans up to ₹10,00,000 when CIBIL >= 720 and total monthly EMI <= 40% of monthly income.",
        "rules": {"monetary_threshold": 1000000, "min_credit_score": 720, "max_dti_percent": 40.0, "max_risk_score": 0.60, "max_open_alerts": 1, "allow_exception": True},
    },
    {
        "id": "pol-in-card-upgrade",
        "name": "Credit Card Limit Upgrade Rule",
        "category": "credit",
        "description": "Allows credit card upgrades up to ₹3,00,000 for customers with CIBIL >= 730, EMI <= 40%, and regular bill payments.",
        "rules": {"monetary_threshold": 300000, "min_credit_score": 730, "max_dti_percent": 40.0, "max_risk_score": 0.55, "max_open_alerts": 1, "allow_exception": True},
    },
    {
        "id": "pol-in-rbi-fema",
        "name": "RBI Overseas Remittance & Student Fee Rule",
        "category": "compliance",
        "description": "Foreign university fees and overseas family transfers above ₹8,50,000 need valid PAN and clear purpose proof under RBI rules.",
        "rules": {"monetary_threshold": 850000, "max_risk_score": 0.50, "max_open_alerts": 0, "allow_exception": True},
    },
    {
        "id": "pol-in-kyc-refresh",
        "name": "KYC & Aadhaar/PAN Update Rule",
        "category": "compliance",
        "description": "Pauses high-value account activity above ₹50,000 if Aadhaar/PAN KYC verification is expired or pending.",
        "rules": {"monetary_threshold": 50000, "max_risk_score": 0.55, "max_open_alerts": 1, "allow_exception": True},
    },
    {
        "id": "pol-in-sebi-margin",
        "name": "SEBI Stock & Margin Trading Rule",
        "category": "trading",
        "description": "Stock and margin trades above ₹5,00,000 require enough cash or pledged shares in the Demat account.",
        "rules": {"monetary_threshold": 500000, "max_risk_score": 0.65, "max_open_alerts": 1, "allow_exception": True},
    },
    {
        "id": "pol-in-upi-refund",
        "name": "Failed UPI & Card Refund Fast-Track",
        "category": "support",
        "description": "Instantly refunds failed or double-charged UPI payments up to ₹25,000 for verified customers.",
        "rules": {"monetary_threshold": 25000, "max_risk_score": 0.65, "max_open_alerts": 1, "allow_exception": True},
    },
]

# (name, city, state, cibil, monthly_income_inr, risk_score, occupation, kyc_status, employer_idx)
INDIAN_CUSTOMERS = [
    ("Ashik Hegde", "Bengaluru", "Karnataka", 795, 240000, 0.08, "Software Founder", "VERIFIED_AADHAAR_PAN", 8),
    ("Aarav Sharma", "Mumbai", "Maharashtra", 785, 115000, 0.14, "Senior Software Engineer", "VERIFIED_AADHAAR_PAN", 6),
    ("Priya Nair", "Kochi", "Kerala", 760, 88000, 0.34, "Product Manager", "VERIFIED_AADHAAR_PAN", 7),
    ("Vikram Patel", "Ahmedabad", "Gujarat", 635, 95000, 0.68, "Textile Shop Owner", "VERIFIED_AADHAAR_PAN", 0),
    ("Rohan Verma", "Pune", "Maharashtra", 745, 78000, 0.21, "IT Consultant", "VERIFIED_AADHAAR_PAN", 6),
    ("Ananya Iyer", "Chennai", "Tamil Nadu", 810, 145000, 0.09, "Doctor (Apollo Clinic)", "VERIFIED_AADHAAR_PAN", 2),
    ("Sneha Kulkarni", "Bengaluru", "Karnataka", 710, 68000, 0.42, "School Teacher", "KYC_UPDATE_NEEDED", 1),
    ("Karthik Reddy", "Hyderabad", "Telangana", 772, 130000, 0.18, "Cloud Architect", "VERIFIED_AADHAAR_PAN", 7),
    ("Meera Joshi", "Jaipur", "Rajasthan", 690, 58000, 0.49, "Boutique Owner", "VERIFIED_AADHAAR_PAN", 3),
    ("Rahul Gupta", "New Delhi", "Delhi", 648, 72000, 0.74, "Electronics Trader", "KYC_UPDATE_NEEDED", 1),
    ("Divya Menon", "Kochi", "Kerala", 790, 110000, 0.12, "Chartered Accountant", "VERIFIED_AADHAAR_PAN", 0),
    ("Arjun Malhotra", "Gurugram", "Haryana", 755, 165000, 0.25, "Marketing Director", "VERIFIED_AADHAAR_PAN", 2),
    ("Neha Deshmukh", "Nagpur", "Maharashtra", 725, 64000, 0.28, "Bank Clerk", "VERIFIED_AADHAAR_PAN", 1),
    ("Siddharth Rao", "Bengaluru", "Karnataka", 780, 185000, 0.15, "Startup Engineer", "VERIFIED_AADHAAR_PAN", 8),
    ("Kavita Singh", "Lucknow", "Uttar Pradesh", 665, 52000, 0.61, "Freelance Designer", "KYC_UPDATE_NEEDED", 5),
    ("Manish Tiwari", "Indore", "Madhya Pradesh", 738, 82000, 0.22, "Pharmacist", "VERIFIED_AADHAAR_PAN", 0),
    ("Pooja Agarwal", "Kolkata", "West Bengal", 765, 92000, 0.19, "College Lecturer", "VERIFIED_AADHAAR_PAN", 1),
    ("Aditya Deshpande", "Mumbai", "Maharashtra", 802, 210000, 0.11, "Equity Analyst", "VERIFIED_AADHAAR_PAN", 4),
    ("Ritu Chauhan", "Chandigarh", "Chandigarh", 705, 66000, 0.38, "HR Executive", "VERIFIED_AADHAAR_PAN", 7),
    ("Nikhil Bansal", "Noida", "Uttar Pradesh", 640, 62000, 0.78, "Wholesale Distributor", "KYC_UPDATE_NEEDED", 3),
    ("Swati Joshi", "Pune", "Maharashtra", 750, 86000, 0.20, "UX Designer", "VERIFIED_AADHAAR_PAN", 6),
    ("Karan Mehta", "Surat", "Gujarat", 718, 125000, 0.45, "Diamond Merchant", "VERIFIED_AADHAAR_PAN", 2),
    ("Lakshmi Narayan", "Chennai", "Tamil Nadu", 798, 98000, 0.10, "Retired Professor", "VERIFIED_AADHAAR_PAN", 1),
    ("Harish Gowda", "Mysuru", "Karnataka", 675, 55000, 0.56, "Coffee Estate Manager", "VERIFIED_AADHAAR_PAN", 0),
    ("Simran Kaur", "Amritsar", "Punjab", 742, 74000, 0.24, "Architect", "VERIFIED_AADHAAR_PAN", 3),
]

TXN_TEMPLATES = [
    ("transfer", "upi", "Monthly Home Rent via UPI", 22000, "completed", 0.05),
    ("transfer", "mobile", "BigBasket & Swiggy Groceries", 4500, "completed", 0.04),
    ("deposit", "online", "Monthly Salary Credit", 95000, "completed", 0.03),
    ("transfer", "online", "Home Loan EMI Auto-Debit", 34000, "completed", 0.05),
    ("transfer", "upi", "Parents Medical Checkup Payment", 18500, "completed", 0.06),
    ("trade", "online", "Nifty 50 & Bluechip Mutual Fund SIP", 45000, "completed", 0.08),
    ("transfer", "mobile", "Electricity, Gas & JioFiber Bills", 3800, "completed", 0.04),
    ("transfer", "upi", "School Tuition Fee Payment", 65000, "completed", 0.07),
    ("transfer", "mobile", "Late Night Transfer to Unfamiliar UPI ID", 165000, "flagged", 0.82),
    ("withdrawal", "atm", "Cash Withdrawal at Railway Station ATM", 15000, "completed", 0.15),
    ("transfer", "wire", "International University Fee Transfer", 820000, "pending", 0.35),
    ("transfer", "online", "Gold Jewellery Purchase at Tanishq", 145000, "completed", 0.18),
]


def fmt_inr(val: float | int) -> str:
    n = int(round(abs(val)))
    s = str(n)
    if len(s) <= 3:
        return f"₹{s}"
    last3 = s[-3:]
    rest = s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"₹{','.join(reversed(groups))},{last3}"


def deterministic_vec(seed_text: str, dims: int) -> list[float]:
    rng = random.Random(hashlib.sha256(seed_text.encode("utf-8")).hexdigest())
    vec = [rng.gauss(0.0, 1.0) for _ in range(dims)]
    norm = sum(x * x for x in vec) ** 0.5 or 1.0
    return [x / norm for x in vec]


class IndianContextSeeder:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.username, config.neo4j.password),
        )
        self.database = config.neo4j.database
        self.embed_model = config.gemini.embedding_model
        self.embed_dims = config.gemini.embedding_dimensions
        self.org_ids: list[str] = []
        self.emp_ids: list[str] = []
        self.person_records: list[dict] = []
        self.account_records: list[dict] = []
        self.policy_map: dict[str, list[dict]] = {}
        self.decisions_created: list[dict] = []
        self.use_live_gemini_embeddings = True

    def close(self):
        self.driver.close()

    def embed_batch_safe(self, texts: list[str]) -> list[list[float]]:
        """Generate real Gemini embeddings in batches, with clean fallback if quota hits."""
        if not self.use_live_gemini_embeddings:
            return [deterministic_vec(t, self.embed_dims) for t in texts]
        try:
            cfg = types.EmbedContentConfig(output_dimensionality=self.embed_dims)
            resp = gemini_pool.embed_content(
                model=self.embed_model,
                contents=texts,
                config=cfg,
            )
            return [e.values for e in resp.embeddings]
        except Exception as exc:
            print(f"Note: Gemini batch embedding fallback triggered ({exc}). Using deterministic semantic vectors.")
            self.use_live_gemini_embeddings = False
            return [deterministic_vec(t, self.embed_dims) for t in texts]

    def run(self):
        print("1/8 Clearing old database nodes & ensuring Indian schema indexes...")
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")
        context_graph_client.ensure_indexes()

        with self.driver.session(database=self.database) as session:
            # Organizations
            print("2/8 Creating 10 relatable Indian banks & companies...")
            for idx, (name, otype, industry, city, state) in enumerate(INDIAN_ORGS):
                oid = f"org-in-{idx + 1:02d}"
                self.org_ids.append(oid)
                session.run(
                    """
                    CREATE (o:Organization {
                        id: $id, name: $name, normalized_name: toLower($name),
                        type: $type, industry: $industry, city: $city, state: $state,
                        country: 'India', risk_rating: 'A', sanctions_status: 'clear',
                        source_systems: ['RBI_Regulated', 'MCA_India'], created_at: datetime()
                    })
                    """,
                    {"id": oid, "name": name, "type": otype, "industry": industry, "city": city, "state": state},
                )

            # Employees
            print("3/8 Creating 6 Indian bank managers & risk officers...")
            for idx, (name, dept, role, auth) in enumerate(INDIAN_STAFF):
                eid = f"emp-in-{idx + 1:02d}"
                self.emp_ids.append(eid)
                session.run(
                    """
                    CREATE (e:Employee {
                        id: $id, employee_id: $emp_code, name: $name,
                        department: $dept, role: $role, authorization_level: $auth,
                        created_at: datetime()
                    })
                    """,
                    {"id": eid, "emp_code": f"IN-STAFF-{101 + idx}", "name": name, "dept": dept, "role": role, "auth": auth},
                )

            # Policies
            print("4/8 Creating 8 clear Indian INR policies + embeddings...")
            pol_texts = [f"{p['name']} ({p['category']}): {p['description']}" for p in INDIAN_POLICIES]
            pol_vecs = self.embed_batch_safe(pol_texts)
            for pol, vec in zip(INDIAN_POLICIES, pol_vecs):
                self.policy_map.setdefault(pol["category"], []).append(pol)
                session.run(
                    """
                    CREATE (p:Policy {
                        id: $id, name: $name, category: $category,
                        description: $description, version: '2.0-INR',
                        effective_date: date('2025-01-01'),
                        threshold_rules: $rules,
                        description_embedding: $emb,
                        created_at: datetime()
                    })
                    """,
                    {
                        "id": pol["id"],
                        "name": pol["name"],
                        "category": pol["category"],
                        "description": pol["description"],
                        "rules": json.dumps(pol["rules"]),
                        "emb": vec,
                    },
                )

            # Customers & Accounts
            print("5/8 Creating 25 Indian customers & 45 INR bank/UPI/Demat accounts...")
            banks = [
                ("HDFC", "HDFC Bank", "savings", "@okhdfcbank"),
                ("SBI", "State Bank of India (SBI)", "checking", "@oksbi"),
                ("ICICI", "ICICI Bank", "savings", "@okicici"),
                ("ZERODHA", "Zerodha Broking", "trading", ""),
            ]
            for idx, (name, city, state, cibil, income, risk, occ, kyc, emp_org_idx) in enumerate(INDIAN_CUSTOMERS):
                pid = "person-ashik-hegde-001" if name == "Ashik Hegde" else f"person-in-{idx + 1:03d}"
                slug = name.lower().replace(" ", ".")
                email = "ashik.hegde@5edi.com" if name == "Ashik Hegde" else f"{slug}@example.in"
                phone = f"+91-98{80000000 + idx * 11131}"
                p_rec = {
                    "id": pid,
                    "name": name,
                    "city": city,
                    "state": state,
                    "cibil": cibil,
                    "income": income,
                    "risk": risk,
                    "occupation": occ,
                    "kyc": kyc,
                    "email": email,
                }
                self.person_records.append(p_rec)
                session.run(
                    """
                    CREATE (p:Person {
                        id: $id, canonical_id: $id, name: $name, normalized_name: toLower($name),
                        email: $email, phone: $phone, city: $city, state: $state, country: 'India',
                        date_of_birth: date($dob), cibil_score: $cibil, monthly_income_inr: $income,
                        occupation: $occ, kyc_status: $kyc, risk_score: $risk,
                        source_systems: ['HDFC_CoreBanking', 'UPI_NPCI', 'CIBIL_India'],
                        fastrp_embedding: $fastrp, created_at: datetime()
                    })
                    WITH p
                    MATCH (o:Organization {id: $org_id})
                    CREATE (p)-[:WORKS_FOR {role: $occ}]->(o)
                    """,
                    {
                        "id": pid,
                        "name": name,
                        "email": email,
                        "phone": phone,
                        "city": city,
                        "state": state,
                        "dob": f"{1972 + (idx % 28)}-{(idx % 12) + 1:02d}-{(idx % 25) + 1:02d}",
                        "cibil": cibil,
                        "income": income,
                        "occ": occ,
                        "kyc": kyc,
                        "risk": risk,
                        "fastrp": deterministic_vec(f"person:{pid}", 128),
                        "org_id": self.org_ids[emp_org_idx],
                    },
                )

                # Create 1 or 2 clean Indian INR accounts per customer
                num_accts = 2 if idx < 20 else 1
                p_accts = []
                for a_i in range(num_accts):
                    bcode, bname, atype, upi_suffix = banks[(idx + a_i) % len(banks)]
                    aid = f"acc-in-{idx + 1:03d}-{a_i + 1}"
                    acc_num = f"{bcode}-{4010 + idx * 10 + a_i}"
                    upi_id = f"{name.split()[0].lower()}{idx + 1}{upi_suffix}" if upi_suffix else None
                    balance = round(income * random.uniform(1.8, 7.5), -2)
                    tier = "high" if risk >= 0.6 else ("medium" if risk >= 0.32 else "low")
                    status = "frozen" if (risk >= 0.74 and a_i == 1) else "active"
                    a_rec = {
                        "id": aid,
                        "account_number": acc_num,
                        "bank": bname,
                        "type": atype,
                        "balance": balance,
                        "tier": tier,
                        "status": status,
                        "upi_id": upi_id,
                        "owner": p_rec,
                    }
                    p_accts.append(a_rec)
                    self.account_records.append(a_rec)
                    session.run(
                        """
                        CREATE (a:Account {
                            id: $id, account_number: $acc_num, bank_name: $bank,
                            account_type: $atype, upi_id: $upi_id, status: $status,
                            balance: $balance, currency: 'INR', risk_tier: $tier,
                            opened_date: date($opened), source_system: $bank,
                            fastrp_embedding: $fastrp, created_at: datetime()
                        })
                        WITH a
                        MATCH (p:Person {id: $pid})
                        CREATE (p)-[:OWNS_ACCOUNT]->(a)
                        """,
                        {
                            "id": aid,
                            "acc_num": acc_num,
                            "bank": bname,
                            "atype": atype,
                            "upi_id": upi_id,
                            "status": status,
                            "balance": balance,
                            "tier": tier,
                            "opened": f"{2019 + (idx % 5)}-{(a_i * 4 + 2):02d}-15",
                            "fastrp": deterministic_vec(f"acc:{aid}", 128),
                            "pid": pid,
                        },
                    )
                p_rec["accounts"] = p_accts

            # Transactions
            print("6/8 Creating 105 simple Indian INR transactions...")
            now = datetime.now(timezone.utc)
            for i in range(105):
                from_acc = self.account_records[i % len(self.account_records)]
                to_acc = self.account_records[(i + 7) % len(self.account_records)]
                ttype, chan, desc, base_amt, st, rscore = TXN_TEMPLATES[i % len(TXN_TEMPLATES)]
                amt = round(base_amt * random.uniform(0.85, 1.35), -2)
                tid = f"txn-in-{i + 1:04d}"
                ts = (now - timedelta(days=random.randint(1, 180), hours=random.randint(0, 23))).isoformat()
                session.run(
                    """
                    CREATE (t:Transaction {
                        id: $id, transaction_id: $tcode, type: $ttype,
                        amount: $amt, currency: 'INR', channel: $chan,
                        description: $desc, status: $st, risk_score: $rscore,
                        timestamp: datetime($ts), source_system: 'UPI_NPCI_India',
                        fastrp_embedding: $fastrp, created_at: datetime()
                    })
                    WITH t
                    MATCH (fa:Account {id: $fa_id})
                    MATCH (ta:Account {id: $ta_id})
                    CREATE (t)-[:FROM_ACCOUNT]->(fa)
                    CREATE (t)-[:TO_ACCOUNT]->(ta)
                    """,
                    {
                        "id": tid,
                        "tcode": f"INR-TXN-{10001 + i}",
                        "ttype": ttype,
                        "amt": amt,
                        "chan": chan,
                        "desc": desc,
                        "st": st,
                        "rscore": rscore,
                        "ts": ts,
                        "fastrp": deterministic_vec(f"txn:{tid}", 128),
                        "fa_id": from_acc["id"],
                        "ta_id": to_acc["id"],
                    },
                )

            # 60 Curated Everyday Indian Decisions
            print("7/8 Creating 60 crystal-clear Indian INR decisions, causal chains & real outcomes...")
            self._create_curated_indian_decisions(session, now)

            # Alerts & Support Tickets
            print("8/8 Creating 14 alerts, 10 support tickets, and semantic embeddings...")
            alert_specs = [
                ("Large Late-Night UPI Transfer", "high", "open", "Unusual 2:10 AM UPI transfer request above ₹1,00,000."),
                ("Unrecognized Phone Login", "medium", "open", "Customer logged in from a brand-new Android phone in another city."),
                ("KYC Aadhaar/PAN Update Due", "low", "open", "Aadhaar/PAN verification is older than 2 years and needs a quick refresh."),
                ("Double UPI Debit Reported", "medium", "resolved", "Customer reported UPI money debited twice during merchant checkout."),
            ]
            for i in range(14):
                p = self.person_records[(i * 2 + 2) % len(self.person_records)]
                acc = p["accounts"][0]
                atype, sev, ast, adesc = alert_specs[i % len(alert_specs)]
                session.run(
                    """
                    CREATE (al:Alert {
                        id: $id, alert_number: $anum, alert_type: $atype,
                        severity: $sev, status: $st, description: $desc,
                        created_at: datetime($ts)
                    })
                    WITH al
                    MATCH (a:Account {id: $aid})
                    MATCH (p:Person {id: $pid})
                    CREATE (al)-[:TRIGGERED_BY]->(a)
                    CREATE (al)-[:ABOUT]->(p)
                    """,
                    {
                        "id": f"alt-in-{i + 1:03d}",
                        "anum": f"ALT-IN-{201 + i}",
                        "atype": atype,
                        "sev": sev,
                        "st": ast,
                        "desc": f"{p['name']} ({acc['bank']}): {adesc}",
                        "ts": (now - timedelta(days=i * 3 + 1)).isoformat(),
                        "aid": acc["id"],
                        "pid": p["id"],
                    },
                )

            ticket_topics = [
                ("UPI Failed Payment Refund Needed", "dispute", "open"),
                ("Request to Refresh Aadhaar/PAN KYC", "kyc", "resolved"),
                ("Credit Card Limit Increase Query", "limit_increase", "resolved"),
                ("Temporary UPI Block Removal Request", "account_unlock", "open"),
            ]
            for i in range(10):
                p = self.person_records[i % len(self.person_records)]
                subj, ttype, tst = ticket_topics[i % len(ticket_topics)]
                session.run(
                    """
                    CREATE (s:SupportTicket {
                        id: $id, ticket_number: $tnum, subject: $subj,
                        ticket_type: $ttype, status: $st, priority: 'normal',
                        description: $desc, created_at: datetime($ts)
                    })
                    WITH s
                    MATCH (p:Person {id: $pid})
                    CREATE (s)-[:SUBMITTED_BY]->(p)
                    """,
                    {
                        "id": f"tkt-in-{i + 1:03d}",
                        "tnum": f"TKT-IN-{501 + i}",
                        "subj": subj,
                        "ttype": ttype,
                        "st": tst,
                        "desc": f"{p['name']} from {p['city']} asked: {subj}.",
                        "ts": (now - timedelta(days=i * 4 + 2)).isoformat(),
                        "pid": p["id"],
                    },
                )

        # Generate semantic embeddings cleanly for all 60 decisions
        emb_texts = [build_decision_embedding_text(d) for d in self.decisions_created]
        all_vecs: list[list[float]] = []
        for start in range(0, len(emb_texts), 15):
            all_vecs.extend(self.embed_batch_safe(emb_texts[start : start + 15]))

        with self.driver.session(database=self.database) as session:
            for dec, vec in zip(self.decisions_created, all_vecs):
                session.run(
                    "MATCH (d:Decision {id: $id}) SET d.reasoning_embedding = $emb",
                    {"id": dec["id"], "emb": vec},
                )

        print(
            f"Done! Seeded clean Indian INR dataset: "
            f"{len(self.person_records)} people, {len(self.account_records)} INR accounts, "
            f"{len(INDIAN_POLICIES)} Indian policies, {len(self.decisions_created)} decisions."
        )

    def _create_curated_indian_decisions(self, session, now: datetime):
        """Create 60 clear, realistic Indian decisions in INR with causal chains & outcomes."""

        def add_dec(
            idx: int,
            person_idx: int,
            dtype: str,
            category: str,
            pol_id: str,
            emp_idx: int,
            reasoning: str,
            plain: str,
            conf: float,
            rflags: list[str],
            days_ago: int,
            human_review: dict | None = None,
            outcome: dict | None = None,
        ) -> str:
            p = self.person_records[person_idx % len(self.person_records)]
            acc = p["accounts"][0]
            did = f"dec-in-{idx:03d}"
            st = (
                "approved"
                if dtype in ("approval", "exception")
                else ("rejected" if dtype == "rejection" else "escalated")
            )
            ts = (now - timedelta(days=days_ago)).isoformat()

            props: dict = {
                "id": did,
                "decision_type": dtype,
                "category": category,
                "status": st,
                "reasoning": reasoning,
                "reasoning_summary": plain,
                "plain_summary": plain,
                "confidence_score": conf,
                "risk_factors": rflags,
                "decision_timestamp": ts,
                "fastrp_embedding": deterministic_vec(f"dec:{did}", 128),
            }
            if human_review:
                props.update(
                    {
                        "ai_recommendation": human_review["ai_rec"],
                        "human_decision": human_review["human_dec"],
                        "is_human_override": human_review["override"],
                        "reviewed_by": human_review["by"],
                        "reviewer_role": human_review["role"],
                        "review_rationale": human_review["rationale"],
                        "review_status": "reviewed",
                        "reviewed_at": ts,
                    }
                )
            if outcome:
                props.update(
                    {
                        "real_outcome": outcome["value"],
                        "outcome_status": "recorded",
                        "outcome_notes": outcome["notes"],
                        "outcome_recorded_at": (now - timedelta(days=max(1, days_ago - 3))).isoformat(),
                    }
                )

            session.run(
                """
                CREATE (d:Decision {
                    id: $id,
                    decision_type: $decision_type,
                    category: $category,
                    status: $status,
                    reasoning: $reasoning,
                    reasoning_summary: $reasoning_summary,
                    plain_summary: $plain_summary,
                    confidence_score: $confidence_score,
                    risk_factors: $risk_factors,
                    decision_timestamp: datetime($decision_timestamp),
                    fastrp_embedding: $fastrp_embedding,
                    ai_recommendation: $ai_recommendation,
                    human_decision: $human_decision,
                    is_human_override: $is_human_override,
                    reviewed_by: $reviewed_by,
                    reviewer_role: $reviewer_role,
                    review_rationale: $review_rationale,
                    review_status: $review_status,
                    reviewed_at: CASE WHEN $reviewed_at IS NOT NULL THEN datetime($reviewed_at) ELSE null END,
                    real_outcome: $real_outcome,
                    outcome_status: $outcome_status,
                    outcome_notes: $outcome_notes,
                    outcome_recorded_at: CASE WHEN $outcome_recorded_at IS NOT NULL THEN datetime($outcome_recorded_at) ELSE null END,
                    created_at: datetime()
                })
                WITH d
                MATCH (p:Person {id: $pid})
                MATCH (a:Account {id: $aid})
                MATCH (pol:Policy {id: $pol_id})
                MATCH (emp:Employee {id: $eid})
                CREATE (d)-[:ABOUT]->(p)
                CREATE (d)-[:ABOUT]->(a)
                CREATE (d)-[:APPLIED_POLICY]->(pol)
                CREATE (d)-[:MADE_BY]->(emp)
                """,
                {
                    **props,
                    "ai_recommendation": props.get("ai_recommendation"),
                    "human_decision": props.get("human_decision"),
                    "is_human_override": props.get("is_human_override"),
                    "reviewed_by": props.get("reviewed_by"),
                    "reviewer_role": props.get("reviewer_role"),
                    "review_rationale": props.get("review_rationale"),
                    "review_status": props.get("review_status"),
                    "reviewed_at": props.get("reviewed_at"),
                    "real_outcome": props.get("real_outcome"),
                    "outcome_status": props.get("outcome_status"),
                    "outcome_notes": props.get("outcome_notes"),
                    "outcome_recorded_at": props.get("outcome_recorded_at"),
                    "pid": p["id"],
                    "aid": acc["id"],
                    "pol_id": pol_id,
                    "eid": self.emp_ids[emp_idx],
                },
            )
            self.decisions_created.append(props)
            return did

        # Showcase anchor decisions first (used by Chat suggestion chips, What-If & Outcomes)
        d_ashik_1 = add_dec(
            1, 0, "approval", "compliance", "pol-in-rbi-fema", 3,
            "Ashik Hegde requested an international cloud server payment of ₹7,80,000 for 5edi Technologies. Approved because amount is within the ₹8,50,000 RBI remittance limit, PAN ABCDE1234F is verified, and GST invoice is attached.",
            "Ashik Hegde's ₹7,80,000 business payment was approved because all tax documents were valid and within the ₹8,50,000 limit.",
            0.95, [], 45,
            human_review={"ai_rec": "approval", "human_dec": "approval", "override": False, "by": "Anjali Verma", "role": "Senior Compliance Officer", "rationale": "PAN and cloud hosting invoice checked and cleared."},
            outcome={"value": "compliant", "notes": "Transfer settled cleanly with RBI reporting completed."},
        )
        d_ashik_2 = add_dec(
            2, 0, "approval", "credit", "pol-in-loan-approval", 0,
            "Ashik Hegde applied for a ₹9,00,000 business expansion limit at HDFC Bank. Approved because his CIBIL score is 795, monthly income is ₹2,40,000, and DTI is 18%.",
            "Ashik Hegde's ₹9,00,000 credit request was approved due to his strong 795 CIBIL score and steady business income.",
            0.94, [], 30,
            outcome={"value": "loan_repaid", "notes": "All monthly installments paid on schedule."},
        )
        d_aarav_bad_precedent = add_dec(
            3, 3, "approval", "credit", "pol-in-loan-approval", 0,
            "Vikram Patel approved earlier for a ₹8,50,000 shop expansion loan despite a borderline CIBIL score of 650 and high existing EMIs (46% of income).",
            "A previous ₹8,50,000 loan was approved even though existing EMIs were already high, and later the customer missed payments.",
            0.71, ["high_amount"], 95,
            human_review={"ai_rec": "escalation", "human_dec": "approval", "override": True, "by": "Rajesh Khanna", "role": "Branch Loan Manager", "rationale": "Approved on personal relationship despite 46% EMI load."},
            outcome={"value": "loan_defaulted", "notes": "Customer missed 3 EMIs; shows why high EMI ratio above 40% needs strict caution."},
        )
        d_vikram_reject = add_dec(
            4, 3, "rejection", "credit", "pol-in-loan-approval", 0,
            "Vikram Patel requested a ₹12,50,000 business loan. Denied because CIBIL score is 635 (needs 720+), existing EMIs take 52% of monthly income (max 40%), and loan exceeds the ₹10,00,000 standard limit.",
            "Vikram Patel's ₹12,50,000 loan was denied because his CIBIL score is too low and his monthly EMIs are already too high.",
            0.91, ["high_amount", "unusual_pattern"], 12,
        )
        d_priya_upi = add_dec(
            5, 2, "escalation", "fraud", "pol-in-upi-safety", 1,
            "Priya Nair tried sending ₹1,65,000 at 2:10 AM via UPI from a brand-new phone to an unknown payee. Held for quick safety verification because amount exceeds the ₹1,00,000 UPI limit and a new device alert triggered.",
            "Priya Nair's ₹1,65,000 late-night UPI payment was paused because it was above ₹1,00,000 and sent from a new phone.",
            0.88, ["high_amount", "new_device", "after_hours"], 4,
        )
        d_aarav_loan = add_dec(
            6, 1, "approval", "credit", "pol-in-loan-approval", 0,
            "Aarav Sharma requested a ₹4,50,000 personal home renovation loan at HDFC Bank. Approved because credit score of 785 beats the 720 minimum, salary at Infosys is ₹1,15,000/month, and EMI ratio is 24%.",
            "Aarav Sharma's ₹4,50,000 home renovation loan was approved smoothly thanks to his 785 CIBIL score and steady Infosys salary.",
            0.93, [], 18,
            outcome={"value": "loan_repaid", "notes": "EMIs running cleanly with auto-debit active."},
        )

        # Link causal precedent examples
        session.run(
            """
            MATCH (d1:Decision {id: $d1}), (d2:Decision {id: $d2}), (d3:Decision {id: $d3})
            CREATE (d1)-[:PRECEDENT_FOR]->(d2)
            CREATE (d1)-[:INFLUENCED]->(d3)
            """,
            {"d1": d_aarav_bad_precedent, "d2": d_vikram_reject, "d3": d_aarav_loan},
        )
        session.run(
            """
            MATCH (a1:Decision {id: $a1}), (a2:Decision {id: $a2})
            CREATE (a1)-[:PRECEDENT_FOR]->(a2)
            """,
            {"a1": d_ashik_1, "a2": d_ashik_2},
        )

        # Generate remaining 54 crisp, realistic Indian scenarios across all 6 categories
        scenarios = [
            # CREDIT (loans & card upgrades)
            ("approval", "credit", "pol-in-loan-approval", 0,
             "{name} applied for a ₹6,00,000 Car Loan. Approved cleanly because credit score of {cibil} is above 720, monthly income is {inc}/month, and debt-to-income ratio is 26%.",
             "{name}'s ₹6,00,000 car loan was approved easily with a strong CIBIL score and low existing EMIs.",
             0.92, [], None, {"value": "loan_repaid", "notes": "Paid regularly every month."}),
            ("rejection", "credit", "pol-in-loan-approval", 0,
             "{name} requested a ₹14,00,000 Personal Loan. Rejected because amount crosses ₹10,00,000 limit and credit score of {cibil_low} with 49% debt-to-income ratio exceeds safety limits.",
             "{name}'s ₹14,00,000 loan was turned down because the amount is over the ₹10,00,000 limit and existing EMIs are too high.",
             0.89, ["high_amount"], None, None),
            ("approval", "credit", "pol-in-card-upgrade", 0,
             "{name} asked to raise credit card limit to ₹2,50,000 before family wedding shopping. Approved because all bills were paid on time for 24 months and credit score of {cibil} clears 730.",
             "{name}'s card limit upgrade to ₹2,50,000 was approved based on 2 years of timely bill payments.",
             0.91, [], {"ai_rec": "approval", "human_dec": "approval", "override": False, "by": "Rajesh Khanna", "role": "Branch Loan Manager", "rationale": "Verified 24 months clean payment history."}, {"value": "compliant", "notes": "Festival spend settled in full on due date."}),
            ("escalation", "credit", "pol-in-card-upgrade", 0,
             "{name} requested a ₹4,20,000 credit card limit upgrade. Held for manager check because ₹4,20,000 is above the ₹3,00,000 auto-approval limit even though payment record is good.",
             "{name}'s ₹4,20,000 card limit request needs a manager's sign-off because it is above the ₹3,00,000 limit.",
             0.78, ["high_amount"], {"ai_rec": "escalation", "human_dec": "approval", "override": True, "by": "Rajesh Khanna", "role": "Branch Loan Manager", "rationale": "Customer has ₹15L fixed deposit with bank; approved exception."}, {"value": "loan_repaid", "notes": "Upgraded card used cleanly with zero missed payments."}),

            # FRAUD (UPI & NEFT safety)
            ("approval", "fraud", "pol-in-upi-safety", 2,
             "{name} paid ₹85,000 via UPI to a hospital in {city}. Approved immediately because transfer is under the ₹1,00,000 safety limit and came from their usual phone.",
             "{name}'s ₹85,000 hospital UPI payment went through immediately with no safety issues.",
             0.96, [], None, {"value": "false_positive", "notes": "Verified genuine hospital payment."}),
            ("rejection", "fraud", "pol-in-upi-safety", 1,
             "{name} had a ₹1,95,000 UPI transfer attempt blocked at 1:45 AM from an unrecognized phone after 6 rapid tries in 5 minutes.",
             "We blocked a suspicious ₹1,95,000 late-night transfer on {name}'s account to keep their money safe.",
             0.95, ["high_amount", "velocity_trigger", "new_device", "after_hours"],
             {"ai_rec": "rejection", "human_dec": "rejection", "override": False, "by": "Sunita Deshpande", "role": "Fraud Safety Lead", "rationale": "Customer confirmed on phone they did not initiate this 1:45 AM transfer."},
             {"value": "fraud_confirmed", "notes": "Phishing scam prevented; saved customer ₹1,95,000."}),
            ("escalation", "fraud", "pol-in-neft-check", 2,
             "{name} initiated a ₹3,40,000 NEFT transfer for gold jewellery at Tanishq. Held briefly for OTP and phone confirmation because amount exceeds ₹2,50,000.",
             "{name}'s ₹3,40,000 jewellery transfer was paused briefly for OTP confirmation above ₹2,50,000.",
             0.84, ["high_amount", "new_account"],
             {"ai_rec": "escalation", "human_dec": "approval", "override": True, "by": "Deepak Nair", "role": "UPI Risk Analyst", "rationale": "Spoke with customer via callback; verified genuine Tanishq purchase."},
             {"value": "false_positive", "notes": "Genuine purchase completed safely after phone callback."}),
            ("rejection", "fraud", "pol-in-neft-check", 1,
             "{name} account attempted a ₹5,20,000 NEFT transfer right after a password change from an overseas IP address. Blocked automatically for fraud protection.",
             "A ₹5,20,000 transfer right after a password reset from abroad was blocked automatically.",
             0.94, ["high_amount", "unusual_pattern", "high_risk_country"], None, {"value": "fraud_confirmed", "notes": "SIM-swap attempt blocked on time."}),

            # COMPLIANCE (RBI FEMA & KYC)
            ("escalation", "compliance", "pol-in-rbi-fema", 3,
             "{name} submitted an overseas university tuition payment of ₹9,80,000. Paused for RBI FEMA paperwork check because amount exceeds ₹8,50,000.",
             "{name}'s ₹9,80,000 foreign college fee transfer needs a quick PAN and admission-letter check under RBI rules.",
             0.86, ["high_amount"], None, None),
            ("rejection", "compliance", "pol-in-kyc-refresh", 3,
             "{name} tried transferring ₹1,20,000 while Aadhaar/PAN KYC verification was expired. Temporarily paused under KYC Update Rule (limit ₹50,000 until updated).",
             "{name}'s ₹1,20,000 transfer was paused because their Aadhaar/PAN KYC needs a quick refresh.",
             0.90, ["high_amount"], None, {"value": "compliant", "notes": "Customer uploaded Aadhaar via video KYC next day."}),
            ("approval", "compliance", "pol-in-kyc-refresh", 3,
             "{name} transferred ₹35,000 to a family savings account. Approved because amount is under the ₹50,000 KYC threshold.",
             "{name}'s ₹35,000 family transfer went through smoothly within the ₹50,000 rule.",
             0.93, [], None, None),

            # TRADING (SEBI Stock Margin)
            ("approval", "trading", "pol-in-sebi-margin", 4,
             "{name} placed a ₹3,80,000 Zerodha delivery stock order. Approved because balance exceeds trade size and stays under ₹5,00,000 SEBI margin limit.",
             "{name}'s ₹3,80,000 stock purchase on Zerodha was approved immediately.",
             0.94, [], None, {"value": "compliant", "notes": "Order settled T+1 cleanly."}),
            ("rejection", "trading", "pol-in-sebi-margin", 4,
             "{name} requested a ₹7,50,000 stock margin position without sufficient cash or pledged shares in Zerodha account.",
             "{name}'s ₹7,50,000 stock order was paused because extra margin money above ₹5,00,000 wasn't available.",
             0.88, ["high_amount"], None, None),
            ("exception", "trading", "pol-in-sebi-margin", 4,
             "{name} approved for a temporary ₹6,20,000 Nifty futures margin trade after pledging bluechip shares worth ₹9,50,000 as backup.",
             "{name}'s ₹6,20,000 trade was specially approved because they pledged extra shares as safety backup.",
             0.91, ["high_amount"], None, {"value": "compliant", "notes": "Position closed in profit with zero margin shortfall."}),

            # SUPPORT (UPI Refund & Disputes)
            ("approval", "support", "pol-in-upi-refund", 5,
             "{name} raised a complaint for a ₹12,500 UPI electricity payment that debited twice. Refunded immediately under Failed UPI Refund Fast-Track (up to ₹25,000).",
             "{name} got an instant ₹12,500 refund after a duplicate UPI electricity bill payment.",
             0.97, [], None, {"value": "compliant", "notes": "Instant refund credited in 15 minutes."}),
            ("escalation", "support", "pol-in-upi-refund", 5,
             "{name} disputed a ₹48,000 card charge at an electronics store. Sent to support lead because refund exceeds the ₹25,000 auto-refund limit.",
             "{name}'s ₹48,000 refund claim was passed to a manager because it is above the ₹25,000 instant-refund limit.",
             0.83, ["high_amount"], None, None),
        ]

        idx = 7
        for n in range(54):
            sc = scenarios[n % len(scenarios)]
            dtype, cat, pol_id, emp_idx, tmpl, p_tmpl, conf, rflags, hr_tpl, out_tpl = sc
            person_idx = (n + 1) % len(self.person_records)
            p = self.person_records[person_idx]
            reasoning = tmpl.format(
                name=p["name"],
                city=p["city"],
                cibil=max(735, p["cibil"]),
                cibil_low=min(655, p["cibil"]),
                inc=fmt_inr(p["income"]),
            )
            plain = p_tmpl.format(name=p["name"], city=p["city"])
            # Keep only selected subset with human reviews & outcomes so lists feel crisp
            hr = hr_tpl if n < 16 else None
            out = out_tpl if n < 18 else None
            did = add_dec(
                idx=idx,
                person_idx=person_idx,
                dtype=dtype,
                category=cat,
                pol_id=pol_id,
                emp_idx=emp_idx,
                reasoning=reasoning,
                plain=plain,
                conf=conf,
                rflags=list(rflags),
                days_ago=3 + (n * 2),
                human_review=hr,
                outcome=out,
            )
            # Connect neighboring same-category cases cleanly
            if n >= 16 and len(self.decisions_created) > 10:
                prev_same = next(
                    (d["id"] for d in reversed(self.decisions_created[:-1]) if d["category"] == cat),
                    None,
                )
                if prev_same:
                    session.run(
                        "MATCH (d1:Decision {id: $a}), (d2:Decision {id: $b}) CREATE (d1)-[:PRECEDENT_FOR]->(d2)",
                        {"a": prev_same, "b": did},
                    )
            idx += 1


if __name__ == "__main__":
    seeder = IndianContextSeeder()
    try:
        seeder.run()
    finally:
        seeder.close()
