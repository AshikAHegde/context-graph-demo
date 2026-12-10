"""
Unit tests for Tamper-Evident Merkle-DAG, Frozen Snapshots, Signed AuditAttestation
Chain, and secp256k1 Zero-Knowledge Precedent Verification.
"""

import copy
import json
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.crypto_merkle import (
    CRYPTO_DISCLAIMER,
    InstitutionKeyManager,
    canonical_dumps,
    create_signed_attestation,
    seal_decision_provenance,
    verify_decision_seal,
)
from app.zk_prover import (
    create_pedersen_commitments,
    generate_cross_bank_zk_proof,
    verify_cross_bank_zk_proof,
)


def _build_sample_seal(manager: InstitutionKeyManager):
    entities = [
        {
            "id": "person-uuid-001",
            "labels": ["Person"],
            "attributes": {
                "name": "Alice Secret-PII",
                "email": "alice.pii@example.com",
                "risk_score": 0.24,
                "credit_score": 765,
            },
        },
        {
            "id": "account-uuid-001",
            "labels": ["Account"],
            "attributes": {"account_number": "ACCT-99887766", "balance": 125000},
        },
    ]
    policies = [
        {
            "id": "policy-uuid-001",
            "name": "Credit Limit Expansion Policy",
            "category": "credit",
            "attributes": {"max_risk_score": 0.65, "min_credit_score": 660},
        }
    ]
    precedents = [
        {
            "id": "dec-parent-001",
            "root_hash": "a" * 64,
            "category": "credit",
            "decision_type": "approval",
            "outcome_sentiment": "positive",
            "confidence_score": 0.91,
        }
    ]
    relationships = [
        {
            "id": "rel-1",
            "type": "ABOUT",
            "start_id": "dec-001",
            "end_id": "person-uuid-001",
        }
    ]

    seal = seal_decision_provenance(
        decision_id="dec-001",
        decision_type="approval",
        category="credit",
        reasoning="Approved limit increase based on verified cashflow and low risk.",
        confidence_score=0.88,
        risk_factors=["moderate_utilization"],
        ai_recommendation="approval",
        decision_timestamp_iso="2026-12-10T10:00:00+00:00",
        llm_provider="gemini",
        llm_model="gemini-3.5-flash",
        prompt_payload={"user": "Evaluate Alice limit increase"},
        entities=entities,
        policies=policies,
        precedents=precedents,
        relationships=relationships,
        zk_witness_inputs={
            "risk_score_bps": 2400,
            "confidence_bps": 8800,
            "credit_score": 765,
        },
        seal_status="live-sealed",
        manager=manager,
    )

    decision_record = {
        "id": "dec-001",
        "decision_type": "approval",
        "category": "credit",
        "status": "approved",
        "reasoning": "Approved limit increase based on verified cashflow and low risk.",
        "confidence_score": 0.88,
        "risk_factors": ["moderate_utilization"],
        "ai_recommendation": "approval",
        "human_decision": None,
        "reviewed_by": None,
        "is_human_override": False,
        "real_outcome": None,
        "root_hash": seal["root_hash"],
        "state_snapshot_hash": seal["state_snapshot_hash"],
        "policy_hash": seal["policy_hash"],
        "llm_version": seal["llm_version"],
        "llm_version_hash": seal["llm_version_hash"],
        "prompt_hash": seal["prompt_hash"],
        "context_merkle_root": seal["context_merkle_root"],
        "signature": seal["signature"],
        "signer_key_id": seal["signer_key_id"],
        "signer_public_key_hex": seal["signer_public_key_hex"],
        "seal_status": seal["seal_status"],
    }
    snapshot_record = {
        "frozen_leaves_json": json.dumps(seal["frozen_leaves"]),
        "state_snapshot_json": json.dumps(seal["state_snapshot"]),
        "policy_snapshot_json": json.dumps(seal["policy_snapshot"]),
        "llm_version_json": json.dumps(seal["llm_version_obj"]),
        "reasoning_salt": seal["reasoning_salt"],
        "prompt_salt": seal["prompt_salt"],
        "decision_nonce": seal["decision_nonce"],
    }
    return seal, decision_record, snapshot_record, entities, policies


class TestMerkleDagAndZkProofs(unittest.TestCase):
    def setUp(self):
        self.tmp_key_dir = BACKEND_DIR / "tests" / "_tmp_keys"
        self.manager = InstitutionKeyManager(key_dir=self.tmp_key_dir)

    def tearDown(self):
        if self.tmp_key_dir.exists():
            for p in self.tmp_key_dir.iterdir():
                p.unlink(missing_ok=True)
            self.tmp_key_dir.rmdir()

    def test_canonical_dumps_forbids_floats(self):
        with self.assertRaises(TypeError):
            canonical_dumps({"confidence": 0.88})

    def test_a_live_person_or_policy_update_does_not_trigger_tamper_alert(self):
        """(a) Updating mutable Policy/Person nodes after sealing must NOT trigger a tamper alert."""
        seal, dec, snap, live_entities, live_policies = _build_sample_seal(self.manager)

        # Mutate live Person & Policy objects outside the frozen snapshot
        live_entities[0]["attributes"]["name"] = "Alice Updated Name"
        live_entities[0]["attributes"]["risk_score"] = 0.99
        live_policies[0]["attributes"]["max_risk_score"] = 0.10

        # Also simulate legitimate post-hoc human review + outcome updates on Decision
        dec["status"] = "escalated"
        dec["human_decision"] = "escalation"
        dec["reviewed_by"] = "VP Risk"
        dec["is_human_override"] = True
        dec["real_outcome"] = "loan_repaid"

        att1 = create_signed_attestation(
            decision_id="dec-001",
            seq=1,
            event_type="human_review",
            payload={"human_decision": "escalation", "reviewed_by": "VP Risk"},
            prev_hash=dec["root_hash"],
            manager=self.manager,
        )
        att2 = create_signed_attestation(
            decision_id="dec-001",
            seq=2,
            event_type="real_outcome",
            payload={"real_outcome": "loan_repaid"},
            prev_hash=att1["attestation_hash"],
            manager=self.manager,
        )

        res = verify_decision_seal(
            decision_record=dec,
            snapshot_record=snap,
            attestations=[att1, att2],
            parent_decisions={"dec-parent-001": {"root_hash": "a" * 64}},
            manager=self.manager,
        )
        self.assertTrue(res["verified"], f"Expected verified=True, got mismatches: {res['mismatches']}")
        self.assertEqual(res["disclaimer"], CRYPTO_DISCLAIMER)
        self.assertEqual(res["seal_status"], "live-sealed")

    def test_b_changing_sealed_field_triggers_tamper_alert(self):
        """(b) Modifying any sealed AI core field, snapshot leaf, or parent precedent root MUST trigger tamper alert."""
        _, dec, snap, _, _ = _build_sample_seal(self.manager)

        # Tamper 1: Alter sealed reasoning on Decision
        tampered_dec = copy.deepcopy(dec)
        tampered_dec["reasoning"] = "Tampered reasoning after the fact."
        res1 = verify_decision_seal(
            decision_record=tampered_dec,
            snapshot_record=snap,
            manager=self.manager,
        )
        self.assertFalse(res1["verified"])
        self.assertFalse(res1["checks"]["immutable_core_matches_snapshot"])

        # Tamper 2: Alter sealed confidence_score on Decision
        tampered_conf = copy.deepcopy(dec)
        tampered_conf["confidence_score"] = 0.99
        res2 = verify_decision_seal(
            decision_record=tampered_conf,
            snapshot_record=snap,
            manager=self.manager,
        )
        self.assertFalse(res2["verified"])

        # Tamper 3: Alter upstream parent precedent root_hash in Merkle-DAG
        res3 = verify_decision_seal(
            decision_record=dec,
            snapshot_record=snap,
            parent_decisions={"dec-parent-001": {"root_hash": "f" * 64}},
            manager=self.manager,
        )
        self.assertFalse(res3["verified"])
        self.assertFalse(res3["checks"]["merkle_dag_parents"])

    def test_c_zk_proof_from_fresh_fake_commitment_fails_verification(self):
        """(c) A ZK proof constructed with a fresh/fake commitment MUST fail verification."""
        seal, dec, snap, _, _ = _build_sample_seal(self.manager)

        # Valid ZK proof reusing sealed commitments succeeds
        valid_bundle = generate_cross_bank_zk_proof(
            decision_record=dec,
            snapshot_record=snap,
            encrypted_witness=seal["encrypted_witness"],
            verifier_nonce="bank-b-nonce-42",
            max_risk_bps=5000,
            min_confidence_bps=7500,
            min_credit_score=650,
            manager=self.manager,
        )
        valid_res = verify_cross_bank_zk_proof(
            valid_bundle,
            expected_verifier_nonce="bank-b-nonce-42",
            trusted_public_key_hex=self.manager.public_key_hex(),
            manager=self.manager,
        )
        self.assertTrue(valid_res["verified"], f"Expected valid ZK proof, errors={valid_res['errors']}")

        # Zero-PII check: ensure no customer PII or raw reasoning leaks in proof bundle
        serialized = json.dumps(valid_bundle)
        self.assertNotIn("Alice Secret-PII", serialized)
        self.assertNotIn("alice.pii@example.com", serialized)
        self.assertNotIn("ACCT-99887766", serialized)
        self.assertNotIn("Approved limit increase based on verified cashflow", serialized)

        # Nonce replay check: different verifier nonce fails
        wrong_nonce_res = verify_cross_bank_zk_proof(
            valid_bundle,
            expected_verifier_nonce="different-nonce",
            manager=self.manager,
        )
        self.assertFalse(wrong_nonce_res["verified"])

        # (c) Fresh/fake commitment swap: attacker creates new commitment for fake low risk (e.g. 100 bps)
        fake = create_pedersen_commitments(
            risk_score_bps=100,
            confidence_bps=9900,
            credit_score=850,
        )
        spoofed_bundle = copy.deepcopy(valid_bundle)
        spoofed_bundle["sealed_zk_leaf"]["commitments"]["risk_score_bps"] = fake[
            "public_commitments"
        ]["risk_score_bps"]

        spoofed_res = verify_cross_bank_zk_proof(
            spoofed_bundle,
            expected_verifier_nonce="bank-b-nonce-42",
            trusted_public_key_hex=self.manager.public_key_hex(),
            manager=self.manager,
        )
        self.assertFalse(spoofed_res["verified"])
        self.assertFalse(spoofed_res["checks"]["zk_commitments_merkle_binding"])

    def test_legacy_sealed_label_preserved(self):
        seal = seal_decision_provenance(
            decision_id="legacy-dec-1",
            decision_type="rejection",
            category="fraud",
            reasoning="Legacy decision.",
            confidence_score=0.75,
            risk_factors=[],
            ai_recommendation="rejection",
            decision_timestamp_iso="2025-01-01T00:00:00+00:00",
            llm_provider="legacy_seed",
            llm_model="legacy_seed",
            prompt_payload={"legacy": True},
            entities=[],
            policies=[],
            precedents=[],
            relationships=[],
            zk_witness_inputs={"risk_score_bps": 7000, "confidence_bps": 7500, "credit_score": 600},
            seal_status="legacy-sealed",
            manager=self.manager,
        )
        self.assertEqual(seal["seal_status"], "legacy-sealed")


if __name__ == "__main__":
    unittest.main()
