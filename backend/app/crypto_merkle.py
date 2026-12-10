"""
Tamper-Evident Merkle-DAG Sealing, Canonical Integer-Only Hashing, and Ed25519
Non-Repudiation for Context Graph Decisions.

PROTOTYPE NOTICE:
This module implements prototype, unaudited cryptography for research and
demonstration purposes. Do not rely on it in production without an independent
cryptographic security audit.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

CRYPTO_DISCLAIMER = "prototype, unaudited crypto"
DEFAULT_KEY_DIR = Path(__file__).resolve().parents[1] / ".keys"


def _forbid_floats(obj: Any, path: str = "root") -> None:
    """Enforce integer-only / non-float canonical payloads."""
    if isinstance(obj, float):
        raise TypeError(
            f"Floating-point value forbidden in canonical crypto payload at {path}: {obj!r}"
        )
    if isinstance(obj, dict):
        for k, v in obj.items():
            _forbid_floats(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _forbid_floats(item, f"{path}[{idx}]")


def canonical_dumps(obj: Any) -> str:
    """Serialize an integer-only structure into deterministic canonical JSON."""
    _forbid_floats(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def to_bps(value: Any, default_bps: int = 0) -> int:
    """Convert a scalar in [0.0, 1.0] (or None) into integer basis points [0, 10000]."""
    if value is None:
        return default_bps
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default_bps
    if num != num:  # NaN
        return default_bps
    return max(0, min(10000, int(round(num * 10000))))


def to_scaled_int(value: Any, scale: int = 100, default: int = 0) -> int:
    """Convert numeric value (e.g. monetary amount) to deterministic scaled integer."""
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:
        return default
    return int(round(num * scale))


def sanitize_for_canonical(value: Any) -> Any:
    """Recursively convert arbitrary Neo4j/JSON values into float-free canonical values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        # Store scaled integer basis-10000 stringless representation for arbitrary metadata
        return int(round(value * 10000))
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): sanitize_for_canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_canonical(v) for v in value]
    return str(value)


# ============================================
# DOMAIN-SEPARATED BINARY MERKLE TREE
# ============================================


def hash_merkle_leaf(leaf_obj: dict[str, Any]) -> bytes:
    """Domain-separated leaf digest: SHA256(0x00 || canonical_json(leaf))."""
    payload = b"\x00" + canonical_dumps(leaf_obj).encode("utf-8")
    return sha256_bytes(payload)


def hash_merkle_internal(left: bytes, right: bytes) -> bytes:
    """Domain-separated internal node digest: SHA256(0x01 || left || right)."""
    return sha256_bytes(b"\x01" + left + right)


def build_merkle_tree(leaves: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Build a deterministic binary Merkle tree over canonical leaves.
    Returns {root_hex, leaf_hashes, levels}.
    """
    if not leaves:
        empty_digest = sha256_bytes(b"\x00empty_context_graph")
        return {
            "root_hex": empty_digest.hex(),
            "leaf_hashes": [],
            "levels": [[empty_digest.hex()]],
        }

    current_level = [hash_merkle_leaf(leaf) for leaf in leaves]
    levels: list[list[str]] = [[h.hex() for h in current_level]]

    while len(current_level) > 1:
        next_level: list[bytes] = []
        for idx in range(0, len(current_level), 2):
            left = current_level[idx]
            right = current_level[idx + 1] if idx + 1 < len(current_level) else left
            next_level.append(hash_merkle_internal(left, right))
        current_level = next_level
        levels.append([h.hex() for h in current_level])

    return {
        "root_hex": current_level[0].hex(),
        "leaf_hashes": levels[0],
        "levels": levels,
    }


def get_merkle_inclusion_proof(
    leaves: list[dict[str, Any]], leaf_index: int
) -> dict[str, Any]:
    """Generate a Merkle inclusion proof for `leaves[leaf_index]`."""
    if leaf_index < 0 or leaf_index >= len(leaves):
        raise IndexError(f"Leaf index {leaf_index} out of range for {len(leaves)} leaves")

    tree = build_merkle_tree(leaves)
    levels = tree["levels"]
    siblings: list[dict[str, str]] = []
    idx = leaf_index

    for level in levels[:-1]:
        if idx % 2 == 0:
            sib_idx = idx + 1 if idx + 1 < len(level) else idx
            siblings.append({"position": "right", "hash": level[sib_idx]})
        else:
            siblings.append({"position": "left", "hash": level[idx - 1]})
        idx //= 2

    return {
        "leaf_index": leaf_index,
        "leaf_hash": levels[0][leaf_index],
        "merkle_root": tree["root_hex"],
        "siblings": siblings,
    }


def verify_merkle_inclusion_proof(
    leaf_obj: dict[str, Any],
    proof: dict[str, Any],
    expected_root_hex: str,
) -> bool:
    """Verify a Merkle inclusion proof against an expected root digest."""
    try:
        current = hash_merkle_leaf(leaf_obj)
        if current.hex() != proof.get("leaf_hash"):
            return False
        for step in proof.get("siblings", []):
            sibling = bytes.fromhex(step["hash"])
            if step["position"] == "right":
                current = hash_merkle_internal(current, sibling)
            elif step["position"] == "left":
                current = hash_merkle_internal(sibling, current)
            else:
                return False
        return current.hex() == expected_root_hex == proof.get("merkle_root")
    except Exception:
        return False


# ============================================
# INSTITUTION ED25519 & WITNESS KEY MANAGER
# ============================================


class InstitutionKeyManager:
    """
    Manages the institution's Ed25519 signing keypair and witness encryption key.
    Persists keys locally in `backend/.keys/` unless provided via environment variables.
    """

    def __init__(self, key_dir: Optional[Path] = None):
        self.key_dir = key_dir or DEFAULT_KEY_DIR
        self._signing_key: Optional[ed25519.Ed25519PrivateKey] = None
        self._fernet: Optional[Fernet] = None
        self._key_id: Optional[str] = None

    def _ensure_loaded(self) -> None:
        if self._signing_key is not None and self._fernet is not None:
            return

        env_sk_hex = os.getenv("INSTITUTION_ED25519_PRIVATE_KEY", "").strip()
        if env_sk_hex:
            sk_bytes = bytes.fromhex(env_sk_hex)
            self._signing_key = ed25519.Ed25519PrivateKey.from_private_bytes(sk_bytes)
        else:
            self.key_dir.mkdir(parents=True, exist_ok=True)
            sk_path = self.key_dir / "institution_ed25519.key"
            if sk_path.exists():
                sk_bytes = bytes.fromhex(sk_path.read_text(encoding="utf-8").strip())
                self._signing_key = ed25519.Ed25519PrivateKey.from_private_bytes(sk_bytes)
            else:
                self._signing_key = ed25519.Ed25519PrivateKey.generate()
                raw = self._signing_key.private_bytes(
                    encoding=serialization.Encoding.Raw,
                    format=serialization.PrivateFormat.Raw,
                    encryption_algorithm=serialization.NoEncryption(),
                )
                sk_path.write_text(raw.hex(), encoding="utf-8")

        pub_raw = self.public_key_bytes()
        self._key_id = f"inst-ed25519-{sha256_hex(pub_raw)[:12]}"

        env_master = os.getenv("ZK_WITNESS_MASTER_KEY", "").strip()
        if env_master:
            fernet_key = base64.urlsafe_b64encode(sha256_bytes(env_master.encode("utf-8")))
        else:
            self.key_dir.mkdir(parents=True, exist_ok=True)
            wk_path = self.key_dir / "zk_witness_master.key"
            if wk_path.exists():
                raw_master = wk_path.read_text(encoding="utf-8").strip().encode("utf-8")
            else:
                raw_master = secrets.token_hex(32).encode("utf-8")
                wk_path.write_text(raw_master.decode("utf-8"), encoding="utf-8")
            fernet_key = base64.urlsafe_b64encode(sha256_bytes(raw_master))
        self._fernet = Fernet(fernet_key)

    @property
    def key_id(self) -> str:
        self._ensure_loaded()
        assert self._key_id is not None
        return self._key_id

    def public_key_bytes(self) -> bytes:
        assert self._signing_key is not None
        return self._signing_key.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    def public_key_hex(self) -> str:
        self._ensure_loaded()
        return self.public_key_bytes().hex()

    def public_key_pem(self) -> str:
        self._ensure_loaded()
        assert self._signing_key is not None
        return (
            self._signing_key.public_key()
            .public_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PublicFormat.SubjectPublicKeyInfo,
            )
            .decode("utf-8")
        )

    def sign_digest(self, digest_hex: str) -> str:
        self._ensure_loaded()
        assert self._signing_key is not None
        sig = self._signing_key.sign(bytes.fromhex(digest_hex))
        return sig.hex()

    def verify_digest(
        self,
        digest_hex: str,
        signature_hex: str,
        public_key_hex: Optional[str] = None,
    ) -> bool:
        try:
            self._ensure_loaded()
            pub_bytes = (
                bytes.fromhex(public_key_hex)
                if public_key_hex
                else self.public_key_bytes()
            )
            pub = ed25519.Ed25519PublicKey.from_public_bytes(pub_bytes)
            pub.verify(bytes.fromhex(signature_hex), bytes.fromhex(digest_hex))
            return True
        except Exception:
            return False

    def encrypt_witness(self, witness_payload: dict[str, Any]) -> str:
        self._ensure_loaded()
        assert self._fernet is not None
        raw = canonical_dumps(witness_payload).encode("utf-8")
        return self._fernet.encrypt(raw).decode("utf-8")

    def decrypt_witness(self, ciphertext: str) -> dict[str, Any]:
        self._ensure_loaded()
        assert self._fernet is not None
        raw = self._fernet.decrypt(ciphertext.encode("utf-8"))
        return json.loads(raw.decode("utf-8"))


key_manager = InstitutionKeyManager()


# ============================================
# DECISION MERKLE-DAG SEALING & VERIFICATION
# ============================================


def _sort_context_leaves(leaves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically sort G_context leaves by (leaf_type, application UUID id)."""
    return sorted(
        leaves,
        key=lambda item: (
            str(item.get("leaf_type", "")),
            str(item.get("id", "")),
        ),
    )


def build_frozen_context_leaves(
    *,
    entities: list[dict[str, Any]],
    policies: list[dict[str, Any]],
    precedents: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    zk_commitments: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Construct the canonical, salted, UUID-ordered G_context leaves.
    Never uses Neo4j internal IDs or elementIds.
    """
    leaves: list[dict[str, Any]] = []

    for ent in sorted(entities, key=lambda e: str(e.get("id", ""))):
        ent_id = str(ent.get("id") or "")
        if not ent_id:
            continue
        leaves.append(
            {
                "leaf_type": "entity",
                "id": ent_id,
                "labels": sorted(str(lbl) for lbl in (ent.get("labels") or [])),
                "salt": secrets.token_hex(16),
                "attributes": sanitize_for_canonical(ent.get("attributes") or {}),
            }
        )

    for pol in sorted(policies, key=lambda p: str(p.get("id", ""))):
        pol_id = str(pol.get("id") or "")
        if not pol_id:
            continue
        leaves.append(
            {
                "leaf_type": "policy",
                "id": pol_id,
                "salt": secrets.token_hex(16),
                "name": str(pol.get("name") or ""),
                "category": str(pol.get("category") or ""),
                "attributes": sanitize_for_canonical(pol.get("attributes") or {}),
            }
        )

    for prec in sorted(precedents, key=lambda p: str(p.get("id", ""))):
        prec_id = str(prec.get("id") or "")
        if not prec_id:
            continue
        leaves.append(
            {
                "leaf_type": "precedent_decision",
                "id": prec_id,
                "salt": secrets.token_hex(16),
                "parent_root_hash": str(prec.get("root_hash") or "UNSEALED_LEGACY"),
                "category": str(prec.get("category") or ""),
                "decision_type": str(prec.get("decision_type") or ""),
                "outcome_sentiment": str(prec.get("outcome_sentiment") or "unknown"),
                "confidence_bps": to_bps(prec.get("confidence_score"), 8000),
            }
        )

    for rel in sorted(
        relationships,
        key=lambda r: (
            str(r.get("type", "")),
            str(r.get("start_id", "")),
            str(r.get("end_id", "")),
            str(r.get("id", "")),
        ),
    ):
        leaves.append(
            {
                "leaf_type": "relationship",
                "id": str(rel.get("id") or f"{rel.get('type')}:{rel.get('start_id')}->{rel.get('end_id')}"),
                "rel_type": str(rel.get("type") or ""),
                "start_id": str(rel.get("start_id") or ""),
                "end_id": str(rel.get("end_id") or ""),
                "salt": secrets.token_hex(16),
            }
        )

    # Dedicated ZK commitment leaf bound inside G_context and covered by H_node
    leaves.append(
        {
            "leaf_type": "zk_commitments",
            "id": "zk_commitments",
            "curve": "secp256k1",
            "generator_h": str(zk_commitments["generator_h"]),
            "commitments": {
                "risk_score_bps": str(zk_commitments["risk_score_bps"]),
                "confidence_bps": str(zk_commitments["confidence_bps"]),
                "credit_score": str(zk_commitments["credit_score"]),
            },
        }
    )

    return _sort_context_leaves(leaves)


def compute_node_root_hash(
    *,
    state_snapshot_hash: str,
    policy_hash: str,
    llm_version_hash: str,
    prompt_hash: str,
    context_merkle_root: str,
    decision_nonce: str,
) -> str:
    """
    Compute H_node over fixed-width 32-byte component digests:
    H_node = SHA256(H_state || H_policy || H_llm || H_prompt || H_merkle || H_nonce)
    """
    nonce_digest = sha256_bytes(bytes.fromhex(decision_nonce))
    combined = (
        bytes.fromhex(state_snapshot_hash)
        + bytes.fromhex(policy_hash)
        + bytes.fromhex(llm_version_hash)
        + bytes.fromhex(prompt_hash)
        + bytes.fromhex(context_merkle_root)
        + nonce_digest
    )
    return sha256_hex(combined)


def seal_decision_provenance(
    *,
    decision_id: str,
    decision_type: str,
    category: str,
    reasoning: str,
    confidence_score: float,
    risk_factors: list[str],
    ai_recommendation: str,
    decision_timestamp_iso: str,
    llm_provider: str,
    llm_model: str,
    prompt_payload: dict[str, Any],
    entities: list[dict[str, Any]],
    policies: list[dict[str, Any]],
    precedents: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    zk_witness_inputs: dict[str, int],
    seal_status: str = "live-sealed",
    manager: InstitutionKeyManager = key_manager,
) -> dict[str, Any]:
    """
    Seal an immutable AI decision snapshot with:
      - secp256k1 Pedersen commitments bound inside G_context
      - Domain-separated Merkle-DAG over frozen G_context leaves
      - Fixed-width H_node root hash with per-field salts & decision nonce
      - Ed25519 signature + encrypted server-side ZK witness storage
    """
    from .zk_prover import create_pedersen_commitments

    decision_nonce = secrets.token_hex(16)
    reasoning_salt = secrets.token_hex(16)
    prompt_salt = secrets.token_hex(16)

    reasoning_hash = sha256_hex(
        bytes.fromhex(reasoning_salt) + str(reasoning or "").encode("utf-8")
    )

    # Immutable AI core ONLY — excludes mutable review/status/outcome fields
    state_snapshot = {
        "decision_id": str(decision_id),
        "decision_type": str(decision_type),
        "category": str(category),
        "confidence_bps": to_bps(confidence_score, 8000),
        "risk_factors": sorted(str(r) for r in (risk_factors or [])),
        "reasoning_hash": reasoning_hash,
        "ai_recommendation": str(ai_recommendation or decision_type),
        "decision_timestamp": str(decision_timestamp_iso),
    }
    state_snapshot_hash = sha256_hex(canonical_dumps(state_snapshot).encode("utf-8"))

    normalized_policies = [
        {
            "id": str(p.get("id") or ""),
            "name": str(p.get("name") or ""),
            "category": str(p.get("category") or ""),
            "attributes": sanitize_for_canonical(p.get("attributes") or {}),
        }
        for p in sorted(policies, key=lambda x: str(x.get("id", "")))
    ]
    policy_hash = sha256_hex(canonical_dumps(normalized_policies).encode("utf-8"))

    llm_version_obj = {
        "provider": str(llm_provider or "unknown"),
        "model": str(llm_model or "unknown"),
    }
    llm_version_label = f"{llm_version_obj['provider']}:{llm_version_obj['model']}"
    llm_version_hash = sha256_hex(canonical_dumps(llm_version_obj).encode("utf-8"))

    sanitized_prompt = sanitize_for_canonical(prompt_payload)
    prompt_hash = sha256_hex(
        bytes.fromhex(prompt_salt) + canonical_dumps(sanitized_prompt).encode("utf-8")
    )

    zk_bundle = create_pedersen_commitments(
        risk_score_bps=int(zk_witness_inputs["risk_score_bps"]),
        confidence_bps=int(zk_witness_inputs["confidence_bps"]),
        credit_score=int(zk_witness_inputs["credit_score"]),
    )

    frozen_leaves = build_frozen_context_leaves(
        entities=entities,
        policies=policies,
        precedents=precedents,
        relationships=relationships,
        zk_commitments=zk_bundle["public_commitments"],
    )
    merkle_tree = build_merkle_tree(frozen_leaves)
    context_merkle_root = merkle_tree["root_hex"]

    root_hash = compute_node_root_hash(
        state_snapshot_hash=state_snapshot_hash,
        policy_hash=policy_hash,
        llm_version_hash=llm_version_hash,
        prompt_hash=prompt_hash,
        context_merkle_root=context_merkle_root,
        decision_nonce=decision_nonce,
    )
    signature = manager.sign_digest(root_hash)
    encrypted_witness = manager.encrypt_witness(zk_bundle["private_witness"])

    parent_root_hashes = [
        str(p["root_hash"])
        for p in sorted(precedents, key=lambda x: str(x.get("id", "")))
        if p.get("root_hash")
    ]

    return {
        "root_hash": root_hash,
        "state_snapshot": state_snapshot,
        "state_snapshot_hash": state_snapshot_hash,
        "policy_snapshot": normalized_policies,
        "policy_hash": policy_hash,
        "llm_version": llm_version_label,
        "llm_version_obj": llm_version_obj,
        "llm_version_hash": llm_version_hash,
        "prompt_hash": prompt_hash,
        "prompt_salt": prompt_salt,
        "reasoning_salt": reasoning_salt,
        "reasoning_hash": reasoning_hash,
        "decision_nonce": decision_nonce,
        "context_merkle_root": context_merkle_root,
        "frozen_leaves": frozen_leaves,
        "signature": signature,
        "signer_key_id": manager.key_id,
        "signer_public_key_hex": manager.public_key_hex(),
        "parent_root_hashes": parent_root_hashes,
        "seal_status": seal_status,
        "encrypted_witness": encrypted_witness,
        "zk_commitments": zk_bundle["public_commitments"],
        "sealed_at": datetime.now(timezone.utc).isoformat(),
    }


def verify_decision_seal(
    *,
    decision_record: dict[str, Any],
    snapshot_record: dict[str, Any],
    attestations: Optional[list[dict[str, Any]]] = None,
    parent_decisions: Optional[dict[str, dict[str, Any]]] = None,
    manager: InstitutionKeyManager = key_manager,
) -> dict[str, Any]:
    """
    Recompute and verify a Decision's cryptographic seal strictly from its frozen
    `:DecisionSnapshot` + immutable AI core fields + Ed25519 signature + attestation chain.
    Never queries live Person/Policy/Transaction nodes for Merkle recomputation.
    """
    checks: dict[str, bool] = {}
    mismatches: list[str] = []

    if not decision_record.get("root_hash") or not snapshot_record:
        return {
            "verified": False,
            "seal_status": decision_record.get("seal_status") or "unsealed",
            "disclaimer": CRYPTO_DISCLAIMER,
            "checks": {"has_seal": False},
            "mismatches": ["Decision does not have a frozen cryptographic snapshot."],
        }

    try:
        frozen_leaves = json.loads(snapshot_record["frozen_leaves_json"])
        stored_state = json.loads(snapshot_record["state_snapshot_json"])
        stored_policies = json.loads(snapshot_record["policy_snapshot_json"])
        stored_llm = json.loads(snapshot_record["llm_version_json"])
    except Exception as exc:
        return {
            "verified": False,
            "seal_status": decision_record.get("seal_status") or "corrupted",
            "disclaimer": CRYPTO_DISCLAIMER,
            "checks": {"snapshot_parse": False},
            "mismatches": [f"Corrupted snapshot JSON: {exc}"],
        }

    # 1. Verify immutable AI core fields on the Decision match the frozen StateSnapshot
    reasoning_salt = str(snapshot_record.get("reasoning_salt") or "")
    expected_reasoning_hash = sha256_hex(
        bytes.fromhex(reasoning_salt)
        + str(decision_record.get("reasoning") or "").encode("utf-8")
    )
    live_core_state = {
        "decision_id": str(decision_record.get("id") or ""),
        "decision_type": str(decision_record.get("decision_type") or ""),
        "category": str(decision_record.get("category") or ""),
        "confidence_bps": to_bps(decision_record.get("confidence_score"), 8000),
        "risk_factors": sorted(str(r) for r in (decision_record.get("risk_factors") or [])),
        "reasoning_hash": expected_reasoning_hash,
        "ai_recommendation": str(
            decision_record.get("ai_recommendation")
            or decision_record.get("decision_type")
            or ""
        ),
        "decision_timestamp": str(stored_state.get("decision_timestamp") or ""),
    }
    state_matches = canonical_dumps(live_core_state) == canonical_dumps(stored_state)
    checks["immutable_core_matches_snapshot"] = state_matches
    if not state_matches:
        mismatches.append("Immutable AI core fields on Decision diverge from frozen StateSnapshot.")

    recomputed_state_hash = sha256_hex(canonical_dumps(live_core_state).encode("utf-8"))
    state_hash_ok = recomputed_state_hash == decision_record.get("state_snapshot_hash")
    checks["state_snapshot_hash"] = state_hash_ok
    if not state_hash_ok:
        mismatches.append("StateSnapshot SHA-256 mismatch.")

    recomputed_policy_hash = sha256_hex(canonical_dumps(stored_policies).encode("utf-8"))
    policy_hash_ok = recomputed_policy_hash == decision_record.get("policy_hash")
    checks["policy_hash"] = policy_hash_ok
    if not policy_hash_ok:
        mismatches.append("PolicyHash mismatch.")

    recomputed_llm_hash = sha256_hex(canonical_dumps(stored_llm).encode("utf-8"))
    llm_hash_ok = recomputed_llm_hash == decision_record.get("llm_version_hash")
    checks["llm_version_hash"] = llm_hash_ok
    if not llm_hash_ok:
        mismatches.append("LLMVersion hash mismatch.")

    # 2. Recompute MerkleRoot(G_context) strictly from frozen leaves (UUID-sorted)
    sorted_leaves = _sort_context_leaves(frozen_leaves)
    recomputed_merkle_root = build_merkle_tree(sorted_leaves)["root_hex"]
    merkle_ok = recomputed_merkle_root == decision_record.get("context_merkle_root")
    checks["context_merkle_root"] = merkle_ok
    if not merkle_ok:
        mismatches.append("MerkleRoot(G_context) recomputation mismatch.")

    # 3. Verify H_node
    decision_nonce = str(snapshot_record.get("decision_nonce") or "")
    prompt_hash = str(decision_record.get("prompt_hash") or "")
    recomputed_root_hash = compute_node_root_hash(
        state_snapshot_hash=recomputed_state_hash,
        policy_hash=recomputed_policy_hash,
        llm_version_hash=recomputed_llm_hash,
        prompt_hash=prompt_hash,
        context_merkle_root=recomputed_merkle_root,
        decision_nonce=decision_nonce,
    )
    root_hash_ok = recomputed_root_hash == decision_record.get("root_hash")
    checks["root_hash"] = root_hash_ok
    if not root_hash_ok:
        mismatches.append("H_node root hash mismatch.")

    # 4. Verify Ed25519 signature
    sig_ok = manager.verify_digest(
        str(decision_record.get("root_hash") or ""),
        str(decision_record.get("signature") or ""),
        public_key_hex=decision_record.get("signer_public_key_hex"),
    )
    checks["ed25519_signature"] = sig_ok
    if not sig_ok:
        mismatches.append("Ed25519 institution signature verification failed.")

    # 5. Verify Merkle-DAG parent precedent root_hash consistency if parent records provided
    dag_ok = True
    if parent_decisions is not None:
        for leaf in sorted_leaves:
            if leaf.get("leaf_type") == "precedent_decision":
                pid = str(leaf.get("id") or "")
                expected_parent_root = leaf.get("parent_root_hash")
                parent_rec = parent_decisions.get(pid)
                if parent_rec and expected_parent_root not in (None, "UNSEALED_LEGACY"):
                    if parent_rec.get("root_hash") != expected_parent_root:
                        dag_ok = False
                        mismatches.append(
                            f"Precedent Merkle-DAG mismatch on parent {pid}."
                        )
    checks["merkle_dag_parents"] = dag_ok

    # 6. Verify append-only signed :AuditAttestation chain
    attest_ok = True
    prev_expected = str(decision_record.get("root_hash") or "")
    ordered_attestations = sorted(
        attestations or [], key=lambda a: int(a.get("seq") or 0)
    )
    for att in ordered_attestations:
        try:
            payload_obj = json.loads(att["payload_json"])
            payload_digest = sha256_bytes(canonical_dumps(payload_obj).encode("utf-8"))
            expected_att_hash = sha256_hex(
                bytes.fromhex(prev_expected) + payload_digest
            )
            att_hash_ok = expected_att_hash == att.get("attestation_hash")
            att_prev_ok = att.get("prev_hash") == prev_expected
            att_sig_ok = manager.verify_digest(
                str(att.get("attestation_hash") or ""),
                str(att.get("signature") or ""),
                public_key_hex=att.get("signer_public_key_hex"),
            )
            if not (att_hash_ok and att_prev_ok and att_sig_ok):
                attest_ok = False
                mismatches.append(
                    f"AuditAttestation seq={att.get('seq')} failed hash-chain or signature verification."
                )
                break
            prev_expected = expected_att_hash
        except Exception as exc:
            attest_ok = False
            mismatches.append(f"AuditAttestation verification error: {exc}")
            break
    checks["attestation_chain"] = attest_ok

    verified = all(checks.values())
    return {
        "verified": verified,
        "seal_status": decision_record.get("seal_status") or "live-sealed",
        "disclaimer": CRYPTO_DISCLAIMER,
        "root_hash": decision_record.get("root_hash"),
        "recomputed_root_hash": recomputed_root_hash,
        "context_merkle_root": decision_record.get("context_merkle_root"),
        "signer_key_id": decision_record.get("signer_key_id"),
        "attestation_count": len(ordered_attestations),
        "checks": checks,
        "mismatches": mismatches,
    }


def create_signed_attestation(
    *,
    decision_id: str,
    seq: int,
    event_type: str,
    payload: dict[str, Any],
    prev_hash: str,
    manager: InstitutionKeyManager = key_manager,
) -> dict[str, Any]:
    """Create a signed, hash-chained AuditAttestation record for mutable post-hoc events."""
    sanitized_payload = sanitize_for_canonical(payload)
    payload_json = canonical_dumps(sanitized_payload)
    payload_digest = sha256_bytes(payload_json.encode("utf-8"))
    attestation_hash = sha256_hex(bytes.fromhex(prev_hash) + payload_digest)
    signature = manager.sign_digest(attestation_hash)
    return {
        "id": f"att-{decision_id}-{seq}-{attestation_hash[:8]}",
        "decision_id": decision_id,
        "seq": seq,
        "event_type": event_type,
        "payload_json": payload_json,
        "prev_hash": prev_hash,
        "attestation_hash": attestation_hash,
        "signature": signature,
        "signer_key_id": manager.key_id,
        "signer_public_key_hex": manager.public_key_hex(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
