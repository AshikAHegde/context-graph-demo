"""
Zero-Knowledge Proof System (secp256k1 Pedersen Commitments + Fiat-Shamir NIZK
Schnorr Knowledge & 16-Bit Range Proofs + Salted Merkle-DAG Inclusion).

PROTOTYPE NOTICE:
This module implements prototype, unaudited cryptography for research and
demonstration purposes. Do not rely on it in production without an independent
cryptographic security audit.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime, timezone
from typing import Any, Optional

from coincurve import PublicKey

from .crypto_merkle import (
    CRYPTO_DISCLAIMER,
    InstitutionKeyManager,
    build_merkle_tree,
    canonical_dumps,
    compute_node_root_hash,
    get_merkle_inclusion_proof,
    key_manager,
    sha256_bytes,
    verify_merkle_inclusion_proof,
)

SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
RANGE_BITS = 16
INV_2_POW_15 = pow(1 << (RANGE_BITS - 1), -1, SECP256K1_N)

# Standard secp256k1 generator G
GENERATOR_G = PublicKey.from_valid_secret((1).to_bytes(32, "big"))


def _derive_generator_h() -> PublicKey:
    """
    Deterministically derive second secp256k1 generator H via hash-to-curve
    try-and-increment so no party knows log_G(H).
    """
    seed = b"CONTEXT_GRAPH_ZK_SECP256K1_H_GENERATOR_V1"
    for counter in range(4096):
        candidate_x = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
        try:
            pt = PublicKey(b"\x02" + candidate_x)
            if pt.format(True) != GENERATOR_G.format(True):
                return pt
        except ValueError:
            continue
    raise RuntimeError("Failed to derive secp256k1 generator H")


GENERATOR_H = _derive_generator_h()
GENERATOR_H_HEX = GENERATOR_H.format(True).hex()


# ============================================
# SECP256K1 POINT ARITHMETIC (INFINITY-SAFE)
# ============================================


def _rand_scalar() -> int:
    return secrets.randbelow(SECP256K1_N - 1) + 1


def _point_from_hex(hex_str: str) -> PublicKey:
    return PublicKey(bytes.fromhex(hex_str))


def _point_hex(pt: Optional[PublicKey]) -> str:
    if pt is None:
        return "INFINITY"
    return pt.format(True).hex()


def _point_neg(pt: Optional[PublicKey]) -> Optional[PublicKey]:
    if pt is None:
        return None
    raw = bytearray(pt.format(True))
    raw[0] = 0x03 if raw[0] == 0x02 else 0x02
    return PublicKey(bytes(raw))


def _point_mul(pt: Optional[PublicKey], scalar: int) -> Optional[PublicKey]:
    s = scalar % SECP256K1_N
    if pt is None or s == 0:
        return None
    return pt.multiply(s.to_bytes(32, "big"))


def _point_add(a: Optional[PublicKey], b: Optional[PublicKey]) -> Optional[PublicKey]:
    if a is None:
        return b
    if b is None:
        return a
    neg_b = _point_neg(b)
    if neg_b is not None and a.format(True) == neg_b.format(True):
        return None
    return PublicKey.combine_keys([a, b])


def _point_sub(a: Optional[PublicKey], b: Optional[PublicKey]) -> Optional[PublicKey]:
    return _point_add(a, _point_neg(b))


def _point_sum(points: list[Optional[PublicKey]]) -> Optional[PublicKey]:
    acc: Optional[PublicKey] = None
    for pt in points:
        acc = _point_add(acc, pt)
    return acc


def _pedersen_commit(value: int, blinding: int) -> PublicKey:
    """Compute Pedersen commitment C = value * G + blinding * H on secp256k1."""
    pt = _point_add(_point_mul(GENERATOR_G, value), _point_mul(GENERATOR_H, blinding))
    if pt is None:
        raise ValueError("Degenerate Pedersen commitment at infinity")
    return pt


def _fiat_shamir_challenge(
    domain_tag: str,
    public_inputs: dict[str, Any],
    points: list[Optional[PublicKey]],
    verifier_nonce: str,
) -> int:
    """
    Fiat-Shamir hash over domain tag, all canonical public inputs, EC points,
    and verifier-supplied nonce.
    """
    payload = {
        "domain": domain_tag,
        "public_inputs": public_inputs,
        "points": [_point_hex(p) for p in points],
        "verifier_nonce": str(verifier_nonce),
    }
    digest = sha256_bytes(canonical_dumps(payload).encode("utf-8"))
    challenge = int.from_bytes(digest, "big") % SECP256K1_N
    return challenge if challenge != 0 else 1


# ============================================
# SEALED PEDERSEN COMMITMENTS (CREATION TIME)
# ============================================


def create_pedersen_commitments(
    *,
    risk_score_bps: int,
    confidence_bps: int,
    credit_score: int,
) -> dict[str, Any]:
    """
    Create sealed secp256k1 Pedersen commitments for private scalar metrics
    at decision creation time.
    Returns public commitment hex points (to embed in G_context) and private
    witnesses + blinding factors (to store encrypted server-side).
    """
    r_risk = _rand_scalar()
    r_conf = _rand_scalar()
    r_credit = _rand_scalar()

    c_risk = _pedersen_commit(int(risk_score_bps), r_risk)
    c_conf = _pedersen_commit(int(confidence_bps), r_conf)
    c_credit = _pedersen_commit(int(credit_score), r_credit)

    return {
        "public_commitments": {
            "curve": "secp256k1",
            "generator_h": GENERATOR_H_HEX,
            "risk_score_bps": c_risk.format(True).hex(),
            "confidence_bps": c_conf.format(True).hex(),
            "credit_score": c_credit.format(True).hex(),
        },
        "private_witness": {
            "risk_score_bps": int(risk_score_bps),
            "r_risk": str(r_risk),
            "confidence_bps": int(confidence_bps),
            "r_conf": str(r_conf),
            "credit_score": int(credit_score),
            "r_credit": str(r_credit),
        },
    }


# ============================================
# NIZK OPENING & 16-BIT RANGE PROOFS
# ============================================


def _prove_opening(
    *,
    value: int,
    blinding: int,
    commitment: PublicKey,
    public_inputs: dict[str, Any],
    verifier_nonce: str,
    label: str,
) -> dict[str, str]:
    """Schnorr NIZK proof of knowledge of (value, blinding) such that C = value*G + blinding*H."""
    k_v = _rand_scalar()
    k_r = _rand_scalar()
    R = _point_add(_point_mul(GENERATOR_G, k_v), _point_mul(GENERATOR_H, k_r))
    e = _fiat_shamir_challenge(
        f"ZK_OPENING_V1:{label}",
        public_inputs,
        [GENERATOR_G, GENERATOR_H, commitment, R],
        verifier_nonce,
    )
    s_v = (k_v + e * value) % SECP256K1_N
    s_r = (k_r + e * blinding) % SECP256K1_N
    return {
        "commitment": _point_hex(commitment),
        "R": _point_hex(R),
        "s_v": hex(s_v),
        "s_r": hex(s_r),
    }


def _verify_opening(
    *,
    proof: dict[str, str],
    expected_commitment_hex: str,
    public_inputs: dict[str, Any],
    verifier_nonce: str,
    label: str,
) -> bool:
    try:
        if proof.get("commitment") != expected_commitment_hex:
            return False
        C = _point_from_hex(expected_commitment_hex)
        R = _point_from_hex(proof["R"])
        s_v = int(proof["s_v"], 16) % SECP256K1_N
        s_r = int(proof["s_r"], 16) % SECP256K1_N
        e = _fiat_shamir_challenge(
            f"ZK_OPENING_V1:{label}",
            public_inputs,
            [GENERATOR_G, GENERATOR_H, C, R],
            verifier_nonce,
        )
        lhs = _point_add(_point_mul(GENERATOR_G, s_v), _point_mul(GENERATOR_H, s_r))
        rhs = _point_add(R, _point_mul(C, e))
        return _point_hex(lhs) == _point_hex(rhs)
    except Exception:
        return False


def _prove_range_16bit(
    *,
    metric_name: str,
    value: int,
    blinding: int,
    commitment: PublicKey,
    threshold: int,
    mode: str,  # "le" (value <= threshold) or "ge" (value >= threshold)
    public_inputs: dict[str, Any],
    verifier_nonce: str,
) -> dict[str, Any]:
    """
    Prove 0 <= delta < 2^16 in Zero Knowledge using 16 Pedersen bit commitments
    and 1-of-2 CDS Schnorr OR-proofs bound directly to the sealed `commitment`.
    """
    if mode == "le":
        delta = threshold - value
        delta_blinding = (-blinding) % SECP256K1_N
    elif mode == "ge":
        delta = value - threshold
        delta_blinding = blinding % SECP256K1_N
    else:
        raise ValueError(f"Unsupported range mode: {mode}")

    if delta < 0 or delta >= (1 << RANGE_BITS):
        raise ValueError(
            f"Predicate '{metric_name} {mode} {threshold}' is false for sealed witness (delta={delta})."
        )

    bit_blindings = [_rand_scalar() for _ in range(RANGE_BITS - 1)]
    weighted_sum = sum(((1 << i) * bit_blindings[i]) for i in range(RANGE_BITS - 1)) % SECP256K1_N
    last_blinding = ((delta_blinding - weighted_sum) * INV_2_POW_15) % SECP256K1_N
    bit_blindings.append(last_blinding)

    bit_proofs: list[dict[str, str]] = []
    for i in range(RANGE_BITS):
        bit = (delta >> i) & 1
        r_i = bit_blindings[i]
        B_i = _pedersen_commit(bit, r_i)
        P0 = B_i
        P1 = _point_sub(B_i, GENERATOR_G)

        bit_pub = {
            **public_inputs,
            "metric": metric_name,
            "mode": mode,
            "threshold": int(threshold),
            "bit_index": i,
        }

        if bit == 0:
            w = _rand_scalar()
            R0 = _point_mul(GENERATOR_H, w)
            e1 = _rand_scalar()
            s1 = _rand_scalar()
            R1 = _point_sub(_point_mul(GENERATOR_H, s1), _point_mul(P1, e1))
            e = _fiat_shamir_challenge(
                "ZK_BIT_OR_V1", bit_pub, [B_i, R0, R1], verifier_nonce
            )
            e0 = (e - e1) % SECP256K1_N
            s0 = (w + e0 * r_i) % SECP256K1_N
        else:
            w = _rand_scalar()
            R1 = _point_mul(GENERATOR_H, w)
            e0 = _rand_scalar()
            s0 = _rand_scalar()
            R0 = _point_sub(_point_mul(GENERATOR_H, s0), _point_mul(P0, e0))
            e = _fiat_shamir_challenge(
                "ZK_BIT_OR_V1", bit_pub, [B_i, R0, R1], verifier_nonce
            )
            e1 = (e - e0) % SECP256K1_N
            s1 = (w + e1 * r_i) % SECP256K1_N

        bit_proofs.append(
            {
                "B": _point_hex(B_i),
                "R0": _point_hex(R0),
                "R1": _point_hex(R1),
                "e0": hex(e0),
                "e1": hex(e1),
                "s0": hex(s0),
                "s1": hex(s1),
            }
        )

    return {
        "metric": metric_name,
        "mode": mode,
        "threshold": int(threshold),
        "sealed_commitment": _point_hex(commitment),
        "bits": bit_proofs,
    }


def _verify_range_16bit(
    *,
    range_proof: dict[str, Any],
    expected_commitment_hex: str,
    public_inputs: dict[str, Any],
    verifier_nonce: str,
) -> bool:
    try:
        if range_proof.get("sealed_commitment") != expected_commitment_hex:
            return False

        C_metric = _point_from_hex(expected_commitment_hex)
        threshold = int(range_proof["threshold"])
        mode = range_proof["mode"]
        metric_name = str(range_proof["metric"])
        bits = range_proof.get("bits") or []
        if len(bits) != RANGE_BITS:
            return False

        weighted_B: list[Optional[PublicKey]] = []
        for i, bp in enumerate(bits):
            B_i = _point_from_hex(bp["B"])
            R0 = _point_from_hex(bp["R0"])
            R1 = _point_from_hex(bp["R1"])
            e0 = int(bp["e0"], 16) % SECP256K1_N
            e1 = int(bp["e1"], 16) % SECP256K1_N
            s0 = int(bp["s0"], 16) % SECP256K1_N
            s1 = int(bp["s1"], 16) % SECP256K1_N

            bit_pub = {
                **public_inputs,
                "metric": metric_name,
                "mode": mode,
                "threshold": threshold,
                "bit_index": i,
            }
            e = _fiat_shamir_challenge(
                "ZK_BIT_OR_V1", bit_pub, [B_i, R0, R1], verifier_nonce
            )
            if (e0 + e1) % SECP256K1_N != e:
                return False

            # Branch 0: s0*H == R0 + e0*B_i
            lhs0 = _point_mul(GENERATOR_H, s0)
            rhs0 = _point_add(R0, _point_mul(B_i, e0))
            if _point_hex(lhs0) != _point_hex(rhs0):
                return False

            # Branch 1: s1*H == R1 + e1*(B_i - G)
            P1 = _point_sub(B_i, GENERATOR_G)
            lhs1 = _point_mul(GENERATOR_H, s1)
            rhs1 = _point_add(R1, _point_mul(P1, e1))
            if _point_hex(lhs1) != _point_hex(rhs1):
                return False

            weighted_B.append(_point_mul(B_i, 1 << i))

        sum_B = _point_sum(weighted_B)
        T_G = _point_mul(GENERATOR_G, threshold)
        if mode == "le":
            target = _point_sub(T_G, C_metric)
        elif mode == "ge":
            target = _point_sub(C_metric, T_G)
        else:
            return False

        return _point_hex(sum_B) == _point_hex(target)
    except Exception:
        return False


# ============================================
# CROSS-BANK ZK PROOF GENERATION & VERIFICATION
# ============================================


def generate_cross_bank_zk_proof(
    *,
    decision_record: dict[str, Any],
    snapshot_record: dict[str, Any],
    encrypted_witness: str,
    verifier_nonce: Optional[str] = None,
    max_risk_bps: int = 8500,
    min_confidence_bps: int = 5000,
    min_credit_score: int = 500,
    manager: InstitutionKeyManager = key_manager,
) -> dict[str, Any]:
    """
    Generate a PII-free Zero-Knowledge Precedent & Compliance Proof Bundle
    reusing ONLY the sealed Pedersen commitments stored inside G_context.
    """
    nonce = (verifier_nonce or secrets.token_hex(16)).strip()
    frozen_leaves: list[dict[str, Any]] = json.loads(
        snapshot_record["frozen_leaves_json"]
    )
    witness = manager.decrypt_witness(encrypted_witness)

    zk_idx = next(
        (i for i, lf in enumerate(frozen_leaves) if lf.get("leaf_type") == "zk_commitments"),
        None,
    )
    if zk_idx is None:
        raise ValueError("Decision snapshot does not contain sealed zk_commitments leaf.")

    zk_leaf = frozen_leaves[zk_idx]
    if zk_leaf.get("generator_h") != GENERATOR_H_HEX:
        raise ValueError("Sealed generator_h does not match secp256k1 H generator.")

    zk_merkle_proof = get_merkle_inclusion_proof(frozen_leaves, zk_idx)

    # Reveal only non-PII policy and precedent leaves with their Merkle inclusion proofs
    disclosed_precedent_proofs = []
    disclosed_policy_proofs = []
    for idx, leaf in enumerate(frozen_leaves):
        ltype = leaf.get("leaf_type")
        if ltype == "precedent_decision":
            disclosed_precedent_proofs.append(
                {
                    "leaf": leaf,
                    "merkle_proof": get_merkle_inclusion_proof(frozen_leaves, idx),
                }
            )
        elif ltype == "policy":
            disclosed_policy_proofs.append(
                {
                    "leaf": leaf,
                    "merkle_proof": get_merkle_inclusion_proof(frozen_leaves, idx),
                }
            )

    commitments = zk_leaf["commitments"]
    C_risk = _point_from_hex(commitments["risk_score_bps"])
    C_conf = _point_from_hex(commitments["confidence_bps"])
    C_credit = _point_from_hex(commitments["credit_score"])

    nonce_digest = sha256_bytes(bytes.fromhex(str(snapshot_record["decision_nonce"]))).hex()
    public_statement = {
        "decision_root_hash": str(decision_record["root_hash"]),
        "state_snapshot_hash": str(decision_record["state_snapshot_hash"]),
        "policy_hash": str(decision_record["policy_hash"]),
        "llm_version_hash": str(decision_record["llm_version_hash"]),
        "prompt_hash": str(decision_record["prompt_hash"]),
        "context_merkle_root": str(decision_record["context_merkle_root"]),
        "decision_nonce_digest": nonce_digest,
        "category": str(decision_record.get("category") or ""),
        "decision_type": str(decision_record.get("decision_type") or ""),
        "seal_status": str(decision_record.get("seal_status") or "live-sealed"),
        "predicates": {
            "max_risk_bps": int(max_risk_bps),
            "min_confidence_bps": int(min_confidence_bps),
            "min_credit_score": int(min_credit_score),
        },
    }

    opening_proofs = {
        "risk_score_bps": _prove_opening(
            value=int(witness["risk_score_bps"]),
            blinding=int(witness["r_risk"]),
            commitment=C_risk,
            public_inputs=public_statement,
            verifier_nonce=nonce,
            label="risk_score_bps",
        ),
        "confidence_bps": _prove_opening(
            value=int(witness["confidence_bps"]),
            blinding=int(witness["r_conf"]),
            commitment=C_conf,
            public_inputs=public_statement,
            verifier_nonce=nonce,
            label="confidence_bps",
        ),
        "credit_score": _prove_opening(
            value=int(witness["credit_score"]),
            blinding=int(witness["r_credit"]),
            commitment=C_credit,
            public_inputs=public_statement,
            verifier_nonce=nonce,
            label="credit_score",
        ),
    }

    range_proofs = [
        _prove_range_16bit(
            metric_name="risk_score_bps",
            value=int(witness["risk_score_bps"]),
            blinding=int(witness["r_risk"]),
            commitment=C_risk,
            threshold=int(max_risk_bps),
            mode="le",
            public_inputs=public_statement,
            verifier_nonce=nonce,
        ),
        _prove_range_16bit(
            metric_name="confidence_bps",
            value=int(witness["confidence_bps"]),
            blinding=int(witness["r_conf"]),
            commitment=C_conf,
            threshold=int(min_confidence_bps),
            mode="ge",
            public_inputs=public_statement,
            verifier_nonce=nonce,
        ),
        _prove_range_16bit(
            metric_name="credit_score",
            value=int(witness["credit_score"]),
            blinding=int(witness["r_credit"]),
            commitment=C_credit,
            threshold=int(min_credit_score),
            mode="ge",
            public_inputs=public_statement,
            verifier_nonce=nonce,
        ),
    ]

    return {
        "protocol": "context-graph-zk-merkle-dag-v1",
        "disclaimer": CRYPTO_DISCLAIMER,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "verifier_nonce": nonce,
        "institution": {
            "signer_key_id": str(decision_record["signer_key_id"]),
            "public_key_hex": str(decision_record["signer_public_key_hex"]),
            "signature": str(decision_record["signature"]),
        },
        "public_statement": public_statement,
        "sealed_zk_leaf": zk_leaf,
        "sealed_zk_merkle_proof": zk_merkle_proof,
        "disclosed_policies": disclosed_policy_proofs,
        "disclosed_precedents": disclosed_precedent_proofs,
        "zk_proofs": {
            "curve": "secp256k1",
            "generator_h": GENERATOR_H_HEX,
            "openings": opening_proofs,
            "ranges": range_proofs,
        },
        "pii_redacted": [
            "Person.name",
            "Person.email",
            "Person.phone",
            "Account.account_number",
            "Transaction.details",
            "Decision.reasoning",
            "raw_risk_score_bps",
            "raw_credit_score",
        ],
    }


def verify_cross_bank_zk_proof(
    proof_bundle: dict[str, Any],
    *,
    expected_verifier_nonce: Optional[str] = None,
    trusted_public_key_hex: Optional[str] = None,
    manager: InstitutionKeyManager = key_manager,
) -> dict[str, Any]:
    """
    Statelessly verify a Cross-Bank Zero-Knowledge Proof Bundle without access
    to Bank A's Neo4j database or customer PII.
    """
    checks: dict[str, bool] = {}
    errors: list[str] = []

    try:
        pub_stmt = proof_bundle["public_statement"]
        inst = proof_bundle["institution"]
        nonce = str(proof_bundle["verifier_nonce"])

        if expected_verifier_nonce is not None and nonce != expected_verifier_nonce:
            checks["verifier_nonce_match"] = False
            errors.append("Verifier nonce mismatch.")
        else:
            checks["verifier_nonce_match"] = True

        # 1. Verify Ed25519 signature on H_node
        pub_key_hex = trusted_public_key_hex or str(inst["public_key_hex"])
        sig_ok = manager.verify_digest(
            str(pub_stmt["decision_root_hash"]),
            str(inst["signature"]),
            public_key_hex=pub_key_hex,
        )
        checks["ed25519_signature"] = sig_ok
        if not sig_ok:
            errors.append("Invalid Ed25519 institution signature.")

        # 2. Verify H_node recomputation over fixed-width 32-byte digests
        combined = (
            bytes.fromhex(pub_stmt["state_snapshot_hash"])
            + bytes.fromhex(pub_stmt["policy_hash"])
            + bytes.fromhex(pub_stmt["llm_version_hash"])
            + bytes.fromhex(pub_stmt["prompt_hash"])
            + bytes.fromhex(pub_stmt["context_merkle_root"])
            + bytes.fromhex(pub_stmt["decision_nonce_digest"])
        )
        recomputed_root = sha256_bytes(combined).hex()
        root_ok = recomputed_root == pub_stmt["decision_root_hash"]
        checks["h_node_recomputation"] = root_ok
        if not root_ok:
            errors.append("H_node root hash does not match component digests.")

        # 3. Verify sealed zk_commitments leaf belongs to MerkleRoot(G_context)
        zk_leaf = proof_bundle["sealed_zk_leaf"]
        zk_merkle_ok = (
            zk_leaf.get("leaf_type") == "zk_commitments"
            and zk_leaf.get("generator_h") == GENERATOR_H_HEX
            and verify_merkle_inclusion_proof(
                zk_leaf,
                proof_bundle["sealed_zk_merkle_proof"],
                pub_stmt["context_merkle_root"],
            )
        )
        checks["zk_commitments_merkle_binding"] = zk_merkle_ok
        if not zk_merkle_ok:
            errors.append(
                "ZK commitment points are not validly committed inside sealed MerkleRoot(G_context)."
            )

        # 4. Verify all disclosed precedent & policy Merkle inclusion proofs
        merkle_root = pub_stmt["context_merkle_root"]
        precedent_ok = all(
            item["leaf"].get("leaf_type") == "precedent_decision"
            and verify_merkle_inclusion_proof(item["leaf"], item["merkle_proof"], merkle_root)
            for item in proof_bundle.get("disclosed_precedents", [])
        )
        policy_ok = all(
            item["leaf"].get("leaf_type") == "policy"
            and verify_merkle_inclusion_proof(item["leaf"], item["merkle_proof"], merkle_root)
            for item in proof_bundle.get("disclosed_policies", [])
        )
        checks["disclosed_precedents_merkle"] = precedent_ok
        checks["disclosed_policies_merkle"] = policy_ok
        if not precedent_ok or not policy_ok:
            errors.append("One or more disclosed policy/precedent Merkle proofs failed.")

        # 5. Verify Schnorr opening proofs & 16-bit range proofs against sealed commitments
        sealed_commitments = zk_leaf["commitments"]
        openings = proof_bundle["zk_proofs"]["openings"]
        openings_ok = all(
            _verify_opening(
                proof=openings[metric],
                expected_commitment_hex=sealed_commitments[metric],
                public_inputs=pub_stmt,
                verifier_nonce=nonce,
                label=metric,
            )
            for metric in ("risk_score_bps", "confidence_bps", "credit_score")
        )
        checks["schnorr_openings"] = openings_ok
        if not openings_ok:
            errors.append("Schnorr opening proof failed against sealed Pedersen commitments.")

        predicates = pub_stmt["predicates"]
        expected_thresholds = {
            "risk_score_bps": ("le", int(predicates["max_risk_bps"])),
            "confidence_bps": ("ge", int(predicates["min_confidence_bps"])),
            "credit_score": ("ge", int(predicates["min_credit_score"])),
        }
        ranges = proof_bundle["zk_proofs"]["ranges"]
        ranges_ok = len(ranges) == 3 and all(
            r["metric"] in expected_thresholds
            and r["mode"] == expected_thresholds[r["metric"]][0]
            and int(r["threshold"]) == expected_thresholds[r["metric"]][1]
            and _verify_range_16bit(
                range_proof=r,
                expected_commitment_hex=sealed_commitments[r["metric"]],
                public_inputs=pub_stmt,
                verifier_nonce=nonce,
            )
            for r in ranges
        )
        checks["zk_range_proofs"] = ranges_ok
        if not ranges_ok:
            errors.append("16-bit Zero-Knowledge range proof failed.")

    except Exception as exc:
        checks["malformed_bundle"] = False
        errors.append(f"Malformed ZK proof bundle: {exc}")

    return {
        "verified": bool(checks) and all(checks.values()),
        "disclaimer": CRYPTO_DISCLAIMER,
        "checks": checks,
        "errors": errors,
        "precedent_count": len(proof_bundle.get("disclosed_precedents", [])),
        "policy_count": len(proof_bundle.get("disclosed_policies", [])),
    }
