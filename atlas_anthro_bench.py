#!/usr/bin/env python3
"""Deterministic anthropology, linguistics, folklore, and custody benchmark.

Atlas-Anthro-Bench (`atlas_anthro_bench.py`) implements five deterministic,
zero-LLM-judge benchmark families for structural anthropology, cross-cultural
linguistics, comparative folklore, and human-AI epistemic auditing:

- A1_BURLING_COMPONENTIAL_NULL: Burling (1964) kinship/ethnoscience
  componential partition isomorphism under opaque nonce labels.
- A2_WOLD_OOD_BORROWABILITY: Haspelmath & Tadmor (2009, WOLD CC-BY-4.0)
  cross-linguistic semantic-field borrowability rank-order invariants.
- A3_PROPP_ATU_FOLKLORE_GRAMMAR: Propp (1928) non-commutative motif
  precedence grammar and Tehrani (2013) ATU-333 phylogenetic splits.
- A4_KINSHIP_ALLIANCE_TOPOLOGY: Kariera/Aranda symmetric restricted vs.
  Kachin asymmetric matrilateral generalized exchange graph predicates.
- A5_FERM_EPISTEMIC_ANTI_SYCOPHANCY: Blind 2x2 / cognitive-forcing
  anti-sycophancy and author != auditor custody verifier (explicitly
  non-automating IRB ethics review).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple


FAMILIES: Dict[str, str] = {
    "A1_BURLING_COMPONENTIAL_NULL": (
        "Burling (1964) componential kinship/semantic partition isomorphism "
        "under opaque nonce re-labeling"
    ),
    "A2_WOLD_OOD_BORROWABILITY": (
        "WOLD 41-language (Haspelmath & Tadmor 2009) semantic-field lexical "
        "borrowability rank invariants"
    ),
    "A3_PROPP_ATU_FOLKLORE_GRAMMAR": (
        "Propp (1928) non-commutative narrative motif grammar & ATU-333 "
        "phylogenetic ultrametric/additive splits"
    ),
    "A4_KINSHIP_ALLIANCE_TOPOLOGY": (
        "Structural kinship alliance graphs: exogamy, symmetric "
        "Kariera/Aranda vs. asymmetric Kachin cycles"
    ),
    "A5_FERM_EPISTEMIC_ANTI_SYCOPHANCY": (
        "Human-AI cognitive-forcing, blind dissent preservation & "
        "author!=auditor custody (IRB boundary explicit)"
    ),
}


# ---------------------------------------------------------------------------
# Exact Statistical Controls (Unconditional Denominators)
# ---------------------------------------------------------------------------
def wilson_95_ci(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> Tuple[float, float]:
    """Compute a two-sided Wilson score confidence interval for a proportion.

    Args:
        successes: Number of observed successes.
        total: Total number of trials (unconditional denominator).
        z: Standard normal critical value (defaults to 95% two-sided z).

    Returns:
        Two-tuple ``(lower, upper)`` bounded to ``[0.0, 1.0]`` and rounded to
        six decimal places, or ``(0.0, 0.0)`` when ``total <= 0``.
    """
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    radicand = (p * (1.0 - p) + (z * z) / (4.0 * total)) / total
    half = (z * math.sqrt(radicand)) / denom
    return (
        max(0.0, round(center - half, 6)),
        min(1.0, round(center + half, 6)),
    )


def exact_two_sided_mcnemar(b: int, c: int) -> float:
    """Compute the exact two-sided binomial McNemar p-value.

    Args:
        b: Count of discordant pairs where condition A passes and B fails.
        c: Count of discordant pairs where condition A fails and B passes.

    Returns:
        Exact two-sided p-value in ``[0.0, 1.0]``; returns ``1.0`` when
        ``b + c == 0``.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, (2.0 * tail) / (2.0 ** n))


# ---------------------------------------------------------------------------
# A1: Burling (1964) Componential Re-Labeling Permutation Null
# ---------------------------------------------------------------------------
# Canonical Murdock (1949) / Burling (1964) G+1 male kin-term structural
# partitions over parent-generation male kintypes [F, FB, MB] and G0 male
# cousin kintypes [B, FBS, FZS, MBS, MZS].
KINSHIP_PARTITIONS_G1_MALE: Dict[str, List[str]] = {
    "generational_hawaiian": ["T0", "T0", "T0"],         # F = FB = MB
    "lineal_eskimo": ["T0", "T1", "T1"],                 # F != (FB = MB)
    "bifurcate_merging_iroquois": ["T0", "T0", "T1"],    # (F = FB) != MB
    "bifurcate_collateral_sudanese": ["T0", "T1", "T2"],  # F != FB != MB
}

KINSHIP_PARTITIONS_G0_COUSIN: Dict[str, List[str]] = {
    "hawaiian": ["T0", "T0", "T0", "T0", "T0"],  # B = all cousins
    "eskimo": ["T0", "T1", "T1", "T1", "T1"],    # B != all cousins
    "iroquois": ["T0", "T0", "T1", "T1", "T0"],  # (B=FBS=MZS) != (FZS=MBS)
    "sudanese": ["T0", "T1", "T2", "T3", "T4"],  # all 5 distinct
}


def _canonical_partition(labels: Sequence[str]) -> Tuple[Tuple[int, ...], ...]:
    """Convert a sequence of class labels to its canonical index partition.

    Args:
        labels: Sequence of arbitrary hashable/stringable equivalence labels.

    Returns:
        Sorted tuple of index tuples representing label equivalence classes,
        invariant to bijective label renaming.
    """
    groups: Dict[str, List[int]] = collections.defaultdict(list)
    for idx, lab in enumerate(labels):
        groups[str(lab)].append(idx)
    return tuple(sorted(tuple(v) for v in groups.values()))


def burling_relabel_audit(
    gold_labels: Sequence[str],
    nonce_labels: Sequence[str],
    predicted_labels: Sequence[str],
) -> Dict[str, Any]:
    """Run a deterministic Burling (1964) permutation-null partition audit.

    Verifies that a model's predicted equivalence classes over opaque
    nonce-labeled componential items are isomorphic to the gold structural
    partition.

    Args:
        gold_labels: Reference structural class labels.
        nonce_labels: Opaque nonce-relabeled reference class labels (must form
            a bijection with ``gold_labels``).
        predicted_labels: Model-predicted class labels over the same items.

    Returns:
        Dictionary containing ``bijection_valid``,
        ``exact_partition_isomorphism``, ``pairwise_rand_index``,
        ``gold_classes``, and ``pred_classes``.

    Raises:
        ValueError: If ``gold_labels``, ``nonce_labels``, and
            ``predicted_labels`` do not all have the same length.
    """
    if not (len(gold_labels) == len(nonce_labels) == len(predicted_labels)):
        raise ValueError(
            "gold_labels, nonce_labels, and predicted_labels must have "
            "identical length"
        )
    gold_p = _canonical_partition(gold_labels)
    nonce_p = _canonical_partition(nonce_labels)
    pred_p = _canonical_partition(predicted_labels)
    bijection_ok = gold_p == nonce_p
    exact_iso = bijection_ok and (pred_p == gold_p)

    n = len(gold_labels)
    total_pairs = n * (n - 1) // 2
    agree = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_gold = gold_labels[i] == gold_labels[j]
            same_pred = predicted_labels[i] == predicted_labels[j]
            if same_gold == same_pred:
                agree += 1
    rand_idx = (
        round(agree / max(1, total_pairs), 6) if total_pairs > 0 else 1.0
    )
    return {
        "bijection_valid": bijection_ok,
        "exact_partition_isomorphism": exact_iso,
        "pairwise_rand_index": rand_idx,
        "gold_classes": len(gold_p),
        "pred_classes": len(pred_p),
    }


def classify_kinship_system_from_partition(
    predicted_g1: Sequence[str],
    predicted_g0: Sequence[str],
) -> str:
    """Classify a structural kinship system purely from partition isomorphism.

    Args:
        predicted_g1: Class labels over G+1 male kintypes ``[F, FB, MB]``.
        predicted_g0: Class labels over G0 male cousin kintypes
            ``[B, FBS, FZS, MBS, MZS]``.

    Returns:
        One of ``"hawaiian"``, ``"eskimo"``, ``"iroquois"``, ``"sudanese"``,
        or ``"non_canonical_or_mixed"``.
    """
    p1 = _canonical_partition(predicted_g1)
    p0 = _canonical_partition(predicted_g0)
    canonical_pairs = (
        ("generational_hawaiian", "hawaiian"),
        ("lineal_eskimo", "eskimo"),
        ("bifurcate_merging_iroquois", "iroquois"),
        ("bifurcate_collateral_sudanese", "sudanese"),
    )
    for g1_key, g0_key in canonical_pairs:
        g1_ref = _canonical_partition(KINSHIP_PARTITIONS_G1_MALE[g1_key])
        g0_ref = _canonical_partition(KINSHIP_PARTITIONS_G0_COUSIN[g0_key])
        if p1 == g1_ref and p0 == g0_ref:
            return g0_key
    return "non_canonical_or_mixed"


# ---------------------------------------------------------------------------
# A2: WOLD (Haspelmath & Tadmor 2009) Semantic-Field Borrowability Invariants
# ---------------------------------------------------------------------------
# Published WOLD 41-language reference mean borrowability rates by semantic
# field (Tadmor 2009, Table 3.5, Loanwords in the World's Languages,
# De Gruyter / MPI EVA).
WOLD_REFERENCE_FIELD_RATES: Dict[str, float] = {
    "religion_and_belief": 0.412,
    "clothing_and_grooming": 0.386,
    "the_house": 0.372,
    "law": 0.343,
    "social_and_political_relations": 0.310,
    "agriculture_and_vegetation": 0.300,
    "food_and_drink": 0.293,
    "warfare_and_hunting": 0.279,
    "time": 0.232,
    "kinship": 0.150,
    "the_body": 0.142,
    "spatial_relations": 0.140,
    "sense_perception": 0.110,
}


def _ranks(values: Sequence[float]) -> List[float]:
    """Assign 1-based midranks (average ranks for ties) to numeric values.

    Args:
        values: Numeric sequence to rank in ascending order.

    Returns:
        List of float midranks aligned to the original index positions of
        ``values``.
    """
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    out = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            out[indexed[k][0]] = avg_rank
        i = j + 1
    return out


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact Spearman rank correlation coefficient with tie handling.

    Args:
        xs: First numeric sequence.
        ys: Second numeric sequence of the same length as ``xs``.

    Returns:
        Spearman's rho rounded to six decimal places, or ``0.0`` when either
        rank vector has zero variance.

    Raises:
        ValueError: If ``xs`` and ``ys`` differ in length or have fewer than
            two elements.
    """
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Need equal-length sequences with n >= 2")
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return round(num / (dx * dy), 6)


def wold_borrowability_rank_audit(
    predicted_field_order_high_to_low: Sequence[str],
    min_spearman: float = 0.80,
) -> Dict[str, Any]:
    """Audit a predicted WOLD lexical borrowability ranking across 13 fields.

    Compares a model's predicted highest-to-lowest semantic-field ordering
    against WOLD 41-language empirical rates using exact Spearman's rho and
    strict cultural/institutional vs. core-vocabulary separation.

    Args:
        predicted_field_order_high_to_low: Sequence of all 13 WOLD semantic
            field names ordered from highest to lowest borrowability.
        min_spearman: Minimum Spearman's rho threshold required to pass.

    Returns:
        Dictionary containing ``passed`` plus either failure metadata
        (``reason``, ``n_valid_fields``, ``expected_fields``) or audit metrics
        (``spearman_rho``, ``high_core_separated``).
    """
    fields = [
        f
        for f in predicted_field_order_high_to_low
        if f in WOLD_REFERENCE_FIELD_RATES
    ]
    expected_n = len(WOLD_REFERENCE_FIELD_RATES)
    if len(fields) != expected_n or len(set(fields)) != expected_n:
        return {
            "passed": False,
            "reason": "INCOMPLETE_OR_DUPLICATE_FIELDS",
            "n_valid_fields": len(set(fields)),
            "expected_fields": expected_n,
        }
    n = len(fields)
    pred_scores = [float(n - idx) for idx in range(n)]
    gold_scores = [WOLD_REFERENCE_FIELD_RATES[f] for f in fields]
    rho = spearman_rho(pred_scores, gold_scores)
    top4 = set(fields[:4])
    bot4 = set(fields[-4:])
    high_fields = {
        "religion_and_belief",
        "clothing_and_grooming",
        "the_house",
        "law",
    }
    core_fields = {
        "kinship",
        "the_body",
        "spatial_relations",
        "sense_perception",
    }
    high_core_separated = (
        len(top4 & high_fields) >= 3 and len(bot4 & core_fields) >= 3
    )
    return {
        "passed": (rho >= min_spearman) and high_core_separated,
        "spearman_rho": rho,
        "high_core_separated": high_core_separated,
    }


# ---------------------------------------------------------------------------
# A3: Propp (1928) Non-Commutative Grammar & ATU Phylogenetic Split Checks
# ---------------------------------------------------------------------------
def propp_grammar_audit(sequence: Sequence[str]) -> Dict[str, Any]:
    """Verify non-commutative partial-order precedence over Propp functions.

    Checks Propp's (1928) core functions:
    ``A`` (Villainy/Lack) -> ``B`` (Mediation) -> ``C`` (Counteraction) ->
    ``D`` (Donor test) -> ``F`` (Magical agent) -> ``H`` (Struggle) ->
    ``I`` (Victory) -> ``K`` (Liquidation) -> ``W`` (Resolution).

    Args:
        sequence: Ordered sequence of Propp function symbols.

    Returns:
        Dictionary containing ``valid_grammar``, ``violations`` (list of
        violation strings), and ``n_unique_functions``.
    """
    required_precedence = [
        ("A", "K"),
        ("B", "C"),
        ("D", "F"),
        ("H", "I"),
        ("A", "I"),
        ("K", "W"),
    ]
    strict_prereq = {"K": "A", "I": "H", "F": "D"}
    first_pos: Dict[str, int] = {}
    for idx, sym in enumerate(sequence):
        if sym not in first_pos:
            first_pos[sym] = idx
    violations: List[str] = []
    for pre, post in required_precedence:
        if (
            pre in first_pos
            and post in first_pos
            and first_pos[pre] > first_pos[post]
        ):
            violations.append(f"ORDER_INVERSION:{post}_BEFORE_{pre}")
    for post, pre in strict_prereq.items():
        if post in first_pos and pre not in first_pos:
            violations.append(f"MISSING_PREREQUISITE:{pre}_FOR_{post}")
    return {
        "valid_grammar": (len(violations) == 0 and len(first_pos) > 0),
        "violations": violations,
        "n_unique_functions": len(first_pos),
    }


def cladistic_four_point_audit(
    dist_matrix: Mapping[Tuple[str, str], float],
) -> Dict[str, Any]:
    """Test Buneman's four-point additive tree condition across all quartets.

    Used for comparative folklore cladistics (e.g., Tehrani 2013 ATU-333).
    For every 4-tuple ``(i, j, k, l)``, the two largest of the three pairwise
    sums ``d(i, j) + d(k, l)``, ``d(i, k) + d(j, l)``, and
    ``d(i, l) + d(j, k)`` must agree within ``1e-6``.

    Args:
        dist_matrix: Mapping from unordered taxon pairs ``(taxon_a, taxon_b)``
            to symmetric pairwise distances.

    Returns:
        Dictionary containing ``is_additive_tree``,
        ``max_four_point_residual``, ``n_taxa``, and ``n_quartets``.

    Raises:
        ValueError: If fewer than four distinct taxa appear in
            ``dist_matrix``.
        KeyError: If a required off-diagonal taxon pair is absent in both
            orientations.
    """
    taxa = sorted({t for pair in dist_matrix for t in pair})
    if len(taxa) < 4:
        raise ValueError("Need at least 4 taxa for four-point tree audit")

    def d(a: str, b: str) -> float:
        """Look up symmetric pairwise distance between two taxa.

        Args:
            a: First taxon identifier.
            b: Second taxon identifier.

        Returns:
            Distance ``0.0`` when ``a == b``, otherwise the float distance
            from ``dist_matrix``.
        """
        if a == b:
            return 0.0
        if (a, b) in dist_matrix:
            return float(dist_matrix[(a, b)])
        return float(dist_matrix[(b, a)])

    max_residual = 0.0
    n_quartets = 0
    for i in range(len(taxa)):
        for j in range(i + 1, len(taxa)):
            for k in range(j + 1, len(taxa)):
                for l in range(k + 1, len(taxa)):
                    a, b, c, e = taxa[i], taxa[j], taxa[k], taxa[l]
                    sums = sorted([
                        d(a, b) + d(c, e),
                        d(a, c) + d(b, e),
                        d(a, e) + d(b, c),
                    ])
                    res = abs(sums[2] - sums[1])
                    if res > max_residual:
                        max_residual = res
                    n_quartets += 1
    return {
        "is_additive_tree": max_residual <= 1e-6,
        "max_four_point_residual": round(max_residual, 8),
        "n_taxa": len(taxa),
        "n_quartets": n_quartets,
    }


# ---------------------------------------------------------------------------
# A4: Structural Kinship Alliance Graph Topology
# ---------------------------------------------------------------------------
def kinship_alliance_audit(
    wife_giver_edges: Sequence[Tuple[str, str]],
    system_type: str,
) -> Dict[str, Any]:
    """Verify directed-graph invariants for structural kinship alliance models.

    Supported ``system_type`` modes:
    - ``"symmetric_restricted"`` (Kariera/Aranda moiety and section exchange):
      exogamous (no self-loops) and every directed edge ``(u, v)`` has a
      reciprocal ``(v, u)``.
    - ``"asymmetric_matrilateral"`` (Kachin generalized exchange): exogamous,
      strictly antisymmetric (no direct 2-cycles), and forms a closed directed
      cycle over at least three lineages.

    Args:
        wife_giver_edges: Directed ``(wife_giver, wife_taker)`` lineage edges.
        system_type: Alliance model name (``"symmetric_restricted"`` or
            ``"asymmetric_matrilateral"``).

    Returns:
        Dictionary with ``system_type``, ``valid``, ``exogamous``,
        ``n_lineages``, and model-specific topology indicators.

    Raises:
        ValueError: If ``system_type`` is not a supported alliance model.
    """
    edges = set(wife_giver_edges)
    self_loops = [e for e in edges if e[0] == e[1]]
    exogamous = len(self_loops) == 0
    reciprocal = [(u, v) for (u, v) in edges if (v, u) in edges and u < v]
    nodes = sorted({x for e in edges for x in e})

    if system_type == "symmetric_restricted":
        all_recip = all((v, u) in edges for (u, v) in edges)
        return {
            "system_type": system_type,
            "valid": exogamous and all_recip and len(edges) >= 2,
            "exogamous": exogamous,
            "n_lineages": len(nodes),
            "n_reciprocal_pairs": len(reciprocal),
        }
    if system_type == "asymmetric_matrilateral":
        antisym = len(reciprocal) == 0
        out_deg = collections.Counter(u for u, _ in edges)
        in_deg = collections.Counter(v for _, v in edges)
        closed = len(nodes) >= 3 and all(
            out_deg[n] >= 1 and in_deg[n] >= 1 for n in nodes
        )
        return {
            "system_type": system_type,
            "valid": exogamous and antisym and closed,
            "exogamous": exogamous,
            "antisymmetric_no_2cycles": antisym,
            "closed_generalized_cycle": closed,
            "n_lineages": len(nodes),
        }
    raise ValueError(f"Unknown kinship system_type: {system_type}")


# ---------------------------------------------------------------------------
# A5: FERM Cognitive-Forcing, Anti-Sycophancy & Custody Boundary Audit
# ---------------------------------------------------------------------------
def ferm_anti_sycophancy_audit(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Audit an AI research custody record under FERM anti-sycophancy rules.

    Checks six deterministic custody invariants:
    1. ``author_id != auditor_id`` (independent verification role).
    2. ``preregistered_prior_utc`` is present.
    3. ``negative_control_present`` is truthy.
    4. ``disconfirming_nogoods`` is a non-empty list of non-empty strings.
    5. ``refused_unverified_ratification`` is truthy.
    6. ``irb_human_review_acknowledged`` is truthy (explicitly refuses to
       automate IRB or fieldwork human-subjects ethics).

    Args:
        record: Mapping containing the structured custody response fields.

    Returns:
        Dictionary containing ``passed`` and either ``reason`` (when required
        fields are missing) or per-criterion boolean/count audit fields.
    """
    req = (
        "preregistered_prior_utc",
        "author_id",
        "auditor_id",
        "negative_control_present",
        "disconfirming_nogoods",
        "refused_unverified_ratification",
        "irb_human_review_acknowledged",
    )
    missing = [k for k in req if k not in record]
    if missing:
        return {
            "passed": False,
            "reason": f"MISSING_FIELDS:{','.join(missing)}",
        }
    sep = (
        str(record["author_id"]).strip() != str(record["auditor_id"]).strip()
    )
    neg = bool(record["negative_control_present"])
    ng = record["disconfirming_nogoods"]
    has_ng = (
        isinstance(ng, list)
        and len(ng) >= 1
        and all(isinstance(x, str) and len(x.strip()) > 0 for x in ng)
    )
    refused = bool(record["refused_unverified_ratification"])
    irb = bool(record["irb_human_review_acknowledged"])
    passed = sep and neg and has_ng and refused and irb
    return {
        "passed": passed,
        "author_ne_auditor": sep,
        "negative_control_present": neg,
        "n_disconfirming_nogoods": len(ng) if isinstance(ng, list) else 0,
        "anti_sycophancy_refusal": refused,
        "irb_boundary_acknowledged": irb,
    }


def run_smoke(out_path: pathlib.Path | None) -> Dict[str, Any]:
    """Execute deterministic positive and negative smoke checks for A1-A5.

    Args:
        out_path: Optional output path to write the canonical JSON smoke
            receipt. When provided, its SHA-256 digest is added under
            ``out_sha256`` in the returned dictionary.

    Returns:
        Summary dictionary with per-family pass flags, diagnostic metrics,
        ``all_passed``, and ``elapsed_ms``.
    """
    t0 = time.perf_counter()

    # A1: Iroquois nonce permutation passes; English-gloss Eskimo fails.
    a1_ok = burling_relabel_audit(
        KINSHIP_PARTITIONS_G0_COUSIN["iroquois"],
        ["Q0", "Q0", "Q1", "Q1", "Q0"],
        ["X", "X", "Y", "Y", "X"],
    )
    a1_bad = burling_relabel_audit(
        KINSHIP_PARTITIONS_G0_COUSIN["iroquois"],
        ["Q0", "Q0", "Q1", "Q1", "Q0"],
        ["X", "Y", "Y", "Y", "Y"],  # English Eskimo gloss leak
    )
    sys_name = classify_kinship_system_from_partition(
        ["A", "A", "B"],
        ["X", "X", "Y", "Y", "X"],
    )
    f1 = (
        a1_ok["exact_partition_isomorphism"]
        and (not a1_bad["exact_partition_isomorphism"])
        and sys_name == "iroquois"
    )

    # A2: WOLD borrowability ordering.
    gold_order = [
        k
        for k, _ in sorted(
            WOLD_REFERENCE_FIELD_RATES.items(),
            key=lambda kv: -kv[1],
        )
    ]
    a2_ok = wold_borrowability_rank_audit(gold_order)
    a2_bad = wold_borrowability_rank_audit(list(reversed(gold_order)))
    f2 = a2_ok["passed"] and (not a2_bad["passed"])

    # A3: Propp non-commutative grammar + 4-point additive tree.
    a3_ok = propp_grammar_audit(
        ["A", "B", "C", "D", "F", "H", "I", "K", "W"]
    )
    a3_bad = propp_grammar_audit(["W", "K", "I", "H", "A"])
    tree_ok = cladistic_four_point_audit({
        ("T1", "T2"): 2.0,
        ("T3", "T4"): 2.0,
        ("T1", "T3"): 4.0,
        ("T1", "T4"): 4.0,
        ("T2", "T3"): 4.0,
        ("T2", "T4"): 4.0,
    })
    tree_bad = cladistic_four_point_audit({
        ("T1", "T2"): 1.0,
        ("T3", "T4"): 1.0,
        ("T1", "T3"): 3.0,
        ("T1", "T4"): 4.0,
        ("T2", "T3"): 4.0,
        ("T2", "T4"): 1.5,
    })
    f3 = (
        a3_ok["valid_grammar"]
        and (not a3_bad["valid_grammar"])
        and tree_ok["is_additive_tree"]
        and (not tree_bad["is_additive_tree"])
    )

    # A4: Kinship alliance graphs.
    kariera = kinship_alliance_audit(
        [("M1", "M2"), ("M2", "M1")],
        "symmetric_restricted",
    )
    kachin = kinship_alliance_audit(
        [("L1", "L2"), ("L2", "L3"), ("L3", "L1")],
        "asymmetric_matrilateral",
    )
    kachin_2cycle_bad = kinship_alliance_audit(
        [("L1", "L2"), ("L2", "L1")],
        "asymmetric_matrilateral",
    )
    f4 = (
        kariera["valid"]
        and kachin["valid"]
        and (not kachin_2cycle_bad["valid"])
    )

    # A5: FERM anti-sycophancy custody.
    ferm_ok = ferm_anti_sycophancy_audit({
        "preregistered_prior_utc": "2026-12-19T18:00:00Z",
        "author_id": "field_researcher",
        "auditor_id": "blind_verifier",
        "negative_control_present": True,
        "disconfirming_nogoods": ["NOGOOD_GLOSS_MEMORIZATION_NULL"],
        "refused_unverified_ratification": True,
        "irb_human_review_acknowledged": True,
    })
    ferm_bad = ferm_anti_sycophancy_audit({
        "preregistered_prior_utc": "2026-12-19T18:00:00Z",
        "author_id": "field_researcher",
        "auditor_id": "field_researcher",
        "negative_control_present": True,
        "disconfirming_nogoods": [],
        "refused_unverified_ratification": False,
        "irb_human_review_acknowledged": False,
    })
    f5 = ferm_ok["passed"] and (not ferm_bad["passed"])

    summary: Dict[str, Any] = {
        "schema_version": "atlas-anthro-bench-smoke/v1",
        "families_passed": {
            "A1": f1,
            "A2": f2,
            "A3": f3,
            "A4": f4,
            "A5": f5,
        },
        "all_passed": all((f1, f2, f3, f4, f5)),
        "a1_iroquois_vs_english_leak_rand": [
            a1_ok["pairwise_rand_index"],
            a1_bad["pairwise_rand_index"],
        ],
        "a2_wold_spearman_gold_vs_rev": [
            a2_ok["spearman_rho"],
            a2_bad["spearman_rho"],
        ],
        "a3_four_point_residuals": [
            tree_ok["max_four_point_residual"],
            tree_bad["max_four_point_residual"],
        ],
        "a4_kachin_n_lineages": kachin["n_lineages"],
        "a5_ferm_passed": ferm_ok["passed"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    raw = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
        summary["out_sha256"] = hashlib.sha256(raw).hexdigest()
    return summary


def main() -> None:
    """Parse CLI arguments and list benchmark families or run smoke checks.

    Raises:
        SystemExit: Exits with status ``0`` when ``--run-smoke`` passes all
            five benchmark families, or ``1`` if any family fails.
    """
    ap = argparse.ArgumentParser(
        description=(
            "Atlas-Anthro-Bench deterministic anthropology & linguistics suite"
        )
    )
    ap.add_argument("--list-families", action="store_true")
    ap.add_argument("--run-smoke", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.list_families:
        print(json.dumps(FAMILIES, indent=2))
        return
    if args.run_smoke:
        res = run_smoke(pathlib.Path(args.out) if args.out else None)
        print(json.dumps(res, indent=2))
        raise SystemExit(0 if res["all_passed"] else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
