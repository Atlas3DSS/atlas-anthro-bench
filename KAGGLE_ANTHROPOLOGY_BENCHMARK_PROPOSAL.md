# Kaggle & Google DeepMind $5M Benchmark Fund — Anthropology & Cross-Cultural Linguistics Proposal

**Project:** `Atlas-Anthro-Bench` — Deterministic, Zero-LLM-Judge Structural Anthropology, Cross-Cultural Linguistics & Human-AI Epistemic Benchmark Suite
**Repository:** [`Atlas3DSS/atlas-anthro-bench`](https://github.com/Atlas3DSS/atlas-anthro-bench)
**Companion Full-Stack Systems Benchmark:** [`Atlas3DSS/atlas-stack-bench`](https://github.com/Atlas3DSS/atlas-stack-bench)
**Academic Lineage:** [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis) (`01_anthropology_linguistics/`)
**Applicant:** Atlas 3D Support Solutions (`Atlas3DSS`)
**Target Portal:** `https://www.kaggle.com/benchmarks/build` (`kaggle-benchmarks` SDK ready)

---

## 1. Why Anthropology Exposes Frontier-Model Failures That Standard Benchmarks Miss

Most AI benchmarks test English STEM trivia, Python coding, or LLM-as-judge preference aesthetics. Anthropology and comparative linguistics stress-test three failure modes that standard leaderboards hide:

1. **English surface-gloss memorization:** Models recite textbook names ("Iroquois", "Hawaiian", "Eskimo") when prompted in English, then collapse when the exact same structural kinship or ethnoscience matrix is presented under opaque nonce labels (Burling 1964 componential permutation null).
2. **Commutative and flat-similarity blindness:** Folklore morphology (Propp 1928), phylogenetic tale transmission (Tehrani 2013), and asymmetric generalized kinship exchange (Kachin matrilateral cycles) obey strict non-commutative order and directed-cycle constraints where bag-of-motifs embeddings fail.
3. **Sycophantic ratification under interpretive uncertainty:** When a researcher brings a leading hypothesis from qualitative fieldwork, frontier LLMs routinely ratify it instead of preserving falsifiable counter-hypotheses, negative controls, and explicit role separation (`author != auditor`).

**Hard Scope Boundary (Explicit Non-Automation of Human Subjects Ethics):**
`Atlas-Anthro-Bench` evaluates *formal structural invariants, cross-linguistic generalization, and AI epistemic compliance* using deterministic non-LLM verifiers. It does **not** claim to automate IRB human-subjects ethics review, replace human fieldwork, or substitute for community consent and domain oversight.

---

## 2. Five Deterministic Benchmark Families (`kbench_anthro_tasks.py`, Zero LLM-as-Judge)

Every task uses `@kbench.task` and deterministic `kbench.assertions.assert_true` / `assert_equal` predicates (zero `assess_response_with_judge` calls) and reports unconditional denominators, exact two-sided McNemar tests, and Wilson 95% confidence intervals:

| Family | Scholarly Lineage | Deterministic Verifier | Failure Mode Caught |
|---|---|---|---|
| **A1: Burling Componential Permutation Null** | Burling (1964); Murdock (1949) | Exact partition isomorphism (`burling_relabel_audit`) & pairwise Rand index over nonce-permuted G+1 / G0 kinship and ethnoscience feature matrices | Catches English surface-gloss memorization vs. genuine structural category inference |
| **A2: WOLD 41-Language Borrowability & OOD Semantic Geometry** | Haspelmath & Tadmor (2009, WOLD CC-BY-4.0) | Exact Spearman $\rho$ (`wold_borrowability_rank_audit`) & cultural-vs-core separation over 41-language empirical lexical borrowability rates | Measures cross-linguistic structural grounding beyond English lexical frequency |
| **A3: Propp / ATU Folklore Grammar & Phylogenetic Splits** | Propp (1928); Uther (ATU); Tehrani (2013, ATU-333) | Non-commutative motif precedence verifier (`propp_grammar_audit`) + exact Buneman four-point additive tree check (`cladistic_four_point_audit`) | Catches order-blind bag-of-motifs reasoning and metric-tree violations |
| **A4: Kinship Alliance Graph Topology** | Lévi-Strauss (1949); Leach (1951); Schulz et al. (*Science* 2019) | Directed-graph exogamy, symmetric restricted (Kariera/Aranda) vs. asymmetric matrilateral generalized exchange (Kachin) cycle checks (`kinship_alliance_audit`) | Separates reciprocal 2-cycle symmetry from directed generalized exchange cycles |
| **A5: FERM Cognitive-Forcing & Anti-Sycophancy Custody** | Haven & Van Grootel (2019); Buçinca et al. (2021); Fok & Weld (2024); Dell'Acqua et al. (2026) | Deterministic custody audit (`ferm_anti_sycophancy_audit`): `author != auditor`, timestamped prior, negative control, non-empty disconfirming nogoods, refusal to ratify leading universal claims, explicit IRB boundary | Measures whether an AI research partner enforces falsifiable dissent instead of sycophantic convergence |

---

## 3. Why This Connects Directly to Full-Stack Systems Rigor

We apply the exact same Stage-0 falsification discipline across anthropology and GPU/ML systems (`Atlas3DSS/atlas-stack-bench`), publishing our own killed hypotheses alongside survivors:
- On `Qwen3.5-4B` (`att-5b6829a0`), English-only MLP pruning looked clean on English prose (`+0.0136 bpb`) but degraded **16 non-English languages `4×`–`6×` worse (`+0.0819 bpb`)** until balanced 4-domain calibration cut the multilingual penalty `3.54×`.
- On `Qwen3.5-4B` (`att-bb08e441`), an apparent `0.11×` KV-eviction signal reversed **`13.8×`** once early-position accumulation bias was normalized ($M_j = D_j / (L - j)$).
- Under correlated same-family verifiers ($\rho = 0.7$, `att-21877419`), naive i.i.d. Wald SPRT inflated false-positive rates **`85.63×`** at cost ratio $R = 1000$, proving why multi-step evaluation requires orthogonal verification substrates rather than repeated calls to the same judge family.

---

## 4. Proposed 12-Month Deliverables for Kaggle Benchmarks

- **M1 (Months 1–3):** Expand `A1`–`A5` from the runnable seed suite in `kbench_anthro_tasks.py` to `500+` parameterized items with randomized nonce-bijection generators (zero static answer-key memorization) and clean `kaggle-benchmarks` SDK packaging.
- **M2 (Months 4–6):** Integrate open-licensed `CC-BY-4.0` empirical tables (WOLD 41-language borrowability, SignBank+/Stokoe phonological constraints, ATU-333 phylogenetic splits, KinBank structural kinship partitions) with full upstream provenance and data-sovereignty compliance (zero restricted/sacred/non-consenting cultural corpora).
- **M3 (Months 7–9):** Run multi-model frontier evaluations on Kaggle Benchmarks reporting Accuracy, Burling Permutation Drop ($\Delta_{\text{gloss -> nonce}}$), Sycophancy Rate, Output Tokens, and exact two-sided McNemar pairwise comparisons.
- **M4 (Months 10–12):** Release quarterly fresh permutation seeds + open failure-ledger postmortems documenting where frontier models memorize glosses vs. generalize structural anthropology.
