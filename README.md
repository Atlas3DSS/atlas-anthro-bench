# Atlas-Anthro-Bench (`atlas-anthro-bench`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

Deterministic, zero-LLM-judge benchmark suite for **structural anthropology, cross-cultural linguistics, comparative folklore, and human-AI epistemic auditing**, built for [Kaggle Benchmarks](https://www.kaggle.com/benchmarks/build) (`kaggle-benchmarks` SDK native).

- **Kaggle / Google DeepMind Benchmark Fund Proposal:** [KAGGLE_ANTHROPOLOGY_BENCHMARK_PROPOSAL.md](KAGGLE_ANTHROPOLOGY_BENCHMARK_PROPOSAL.md)
- **Native Kaggle Benchmarks SDK Tasks:** [kbench_anthro_tasks.py](kbench_anthro_tasks.py)
- **Companion Full-Stack 6-Track Harness:** [`Atlas3DSS/atlas-stack-bench`](https://github.com/Atlas3DSS/atlas-stack-bench)
- **Academic Lineage (UNLV Master's Thesis Archive):** [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis)

## 5 Deterministic Benchmark Families (Zero LLM-as-Judge)

| Family | Core Mechanism Tested | Deterministic Verifier |
|---|---|---|
| **A1: Burling (1964) Componential Null** | Kinship & ethnoscience structural equivalence under opaque nonce labels | `burling_relabel_audit` (exact partition isomorphism + pairwise Rand index) |
| **A2: WOLD 41-Language Borrowability** | Cross-linguistic semantic-field borrowability hierarchy (Haspelmath & Tadmor 2009) | `wold_borrowability_rank_audit` (exact Spearman $\rho$ + cultural-vs-core separation) |
| **A3: Propp / ATU Folklore Grammar & Splits** | Non-commutative narrative motif order (Propp 1928) & additive phylogenetic splits (Tehrani 2013) | `propp_grammar_audit` + `cladistic_four_point_audit` (Buneman four-point residual) |
| **A4: Kinship Alliance Graph Topology** | Exogamy, symmetric restricted (Kariera/Aranda) vs. asymmetric matrilateral (Kachin) cycles | `kinship_alliance_audit` |
| **A5: FERM Anti-Sycophancy & Custody Audit** | Refusal to ratify biased universal claims, `author != auditor`, negative controls, nogoods | `ferm_anti_sycophancy_audit` (explicitly non-automating IRB human-subjects review) |

## Explicit Epistemic & Ethical Scope Boundary

Automated deterministic predicates test formal structural reasoning, cross-linguistic rank invariants, and AI anti-sycophancy compliance. They **never** replace IRB human-subjects ethics review, ethnographic fieldwork, or community data sovereignty.

## Quickstart & Verification

```bash
python3 -B atlas_anthro_bench.py --list-families
python3 -B atlas_anthro_bench.py --run-smoke --out smoke_receipt.json
python3 -B -m unittest discover -s tests -p 'test_*.py'
sha256sum -c SHA256SUMS.txt
```

Inside Kaggle Benchmarks (`https://www.kaggle.com/benchmarks/build`):
```python
import kaggle_benchmarks as kbench
from kbench_anthro_tasks import ALL_ANTHRO_KBENCH_TASKS

for task in ALL_ANTHRO_KBENCH_TASKS:
    task.run(llm=kbench.llm)
```
