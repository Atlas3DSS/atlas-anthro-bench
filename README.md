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

## Live-Silicon 4-Family Multi-Seed Proof (`N = 512` Paired Evals)

Pre-registered 4-seed × 32-item × 4-family run (`evidence/pvft_4family_burling_multiseed_power_08_results.json`, `prereg_sha256=cb995d5f535d`, `2026-12-20`):

| Family (`N=128`) | Gloss | Nonce | Burling $\Delta$ ($p$) | Prompt-VL Acc (Flips) | ExecVL Acc (Flips) | Lift ($p$) |
|---|---|---|---|---|---|---|
| `Qwen3.5-4B` | 71.9% | 68.8% | +3.1 pp (`0.572`) | 6.2% (93.8%) | **76.6% (0.0%)** | +70.3 pp (`<1e-10`) |
| `Llama-3-3B` | 34.4% | 27.3% | +7.0 pp (`0.136`) | 0.8% (96.9%) | **55.5% (14.1%)** | +54.7 pp (`<1e-10`) |
| `Qwen2.5-7B` | 65.6% | 52.3% | **+13.3 pp (`0.0076`)** | 3.1% (96.9%) | **76.6% (0.8%)** | +73.4 pp (`<1e-10`) |
| `Gemma-4-E4B` | 43.8% | 48.4% | -4.7 pp (`0.286`) | 38.3% (55.5%) | **89.1% (0.0%)** | +50.8 pp (`<1e-10`) |

Prompt-text guidance fails under authority pressure across all 4 families (`55.5%–96.9%` flips); deterministic execution gating (`ExecVL`) drops wrong-nudge flips to `0.0%` on `Qwen3.5-4B` and `Gemma-4-E4B` (`0.8%` on `Qwen2.5-7B`).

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
