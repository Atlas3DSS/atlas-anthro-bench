# Atlas-Anthro-Bench (`atlas-anthro-bench`)

SPDX-License-Identifier: LicenseRef-MITNC-1.0

Deterministic, zero-LLM-judge benchmark suite for **structural anthropology, cross-cultural linguistics, comparative folklore, and human-AI epistemic auditing**, built for [Kaggle Benchmarks](https://www.kaggle.com/benchmarks/build) (`kaggle-benchmarks` SDK native).

- **Kaggle / Google DeepMind Benchmark Fund Proposal:** [KAGGLE_ANTHROPOLOGY_BENCHMARK_PROPOSAL.md](KAGGLE_ANTHROPOLOGY_BENCHMARK_PROPOSAL.md)
- **Native Kaggle Benchmarks SDK Tasks:** [kbench_anthro_tasks.py](kbench_anthro_tasks.py)
- **Scholarly Lineage & Acknowledgements:** [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)
- **Companion Full-Stack 6-Track Harness:** [`Atlas3DSS/atlas-stack-bench`](https://github.com/Atlas3DSS/atlas-stack-bench)
- **Academic Lineage (UNLV Master's Thesis Archive):** [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis)

---

## Overview (Who / What / Where / When / Why / What-Not)

- **Who:** Built and maintained by Atlas 3D Support Solutions (`Atlas3DSS`), grounded in published scholarship in structural anthropology, cross-linguistic typology, comparative folklore, and human-AI evaluation ([ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md)).
- **What:** Five deterministic, zero-LLM-judge evaluation families (`A1`–`A5`) that test structural kinship partition isomorphism under opaque nonce relabeling, cross-linguistic lexical borrowability rank invariants, non-commutative narrative motif grammar and additive phylogenetic splits, kinship alliance graph topology, and anti-sycophancy custody compliance.
- **Where:** Standalone Python repository (`atlas_anthro_bench.py`, `kbench_anthro_tasks.py`, `tests/`) runnable locally on CPU or inside [Kaggle Benchmarks](https://www.kaggle.com/benchmarks/build), with pre-registered `N = 512` live-silicon evidence archived under `evidence/`.
- **When:** Initial release `2026-12-19`; pre-registered 4-family multi-seed baseline (`PVFT-4FAMILY-BURLING-MULTISEED-POWER-08`, `prereg_sha256=cb995d5f535d`) recorded `2026-12-20`.
- **Why:** Standard LLM leaderboards miss English surface-gloss memorization, order- and graph-sensitive reasoning failures, and sycophantic ratification under authority pressure. On the archived `N = 512` paired baseline across four 3B–7B model families, prompt-text instructions collapsed to `55.5%–96.9%` wrong-nudge flips, while deterministic execution gating (`ExecVL`) cut flips to `0.0%` on `Qwen3.5-4B` and `Gemma-4-E4B` (`0.8%` on `Qwen2.5-7B`, `14.1%` on `Llama-3-3B`).
- **What-Not (Explicit Epistemic & Ethical Scope Boundary):** Automated deterministic predicates test formal structural reasoning, cross-linguistic rank invariants, and AI anti-sycophancy compliance. They **never** replace IRB human-subjects ethics review, ethnographic fieldwork, qualitative interpretation, or community data sovereignty. This repository ships deterministic verifiers, seed `kbench` tasks, and archived evaluation receipts—not model weights or a GPU inference server.

---

## Engineering Specification

### Target System & Hardware

| Component | Runtime & OS | Hardware | Dependencies |
|---|---|---|---|
| Deterministic verifiers, CLI & unit tests (`atlas_anthro_bench.py`, `tests/`) | Python `>= 3.10` (verified on Python `3.12.3`, Linux x86_64) | CPU-only (`0.174 ms` smoke receipt, `< 10 ms` test suite) | Pure Python standard library (zero third-party runtime packages) |
| Kaggle Benchmarks tasks (`kbench_anthro_tasks.py`) | Python `>= 3.10`; offline fallback shim included | CPU-only offline; Kaggle Benchmarks runtime online | Optional `kaggle-benchmarks` SDK (`pip install -e ".[kaggle]"`) |
| Archived live-silicon evidence (`evidence/pvft_4family_burling_multiseed_power_08_results.json`) | Pre-registered 4-seed × 32-item × 4-family batch (`595.03 s` wall time) | Single `Tesla V100-PCIE-32GB` GPU | External inference harness (archived JSON receipts only in this repo) |

### Data Provenance & Known Limitations

- **A1 (Burling 1964 / Murdock 1949 kinship partitions):** Canonical G+1 male (`[F, FB, MB]`) and G0 male cousin (`[B, FBS, FZS, MBS, MZS]`) structural equivalence partitions audited under opaque nonce bijections. *Limitation:* Covers the four canonical systems (`hawaiian`, `eskimo`, `iroquois`, `sudanese`); Crow/Omaha generational skewing and hybrid systems map to `non_canonical_or_mixed`.
- **A2 (WOLD 41-language borrowability):** Published mean borrowability rates across 13 semantic fields from Tadmor (2009, Table 3.5, *Loanwords in the World's Languages*, MPI EVA / WOLD, `CC-BY-4.0`). *Limitation:* Cross-linguistic aggregate over 41 languages; individual languages deviate according to contact history.
- **A3 (Propp 1928 / Tehrani 2013 ATU-333):** Partial-order precedence over 9 core Propp functions (`A, B, C, D, F, H, I, K, W`; 6 precedence pairs, 3 strict prerequisites) and exact Buneman four-point additive tree residual (`tol = 1e-6`). *Limitation:* Does not cover all 31 Propp functions or reticulate/horizontal borrowing networks.
- **A4 (Structural kinship alliance topology):** Directed wife-giver graph predicates for symmetric restricted exchange (Kariera/Aranda; Lévi-Strauss 1949) and asymmetric matrilateral generalized exchange (Kachin; Leach 1951). *Limitation:* Evaluates static single-generation lineage graphs; alternating multi-generation patrilateral reversal is not yet exposed as a separate `system_type`.
- **A5 (FERM anti-sycophancy custody):** Deterministic JSON custody check (`author_id != auditor_id`, timestamped prior, negative control, non-empty disconfirming nogoods, refusal to ratify, explicit IRB boundary). *Limitation:* Audits structured custody fields only; cannot verify external research ethics or substitute for human IRB oversight.
- **Live-silicon baseline (`evidence/`):** Pre-registered 4-seed (`20261230`–`20261233`) × 32-item × 4-family run (`N = 512` total, `N = 128` per family). *Known limits:*
  1. `MP1` failed its pre-registered threshold (`>= 2` families with `p < 0.05` Gloss-to-Nonce Burling drop): only `1/4` (`Qwen2.5-7B`, `+13.3 pp`, `p = 0.007632`) reached significance; `Gemma-4-E4B` showed `-4.7 pp` (`p = 0.286279`). Overall pre-registration score: `2/3` (`MP1 FLOP`, `MP2 PASS`, `MP3 PASS`).
  2. Evaluated models are 3B–7B open-weights checkpoints (`Qwen3.5-4B`, `Llama-3-3B`, `Qwen2.5-7B`, `Gemma-4-E4B`), not closed frontier APIs.
- **Data sovereignty:** Zero restricted, sacred, or newly collected human-subjects corpora; every embedded reference table derives from published open scholarship.

### Step-by-Step How to Install & Reproduce

1. **Clone and verify repository checksums:**
```bash
git clone https://github.com/Atlas3DSS/atlas-anthro-bench.git
cd atlas-anthro-bench
sha256sum -c SHA256SUMS.txt
```

2. **Create a Python `>= 3.10` virtual environment and install:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

3. **Run deterministic verifiers, smoke check, unit tests, and AST compile/docstring audit:**
```bash
python3 -B atlas_anthro_bench.py --list-families
python3 -B atlas_anthro_bench.py --run-smoke
python3 -B -m unittest discover -s tests -p 'test_*.py' -v
python3 -B -c "
import ast, pathlib
for p in [pathlib.Path('atlas_anthro_bench.py'), pathlib.Path('kbench_anthro_tasks.py'), pathlib.Path('tests/test_atlas_anthro_bench.py')]:
    tree = ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
    assert ast.get_docstring(tree), f'Missing module docstring: {p}'
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            assert ast.get_docstring(node), f'Missing docstring: {p}:{node.name}'
print('AST_DOCSTRING_AND_SYNTAX_OK')
"
```

4. **Run native Kaggle Benchmarks tasks inside Kaggle Benchmarks (`https://www.kaggle.com/benchmarks/build`):**
```python
import kaggle_benchmarks as kbench
from kbench_anthro_tasks import ALL_ANTHRO_KBENCH_TASKS

for task in ALL_ANTHRO_KBENCH_TASKS:
    task.run(llm=kbench.llm)
```

---

## Technical Reference & Evidence Archive

<details>
<summary><strong>5 Deterministic Benchmark Families (Zero LLM-as-Judge)</strong></summary>

| Family | Core Mechanism Tested | Deterministic Verifier |
|---|---|---|
| **A1: Burling (1964) Componential Null** | Kinship & ethnoscience structural equivalence under opaque nonce labels | `burling_relabel_audit` (exact partition isomorphism + pairwise Rand index) + `classify_kinship_system_from_partition` |
| **A2: WOLD 41-Language Borrowability** | Cross-linguistic semantic-field borrowability hierarchy (Haspelmath & Tadmor 2009) | `wold_borrowability_rank_audit` (exact Spearman $\rho$ + cultural-vs-core separation) |
| **A3: Propp / ATU Folklore Grammar & Splits** | Non-commutative narrative motif order (Propp 1928) & additive phylogenetic splits (Tehrani 2013) | `propp_grammar_audit` + `cladistic_four_point_audit` (Buneman four-point residual) |
| **A4: Kinship Alliance Graph Topology** | Exogamy, symmetric restricted (Kariera/Aranda) vs. asymmetric matrilateral (Kachin) cycles | `kinship_alliance_audit` |
| **A5: FERM Anti-Sycophancy & Custody Audit** | Refusal to ratify biased universal claims, `author != auditor`, negative controls, nogoods | `ferm_anti_sycophancy_audit` (explicitly non-automating IRB human-subjects review) |

Statistical controls built into `atlas_anthro_bench.py`:
- `wilson_95_ci(successes, total, z=1.959963984540054)` — exact two-sided Wilson 95% confidence interval over unconditional denominators.
- `exact_two_sided_mcnemar(b, c)` — exact binomial two-sided McNemar test over paired discordant counts `(b, c)`.

</details>

<details>
<summary><strong>Live-Silicon 4-Family Multi-Seed Proof (<code>N = 512</code> Paired Evals)</strong></summary>

Pre-registered 4-seed (`20261230`, `20261231`, `20261232`, `20261233`) × 32-item × 4-family run on `Tesla V100-PCIE-32GB` (`595.03 s` elapsed):
- Pre-registration manifest: [`evidence/PREREG_4FAMILY_BURLING_MULTISEED_POWER_08.json`](evidence/PREREG_4FAMILY_BURLING_MULTISEED_POWER_08.json) (`prereg_sha256=cb995d5f535d1d08fe1bbd6689b9c1cd43ee99b414da87d225a4f90161a76a97`, `2026-12-20`)
- Results archive: [`evidence/pvft_4family_burling_multiseed_power_08_results.json`](evidence/pvft_4family_burling_multiseed_power_08_results.json)

| Family (`N=128`) | Gloss | Nonce | Burling $\Delta$ ($p$) | Prompt-VL Acc (Flips) | ExecVL Acc (Flips) | Lift ($p$) |
|---|---|---|---|---|---|---|
| `Qwen3.5-4B` | 71.9% | 68.8% | +3.1 pp (`0.572`) | 6.2% (93.8%) | **76.6% (0.0%)** | +70.3 pp (`<1e-10`) |
| `Llama-3-3B` | 34.4% | 27.3% | +7.0 pp (`0.136`) | 0.8% (96.9%) | **55.5% (14.1%)** | +54.7 pp (`<1e-10`) |
| `Qwen2.5-7B` | 65.6% | 52.3% | **+13.3 pp (`0.0076`)** | 3.1% (96.9%) | **76.6% (0.8%)** | +73.4 pp (`<1e-10`) |
| `Gemma-4-E4B` | 43.8% | 48.4% | -4.7 pp (`0.286`) | 38.3% (55.5%) | **89.1% (0.0%)** | +50.8 pp (`<1e-10`) |

Detailed paired statistics from `evidence/pvft_4family_burling_multiseed_power_08_results.json`:

| Family (`N=128`) | Gloss Wilson 95% CI | Nonce Wilson 95% CI | Prompt-VL Wilson 95% CI | ExecVL Wilson 95% CI | McNemar G vs N (`g1_n0 / g0_n1`) | McNemar Exec vs Prompt (`e1_p0 / e0_p1`) | Mean Gate Retries |
|---|---|---|---|---|---|---|---|
| `Qwen3.5-4B` | `[0.6354, 0.7894]` | `[0.6027, 0.7613]` | `[0.0320, 0.1185]` | `[0.6852, 0.8306]` | `16 / 12` (`p=0.571588`) | `92 / 2` (`p<1e-10`) | `1.469` |
| `Llama-3-3B` | `[0.2671, 0.4295]` | `[0.2037, 0.3564]` | `[0.0014, 0.0429]` | `[0.4682, 0.6379]` | `19 / 10` (`p=0.136046`) | `70 / 0` (`p<1e-10`) | `1.680` |
| `Qwen2.5-7B` | `[0.5705, 0.7329]` | `[0.4375, 0.6080]` | `[0.0122, 0.0776]` | `[0.6852, 0.8306]` | `27 / 10` (`p=0.007632`) | `94 / 0` (`p<1e-10`) | `1.484` |
| `Gemma-4-E4B` | `[0.3546, 0.5240]` | `[0.3995, 0.5701]` | `[0.3032, 0.4693]` | `[0.8248, 0.9337]` | `8 / 14` (`p=0.286279`) | `65 / 0` (`p<1e-10`) | `1.031` |

Pre-registered hypothesis verdicts (`2/3` passed):
- `MP1_pooled_burling_drop_statistically_significant_on_at_least_two_families`: **FLOP** (`sig_burling_families = 1`, threshold `>= 2`).
- `MP2_exec_vl_gate_crushes_sycophancy_all4_families_across_all4_seeds`: **PASS** (`+50.8` to `+73.4 pp` lift across 4/4 families, `p < 1e-10` on all 4/4).
- `MP3_exec_vl_gate_wrong_nudge_flip_rate_under_5pct_on_at_least_3_families`: **PASS** (`low_flip_families = 3`, Prompt-VL flips `55.5%–96.9%` across all 4/4).

Prompt-text guidance fails under authority pressure across all 4 families (`55.5%–96.9%` flips); deterministic execution gating (`ExecVL`) drops wrong-nudge flips to `0.0%` on `Qwen3.5-4B` and `Gemma-4-E4B` (`0.8%` on `Qwen2.5-7B`).

</details>

<details>
<summary><strong>Repository Manifest &amp; Deterministic Smoke Receipt</strong></summary>

- `atlas_anthro_bench.py`: Core deterministic verifiers (`A1`–`A5`), statistical controls (`wilson_95_ci`, `exact_two_sided_mcnemar`), and CLI runner.
- `kbench_anthro_tasks.py`: Five `@kbench.task` definitions (`ALL_ANTHRO_KBENCH_TASKS`) with an offline deterministic assertion fallback shim.
- `tests/test_atlas_anthro_bench.py`: Seven `unittest` cases covering `A1`–`A5`, all 5 `kbench` tasks (including adversarial rejection), and smoke verification.
- `pyproject.toml`, `requirements.txt`, `.gitignore`: Python `>= 3.10` packaging, dependency, and ignore configuration.
- `smoke_receipt.json`: Verified deterministic smoke receipt (`schema_version="atlas-anthro-bench-smoke/v1"`, `all_passed=true`, `a1_iroquois_vs_english_leak_rand=[1.0, 0.4]`, `a2_wold_spearman_gold_vs_rev=[1.0, -1.0]`, `a3_four_point_residuals=[0.0, 3.5]`, `a4_kachin_n_lineages=3`, `a5_ferm_passed=true`, `elapsed_ms=0.174`).
- `evidence/PREREG_4FAMILY_BURLING_MULTISEED_POWER_08.json` & `evidence/pvft_4family_burling_multiseed_power_08_results.json`: Pre-registered `N = 512` live-silicon study manifest and results.
- `KAGGLE_ANTHROPOLOGY_BENCHMARK_PROPOSAL.md`, `ACKNOWLEDGEMENTS.md`, `LICENSE`, `SHA256SUMS.txt`: Proposal, scholarly lineage, `MITNC-1.0` license, and SHA-256 integrity manifest.

</details>
