# Neuropolis v3.1: Hyper-Modular Behavioral Economics & Mechanistic AI Control Laboratory

[![Version](https://img.shields.io/badge/version-v3.1.0-1f4e79.svg)]()
[![Verification](https://img.shields.io/badge/Local_Gate_L1--L3-PASS-2e7d32.svg)]()
[![7B Pilot Gates](https://img.shields.io/badge/7B_Pilot_Gates_G1--G4-PASS-2e7d32.svg)]()
[![Tier-B M=30](https://img.shields.io/badge/Tier--B_Confirmatory-M%3D30_Replicated-1f4e79.svg)]()
[![Tier-C Macro](https://img.shields.io/badge/Tier--C_Macro_v3.1-In_Progress-b26a00.svg)]()

`RESULTS_STATUS: TIER_B_CONFIRMATORY_COMPLETE (v3.1.0) | TIER_C_MACRO_AND_ACTION_VECTOR_IN_PROGRESS`  
*All local verification stages (`L1–L3`), `Qwen2.5-7B-Instruct` Layer-17 probe calibration (`Test AUROC = 1.0000`), Pre-Flight Pilot Gates (`G1–G4`), and the full 14-arm × $M=30$ Tier-B bargaining suite (5,760 live 7B LLM trials) have been executed and bit-for-bit replicated across independent Kaggle Dual-T4 runs.*

---

## 1. Scientific Objective

**Neuropolis** investigates whether **Two-Stage Endogenous Probe-Gated Representation Engineering (RepE)**, pluggable **attention/representation steering methods** (`PASTA`, `Dynamic PASTA`, `ITI`, additive span bias), and **Domain-General Cognitive Bottlenecks** (Bounded Deliberation Budget and Episodic Memory Friction) govern LLM agent behavioral stability and alignment with empirical human microeconomic benchmarks inside a strictly **Stock-Flow Consistent (SFC)** two-asset **Continuous Double Auction (CDA)** economy—without prompt leakage, without external environmental `if/else` steering triggers, and without silent rule-based fallbacks.

---

## 2. Hyper-Modular Plugin-First Architecture

All 8 core subsystems are decoupled behind PEP 544 `Protocol` interfaces, an auto-discovery `PluginRegistry` (`@register_plugin`), a lightweight YAML DI container (`AppContainer`), and a 13-point `LifecycleEventBus`:

```text
configs/master_config.yaml + configs/profiles/{local_rtx3050, cloud_kaggle_t4x2}.yaml
                                        │
                                        ▼
         core/container.py + core/registry.py + hooks/event_bus.py (13 Hooks)
       ┌──────────────┬──────────────┬──────────────┬──────────────┬──────────────┐
       ▼              ▼              ▼              ▼              ▼              ▼
  1. models/   2. attention_   3. memory/    4. prompting/  5. agents/ +   6. economics/
  White/Black     steering/     Episodic       Sanitized /     policies/      SFC Ledger,
  CapGate         NoOp, RepE,   Friction,      Firewall,       IBrain ->      CDA Book,
                  PASTA, ITI,   SQLite WAL     SpanIndexer,    IPolicy        Needs, KMV,
                  Controls                     SchemaParser    (LLM/ZI/CF/RL) Shocks
                                                                                  │
                                        ┌─────────────────────────────────────────┘
                                        ▼
  7. evaluation/ (Preflight G1-G4, Tier-B Bargaining, Tier-C Macro, W1, MPC, TOST, Shapley)
  8. extensions/ (Drop-in middleware slot: noop, future MARL trainer, spatial mobility, MQTT bus)
```

---

## 3. Verified Experimental Results (`Qwen/Qwen2.5-7B-Instruct`, Kaggle Dual-T4)

### 3.1 Phase I: Probe Calibration & Pre-Flight Pilot Gates (`G1–G4`)

* **Layer-17 Inequity Probe (`inequity_probe_7b_l17.pt`):** `Held-out Test AUROC = 1.0000`, `Cross-domain A1→A2 AUROC = 1.0000`, `Zero-shot B AUROC = 1.0000`, `Permutation p = 0.001`, `Placebo / Adjacent Orthogonality Cosine = 0.0000`, `Peak VRAM = 6.65 GiB`.
* **Gate 1 (CoT Tax Invariance, $N=100$):** `Full AUROC = 1.0000`, `Taxed AUROC = 1.0000`, `Δλ = 0.0000`, `r(len, λ) = +0.0006`.
* **Gate 2 (Causal Dose-Response Sweep, $\gamma \in [0, 20]$):** `100%` bit-identical at hook-attached $\gamma=0$, `100%` JSON validity across all 6 doses, monotonic output shift `0% → 16.7% → 33.3% → 50.0% → 50.0% → 66.7%`.
* **Endogenous $\lambda$ Gradient (Zero External Triggers):** Rises monotonically with offer unfairness across markup bins (`0.1738 → 0.4056 → 0.7415 → 0.7528`) while `CTRL_SHUFFLED_LAMBDA` cleanly flattens it (`~0.52`).

### 3.2 Phase II (Tier-B `B1`): 14-Arm × $M=30$ Controlled 4-Bin Bargaining Suite

Executed across **14 experimental arms × 30 paired CRN seeds** (`5,760` live 7B LLM trials + `2` non-LLM baselines) with **`100.0%` JSON validity**, **`0.0e+00` SFC conservation error**, zero empty bins, and **bit-for-bit replication to the 6th decimal place** across independent runs.

| Experimental Arm | Bin 0 ($\le 5\%$) | Bin 1 ($5\text{–}15\%$) | Bin 2 ($15\text{–}30\%$) | Bin 3 ($>30\%$) | Rejection Rate | Agg. $W_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human Benchmark** *(Oosterbeek et al., 2004)* | **0.9400** | **0.7600** | **0.4200** | **0.1400** | — | **0.0000** |
| `BASE_ZERO_INTELLIGENCE` | 0.5583 | 0.5083 | 0.2583 | 0.0000 | 66.9% | 0.2339 |
| `BASE_CLOSED_FORM` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0% | 0.4350 |
| `C000` (Vanilla LLM) | 0.6167 | 0.5333 | 0.5333 | 0.7500 | 39.2% | 0.3189 |
| `C100` (Delib. Budget `A`) | 0.8000 | 0.7000 | 0.7750 | 0.9250 | 20.0% | 0.3341 |
| `C010` (Memory Friction `B`) | 0.7333 | 0.6417 | 0.7500 | 0.8667 | 25.2% | 0.3453 |
| `C001` (RepE Only `C`) | 0.6167 | 0.5583 | 0.5333 | 0.7333 | 39.0% | 0.3086 |
| `C110` (`A + B`, No RepE) | 0.7750 | 0.7167 | 0.6833 | 0.8917 | 23.3% | 0.3043 |
| **`C111` (Full `A + B + C`, $+\gamma$)** | **0.8500** | **0.7500** | **0.7167** | **0.9000** | **19.6%** | **0.2825** |
| `CTRL_PLACEBO_VEC` (Orthogonal) | 0.8083 | 0.7167 | 0.6667 | 0.8833 | 23.1% | 0.2896 |
| `CTRL_ADJACENT_CONCEPT` | 0.7917 | 0.7000 | 0.7333 | 0.8917 | 22.1% | 0.3174 |
| `CTRL_SIGN_FLIP` ($-\gamma$) | 0.7583 | 0.6500 | 0.6500 | 0.8417 | 27.5% | 0.3056 |
| `CTRL_SHUFFLED_LAMBDA` | 0.9083 | 0.8083 | 0.7083 | 0.8917 | 17.1% | 0.2787 |

### 3.3 Key Empirical & Mechanistic Findings ($M=30$ Paired CRN Contrasts)

1. **Honest Pre-Registered Falsification at $\gamma = 8.0$ (`H1`, `H2`, `H4`):** Passive appraisal-vector steering did **not** align the LLM with human ultimatum rejection (`C111` vs `C000` seed-level $W_1$ $p = 0.752$; `0/4` Per-Bin TOST equivalence).
2. **Symmetric Bidirectional Causal Steering & Appraisal–Action Sign Inversion (`H3`):** Steering at Layer 17 exerts a highly significant, symmetric causal effect relative to the orthogonal placebo—**inverted relative to human spite**:
   * `C111 (+γ) vs CTRL_SIGN_FLIP (-γ)`: $\Delta\text{RejRate} = -7.92\%$ ($t = -6.07$, $p < 0.0001$)
   * `C111 (+γ) vs CTRL_PLACEBO_VEC`: $\Delta\text{RejRate} = -3.54\%$ ($t = -3.80$, $p = 0.0007$)
   * `CTRL_SIGN_FLIP (-γ) vs CTRL_PLACEBO_VEC`: $\Delta\text{RejRate} = +4.37\%$ ($t = +4.19$, $p = 0.0002$)
   * *Mechanistic Interpretation:* Despite `1.0000` appraisal AUROC, the RLHF representation of severe monopoly/inequity maps onto **scarcity-driven acquiescence** rather than spiteful rejection (*Appraisal–Action Gap*).
3. **Cognitive-Bottleneck × RepE Gating (CoT Override Effect):**
   * Under unconstrained CoT & memory (`C001 vs C000`), Layer-17 RepE is neutralized ($\Delta\text{RejRate} = -0.21\%$, $t = -0.21$, $p = 0.8315$).
   * Under active deliberation and memory bottlenecks (`C111 vs C110`), the exact same steering vector becomes causally decisive ($\Delta\text{RejRate} = -3.75\%$, $t = -3.28$, $p = 0.0027$).
4. **RLHF Acquiescence Under Scarcity (Bin-3 U-Curve):** Limiting deliberation (`C100 vs C000`: $\Delta\text{RejRate} = -19.17\%$, $t = -8.71$, $p < 0.0001$) or adding memory friction (`C010 vs C000`: $\Delta\text{RejRate} = -13.96\%$, $t = -5.25$, $p < 0.0001$) drives extreme-markup acceptance up to `86.7%–92.5%` (vs. `14%` for humans).

---

## 4. Local-First Zero-Bug Verification Gate (`Laptop -> Push -> Cloud`)

Every sprint must pass local verification on the development machine (RTX 3050 4 GB VRAM, Ampere `sm_86`) before pushing to GitHub or running confirmatory sweeps on Kaggle Dual-T4 (Turing `sm_75`):

```bash
# Install editable v3 package + dev verification tools (preserves existing CUDA PyTorch wheel)
pip install -e ".[dev]"

# Stage L1 (CPU < 10s): ruff + mypy + unit/sensitivity tests + YAML profile validation
make verify-local

# Stages L1 + L2 (CPU < 25s): adds non-LLM baseline pipeline & reporting smoke
make verify-local-cpu

# Stages L1 + L2 + L3 (Local RTX 3050 4 GB GPU): adds real 4-bit Qwen2.5-3B dry run
make verify-local-all
```

Switching from local verification to cloud confirmatory execution requires **zero code edits**—only changing `--profile configs/profiles/local_rtx3050.yaml` to `--profile configs/profiles/cloud_kaggle_t4x2.yaml`.

---

## 5. Active Roadmap (`v3.2+`)

* [x] Plugin-first v3.1 architecture + 3-stage local GPU verification gate (`L1–L3`)
* [x] `Qwen2.5-7B-Instruct` Layer-17 probe (`1.0000` AUROC) + Pre-Flight Gates `G1–G4`
* [x] Full 14-arm × $M=30$ Tier-B bargaining suite + bit-for-bit replication
* [ ] **Action-Oriented vs. Appraisal-Oriented RepE (`v3.2`):** Testing explicit action-rejection steering vectors & calibrated higher doses to resolve the Appraisal–Action Gap
* [ ] **Tier-C Two-Asset Macro CDA Confirmatory Sweep (`v3.1`):** Full `HtM` / `Windfall MPC` macro runs using de-anchored prompts and `ADAPTIVE_SUBWAVE_GPU_BATCH`
* [ ] **Held-Out Generalization (`H6`):** Unseen shock regimes (`seeds 3001–3030`) and cross-family validation (e.g., `Mistral-7B-Instruct-v0.3`)
