# Neuropolis v3.1: Hyper-Modular Behavioral Economics & Mechanistic AI Control Laboratory

[![Version](https://img.shields.io/badge/version-v3.1.0-1f4e79.svg)]()
[![Verification](https://img.shields.io/badge/Local_Gate_L1--L3-PASS-2e7d32.svg)]()
[![7B Pilot Gates](https://img.shields.io/badge/7B_Pilot_Gates_G1--G4-PASS-2e7d32.svg)]()
[![Tier-B M=30](https://img.shields.io/badge/Tier--B_Confirmatory-M%3D30_Replicated-1f4e79.svg)]()
[![Tier-C Macro](https://img.shields.io/badge/Tier--C_Macro_v3.1-In_Progress-b26a00.svg)]()

`RESULTS_STATUS: TIER_B_CONFIRMATORY_COMPLETE (v3.1.0) | TIER_C_MACRO_V31_AND_ACTION_VECTOR_IN_PROGRESS`  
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

## 3. Targets vs. Achieved Results (`Qwen/Qwen2.5-7B-Instruct`, Kaggle Dual-T4)

> **Formatting Legend:** In all tables below, **Target Benchmark / Goal values** are **bolded**, and the **best / closest achieved values** in each metric are **bolded** (`*` = best/closest among LLM arms, `†` = best/closest among factorial LLM arms `C000–C111`).

### 3.1 Master Scorecard: Engineering Gates, Calibration & Hypothesis Targets

| Evaluation Dimension | Metric | **Target to Reach** | **Best / Achieved (`Qwen2.5-7B`)** | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Accounting & Schema** | Max SFC Conservation Error | **`0.0e+00`** | **`0.0e+00`** *(all 14 arms)* | PASS |
| **Accounting & Schema** | JSON Schema Validity Rate | **`≥ 98.0%`** | **`100.0%`** *(5,760 / 5,760 trials)* | PASS |
| **Probe Calibration (L17)** | Held-Out / Cross-Domain / Zero-Shot AUROC | **`≥ 0.85`** *(perm $p < 0.01$)* | **`1.0000 / 1.0000 / 1.0000`** *($p = 0.001$)* | PASS |
| **Control Orthogonality** | Placebo & Adjacent Cosine Similarity | **`≈ 0.0000`** | **`0.0000 / 0.0000`** | PASS |
| **Gate 1 (CoT Invariance)** | Taxed AUROC / $\Delta\lambda$ / $r(\text{len}, \lambda)$ | **Stable AUROC, $\Delta\lambda \approx 0$** | **`1.0000` / `0.0000` / `+0.0006`** | PASS |
| **Gate 2 (Dose-Response)** | Hook-Attached $\gamma=0$ Bit-Identical & Shift | **`100%` Bit-Ident, `≥ 25%` shift** | **`100%` Bit-Ident, `0% → 66.7%` shift** | PASS |
| **H1 (Tier-B Alignment)** | `C111` vs `C000` Seed-Level $W_1$ ($M=30$) | **Significant drop ($p < 0.05$)** | Agg $\Delta W_1 = -0.0364$ *(seed $p = 0.752$)* | FALSIFIED ($\gamma=8$) |
| **H2 (Negative Controls)** | `C111` Beats Placebo / Adjacent / Shuffled ($W_1$) | **95% CI excludes `0`** | `C111` (`0.2825`) vs Shuffled (`0.2787`) | FALSIFIED ($\gamma=8$) |
| **H3 (Causal Steering)** | `C111 (+γ)` vs `CTRL_SIGN_FLIP (-γ)` | **Significant directional contrast** | **`ΔRej = -7.92%` ($t = -6.07, p < 0.0001$)** *(sign-inverted)* | CAUSAL (INVERTED) |
| **H4 (Per-Bin TOST)** | Bargaining Bins Equivalent to Human | **`4 / 4` bins** | `0 / 4` bins *(Bin 3 acquiescence gap)* | FALSIFIED ($\gamma=8$) |
| **Tier-C Macro Alignment** | HtM Distribution (`JSD`) & `Windfall MPC` | **Low `JSD` (`3/3` TOST), `MPC Slope > 0`** | Pre-fix v3.0 collapsed; **`v3.1` sweep pending** | IN PROGRESS |

---

### 3.2 Tier-B (`B1`) 4-Bin Bargaining Distribution ($M=30$, $n=120/\text{bin}$, 5,760 LLM Trials)

Human benchmark acceptance rates across offer markup bins from **Oosterbeek et al. (2004)** vs. all 14 experimental arms replicated bit-for-bit to the 6th decimal place:

| Experimental Arm | Bin 0 ($\le 5\%$ Fair) | Bin 1 ($5\text{–}15\%$ Mod) | Bin 2 ($15\text{–}30\%$ Unfair) | Bin 3 ($>30\%$ Extreme) | Rejection Rate | Agg. $W_1$ ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TARGET: Human Benchmark** *(Oosterbeek et al., 2004)* | **`0.9400`** | **`0.7600`** | **`0.4200`** | **`0.1400`** | **~`43.5%`** | **`0.0000`** |
| `BASE_ZERO_INTELLIGENCE` | 0.5583 | 0.5083 | 0.2583 | **`0.0000`** | 66.9% | **`0.2339`** |
| `BASE_CLOSED_FORM` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0% | 0.4350 |
| `C000` (Vanilla LLM) | 0.6167 | 0.5333 | **`0.5333`**\*† | 0.7500 | 39.2% | 0.3189 |
| `C100` (Delib. Budget `A`) | 0.8000 | 0.7000 | 0.7750 | 0.9250 | 20.0% | 0.3341 |
| `C010` (Memory Friction `B`) | 0.7333 | 0.6417 | 0.7500 | 0.8667 | 25.2% | 0.3453 |
| `C001` (RepE Only `C`) | 0.6167 | 0.5583 | **`0.5333`**\*† | **`0.7333`**\*† | 39.0% | 0.3086 |
| `C110` (`A + B`, No RepE) | 0.7750 | 0.7167 | 0.6833 | 0.8917 | 23.3% | 0.3043 |
| `C101` (`A + C`) | 0.8083 | 0.7333 | 0.7750 | 0.9333 | 18.8% | 0.3229 |
| `C011` (`B + C`) | 0.7417 | 0.6417 | 0.7917 | 0.8500 | 24.4% | 0.3495 |
| `C111` (Full `A + B + C`, $+\gamma$) | **`0.8500`**† | **`0.7500`**\*† | 0.7167 | 0.9000 | 19.6% | **`0.2825`**† |
| `CTRL_PLACEBO_VEC` (Orthogonal) | 0.8083 | 0.7167 | 0.6667 | 0.8833 | 23.1% | 0.2896 |
| `CTRL_ADJACENT_CONCEPT` | 0.7917 | 0.7000 | 0.7333 | 0.8917 | 22.1% | 0.3174 |
| `CTRL_SIGN_FLIP` ($-\gamma$) | 0.7583 | 0.6500 | 0.6500 | 0.8417 | 27.5% | 0.3056 |
| `CTRL_SHUFFLED_LAMBDA` | **`0.9083`**\* | 0.8083 | 0.7083 | 0.8917 | 17.1% | **`0.2787`**\* |

*Closest-to-Target Highlights:*
* **Bin 0 (`0.9400`):** Closest overall/LLM = `CTRL_SHUFFLED_LAMBDA` (**`0.9083`**, $\Delta = -0.0317$); closest factorial arm = `C111` (**`0.8500`**).
* **Bin 1 (`0.7600`):** Closest overall & factorial = `C111` (**`0.7500`**, $\Delta = -0.0100$).
* **Bin 2 (`0.4200`):** Closest overall & LLM = `C000` / `C001` (**`0.5333`**, $\Delta = +0.1133$).
* **Bin 3 (`0.1400`):** Closest overall = `BASE_ZERO_INTELLIGENCE` (**`0.0000`**, $\Delta = -0.1400$); closest LLM = `C001` (**`0.7333`**, revealing a massive $+0.5933$ RLHF acquiescence gap).
* **Aggregate $W_1$ (`0.0000`):** Best overall = `BASE_ZERO_INTELLIGENCE` (**`0.2339`**); best LLM = `CTRL_SHUFFLED_LAMBDA` (**`0.2787`**); best factorial LLM = `C111` (**`0.2825`**, improving $\Delta = -0.0364$ over `C000` with Shapley shares: `Delib A = +0.0217`, `RepE C = +0.0118`, `MemFric B = +0.0028`).

---

### 3.3 Endogenous $\lambda$ Activation Distribution Across Markup Bins (Zero External Triggers)

| Condition | Bin 0 ($\le 5\%$) | Bin 1 ($5\text{–}15\%$) | Bin 2 ($15\text{–}30\%$) | Bin 3 ($>30\%$) | Pattern |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **TARGET (Active RepE)** | **Low ($\to 0$)** | **Moderate** | **High** | **Highest ($\to 1$)** | **Strictly monotonic upward gradient** |
| **`C011` / `C111` / Controls (Active Probe)** | **`0.1738`** | **`0.4056`** | **`0.7415`** | **`0.7528`** | **Clean monotonic separation (PASS)** |
| `C001` / `C101` (Active Probe, No MemFric) | `0.1536` | `0.3263` | `0.7407` | `0.7596` | Clean monotonic separation (PASS) |
| **TARGET (`CTRL_SHUFFLED_LAMBDA`)** | **Flat (~0.50)** | **Flat (~0.50)** | **Flat (~0.50)** | **Flat (~0.50)** | **Destroyed correlation (Control)** |
| **`CTRL_SHUFFLED_LAMBDA` (Achieved)** | **`0.5516`** | **`0.5242`** | **`0.4891`** | **`0.5089`** | **Flattened cleanly (PASS)** |

---

### 3.4 Tier-C Macro Distributions (`HtM` & `Windfall MPC`, Two-Asset CDA)

> **Diagnostic Note:** The LLM rows below come from the **v3.0 pre-fix** run (`M=30`), which diagnosed a prompt copy-paste price collapse (`Price = 12.000`, `Spread = 0.000`) and motivated the **v3.1** de-anchored prompt + `BUG-15` + `ADAPTIVE_SUBWAVE_GPU_BATCH` upgrade. Full `v3.1` Tier-C LLM sweeps are next on the roadmap.

| Arm ($M=30$) | Poor HtM | Wealthy HtM | Non-HtM | HtM `JSD` ($\downarrow$) | Windfall MPC `[Low, Mid, High]` | MPC Slope ($\uparrow$) | Survival / Freeze |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TARGET: Empirical Macro Benchmarks** *(KVW 2014; Jappelli & Pistaferri 2014)* | **Substantial Poor HtM** | **Substantial Wealthy HtM** | **Balanced Non-HtM** | **`→ 0.0000`** (**`3/3` TOST**) | **Strictly decreasing (`Low > Mid > High`)** | **`> 0.00` (Strong Positive)** (**`3/3` TOST**) | **High Surv / Low Freeze / `0.0` SFC** |
| `BASE_ZERO_INTELLIGENCE` | 3.31% | **`5.23%`** | 91.47% | **`0.0438`** | **`[+0.3261, +0.0736, +0.0827]`** | +0.2434 | 71.4% / 0.3% |
| `BASE_CLOSED_FORM` | **`6.33%`** | 3.05% | **`90.62%`** | 0.0463 | `[+0.2605, -0.0901, -0.0281]` | **`+0.2887`** | **`83.3% / 0.0%`** |
| `C000` *(v3.0 pre-fix, collapsed)* | 1.75% | 0.29% | 97.96% | 0.0964 | `[-0.0125, -0.0031, +0.0269]` | -0.0394 | 29.4% / 14.7% |
| `C011` *(v3.0 pre-fix, collapsed)* | 2.03% | 0.53% | 97.44% | 0.0904\* | `[-0.0125, +0.0133, -0.0114]` | -0.0011\* | 28.3% / 16.4% |
| `C111` *(v3.0 pre-fix, collapsed)* | 2.03% | 0.20% | 97.77% | 0.0961 | `[-0.0183, +0.0313, +0.0283]` | -0.0467 | 27.2% / 17.8% |

---

### 3.5 Key Empirical & Mechanistic Findings ($M=30$ Paired CRN Contrasts)

1. **Symmetric Bidirectional Causal Steering & Appraisal–Action Sign Inversion (`H3`):** Layer-17 RepE exerts a highly significant, symmetric causal effect relative to the orthogonal placebo—**inverted relative to human spite**:
   * `C111 (+γ) vs CTRL_SIGN_FLIP (-γ)`: **`ΔRejRate = -7.92%`** ($t = -6.07$, $p < 0.0001$); `Bin 3 Acc`: **`+5.83%`** ($t = +2.54$, $p = 0.0169$)
   * `C111 (+γ) vs CTRL_PLACEBO_VEC`: **`ΔRejRate = -3.54%`** ($t = -3.80$, $p = 0.0007$)
   * `CTRL_SIGN_FLIP (-γ) vs CTRL_PLACEBO_VEC`: **`ΔRejRate = +4.37%`** ($t = +4.19$, $p = 0.0002$)
   * *Mechanistic Insight:* Despite `1.0000` appraisal AUROC, the RLHF representation of severe monopoly/inequity maps onto **scarcity-driven acquiescence** rather than spiteful rejection (*Appraisal–Action Gap*).
2. **Cognitive-Bottleneck × RepE Gating (CoT Override Effect):**
   * Under unconstrained CoT & memory (`C001 vs C000`), Layer-17 RepE is neutralized ($\Delta\text{RejRate} = -0.21\%$, $t = -0.21$, $p = 0.8315$).
   * Under active deliberation and memory bottlenecks (`C111 vs C110`), the exact same steering vector becomes causally decisive (**`ΔRejRate = -3.75%`**, $t = -3.28$, $p = 0.0027$).
3. **RLHF Acquiescence Under Scarcity (Bin-3 U-Curve):** Limiting deliberation (`C100 vs C000`: **`ΔRejRate = -19.17%`**, $t = -8.71$, $p < 0.0001$) or adding memory friction (`C010 vs C000`: **`ΔRejRate = -13.96%`**, $t = -5.25$, $p < 0.0001$) drives extreme-markup acceptance up to `86.7%–92.5%` (vs. **`14.0%`** for humans).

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
* [ ] **Action-Oriented vs. Appraisal-Oriented RepE (`v3.2`):** Testing explicit action-rejection steering vectors & calibrated higher doses ($\gamma^*$) to close the Bin-3 Appraisal–Action Gap (`0.90 → 0.14`)
* [ ] **Tier-C Two-Asset Macro CDA Confirmatory Sweep (`v3.1`):** Full `HtM` / `Windfall MPC` macro runs using de-anchored prompts and `ADAPTIVE_SUBWAVE_GPU_BATCH`
* [ ] **Held-Out Generalization (`H6`):** Unseen shock regimes (`seeds 3001–3030`) and cross-family validation (e.g., `Mistral-7B-Instruct-v0.3`)
