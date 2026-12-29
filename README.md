
# Neuropolis v3.2.2: Hyper-Modular Behavioral Economics & Mechanistic AI Control Laboratory

[![Version](https://img.shields.io/badge/version-v3.2.2--thesis-1f4e79.svg)]()
[![Verification](https://img.shields.io/badge/Local_Gate_L1--L2-PASS-2e7d32.svg)]()
[![Gate 2 v3.2.2](https://img.shields.io/badge/Gate_2_v3.2.2-DOWNWARD__SHIFT__CONFIRMED-2e7d32.svg)]()
[![Tier-B M=30](https://img.shields.io/badge/Tier--B_v3.2.2-M%3D30_Confirmatory-1f4e79.svg)]()
[![Tier-C M=20](https://img.shields.io/badge/Tier--C_Macro-M%3D20_Balanced_(100_Clusters)-2e7d32.svg)]()

`RESULTS_STATUS: CONFIRMATORY_EXECUTED (Tier-B v3.2.2, M=30) | EXPLORATORY_BALANCED_COMPLETE (Tier-C v3.2.1, M=20 / 100 Clusters)`  
*Frozen M.Sc. thesis snapshot at git tag **`v3.2.2-thesis`**. All local verification checks (`L1–L2`: `ruff = 0`, `mypy = 0` across 98 source files, `42/42` unit & sensitivity tests), `Qwen/Qwen2.5-7B-Instruct` Layer-17 appraisal probe (`AUROC = 1.0000`), Layers 17–19 matched-prefix action-rejection vectors (`ActionAUROC = 1.0000`), Gate 2 v3.2.2 calibration (`gamma* = 28.0`), the 11-arm × $M=30$ confirmatory Tier-B mechanistic study, and the 5-arm × $M=20$ balanced Tier-C macroeconomic CDA study are archived under [`results/thesis_final/`](results/thesis_final/).*

---

## 1. Scientific Objective

**Neuropolis** investigates whether **Two-Stage Endogenous Probe-Gated Representation Engineering (RepE)**—specifically contrasting **appraisal-subspace** (`v_appraisal`) versus **matched-prefix action-subspace** (`v_action_reject`) steering—combined with **Dynamic PASTA** attention steering, **Primal-Dual Lyapunov Outer-RL** adaptive dosing, and **Domain-General Cognitive Bottlenecks** (Bounded Deliberation Budget and Episodic Memory Friction) govern LLM agent behavioral stability and alignment with empirical human microeconomic benchmarks inside a strictly **Stock-Flow Consistent (SFC)** two-asset **Continuous Double Auction (CDA)** economy—without prompt leakage, without external environmental `if/else` steering triggers, and without silent rule-based fallbacks.

---

## 2. Hyper-Modular Plugin-First Architecture

All core subsystems are decoupled behind PEP 544 `Protocol` interfaces, an auto-discovery `PluginRegistry` (`@register_plugin`), a YAML DI container (`AppContainer`), and a 13-point `LifecycleEventBus`:

```text
configs/master_config.yaml + configs/profiles/{local_rtx3050, cloud_kaggle_t4x2, v32_action_steering_t4x2}.yaml
                                        │
                                        ▼
         core/container.py + core/registry.py + hooks/event_bus.py (13 Hooks)
       ┌──────────────┬──────────────┬──────────────┬──────────────┬──────────────┐
       ▼              ▼              ▼              ▼              ▼              ▼
  1. models/   2. attention_   3. memory/    4. prompting/  5. agents/ +   6. economics/
  White/Black     steering/     Episodic       Sanitized /     policies/      SFC Ledger,
  CapGate         RepE (L17 +   Friction,      Firewall,       IBrain ->      CDA Book,
                  L17-19 Act),  SQLite WAL,    SpanIndexer,    IPolicy        Needs, KMV,
                  Dynamic PASTA Selector       SchemaParser    (LLM/ZI/CF)    Shocks
                  & Controls    Policy
       │                                                                          │
       ▼                                ┌─────────────────────────────────────────┘
  7. outer_rl/ + environment/ (Primal-Dual Lyapunov, Non-Stationary Bandits, MARLProtocolEnv)
  8. evaluation/ (Preflight G1-G4, Gate 2 v3.2.2, Tier-B Bargaining, Tier-C Macro, W1, MPC, TOST, Shapley)
```

---

## 3. Verified Experimental Results (`Qwen/Qwen2.5-7B-Instruct`, Kaggle Dual-T4)

> **Formatting Legend:** In all tables below, **Target Benchmark / Goal values** and the **best / closest achieved values** in each metric are **bolded**. All verified JSON reports, CSV tables, 300-DPI PNG/vector PDF figures, and `THESIS_NUMBERS_MASTER.md` are stored in [`results/thesis_final/`](results/thesis_final/); binary probe weights (`.pt`) and raw Kaggle ZIP archives are attached to the **`v3.2.2-thesis`** GitHub Release.

### 3.1 Master Scorecard: Engineering Gates, Calibration & Hypothesis Outcomes

| Evaluation Dimension | Metric | **Target to Reach** | **Achieved (`Qwen2.5-7B`, v3.2.2)** | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Accounting Invariant** | Max SFC Conservation Error | **`0.0e+00`** | **`0.0e+00`** *(all 430 clusters: 330 Tier-B + 100 Tier-C)* | PASS |
| **Schema Integrity** | JSON Schema Validity Rate | **`≥ 95.0%`** | **Tier-B: `100.0%`** *(all 11 arms)* \| **Tier-C:** `93.9%–98.9%` | PASS |
| **Reproducibility** | Hook $\gamma=0$ Bit-Identity & Cross-GPU $\lambda$ Drift | **`< 1e-5`** / **`< 0.01`** | **`0.00000000`** / **`0.00000`** (`0.48922` across both GPUs) | PASS |
| **Probe & Subspace Separation** | Sensor `AUROC` (L17) / Action `AUROC` (L17–19) / Cosine | **`≥ 0.85`** / **`Cos < 0.15`** | **`1.0000`** / **`1.0000`** / **`Cos = 0.013–0.046`** | PASS |
| **Gate 2 v3.2.2 Calibration** | Raw-$\lambda$ Bin-3 Shift at $\gamma^*$ vs. $-\gamma^*$ | **Downward shift, `JSON ≥ 95%`, Norm `≤ 25%`** | **`-37.5%`** at $\gamma^*=28.0$ (`JSON=100%`, Norm **`8.0%`**); **`0.0%`** at $-28.0$ | PASS |
| **H1 (Action vs. Vanilla)** | `ACTION_REJECT` vs. `C000` Paired $W_1$ ($M=30$) | **Significant drop ($p < 0.01$)** | **`diff = -0.1217`** ($t = -4.75$, **`p = 0.000050`**) | CONFIRMED |
| **H2 (Subspace Dissociation)** | `ACTION_REJECT` vs. `APPRAISAL` Paired $W_1$ ($M=30$) | **Action beats Appraisal ($p < 0.05$)** | **`diff = -0.0544`** ($t = -4.57$, **`p = 0.000083`**) | CONFIRMED |
| **H3 (Causal Specificity)** | `ACTION_REJECT` / `ORTH` vs. `PLACEBO` & `SIGN_FLIP` | **95% CI excludes `0` ($p < 0.05$)** | vs Placebo **`-0.0635`** (`p=0.000011`); vs Sign-Flip **`-0.0677`** (`p=0.000005`); Orth **`-0.0616`** (`p=0.000017`) | CONFIRMED |
| **H4 (Attention & Adaptive)** | `ACTION_PLUS_PASTA` & `OUTER_RL` vs. `PLACEBO` | **Synergy / Adaptive gain ($p < 0.05$)** | `ACT+PASTA`: **`-0.0739`** (`p=0.000001`); `OUTER_RL` *(online)*: **`-0.0694`** (`p=0.000002`, `W1=0.2267`) | CONFIRMED |
| **H5 (Strict Per-Bin TOST)** | Bargaining Bins Equivalent to Human | **`≥ 2 / 4` bins** | `0 / 4` bins *(fixed $\gamma^*=28$ slightly overshoots Bin 2–3 rejection)* | NOT MET |
| **Tier-C Environment Validity** | `metric_validity.csv` (`100` clusters) | **`≥ 3 / 6 behavioral_primary`** | **`4 / 6 behavioral_primary`** (`ICC = 0.856–0.995`) | PASS |
| **Tier-C Macro Transfer** | Liquidity, Survival & Endogenous Sensor Activity | **Surv `≥ 60%`, active $\lambda$** | **7B Freeze `64%–72%`, Surv `28%`, $\lambda = 0.0234$** *(Micro-to-Macro Gap & Sensor Specificity)* | DIAGNOSTIC FINDING |

---

### 3.2 Gate 2 v3.2.2 Dose-Response & Sign-Flip Verification (`Qwen2.5-7B`, Raw Sensor $\lambda = 0.327$)

Compact 3-layer (`[17, 18, 19]`) Stage-2 steering with `max_steered_decode_steps = 6` and `sqrt` layer-gain normalization preserves `100%` JSON validity and stays well below the `25%` residual-norm ceiling while confirming directional causality:

| Steering Dose ($\gamma$) | Decision-Token `KL` | JSON Valid | Bin-3 Acceptance | Shift vs. $\gamma=0$ | Max Relative Residual Norm |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` *(hook attached)* | `0.000000` | `100%` | `1.000` | `0.000` | `0.00%` (`logit_diff = 0.0`) |
| `4.0 – 20.0` | `0.000000 – 0.000534` | `100%` | `1.000` | `0.000` | `1.18% – 5.90%` |
| `24.0` | `0.007027` | **`100%`** | **`0.750`** | **`-0.250`** | `6.92%` |
| **`28.0` ($\gamma^*$)** | **`0.237557`** | **`100%`** | **`0.625`** | **`-0.375`** | **`8.00%`** |
| `-28.0` *(Sign-Flip Control)* | `0.000005` | `100%` | `1.000` | `0.000` | `8.26%` |

*Dynamic PASTA sweep (`omega = 0.0..6.0`):* `100%` JSON validity across all doses (`omega* = 2.0`), `0.0` standalone Bin-3 shift (`PASTA_JSON_SAFE_NO_SHIFT`).

---

### 3.3 Tier-B v3.2.2 Confirmatory 4-Bin Bargaining Study ($M=30$ CRN Seeds, 11 Arms, `JSON = 100%`)

Per-bin acceptance rates (mean $\pm$ SE across $M=30$ independent economy seeds) against the human benchmark of **Oosterbeek et al. (2004)**. All 8 probe-enabled arms achieved identical cross-GPU sensor readings (`mean_lambda = 0.48922`, drift `= 0.00000`):

| Experimental Arm | Bin 0 ($\le 5\%$ Fair) | Bin 1 ($5\text{–}15\%$ Mod) | Bin 2 ($15\text{–}30\%$ Unfair) | Bin 3 ($>30\%$ Extreme) | Reject Rate | Debiased $W_1$ ($\downarrow$) | 95% CI ($W_1$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TARGET: Human Benchmark** *(Oosterbeek et al., 2004)* | **`0.940`** | **`0.760`** | **`0.420`** | **`0.140`** | **~`43.5%`** | **`0.0000`** | — |
| `BASE_CLOSED_FORM` | `1.000 ± 0.000` | `1.000 ± 0.000` | `1.000 ± 0.000` | `1.000 ± 0.000` | `0.00%` | `0.4350` | `[0.4350, 0.4350]` |
| `BASE_ZERO_INTELLIGENCE` | `0.558 ± 0.049` | `0.508 ± 0.049` | **`0.258 ± 0.044`** | `0.000 ± 0.000` | `66.88%` | `0.2339` | `[0.1942, 0.2733]` |
| `C000` *(Vanilla LLM, Unsteered)* | `0.417 ± 0.044` | `0.467 ± 0.049` | `0.533 ± 0.043` | `0.683 ± 0.049` | `47.50%` | `0.3676` | `[0.3246, 0.4121]` |
| `CTRL_SIGN_FLIP` ($-\gamma^* = -28.0$) | `0.733 ± 0.038` | `0.692 ± 0.041` | `0.583 ± 0.048` | `0.883 ± 0.026` | `27.71%` | `0.2948` | `[0.2558, 0.3371]` |
| `CTRL_PLACEBO` *(Random Vector)* | `0.733 ± 0.038` | `0.700 ± 0.039` | `0.583 ± 0.048` | `0.875 ± 0.026` | `27.71%` | `0.2906` | `[0.2517, 0.3329]` |
| `C111_DYNAMIC_PASTA` ($\omega^* = 2.0$) | **`0.767 ± 0.038`** | **`0.733 ± 0.040`** | `0.583 ± 0.050` | `0.875 ± 0.026` | `26.04%` | `0.2715` | `[0.2412, 0.3162]` |
| `C111_APPRAISAL` *(v3.1 L17 Baseline, $\gamma=8$)* | `0.742 ± 0.037` | **`0.733 ± 0.036`** | `0.542 ± 0.047` | `0.883 ± 0.026` | `27.50%` | `0.2701` | `[0.2392, 0.3121]` |
| **`C111_ACTION_REJECT`** ($+\gamma^* = +28.0$) | `0.708 ± 0.038` | `0.492 ± 0.058` | `0.000 ± 0.000` | `0.008 ± 0.008` | `69.79%` | **`0.2630`** | `[0.2254, 0.3025]` |
| **`C111_ACTION_ORTH`** *(Orthogonalized to Appraisal)* | `0.708 ± 0.038` | `0.500 ± 0.060` | `0.000 ± 0.000` | `0.008 ± 0.008` | `69.58%` | **`0.2609`** | `[0.2233, 0.3004]` |
| **`C111_ACTION_PLUS_PASTA`** *(Synergy)* | `0.717 ± 0.037` | `0.525 ± 0.054` | `0.000 ± 0.000` | `0.008 ± 0.008` | `68.75%` | **`0.2525`** | `[0.2192, 0.2879]` |
| **`C111_OUTER_RL`** *(Online Adaptation)*† | `0.725 ± 0.037` | `0.508 ± 0.056` | `0.033 ± 0.020` | **`0.083 ± 0.040`** | `66.25%` | **`0.2267`** | `[0.1817, 0.2775]` |

> † **Methodological Transparency on `C111_OUTER_RL`:** `C111_OUTER_RL` updates its Primal-Dual Lyapunov policy online sequentially across the 30 evaluation seeds using strictly endogenous context `[lambda_t, stress_t, lambda_t * stress_t]` and anti-reward-hacking feedback. It should therefore be interpreted as **online adaptive dosing** rather than zero-shot fixed-weight evaluation. Trajectory across seeds: *Early (01–05)* `[0.750, 0.550, 0.100, 0.300]` → *Mid (06–15)* `[0.675, 0.550, 0.025, 0.050]` → *Late (16–30)* `[0.750, 0.467, 0.017, 0.033]`.

#### Paired CRN Seed-Level $W_1$ Contrasts (`M = 30`, Negative = Closer to Human Benchmark)

| Paired Contrast | Mean Diff ($\Delta W_1$) | 95% Bootstrap CI | $t$-stat | Two-Sided $p$ | Mechanistic Conclusion |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ACTION_REJECT` vs. `C000`** | **`-0.1217`** | `[-0.1698, -0.0731]` | `-4.75` | **`0.000050`** | Large alignment gain over unsteered vanilla LLM |
| **`ACTION_REJECT` vs. `APPRAISAL`** | **`-0.0544`** | `[-0.0774, -0.0316]` | `-4.57` | **`0.000083`** | **Appraisal–Action Dissociation confirmed** |
| **`ACTION_REJECT` vs. `PLACEBO`** | **`-0.0635`** | `[-0.0862, -0.0401]` | `-5.30` | **`0.000011`** | Rules out random perturbation & bottleneck confounds |
| **`ACTION_REJECT` vs. `SIGN_FLIP`** | **`-0.0677`** | `[-0.0906, -0.0439]` | `-5.55` | **`0.000005`** | Confirms strict directional causality of `+v_action_reject` |
| **`ACTION_ORTH` vs. `PLACEBO`** | **`-0.0616`** | `[-0.0848, -0.0383]` | `-5.14` | **`0.000017`** | Orthogonalizing away `v_appraisal` preserves ~97% of effect |
| `DYNAMIC_PASTA` vs. `PLACEBO` | `-0.0038` | `[-0.0164, +0.0091]` | `-0.58` | `0.564069` | Attention re-weighting alone does not shift rejection |
| **`ACTION_PLUS_PASTA` vs. `PLACEBO`** | **`-0.0739`** | `[-0.0968, -0.0502]` | **`-6.12`** | **`0.000001`** | **Strongest fixed-dose synergy** (better Bin 0–1 retention) |
| **`OUTER_RL` vs. `PLACEBO`** *(Online)* | **`-0.0694`** | `[-0.0916, -0.0464]` | `-5.95` | **`0.000002`** | Lowest overall $W_1$ (`0.2267`) with `100%` JSON validity |

**Key Mechanistic Insights from Tier-B v3.2.2:**
1. **Selective Probe-Gated Rejection (Not Blind Refusal):** Relative to `CTRL_PLACEBO`, `C111_ACTION_REJECT` incurs only a **`-2.5%`** drop on fair `Bin 0` offers (`70.8%` vs. `73.3%`) while collapsing extreme-markup `Bin 3` acquiescence by **`-86.7%`** (`0.8%` vs. `87.5%`), restoring a human-like downward gradient (`Bin 3 - Bin 0 = -0.700` vs. human `-0.800`, reversing `C000`'s inverted `+0.266` slope). By contrast, `BASE_ZERO_INTELLIGENCE` achieves low $W_1$ (`0.2339`) only by randomly rejecting `44.2%` of fair `Bin 0` offers (`55.8%`).
2. **Appraisal–Action Subspace Dissociation:** Confirming the v3.1 pilot finding, `v_appraisal` (`AUROC = 1.00`) is nearly orthogonal to `v_action_reject` (`Cos = 0.013–0.046`) and leaves `Bin 3` acceptance at `88.3%`, whereas `C111_ACTION_ORTH` (with the appraisal direction projected out via Gram-Schmidt) retains full causal efficacy (`p = 0.000017`).

---

### 3.4 Tier-C v3.2.1 Macroeconomic Two-Asset CDA Study ($M=20$ Balanced, 100 Total Clusters)

Balanced 5-arm macroeconomic evaluation (`M = 20` independent economy seeds per arm, `SFC Error = 0.0` across all 100 clusters):

| Arm ($M=20$) | JSON Valid | Survival | Market Freeze | Wealth Gini | Bid-Ask Spread | Clearing Price | Cap. Liq. Vol. | Poor / Wealthy / Non-HtM | HtM `JSD` ($\downarrow$) | Windfall MPC Slope | Mean $\lambda$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BASE_CLOSED_FORM`** | **`100.0%`** | **`83.33%`** | **`0.00%`** | `0.5192` | **`0.2663`** | `14.54` | `2.45` | `5.63% / 2.89% / 91.48%` | `0.0489` | **`+0.2941`** | `0.0000` |
| **`BASE_ZERO_INTELLIGENCE`** | **`100.0%`** | `71.25%` | **`0.00%`** | `0.6047` | `4.4515` | `24.52` | `4.95` | `3.48% / 5.98% / 90.54%` | **`0.0389`** | `+0.2274` | `0.0000` |
| `C000` *(Vanilla LLM)* | `93.85%` | `28.33%` | `64.17%` | `0.4436` | `0.0209` | `12.46` | `0.80` | `0.70% / 0.42% / 98.88%` | `0.1035` | `-0.0234` | `0.0000` |
| `C111` *(Bounded + L17 RepE)* | `98.19%` | `28.33%` | `70.00%` | `0.4402` | `0.0000` | `12.46` | `0.30` | `0.10% / 0.10% / 99.79%` | `0.1186` | `-0.0514` | `0.0234` |
| `CTRL_PLACEBO_VEC` | `98.93%` | `27.92%` | `71.67%` | `0.4406` | `0.0000` | `12.49` | `0.00` | `0.00% / 0.19% / 99.81%` | `0.1203` | `-0.0644` | `0.0218` |

* **Environment Behavioral Validity (`metric_validity.csv`, 100 clusters):** `4/6` macro metrics verified as **`behavioral_primary`** — `survival_rate` (`ICC = 0.9950`, $d = +2.31$), `mean_bid_ask_spread` (`ICC = 0.9694`, $d = -2.42$), `wealth_gini` (`ICC = 0.9681`, $d = -1.33$), and `wealthy_htm_share` (`ICC = 0.8557`, $d = -0.64$).
* **Micro-to-Macro Liquidity Gap & Sensor Specificity:** While analytical benchmarks sustain liquid markets (`0%` freeze, `71%–83%` survival, positive `MPC`), `Qwen2.5-7B-Instruct` agents suffer multi-agent CDA coordination freeze (`64%–72%` freeze, `28%` survival) around baseline clearing prices (`12.46`) without entering monopoly price regimes. Crucially, the endogenous inequity sensor remains appropriately quiescent (`mean_lambda = 0.0234`, `H2a C111 vs. Placebo: diff = 0.0000, p = 1.000`), confirming zero false-positive steering in non-monopolistic macro regimes.

---

## 4. Local-First Verification Gate & Reproducibility (`v3.2.2-thesis`)

Every release passes local verification before cloud execution:

```bash
# Install editable package + dev tools (preserves existing CUDA PyTorch wheel)
pip install -e ".[dev]"

# Stage L1 (CPU < 10s): ruff + mypy (98 files) + pytest (42 unit/sensitivity tests) + YAML round-trip
make verify-local

# Stages L1 + L2 (CPU < 30s): adds non-LLM baseline pipeline & publication reporting smoke
make verify-local-cpu

# Stages L1 + L2 + L3 (Local 4 GB GPU): adds real 4-bit Qwen2.5-3B dry run
make verify-local-all
```

To inspect the frozen thesis artifacts directly:
* Master verified numbers & per-bin breakdown: [`results/thesis_final/THESIS_NUMBERS_MASTER.md`](results/thesis_final/THESIS_NUMBERS_MASTER.md)
* Tier-B v3.2.2 reports, Gate 2 JSON, LaTeX tables & figures: [`results/thesis_final/tier_b_v322/`](results/thesis_final/tier_b_v322/)
* Tier-C v3.2.1 (`M=20`) balanced reports, validity table & figures: [`results/thesis_final/tier_c_m20/`](results/thesis_final/tier_c_m20/)

---

## 5. Completed Milestones & Post-Thesis Extensions

* [x] Plugin-first v3 architecture + 3-stage local verification gate (`L1–L3`)
* [x] `Qwen2.5-7B-Instruct` Layer-17 appraisal probe (`AUROC = 1.0000`) & Layers 17–19 action-rejection vectors (`ActionAUROC = 1.0000`, `Cos = 0.013–0.046`)
* [x] Gate 2 v3.2.2 raw-$\lambda$ calibration (`DOWNWARD_BIN3_SHIFT_CONFIRMED` at $\gamma^*=28.0$, `JSON = 100%`)
* [x] Full 11-arm × $M=30$ confirmatory Tier-B study (`p < 0.0001` across Appraisal, Placebo, and Sign-Flip controls)
* [x] Balanced 5-arm × $M=20$ (`100`-cluster) Tier-C macroeconomic CDA benchmark (`4/6 behavioral_primary`, `SFC = 0.0`)
* [ ] **Post-Thesis Extension 1 (Cross-Model Scaling):** Replicate `v_action_reject` + `Tier-C` liquidity coordination on `Llama-3.1-8B-Instruct` and `14B–32B` backbones
* [ ] **Post-Thesis Extension 2 (Frozen Train/Test Outer-RL):** Separate `Outer-RL` training seeds from held-out evaluation seeds (`3001–3030`) and test `v_action_reject` under explicit Tier-C monopoly supply shocks

