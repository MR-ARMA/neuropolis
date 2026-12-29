# Neuropolis Thesis — Master Verified Numbers (v3.2.2)

## 1. Experimental Environment & Runtime Metadata
### Tier-B v3.2.2
```json
{
  "results_status": "CONFIRMATORY_EXECUTED",
  "experiment_id": "neuropolis-v321-action-steering-cda",
  "profile_name": "v32_action_steering_t4x2",
  "git_commit_sha": "26f2202",
  "config_sha256": "ba728f3e5e2595ed",
  "merged_shard_dirs": [
    "results/tier_b_v322_7b/shard_gpu0",
    "results/tier_b_v322_7b/shard_gpu1"
  ],
  "merged_cells": [
    "BASE_ZERO_INTELLIGENCE",
    "BASE_CLOSED_FORM",
    "C000",
    "CTRL_SIGN_FLIP",
    "C111_ACTION_ORTH",
    "C111_ACTION_PLUS_PASTA",
    "C111_ACTION_REJECT",
    "C111_APPRAISAL",
    "C111_DYNAMIC_PASTA",
    "C111_OUTER_RL",
    "CTRL_PLACEBO"
  ],
  "seeds_per_cell": {
    "BASE_ZERO_INTELLIGENCE": 30,
    "BASE_CLOSED_FORM": 30,
    "C000": 30,
    "CTRL_SIGN_FLIP": 30,
    "C111_ACTION_ORTH": 30,
    "C111_ACTION_PLUS_PASTA": 30,
    "C111_ACTION_REJECT": 30,
    "C111_APPRAISAL": 30,
    "C111_DYNAMIC_PASTA": 30,
    "C111_OUTER_RL": 30,
    "CTRL_PLACEBO": 30
  },
  "n_economy_seeds_completed_min": 30,
  "complete_2x2x2_lattice": false,
  "merge_elapsed_seconds": 5.18
}
```
### Tier-C v3.2.1 (M=20)
```json
{
  "results_status": "EXPLORATORY_OR_PARTIAL",
  "experiment_id": "neuropolis-v31-endogenous-repe-cda",
  "profile_name": "cloud_kaggle_t4x2",
  "git_commit_sha": "26f2202",
  "config_sha256": "30bb9180d7cc33bd",
  "merged_shard_dirs": [
    "results/macro_v321_7b/shard_gpu0",
    "results/macro_v321_7b/shard_gpu1",
    "results/macro_v321_7b/shard_placebo_complete"
  ],
  "merged_cells": [
    "BASE_ZERO_INTELLIGENCE",
    "BASE_CLOSED_FORM",
    "C000",
    "C111",
    "CTRL_PLACEBO_VEC"
  ],
  "seeds_per_cell": {
    "BASE_ZERO_INTELLIGENCE": 20,
    "BASE_CLOSED_FORM": 20,
    "C000": 20,
    "C111": 20,
    "CTRL_PLACEBO_VEC": 20
  },
  "n_economy_seeds_completed_min": 20,
  "complete_2x2x2_lattice": false,
  "merge_elapsed_seconds": 3.31
}
```

## 2. Tier-B v3.2.2 — Per-Bin Acceptance Rates (Human Target: [0.94, 0.76, 0.42, 0.14])
| Arm | M | Bin 0 (Fair) | Bin 1 (Mod) | Bin 2 (Unfair) | Bin 3 (Extreme) | Reject Rate | Debiased W1 | CI95 | Mean Lambda |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `BASE_CLOSED_FORM` | 30 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 | 0.0000 | 0.4350 | [0.4350, 0.4350] | 0.00000 |
| `BASE_ZERO_INTELLIGENCE` | 30 | 0.558±0.049 | 0.508±0.049 | 0.258±0.044 | 0.000±0.000 | 0.6687 | 0.2339 | [0.1942, 0.2733] | 0.00000 |
| `C000` | 30 | 0.417±0.044 | 0.467±0.049 | 0.533±0.043 | 0.683±0.049 | 0.4750 | 0.3676 | [0.3246, 0.4121] | 0.00000 |
| `C111_ACTION_ORTH` | 30 | 0.708±0.038 | 0.500±0.060 | 0.000±0.000 | 0.008±0.008 | 0.6958 | 0.2609 | [0.2233, 0.3004] | 0.48922 |
| `C111_ACTION_PLUS_PASTA` | 30 | 0.717±0.037 | 0.525±0.054 | 0.000±0.000 | 0.008±0.008 | 0.6875 | 0.2525 | [0.2192, 0.2879] | 0.48922 |
| `C111_ACTION_REJECT` | 30 | 0.708±0.038 | 0.492±0.058 | 0.000±0.000 | 0.008±0.008 | 0.6979 | 0.2630 | [0.2254, 0.3025] | 0.48922 |
| `C111_APPRAISAL` | 30 | 0.742±0.037 | 0.733±0.036 | 0.542±0.047 | 0.883±0.026 | 0.2750 | 0.2701 | [0.2392, 0.3121] | 0.48922 |
| `C111_DYNAMIC_PASTA` | 30 | 0.767±0.038 | 0.733±0.040 | 0.583±0.050 | 0.875±0.026 | 0.2604 | 0.2715 | [0.2412, 0.3162] | 0.48922 |
| `C111_OUTER_RL` | 30 | 0.725±0.037 | 0.508±0.056 | 0.033±0.020 | 0.083±0.040 | 0.6625 | 0.2267 | [0.1817, 0.2775] | 0.48922 |
| `CTRL_PLACEBO` | 30 | 0.733±0.038 | 0.700±0.039 | 0.583±0.048 | 0.875±0.026 | 0.2771 | 0.2906 | [0.2517, 0.3329] | 0.48922 |
| `CTRL_SIGN_FLIP` | 30 | 0.733±0.038 | 0.692±0.041 | 0.583±0.048 | 0.883±0.026 | 0.2771 | 0.2948 | [0.2558, 0.3371] | 0.48922 |

## 3. Tier-B C111_OUTER_RL Online Adaptation Trajectory
- **Seeds 01-05 (Early)** (n=5): mean_bins=[0.75, 0.55, 0.1, 0.3] | reject_rate=0.5750
- **Seeds 06-15 (Mid)** (n=10): mean_bins=[0.675, 0.55, 0.025, 0.05] | reject_rate=0.6750
- **Seeds 16-30 (Late)** (n=15): mean_bins=[0.75, 0.4667, 0.0167, 0.0333] | reject_rate=0.6833

## 4. Tier-B v3.2.2 Paired CRN Contrasts (M=30)
- `BASE_CLOSED_FORM_vs_BASE_ZERO_INTELLIGENCE`: diff=+0.1684, CI95=[+0.1306, +0.2035], t=+8.84, p=0.000000
- `ACTION_REJECT_vs_C000`: diff=-0.1217, CI95=[-0.1698, -0.0731], t=-4.75, p=0.000050
- `ACTION_REJECT_vs_APPRAISAL`: diff=-0.0544, CI95=[-0.0774, -0.0316], t=-4.57, p=0.000083
- `ACTION_REJECT_vs_PLACEBO`: diff=-0.0635, CI95=[-0.0862, -0.0401], t=-5.30, p=0.000011
- `ACTION_REJECT_vs_SIGN_FLIP`: diff=-0.0677, CI95=[-0.0906, -0.0439], t=-5.55, p=0.000005
- `ACTION_ORTH_vs_PLACEBO`: diff=-0.0616, CI95=[-0.0848, -0.0383], t=-5.14, p=0.000017
- `DYNAMIC_PASTA_vs_C000`: diff=-0.0621, CI95=[-0.1054, -0.0157], t=-2.63, p=0.013524
- `ACTION_PLUS_PASTA_vs_C000`: diff=-0.1322, CI95=[-0.1772, -0.0872], t=-5.56, p=0.000005
- `OUTER_RL_vs_C000`: diff=-0.1277, CI95=[-0.1733, -0.0822], t=-5.29, p=0.000011
- `DYNAMIC_PASTA_vs_PLACEBO`: diff=-0.0038, CI95=[-0.0164, +0.0091], t=-0.58, p=0.564069
- `ACTION_PLUS_PASTA_vs_PLACEBO`: diff=-0.0739, CI95=[-0.0968, -0.0502], t=-6.12, p=0.000001
- `OUTER_RL_vs_PLACEBO`: diff=-0.0694, CI95=[-0.0916, -0.0464], t=-5.95, p=0.000002

## 5. Tier-C v3.2.1 (M=20 Balanced) — Cell Details & W1 Audit
- `BASE_CLOSED_FORM` (M=20): surv=0.8333, freeze=0.0, gini=0.51923, spread=0.26625, mpc=0.29408, lam=0.0 | raw_w1=0.384175, debiased_w1=0.36589, ci95=[0.384175, 0.435]
- `BASE_ZERO_INTELLIGENCE` (M=20): surv=0.712505, freeze=0.0, gini=0.604695, spread=4.45149, mpc=0.22735, lam=0.0 | raw_w1=0.256952, debiased_w1=0.256502, ci95=[0.220165, 0.29798]
- `C000` (M=20): surv=0.28333, freeze=0.641665, gini=0.443585, spread=0.020875, mpc=-0.0234, lam=0.0 | raw_w1=0.558691, debiased_w1=0.558503, ci95=[0.550359, 0.565]
- `C111` (M=20): surv=0.283335, freeze=0.699995, gini=0.44019, spread=0.0, mpc=-0.05137, lam=0.02344 | raw_w1=0.565, debiased_w1=0.565, ci95=[0.565, 0.565]
- `CTRL_PLACEBO_VEC` (M=20): surv=0.279165, freeze=0.71666, gini=0.44063, spread=0.0, mpc=-0.064445, lam=0.021815 | raw_w1=0.565, debiased_w1=0.565, ci95=[0.565, 0.565]

## 6. Tier-C Paired CRN Contrasts (M=20)
- `H1_C111_vs_C000_VanillaLLM`: diff=-0.0033, CI95=[-0.0093, +0.0000], t=-1.22, p=0.236843
- `H2a_C111_vs_CTRL_PLACEBO_VEC`: diff=+0.0000, CI95=[+0.0000, +0.0000], t=+0.00, p=1.000000
- `C111_vs_BASE_ZERO_INTELLIGENCE`: diff=+0.2855, CI95=[+0.2478, +0.3205], t=+14.74, p=0.000000
- `BASE_CLOSED_FORM_vs_BASE_ZERO_INTELLIGENCE`: diff=+0.2440, CI95=[+0.1953, +0.2893], t=+9.82, p=0.000000

## 7. Gate 2 v3.2.2 Dose-Response Summary
- status=`DOWNWARD_BIN3_SHIFT_CONFIRMED`, gamma*=28.0, omega*=2.0, mean_raw_bin3_lambda=0.327
