# Neuropolis v3: Hyper-Modular Behavioral Economics & Mechanistic AI Control Laboratory

`RESULTS_STATUS: NOT_EXECUTED` *(Clean v3 plugin-first rebuild in progress; confirmatory multi-seed sweeps pending Pre-Flight Pilot Gates G1–G4 and preregistration freeze.)*

---

## 1. Scientific Objective

**Neuropolis v3** investigates whether **Two-Stage Endogenous Probe-Gated Representation Engineering (RepE)**, pluggable **attention/representation steering methods** (`PASTA`, `Dynamic PASTA`, `ITI`, additive span bias), and **Domain-General Cognitive Bottlenecks** (Bounded Deliberation Budget and Episodic Memory Friction) align LLM agent response curves with empirical human microeconomic benchmarks inside a strictly **Stock-Flow Consistent (SFC)** two-asset **Continuous Double Auction (CDA)** economy—without prompt leakage, without external environmental `if/else` steering triggers, and without silent rule-based fallbacks.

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
  7. evaluation/ (Preflight G1-G4, Bernoulli W1, Windfall MPC, Clustered TOST, Shapley, Reporting)
  8. extensions/ (Drop-in middleware slot: noop, future MARL trainer, spatial mobility, MQTT bus)
```

---

## 3. Local-First Zero-Bug Verification Gate (`Laptop -> Push -> Cloud`)

Every sprint must pass local verification on the development laptop (RTX 3050 4 GB VRAM, Ampere `sm_86`) before pushing to GitHub or running confirmatory sweeps on Kaggle Dual-T4 (Turing `sm_75`):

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
```
