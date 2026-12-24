"""
CLI Runner for Pre-Flight Pilot Go/No-Go Gates (G1 through G4).

Supports both full calibration profiles (`local_rtx3050.yaml` / `cloud_kaggle_t4x2.yaml`)
and fast CPU `--tiny-ci-test` verification.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Sequence, Tuple
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuropolis.attention_steering.repe import (
    DisjointRepEArtifacts,
    orthogonalize_against_basis,
)
from neuropolis.core.container import load_master_config
from neuropolis.core.contracts import ModelRuntimeConfig, TwoStageRepEConfig
from neuropolis.evaluation.preflight_gates import run_all_pilot_gates
from neuropolis.models.capability_gate import BackendCapabilityGate
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend


class _TinyCITokenizer:
    eos_token = "<eos>"
    pad_token = "<pad>"
    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"

    def __call__(
        self,
        text: Sequence[str] | str,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        items = [text] if isinstance(text, str) else list(text)
        seqs = [[1] + [((ord(ch) * 31) % 200) + 5 for ch in s[: max_length - 1]] for s in items]
        max_l = max(len(s) for s in seqs)
        padded = [[0] * (max_l - len(s)) + s for s in seqs]
        mask = [[0] * (max_l - len(s)) + [1] * len(s) for s in seqs]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return '{"operation":"WAIT"}'


def _build_tiny_ci_backend_and_artifacts() -> Tuple[WhiteBoxModelBackend, DisjointRepEArtifacts]:
    torch.manual_seed(42)
    q_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    q_cfg._attn_implementation = "eager"
    model = Qwen2ForCausalLM(q_cfg).eval()
    for param in model.parameters():
        param.requires_grad = False
    backend = WhiteBoxModelBackend(config=ModelRuntimeConfig(max_prompt_tokens=256))
    backend.attach_external_model(model, _TinyCITokenizer())

    gen = torch.Generator(device="cpu").manual_seed(42)
    w = F.normalize(torch.randn((64,), generator=gen), p=2, dim=0)
    v = F.normalize(torch.randn((64,), generator=gen), p=2, dim=0)
    vp = orthogonalize_against_basis(torch.randn((64,), generator=gen), [v, w])
    va = orthogonalize_against_basis(torch.randn((64,), generator=gen), [v])
    arts = DisjointRepEArtifacts(
        model_id="tiny-ci-qwen2",
        concept_name="perceived_inequity",
        target_layer=2,
        hidden_size=64,
        probe_weights=w,
        probe_bias=0.0,
        steering_vector=v,
        placebo_vector=vp,
        adjacent_concept_vector=va,
        probe_test_auroc=0.95,
        probe_permutation_p=0.005,
        probe_steering_cosine=float(torch.dot(w, v).item()),
        extracted_from_model=False,
    )
    return (backend, arts)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neuropolis v3 Pre-Flight Pilot Gate Verifier (Gates G1–G4)"
    )
    parser.add_argument("--config", type=str, default="configs/master_config.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--n-cots", type=int, default=100)
    parser.add_argument("--n-gate2-states", type=int, default=12)
    parser.add_argument("--n-gate3-vignettes", type=int, default=30)
    parser.add_argument("--include-llm-gate4", action="store_true")
    parser.add_argument("--smoke-mode", action="store_true")
    parser.add_argument("--tiny-ci-test", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results/pilot_gates")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    config = load_master_config(args.config, profile_config_path=args.profile)

    if args.tiny_ci_test:
        backend, artifacts = _build_tiny_ci_backend_and_artifacts()
        n_cots = min(8, args.n_cots)
        n_g2 = min(4, args.n_gate2_states)
        n_g3 = min(6, args.n_gate3_vignettes)
        smoke = True
    else:
        verdict = BackendCapabilityGate.evaluate(
            config.models.params,
            steering_plugins=[],
            shadow_attention_verification=False,
        )
        backend = WhiteBoxModelBackend(config=config.models.params)
        backend.load(verdict)
        model, _ = backend.get_model_and_tokenizer()
        assert model is not None
        hidden_size = int(getattr(model.config, "hidden_size", 2048))

        repe_params = {}
        for ps in config.attention_steering.plugins:
            if ps.plugin in ("repe", "controls"):
                repe_params = dict(ps.params)
                break
        repe_cfg = TwoStageRepEConfig(**repe_params) if repe_params else TwoStageRepEConfig()
        artifacts = DisjointRepEArtifacts.load_from_pt(
            repe_cfg.probe_artifact_path,
            expected_model_id=config.models.params.model_id,
            expected_hidden_size=hidden_size,
        )
        n_cots = args.n_cots
        n_g2 = args.n_gate2_states
        n_g3 = args.n_gate3_vignettes
        smoke = bool(args.smoke_mode)

    report = run_all_pilot_gates(
        config,
        backend,
        artifacts,
        n_cots=n_cots,
        n_gate2_states=n_g2,
        n_gate3_vignettes=n_g3,
        include_llm_gate4=bool(args.include_llm_gate4),
        smoke_mode=smoke,
    )
    report["elapsed_seconds"] = round(time.time() - t0, 2)

    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "pilot_gates_report.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, allow_nan=False)

    print("\n" + "=" * 90)
    print(f" PRE-FLIGHT PILOT GATES SUMMARY (Saved to {out_json})")
    print("=" * 90)
    for g_key, label in (
        ("gate_1", "Gate 1 (Probe Transfer & B->C Coupling)"),
        ("gate_2", "Gate 2 (KV Faithfulness & Dose-Response)"),
        ("gate_3", "Gate 3 (Deliberation Bandwidth Sign)"),
        ("gate_4", "Gate 4 (Baseline + LLM CDA Liquidity & SFC)"),
    ):
        g_obj = report[g_key]
        status = "PASS" if g_obj["passed"] else "FAIL"
        print(f"  {label:<45}: {status}")
    print(f"  Peak VRAM Allocated                          : {report['peak_vram_gib']:.2f} GiB")
    print("=" * 90, flush=True)
    return 0 if report["all_pilot_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
