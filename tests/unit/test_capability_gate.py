"""
Unit Tests (`U3`) for `BackendCapabilityGate`, `ModelVault`, `WhiteBoxModelBackend`
(tiny 2-layer `Qwen2Config` + `PerSampleBudgetLogitsProcessor`), `BlackBoxModelBackend`,
and `EnvironmentPinning`.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Dict, List, Sequence
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuropolis.core.contracts import (
    BackendType,
    MasterSimulationConfig,
    ModelRuntimeConfig,
    SteeringTelemetryPacket,
)
from neuropolis.core.protocols import IModelBackend, ISteeringPlugin
from neuropolis.core.registry import PLUGIN_REGISTRY, PluginNamespace
from neuropolis.models.capability_gate import BackendCapabilityGate, has_native_bf16
from neuropolis.models.loader_blackbox import BlackBoxModelBackend
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend
from neuropolis.models.pinning import EnvironmentPinning
from neuropolis.models.vault import ModelVault


class _MockSteeringPlugin:
    """Minimal protocol-compliant steering stub for testing capability gate coupling."""

    plugin_version: str = "3.0.0"

    def __init__(
        self,
        name: str,
        *,
        requires_whitebox: bool,
        requires_eager_attention: bool,
        execution_mode: str = "live_steer",
    ) -> None:
        self.plugin_name = name
        self.requires_whitebox = requires_whitebox
        self.requires_eager_attention = requires_eager_attention
        self.execution_mode = execution_mode

    def on_stage1_appraisal(
        self, model: Any, context: Dict[str, Any]
    ) -> AbstractContextManager[None]:
        return nullcontext()

    def compute_gate_telemetry(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[SteeringTelemetryPacket]:
        return [SteeringTelemetryPacket() for _ in range(batch_size)]

    def on_stage2_action(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> AbstractContextManager[None]:
        return nullcontext()

    def describe(self) -> Dict[str, Any]:
        return {"plugin": self.plugin_name}


class _TinyTokenizer:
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
        max_length: int = 128,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        items = [text] if isinstance(text, str) else list(text)
        seqs = [[1] + [((ord(ch) * 19) % 200) + 5 for ch in s[: max_length - 1]] for s in items]
        max_len = max(len(seq) for seq in seqs)
        padded = [[0] * (max_len - len(seq)) + seq for seq in seqs]
        mask = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in seqs]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"t{int(t)}" for t in token_ids)


@pytest.mark.unit
def test_u3_blackbox_forces_steering_noop_with_warning() -> None:
    """U3a: BLACK_BOX forces white-box steering to [noop] and logs an explicit warning."""
    repe_stub = _MockSteeringPlugin(
        "repe", requires_whitebox=True, requires_eager_attention=False
    )
    assert isinstance(repe_stub, ISteeringPlugin)
    cfg = ModelRuntimeConfig(backend_type=BackendType.BLACK_BOX, model_id="gpt-4o-mini")

    verdict = BackendCapabilityGate.evaluate(cfg, [repe_stub])
    assert verdict.backend_type == BackendType.BLACK_BOX
    assert verdict.supports_whitebox_hooks is False
    assert verdict.steering_forced_noop is True
    assert verdict.resolved_attn_impl == "api_managed"
    assert verdict.warning_msg is not None
    assert "forced to [noop]" in verdict.warning_msg


@pytest.mark.unit
def test_u3_whitebox_residual_only_selects_sdpa_and_hardware_dtype() -> None:
    """U3b: Residual-only steering selects `sdpa`; Ampere gets `bfloat16`, T4 gets `float16`."""
    repe_stub = _MockSteeringPlugin(
        "repe", requires_whitebox=True, requires_eager_attention=False
    )
    cfg = ModelRuntimeConfig(
        backend_type=BackendType.WHITE_BOX,
        compute_dtype="auto",
        attn_implementation="auto",
    )

    # Local laptop RTX 3050 (Ampere sm_86)
    v_3050 = BackendCapabilityGate.evaluate(
        cfg,
        [repe_stub],
        cuda_available=True,
        device_name="RTX 3050 Laptop",
        compute_capability=(8, 6),
    )
    assert has_native_bf16((8, 6)) is True
    assert v_3050.resolved_compute_dtype == "bfloat16"
    assert v_3050.resolved_attn_impl == "sdpa"
    assert v_3050.steering_forced_noop is False

    # Cloud Kaggle Tesla T4 (Turing sm_75)
    v_t4 = BackendCapabilityGate.evaluate(
        cfg,
        [repe_stub],
        cuda_available=True,
        device_name="Tesla T4",
        compute_capability=(7, 5),
    )
    assert has_native_bf16((7, 5)) is False
    assert v_t4.resolved_compute_dtype == "float16"
    assert v_t4.resolved_attn_impl == "sdpa"

    # Explicit bfloat16 request on T4 safely downgrades to float16 with warning
    cfg_bf16 = ModelRuntimeConfig(compute_dtype="bfloat16", attn_implementation="auto")
    v_t4_down = BackendCapabilityGate.evaluate(
        cfg_bf16,
        [repe_stub],
        cuda_available=True,
        device_name="Tesla T4",
        compute_capability=(7, 5),
    )
    assert v_t4_down.resolved_compute_dtype == "float16"
    assert v_t4_down.warning_msg is not None

    # CPU fallback resolves cleanly to float32
    v_cpu = BackendCapabilityGate.evaluate(cfg, [repe_stub], cuda_available=False)
    assert v_cpu.resolved_compute_dtype == "float32"


@pytest.mark.unit
def test_u3_whitebox_attention_plugin_or_shadow_forces_eager() -> None:
    """U3c: Attention-matrix plugins (PASTA) or shadow attention force `eager` attention."""
    pasta_stub = _MockSteeringPlugin(
        "pasta", requires_whitebox=True, requires_eager_attention=True
    )
    repe_stub = _MockSteeringPlugin(
        "repe", requires_whitebox=True, requires_eager_attention=False
    )

    cfg_auto = ModelRuntimeConfig(attn_implementation="auto")
    v_pasta = BackendCapabilityGate.evaluate(
        cfg_auto, [pasta_stub], cuda_available=True, compute_capability=(7, 5)
    )
    assert v_pasta.resolved_attn_impl == "eager"

    cfg_sdpa = ModelRuntimeConfig(attn_implementation="sdpa")
    v_override = BackendCapabilityGate.evaluate(
        cfg_sdpa, [pasta_stub], cuda_available=True, compute_capability=(8, 6)
    )
    assert v_override.resolved_attn_impl == "eager"
    assert v_override.warning_msg is not None

    v_shadow = BackendCapabilityGate.evaluate(
        cfg_auto,
        [repe_stub],
        shadow_attention_verification=True,
        cuda_available=True,
        compute_capability=(8, 6),
    )
    assert v_shadow.resolved_attn_impl == "eager"


@pytest.mark.unit
def test_vault_resolves_direct_and_weights_subdir(tmp_path: Path) -> None:
    """Verifies ModelVault detects both `<local_dir>/config.json` and `<local_dir>/weights/config.json`."""
    direct_dir = tmp_path / "model_direct"
    direct_dir.mkdir()
    (direct_dir / "config.json").write_text("{}", encoding="utf-8")

    nested_dir = tmp_path / "Qwen--Qwen2.5-3B-Instruct"
    (nested_dir / "weights").mkdir(parents=True)
    (nested_dir / "weights" / "config.json").write_text("{}", encoding="utf-8")

    cfg_direct = ModelRuntimeConfig(model_id="org/direct", local_dir=str(direct_dir))
    cfg_nested = ModelRuntimeConfig(model_id="org/nested", local_dir=str(nested_dir))
    cfg_missing = ModelRuntimeConfig(
        model_id="org/hub_only", local_dir=str(tmp_path / "missing")
    )

    assert ModelVault.resolve_local_or_hub(cfg_direct) == str(direct_dir)
    assert ModelVault.resolve_local_or_hub(cfg_nested) == str(nested_dir / "weights")
    assert ModelVault.resolve_local_or_hub(cfg_missing) == "org/hub_only"

    scanned = ModelVault.scan_local_vault(tmp_path)
    assert scanned["model_direct"] == str(direct_dir)
    assert scanned["Qwen--Qwen2.5-3B-Instruct"] == str(nested_dir / "weights")


@pytest.mark.unit
def test_whitebox_backend_tiny_qwen2_per_sample_budgets() -> None:
    """Verifies batched generation & PerSampleBudgetLogitsProcessor on a tiny 2-layer Qwen2."""
    torch.manual_seed(42)
    q_cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        _attn_implementation="eager",
    )
    tiny_model = Qwen2ForCausalLM(q_cfg).eval()
    backend = WhiteBoxModelBackend(config=ModelRuntimeConfig(max_prompt_tokens=128))
    backend.attach_external_model(tiny_model, _TinyTokenizer())

    outs = backend.generate_batch(
        prompts=["Agent 1 state prompt", "Agent 2 longer state prompt"],
        max_new_tokens_per_item=[3, 8],
        temperature=0.0,
        top_p=1.0,
        seed_ints=[101, 202],
    )
    assert len(outs) == 2
    assert outs[0][1] <= 3
    assert outs[1][1] <= 8
    # Row 1 should be allowed to generate strictly more tokens than row 0's budget cap
    assert outs[1][1] >= outs[0][1]

    logits, attns = backend.forward_last_logits_and_attentions(
        ["Probe check"], output_attentions=True
    )
    assert logits.shape == (1, 256)
    assert attns is not None
    assert len(attns) == 2


@pytest.mark.unit
def test_blackbox_backend_pinning_and_plugin_registration() -> None:
    """Verifies BlackBoxModelBackend mock HTTP flow, tensor rejection, pinning, and registry."""
    PLUGIN_REGISTRY.discover("neuropolis", force_rescan=True)
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.MODELS, "loader_whitebox"), IModelBackend
    )
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.MODELS, "loader_blackbox"), IModelBackend
    )

    def _mock_transport(
        url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float
    ) -> Dict[str, Any]:
        assert url.endswith("/chat/completions")
        return {
            "choices": [
                {"message": {"content": '{"operation":"WAIT"}'}, "finish_reason": "stop"}
            ],
            "usage": {"completion_tokens": 5},
        }

    cfg = ModelRuntimeConfig(
        backend_type=BackendType.BLACK_BOX,
        model_id="mock-api-llm",
        api_base_url="http://localhost:8000/v1",
    )
    verdict = BackendCapabilityGate.evaluate(cfg, [])
    bb = BlackBoxModelBackend(config=cfg, transport_fn=_mock_transport)
    bb.load(verdict)

    res = bb.generate_batch(["hello"], [32], 0.0, 1.0, [42])
    assert res == [('{"operation":"WAIT"}', 5, False)]

    with pytest.raises(RuntimeError):
        bb.generate_batch(["hello"], [32], 0.0, 1.0, [42], attention_bias_4d=torch.zeros(1))

    manifest = EnvironmentPinning.build_runtime_manifest(MasterSimulationConfig(), verdict)
    assert manifest["results_status"] == "NOT_EXECUTED"
    assert len(manifest["config_sha256"]) == 16
    assert manifest["capability_verdict"]["backend_type"] == "BLACK_BOX"
