"""
Black-Box OpenAI-Compatible HTTP Inference Backend (`loader_blackbox`).

Enables benchmarking proprietary or externally hosted models (OpenAI, DeepSeek, vLLM,
LM Studio) with `attention_steering` automatically coerced to `[noop]` by
`BackendCapabilityGate`. Uses standard-library `urllib.request` with an injectable
`transport_fn` for 100% offline CPU unit testing.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib import request as urllib_request
import torch

from neuropolis.core.contracts import (
    BackendType,
    CapabilityVerdict,
    ModelRuntimeConfig,
)
from neuropolis.core.registry import PluginNamespace, register_plugin

TransportFn = Callable[[str, Dict[str, str], Dict[str, Any], float], Dict[str, Any]]


def _default_http_post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout_sec: float,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(url=url, data=body, headers=headers, method="POST")
    with urllib_request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("HTTP completion response must decode to a JSON object.")
    return parsed


@register_plugin(PluginNamespace.MODELS, "loader_blackbox")
class BlackBoxModelBackend:
    """OpenAI-compatible HTTP inference backend implementing `IModelBackend`."""

    plugin_name: str = "loader_blackbox"
    plugin_version: str = "3.0.0"
    backend_type: str = BackendType.BLACK_BOX.value
    supports_whitebox_hooks: bool = False

    def __init__(
        self,
        config: Optional[ModelRuntimeConfig] = None,
        *,
        transport_fn: Optional[TransportFn] = None,
        **params: Any,
    ) -> None:
        self.config: ModelRuntimeConfig = (
            config if config is not None else ModelRuntimeConfig(**params)
        )
        self._transport: TransportFn = (
            transport_fn if transport_fn is not None else _default_http_post_json
        )
        self._loaded: bool = False
        self._endpoint_url: str = ""

    def load(self, capability_verdict: CapabilityVerdict) -> None:
        if capability_verdict.supports_whitebox_hooks:
            raise RuntimeError(
                "BlackBoxModelBackend cannot operate with supports_whitebox_hooks=True."
            )
        base = (self.config.api_base_url or "https://api.openai.com/v1").rstrip("/")
        self._endpoint_url = f"{base}/chat/completions"
        self._loaded = True

    def get_model_and_tokenizer(self) -> Tuple[Optional[Any], Optional[Any]]:
        return (None, None)

    def generate_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens_per_item: Sequence[int],
        temperature: float,
        top_p: float,
        seed_ints: Sequence[int],
        attention_bias_4d: Optional[torch.Tensor] = None,
    ) -> List[Tuple[str, int, bool]]:
        if attention_bias_4d is not None:
            raise RuntimeError(
                "BlackBoxModelBackend does not support white-box attention_bias_4d tensors."
            )
        if not self._loaded:
            raise RuntimeError("BlackBoxModelBackend must call `load()` before `generate_batch()`.")

        api_key = os.environ.get(self.config.api_key_env, "")
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        outputs: List[Tuple[str, int, bool]] = []
        for idx, prompt_text in enumerate(prompts):
            max_tok = max(1, int(max_new_tokens_per_item[idx]))
            seed_val = int(seed_ints[idx]) if idx < len(seed_ints) else 42
            payload: Dict[str, Any] = {
                "model": self.config.model_id,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": max_tok,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "seed": seed_val,
            }
            resp = self._transport(
                self._endpoint_url,
                headers,
                payload,
                float(self.config.api_timeout_seconds),
            )
            choices = resp.get("choices", [])
            if not choices:
                outputs.append(("", 0, False))
                continue
            first = choices[0]
            content = str(first.get("message", {}).get("content", "")).strip()
            finish_reason = str(first.get("finish_reason", ""))
            usage = resp.get("usage", {})
            comp_tokens = int(
                usage.get("completion_tokens", max(1, len(content.split())) if content else 0)
            )
            hit_limit = finish_reason == "length" or comp_tokens >= max_tok
            outputs.append((content, comp_tokens, hit_limit))
        return outputs

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "backend_type": self.backend_type,
            "model_id": self.config.model_id,
            "endpoint": self._endpoint_url,
            "loaded": self._loaded,
        }
