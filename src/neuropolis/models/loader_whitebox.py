"""
White-Box Local PyTorch / HuggingFace Inference Backend (`loader_whitebox`).

Fixes:
  - `BUG-10`: Clean decoupled plugin implementing `IModelBackend` with zero duplicate
    imports and zero hardcoded steering dependencies.
  - `NEW-07`: Never mutates `config` or `os.environ['HF_TOKEN']` silently; supports
    deterministic per-turn seeding and fused batched generation with exact per-sample
    Stage-1 CoT budgets (`PerSampleBudgetLogitsProcessor`).
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

from neuropolis.core.contracts import (
    BackendType,
    CapabilityVerdict,
    ModelRuntimeConfig,
)
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.models.vault import ModelVault


class PerSampleBudgetLogitsProcessor(LogitsProcessor):
    """
    Enforces exact per-agent Stage-1 Bounded Deliberation Budgets (Factor A) inside
    a single fused GPU batch without distorting any active token logits.
    """

    def __init__(
        self, prompt_len: int, budgets: Sequence[int], eos_token_id: int
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.budgets = [max(1, int(b)) for b in budgets]
        self.eos_token_id = int(eos_token_id)

    def __call__(
        self, input_ids: torch.Tensor, scores: torch.Tensor
    ) -> torch.Tensor:
        gen_step = int(input_ids.shape[1]) - self.prompt_len
        batch_rows = int(scores.shape[0])
        for row_idx, max_toks in enumerate(self.budgets):
            if row_idx < batch_rows and gen_step >= max_toks:
                scores[row_idx, :] = float("-inf")
                scores[row_idx, self.eos_token_id] = 0.0
        return scores


@register_plugin(PluginNamespace.MODELS, "loader_whitebox")
class WhiteBoxModelBackend:
    """Local PyTorch / HuggingFace white-box model backend implementing `IModelBackend`."""

    plugin_name: str = "loader_whitebox"
    plugin_version: str = "3.0.0"
    backend_type: str = BackendType.WHITE_BOX.value
    supports_whitebox_hooks: bool = True

    def __init__(
        self,
        config: Optional[ModelRuntimeConfig] = None,
        **params: Any,
    ) -> None:
        self.config: ModelRuntimeConfig = (
            config if config is not None else ModelRuntimeConfig(**params)
        )
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._verdict: Optional[CapabilityVerdict] = None

    def attach_external_model(
        self,
        model: Any,
        tokenizer: Any,
        verdict: Optional[CapabilityVerdict] = None,
    ) -> None:
        """Injects an existing or tiny CI `Qwen2ForCausalLM` through the production codepath."""
        self._model = model
        self._tokenizer = tokenizer
        self._verdict = verdict
        if getattr(self._tokenizer, "pad_token", None) is None and hasattr(
            self._tokenizer, "eos_token"
        ):
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"

    def load(
        self,
        capability_verdict: CapabilityVerdict,
        *,
        auto_download: bool = False,
    ) -> None:
        if self._model is not None and self._tokenizer is not None:
            self._verdict = capability_verdict
            return

        if not capability_verdict.supports_whitebox_hooks:
            raise RuntimeError(
                "WhiteBoxModelBackend received a non-whitebox CapabilityVerdict."
            )

        source = ModelVault.resolve_local_or_hub(
            self.config, auto_download=auto_download
        )
        tok_kwargs: Dict[str, Any] = {"trust_remote_code": True}
        if source == self.config.model_id:
            tok_kwargs["revision"] = self.config.revision

        tokenizer = AutoTokenizer.from_pretrained(source, **tok_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        compute_dtype = dtype_map[capability_verdict.resolved_compute_dtype]
        has_cuda = torch.cuda.is_available() and capability_verdict.device_name != "cpu"

        load_kwargs: Dict[str, Any] = {
            "attn_implementation": capability_verdict.resolved_attn_impl,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
        if source == self.config.model_id:
            load_kwargs["revision"] = self.config.revision

        if has_cuda and self.config.load_in_4bit:
            from transformers import BitsAndBytesConfig

            torch.cuda.empty_cache()
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            load_kwargs["device_map"] = {"": 0}
        elif has_cuda:
            torch.cuda.empty_cache()
            load_kwargs["dtype"] = compute_dtype
            load_kwargs["device_map"] = {"": 0}
        else:
            load_kwargs["dtype"] = torch.float32
            load_kwargs["device_map"] = "cpu"

        model = AutoModelForCausalLM.from_pretrained(source, **load_kwargs)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id

        actual_impl = getattr(
            model.config,
            "_attn_implementation",
            capability_verdict.resolved_attn_impl,
        )
        if actual_impl != capability_verdict.resolved_attn_impl:
            raise RuntimeError(
                f"Attention backend mismatch: requested={capability_verdict.resolved_attn_impl}, "
                f"actual={actual_impl}"
            )

        self._model = model
        self._tokenizer = tokenizer
        self._verdict = capability_verdict

    def get_model_and_tokenizer(self) -> Tuple[Optional[Any], Optional[Any]]:
        return (self._model, self._tokenizer)

    def format_chat_prompt(
        self,
        system_prompt: str,
        messages: Sequence[Dict[str, str]],
    ) -> str:
        if self._tokenizer is None:
            raise RuntimeError("WhiteBoxModelBackend must be loaded before formatting prompts.")
        full_msgs = [{"role": "system", "content": system_prompt}, *messages]
        if hasattr(self._tokenizer, "apply_chat_template"):
            try:
                return str(
                    self._tokenizer.apply_chat_template(
                        full_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            except Exception:
                pass
        parts = [f"System: {system_prompt}"]
        for msg in messages:
            parts.append(f"{msg['role'].capitalize()}: {msg['content']}")
        parts.append("Assistant:")
        return "\n".join(parts)

    @staticmethod
    def _seed_torch_from_list(seed_ints: Sequence[int]) -> None:
        if not seed_ints:
            return
        if len(seed_ints) == 1:
            combined = int(seed_ints[0]) & 0x7FFFFFFF
        else:
            joined = ":".join(str(int(s)) for s in seed_ints)
            combined = int(hashlib.sha256(joined.encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF
        torch.manual_seed(combined)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(combined)

    def generate_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens_per_item: Sequence[int],
        temperature: float,
        top_p: float,
        seed_ints: Sequence[int],
        attention_bias_4d: Optional[torch.Tensor] = None,
    ) -> List[Tuple[str, int, bool]]:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("WhiteBoxModelBackend must be loaded before `generate_batch`.")
        if not prompts:
            return []

        device = next(self._model.parameters()).device
        self._tokenizer.padding_side = "left"
        eos_id = getattr(self._tokenizer, "eos_token_id", None)
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        eff_pad_id = pad_id if pad_id is not None else eos_id

        enc = self._tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_prompt_tokens,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        prompt_len = int(input_ids.size(1))
        budgets = [max(1, int(b)) for b in max_new_tokens_per_item]
        global_max_new = max(budgets)

        do_sample = float(temperature) > 1e-5
        self._seed_torch_from_list(seed_ints)

        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": global_max_new,
            "do_sample": do_sample,
            "use_cache": True,
            "pad_token_id": eff_pad_id,
            "eos_token_id": eos_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None
            gen_kwargs["repetition_penalty"] = 1.0

        if len(prompts) > 1 and eos_id is not None and len(set(budgets)) > 1:
            gen_kwargs["logits_processor"] = LogitsProcessorList(
                [
                    PerSampleBudgetLogitsProcessor(
                        prompt_len=prompt_len,
                        budgets=budgets,
                        eos_token_id=int(eos_id),
                    )
                ]
            )

        with torch.inference_mode():
            out_ids = self._model.generate(**gen_kwargs)

        new_tokens_batch = out_ids[:, prompt_len:].detach().cpu().tolist()
        del input_ids, attention_mask, out_ids

        stop_ids = {t for t in (eos_id, eff_pad_id) if t is not None}
        outputs: List[Tuple[str, int, bool]] = []
        for idx, tok_seq in enumerate(new_tokens_batch):
            budget_i = budgets[idx]
            trimmed: List[int] = []
            hit_eos = False
            for tid in tok_seq[:budget_i]:
                if tid in stop_ids:
                    hit_eos = True
                    break
                trimmed.append(int(tid))
            num_gen = len(trimmed)
            hit_limit = (num_gen >= budget_i) and (not hit_eos)
            decoded = str(
                self._tokenizer.decode(trimmed, skip_special_tokens=True)
            ).strip()
            outputs.append((decoded, num_gen, hit_limit))
        return outputs

    def forward_last_logits_and_attentions(
        self,
        prompts: Sequence[str],
        *,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, ...]]]:
        """Single-step prefill forward pass for exact KL dose-response & shadow attention measurement."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("WhiteBoxModelBackend must be loaded before forward pass.")
        device = next(self._model.parameters()).device
        self._tokenizer.padding_side = "left"
        enc = self._tokenizer(
            list(prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_prompt_tokens,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        with torch.inference_mode():
            out = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=output_attentions,
                use_cache=False,
            )
            last_logits = out.logits[:, -1, :].detach().float().cpu()
            attns: Optional[Tuple[torch.Tensor, ...]] = None
            if output_attentions and getattr(out, "attentions", None) is not None:
                attns = tuple(a.detach().float().cpu() for a in out.attentions)
        del input_ids, attention_mask, out
        return (last_logits, attns)

    @staticmethod
    def get_peak_vram_gib() -> float:
        if not torch.cuda.is_available():
            return 0.0
        return round(float(torch.cuda.max_memory_allocated()) / float(1024**3), 4)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "backend_type": self.backend_type,
            "model_id": self.config.model_id,
            "load_in_4bit": self.config.load_in_4bit,
            "loaded": self._model is not None,
        }
