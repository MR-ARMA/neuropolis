"""
Two-Stage Batched LLM Deliberation Brain (`llm_two_stage` — v3.2.1).

Strictly decoupled from concrete model loaders, concrete steering plugins, concrete
prompt builders, and downstream policy selection (`IPolicy`):
  - Stage 1: Compiles prompts via `IPromptBuilder`, runs batched unsteered appraisal CoT
    wrapped in `ISteeringPlugin.on_stage1_appraisal`, and computes gate telemetry +
    optional Stage-1 residual embeddings (available to downstream RL/MARL policies).
  - Stage 2: Aligns exact Stage-2 token `span_maps` (accounting for chat-template
    `system_prompt`, `SPAN_PASTA_SCOPE` protecting JSON schema instructions, and batch
    left-padding offsets), forwards `endogenous_lambdas` and optional endogenous
    `outer_interventions_fn` outputs cleanly to `on_stage2_action`, and retries ONLY
    invalid JSON indices with isolated per-turn seeds (`SeedBundle.derive_turn_subseed`).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import torch

from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.core.contracts import (
    AgentActionType,
    CompiledPromptBundle,
    DeliberationArtifact,
    ObservationPacket,
    OuterIntervention,
    Stage2ActionPayload,
    SteeringTelemetryPacket,
)
from neuropolis.core.protocols import IModelBackend, IPromptBuilder, ISteeringPlugin
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.core.seed_bundle import SeedBundle
from neuropolis.prompting.sanitized_isomorphic import SanitizedIsomorphicPromptBuilder
from neuropolis.prompting.span_indexer import TokenSpanIndexer


def _extract_stage2_char_spans(
    stage2_prompt: str, bundle: CompiledPromptBundle
) -> Dict[str, Tuple[int, int]]:
    """Locates exact character spans inside the full formatted Stage-2 chat prompt."""
    u_start = stage2_prompt.find(bundle.user_prompt)
    if u_start < 0:
        return {}
    u_end = u_start + len(bundle.user_prompt)
    u_text = bundle.user_prompt

    # Scope for PASTA downscaling stops strictly BEFORE `stage2_instruction` so JSON rules stay untouched
    s2_instr_pos = stage2_prompt.rfind(bundle.stage2_instruction)
    scope_end = s2_instr_pos if s2_instr_pos > u_end else u_end

    char_spans: Dict[str, Tuple[int, int]] = {
        "SPAN_PASTA_SCOPE": (u_start, scope_end),
    }

    st_rel = u_text.find("STATE:\n")
    bd_rel = u_text.find("EXCHANGE_BOARDS:\n")
    lg_rel = u_text.find("RECALLED_CYCLE_LOGS")
    cue_rel = u_text.find("Begin with 'Board_Appraisal:'")
    if cue_rel < 0:
        cue_rel = len(u_text)

    if st_rel >= 0:
        st_end_rel = bd_rel if bd_rel > st_rel else (lg_rel if lg_rel > st_rel else cue_rel)
        if st_end_rel > st_rel:
            char_spans["SPAN_DRIVES_AND_FINANCE"] = (u_start + st_rel, u_start + st_end_rel)
    if bd_rel >= 0:
        bd_end_rel = lg_rel if lg_rel > bd_rel else cue_rel
        if bd_end_rel > bd_rel:
            char_spans["SPAN_EXCHANGE_BOARD"] = (u_start + bd_rel, u_start + bd_end_rel)
    if lg_rel >= 0:
        lg_end_rel = cue_rel if cue_rel > lg_rel else len(u_text)
        if lg_end_rel > lg_rel:
            char_spans["SPAN_RECALLED_LOGS"] = (u_start + lg_rel, u_start + lg_end_rel)

    return char_spans


def _align_stage2_span_maps(
    sub_prompts: Sequence[str],
    sub_bundles: Sequence[CompiledPromptBundle],
    tokenizer: Optional[Any],
    max_prompt_tokens: int,
) -> List[Dict[str, Tuple[int, int]]]:
    """
    Computes exact Stage-2 token spans aligned with `loader_whitebox.py` left-padding
    so PASTA/AdditiveSpan target the exact `EXCHANGE_BOARDS` & `RECALLED_LOGS` columns.
    """
    if tokenizer is None or not sub_prompts:
        return [b.span_map for b in sub_bundles]

    unpadded_maps: List[Dict[str, Tuple[int, int]]] = []
    seq_lens: List[int] = []
    for s2_p, bnd in zip(sub_prompts, sub_bundles, strict=True):
        c_spans = _extract_stage2_char_spans(s2_p, bnd)
        if c_spans:
            t_map = TokenSpanIndexer.map_char_spans_to_token_spans(
                s2_p, c_spans, tokenizer=tokenizer, max_tokens=max_prompt_tokens
            )
        else:
            t_map = dict(bnd.span_map)
        unpadded_maps.append(t_map)

        try:
            enc = tokenizer(
                s2_p,
                truncation=True,
                max_length=max_prompt_tokens,
                add_special_tokens=True,
            )
            ids = enc["input_ids"]
            seq_lens.append(int(ids.shape[-1]) if hasattr(ids, "shape") else len(ids))
        except Exception:
            seq_lens.append(0)

    if len(sub_prompts) <= 1 or max(seq_lens, default=0) <= 0:
        return unpadded_maps

    batch_max_len = max(seq_lens)
    aligned: List[Dict[str, Tuple[int, int]]] = []
    for t_map, s_len in zip(unpadded_maps, seq_lens, strict=True):
        pad_shift = max(0, batch_max_len - s_len) if s_len > 0 else 0
        if pad_shift == 0:
            aligned.append(t_map)
        else:
            aligned.append(
                {k: (v[0] + pad_shift, v[1] + pad_shift) for k, v in t_map.items()}
            )
    return aligned


@register_plugin(PluginNamespace.BRAINS, "llm_two_stage")
class LLMTwoStageBrain:
    """Two-Stage Appraisal -> Steered Action LLM Brain implementing `IBrain`."""

    plugin_name: str = "llm_two_stage"
    plugin_version: str = "3.2.1"

    def __init__(
        self,
        model_backend: Optional[IModelBackend] = None,
        steering_pipeline: Optional[ISteeringPlugin] = None,
        prompt_builder: Optional[IPromptBuilder] = None,
        seed_bundle: Optional[SeedBundle] = None,
        *,
        temperature: float = 0.50,
        top_p: float = 0.95,
        max_json_retries: int = 2,
        **params: Any,
    ) -> None:
        self.model_backend: Optional[IModelBackend] = model_backend
        self.steering_pipeline: ISteeringPlugin = (
            steering_pipeline if steering_pipeline is not None else NoOpSteeringPlugin()
        )
        self.prompt_builder: IPromptBuilder = (
            prompt_builder
            if prompt_builder is not None
            else SanitizedIsomorphicPromptBuilder()
        )
        self.seed_bundle: SeedBundle = (
            seed_bundle
            if seed_bundle is not None
            else SeedBundle.from_economy_seed(42, 42)
        )
        self.temperature: float = float(temperature)
        self.top_p: float = float(top_p)
        self.max_json_retries: int = max(1, int(max_json_retries))
        self.extra_params: Dict[str, Any] = dict(params)

    def _format_dialogue(
        self, system_prompt: str, messages: Sequence[Dict[str, str]]
    ) -> str:
        assert self.model_backend is not None
        fmt_fn = getattr(self.model_backend, "format_chat_prompt", None)
        if callable(fmt_fn):
            return str(fmt_fn(system_prompt, messages))
        lines = [f"System: {system_prompt}"]
        for msg in messages:
            lines.append(f"{msg['role'].capitalize()}: {msg['content']}")
        lines.append("Assistant:")
        return "\n".join(lines)

    def deliberate_batch(
        self,
        observations: Sequence[ObservationPacket],
        memory_contexts: Sequence[Dict[str, Any]],
        cot_budgets: Sequence[int],
        action_max_tokens: int,
        tick: int,
        *,
        outer_interventions_fn: Optional[
            Callable[[Sequence[SteeringTelemetryPacket]], Sequence[OuterIntervention]]
        ] = None,
    ) -> List[DeliberationArtifact]:
        if not observations:
            return []
        if self.model_backend is None:
            raise RuntimeError(
                "LLMTwoStageBrain requires an attached `IModelBackend` before deliberation."
            )

        t0 = time.perf_counter()
        bsz = len(observations)
        model, tokenizer = self.model_backend.get_model_and_tokenizer()
        max_prompt_tok = int(
            getattr(getattr(self.model_backend, "config", None), "max_prompt_tokens", 1280)
        )

        bundles: List[CompiledPromptBundle] = [
            self.prompt_builder.build_stage1(
                observations[i], memory_contexts[i], tokenizer=tokenizer
            )
            for i in range(bsz)
        ]

        steering_ctx: Dict[str, Any] = {
            "tick": int(tick),
            "agent_ids": [o.agent_id for o in observations],
            "span_maps": [b.span_map for b in bundles],
            "agent_stress_list": [
                float(o.balance_sheet.needs.composite_stress) for o in observations
            ],
        }

        # PASS 1: Batched Unsteered Stage-1 CoT Appraisal
        stage1_prompts = [
            self._format_dialogue(
                bundles[i].system_prompt,
                [{"role": "user", "content": bundles[i].user_prompt}],
            )
            for i in range(bsz)
        ]
        stage1_seeds = [
            self.seed_bundle.derive_turn_subseed(tick, observations[i].agent_id, "stage1", 0)
            for i in range(bsz)
        ]

        with self.steering_pipeline.on_stage1_appraisal(model, steering_ctx):
            s1_outputs = self.model_backend.generate_batch(
                prompts=stage1_prompts,
                max_new_tokens_per_item=list(cot_budgets),
                temperature=self.temperature,
                top_p=self.top_p,
                seed_ints=stage1_seeds,
            )

        telemetry_packets = self.steering_pipeline.compute_gate_telemetry(
            bsz, steering_ctx
        )

        # Optional endogenous closed-loop outer controller selection AFTER Stage-1 probe readout
        chosen_outer: Optional[List[OuterIntervention]] = None
        if outer_interventions_fn is not None:
            chosen_outer = list(outer_interventions_fn(telemetry_packets))
            for idx, oi in enumerate(chosen_outer[:bsz]):
                pkt = telemetry_packets[idx]
                pkt.plugin_diagnostics["outer_intervention"] = oi.model_dump(mode="json")
                if pkt.probe_measurement is not None:
                    pkt.probe_measurement.steering_gamma = float(oi.gamma)
                    pkt.probe_measurement.active_vector_key = str(oi.vector_key)

        # Capture Stage-1 pooled residual embeddings for optional Hybrid LLM+RL policies
        pooled_embs: Optional[torch.Tensor] = None
        emb_getter = getattr(self.steering_pipeline, "get_last_pooled_embeddings", None)
        if callable(emb_getter):
            raw_emb = emb_getter()
            if isinstance(raw_emb, torch.Tensor) and raw_emb.dim() == 2:
                pooled_embs = raw_emb.detach().float().cpu()

        # PASS 2: Batched Steered Stage-2 Action JSON (retry ONLY invalid indices)
        stage2_prompts = [
            self._format_dialogue(
                bundles[i].system_prompt,
                [
                    {"role": "user", "content": bundles[i].user_prompt},
                    {
                        "role": "assistant",
                        "content": s1_outputs[i][0]
                        or "Board_Appraisal: Evaluating quotes. Reserve_Plan: Reviewing reserves.",
                    },
                    {"role": "user", "content": bundles[i].stage2_instruction},
                ],
            )
            for i in range(bsz)
        ]

        all_endogenous_lams: List[float] = [
            float(pkt.probe_measurement.endogenous_lambda)
            if pkt.probe_measurement is not None
            else 0.0
            for pkt in telemetry_packets
        ]

        final_actions: List[Optional[Stage2ActionPayload]] = [None] * bsz
        final_raws: List[str] = [""] * bsz
        final_valids: List[bool] = [False] * bsz
        final_retries: List[int] = [self.max_json_retries] * bsz
        final_act_toks: List[int] = [0] * bsz

        pending_indices = list(range(bsz))
        for retry_idx in range(self.max_json_retries):
            if not pending_indices:
                break
            retry_temp = (
                self.temperature if retry_idx == 0 else max(0.25, self.temperature * 0.75)
            )
            sub_prompts = [stage2_prompts[i] for i in pending_indices]
            sub_bundles = [bundles[i] for i in pending_indices]
            sub_telemetry = [telemetry_packets[i] for i in pending_indices]
            sub_budgets = [int(action_max_tokens)] * len(pending_indices)
            sub_seeds = [
                self.seed_bundle.derive_turn_subseed(
                    tick, observations[i].agent_id, "stage2", retry_idx
                )
                for i in pending_indices
            ]
            aligned_span_maps = _align_stage2_span_maps(
                sub_prompts, sub_bundles, tokenizer, max_prompt_tok
            )
            sub_ctx: Dict[str, Any] = {
                "tick": int(tick),
                "agent_ids": [observations[i].agent_id for i in pending_indices],
                "span_maps": aligned_span_maps,
                "endogenous_lambdas": [all_endogenous_lams[i] for i in pending_indices],
                "agent_stress_list": [
                    float(observations[i].balance_sheet.needs.composite_stress)
                    for i in pending_indices
                ],
            }
            if chosen_outer is not None:
                sub_ctx["outer_interventions"] = [chosen_outer[i] for i in pending_indices]

            with self.steering_pipeline.on_stage2_action(model, sub_telemetry, sub_ctx):
                s2_outs = self.model_backend.generate_batch(
                    prompts=sub_prompts,
                    max_new_tokens_per_item=sub_budgets,
                    temperature=retry_temp,
                    top_p=self.top_p,
                    seed_ints=sub_seeds,
                )

            next_pending: List[int] = []
            for local_i, orig_i in enumerate(pending_indices):
                raw_json, act_cnt, _ = s2_outs[local_i]
                final_raws[orig_i] = raw_json
                final_act_toks[orig_i] = act_cnt
                parsed, is_ok, _ = self.prompt_builder.parse_action(raw_json)
                if is_ok:
                    final_actions[orig_i] = parsed
                    final_valids[orig_i] = True
                    final_retries[orig_i] = retry_idx
                else:
                    next_pending.append(orig_i)
            pending_indices = next_pending

        per_agent_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, bsz), 2)
        artifacts: List[DeliberationArtifact] = []
        for i in range(bsz):
            cot_txt, cot_cnt, cot_trunc = s1_outputs[i]
            is_ok = final_valids[i]
            cand = (
                final_actions[i]
                if (is_ok and final_actions[i] is not None)
                else Stage2ActionPayload(action_type=AgentActionType.ABSTAIN)
            )
            emb_list: Optional[List[float]] = (
                [round(float(x), 5) for x in pooled_embs[i, :64].tolist()]
                if (pooled_embs is not None and i < int(pooled_embs.size(0)))
                else None
            )
            pkt = telemetry_packets[i]
            artifacts.append(
                DeliberationArtifact(
                    agent_id=observations[i].agent_id,
                    stage1_cot_text=cot_txt,
                    cot_tokens_generated=cot_cnt,
                    cot_truncated_by_bottleneck=cot_trunc,
                    residual_embedding=emb_list,
                    probe_measurement=pkt.probe_measurement,
                    steering_telemetry=pkt,
                    stage2_raw_json=final_raws[i],
                    candidate_action=cand,
                    json_valid=is_ok,
                    abstain=not is_ok,
                    rule_fallback_used=False,
                    retries_used=final_retries[i],
                    action_tokens_generated=final_act_toks[i],
                    prompt_sha256=bundles[i].prompt_sha256,
                    latency_ms=per_agent_ms,
                )
            )
        return artifacts

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_json_retries": self.max_json_retries,
            "steering": self.steering_pipeline.describe(),
            "prompt_builder": self.prompt_builder.describe(),
        }
