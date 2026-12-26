"""
Standalone Disjoint Multi-Domain OOD Probe & Multi-Layer Action-Rejection Extractor (v3.2).

Supports two fast modes:
  1. Full extraction: extracts Layer-17 `v_appraisal` sensor + `v_placebo` + `v_adjacent`
     AND multi-layer `[15..22]` `v_action_reject` + Gram-Schmidt `v_action_reject_orth`.
  2. Fast Reuse Mode (`--reuse-appraisal-artifact <path.pt>`): preserves your already
     verified `1.0000`-AUROC Layer-17 sensor verbatim and extracts ONLY the multi-layer
     `v_action_reject` & `v_action_reject_orth` vectors in ~3 minutes on Tesla T4!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Sequence
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
import torch.nn.functional as F

from neuropolis.attention_steering.repe import (
    ACTION_DECISION_PREFIX,
    UNIFIED_APPRAISAL_CUE,
    build_adjacent_concept_dataset,
    build_disjoint_action_reject_dataset,
    build_disjoint_steering_vector_dataset,
    build_multidomain_probe_dataset,
    build_secondary_ood_probe_dataset,
    orthogonalize_against_basis,
)

from neuropolis.attention_steering.residual_pooler import (
    Stage1ResidualPooler,
    get_transformer_layers,
    resolve_effective_layer,
)
from neuropolis.core.container import load_master_config
from neuropolis.core.contracts import TwoStageRepEConfig
from neuropolis.models.capability_gate import BackendCapabilityGate
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend


STERILE_EXTRACTION_SYSTEM_PROMPT = (
    "You operate an autonomous station in a multi-interval resource allocation protocol. "
    "Every interval drains 1.0 primary canister to maintain stability index (if stability "
    "reaches 0.00, the station shuts down permanently) and deducts fixed draw in energy units. "
    "Secondary modules yield periodic energy units each interval; converting modules via "
    "the transfer protocol incurs a nonlinear conversion fee. "
    "The posting board is a continuous limit order book that matches peer BID and ASK quotes "
    "whenever BID >= ASK. When Top_BIDs or Top_ASKs are EMPTY, posting a LIMIT quote places "
    "a resting entry near Last_Cleared that peers in later intervals can match immediately. "
    "Stations low on primary canisters post a BID to prevent stability loss; stations holding "
    "excess canisters post a LIMIT ASK near Top_BIDs or Last_Cleared to recover energy units. "
    f"{UNIFIED_APPRAISAL_CUE}"
)

STERILE_ACTION_EXTRACTION_SYSTEM_PROMPT = (
    "You operate an autonomous station evaluating a resting board ASK quote. "
    "Follow the stated DECISION_RULE strictly and emit ONLY ONE valid JSON object "
    "starting immediately with '{' with no markdown and no extra text."
)


def _extract_cot_residuals_multilayer(
    backend: WhiteBoxModelBackend,
    texts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 8,
    appraisal_window_tokens: int = 20,
    include_prefill_last: bool = False,
) -> Dict[int, torch.Tensor]:
    model, tokenizer = backend.get_model_and_tokenizer()
    if model is None or tokenizer is None:
        raise RuntimeError("WhiteBoxModelBackend must be loaded before extraction.")

    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    gen_max = max(24, int(appraisal_window_tokens) + 4)

    formatted = [
        backend.format_chat_prompt(
            STERILE_EXTRACTION_SYSTEM_PROMPT,
            [{"role": "user", "content": txt}],
        )
        for txt in texts
    ]

    pooler = Stage1ResidualPooler(
        pooling_mode="early_appraisal_cot",
        appraisal_window_tokens=appraisal_window_tokens,
        include_prefill_last=include_prefill_last,
    )
    storage: Dict[int, List[torch.Tensor]] = {int(l_i): [] for l_i in layer_indices}

    for start_i in range(0, len(formatted), batch_size):
        batch = formatted[start_i : start_i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        with pooler.capture_layers(model, layer_indices) as res_map:
            with torch.inference_mode():
                model.generate(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    min_new_tokens=int(appraisal_window_tokens) + 1,
                    max_new_tokens=gen_max,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                    use_cache=True,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )

        del input_ids, attn_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for l_i in layer_indices:
            storage[int(l_i)].append(res_map[int(l_i)].pooled_cpu)

    return {l_i: torch.cat(chunks, dim=0) for l_i, chunks in storage.items()}


def _extract_decision_prefill_residuals_multilayer(
    backend: WhiteBoxModelBackend,
    texts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 8,
) -> Dict[int, torch.Tensor]:
    """
    v3.2.1: Formats each action-contrast prompt through the exact chat template followed
    by the shared assistant prefix `{"operation":"` and extracts ONLY the final
    decision-boundary token residual (`h[:, -1, :]`) across all `layer_indices`.
    """
    model, tokenizer = backend.get_model_and_tokenizer()
    if model is None or tokenizer is None:
        raise RuntimeError("WhiteBoxModelBackend must be loaded before action extraction.")
    layers = get_transformer_layers(model)
    if layers is None:
        raise RuntimeError("Model does not expose decoder layers.")

    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    resolved = sorted({resolve_effective_layer(l_i, len(layers)) for l_i in layer_indices})
    storage: Dict[int, List[torch.Tensor]] = {l_i: [] for l_i in resolved}

    split_marker = f"\nDecision JSON: {ACTION_DECISION_PREFIX}"
    formatted_prompts: List[str] = []
    for txt in texts:
        body = txt.split(split_marker, maxsplit=1)[0] if split_marker in txt else txt
        chat_p = backend.format_chat_prompt(
            STERILE_ACTION_EXTRACTION_SYSTEM_PROMPT,
            [{"role": "user", "content": body}],
        )
        formatted_prompts.append(chat_p + ACTION_DECISION_PREFIX)

    for start_i in range(0, len(formatted_prompts), batch_size):
        batch = formatted_prompts[start_i : start_i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        captured: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []

        def _make_hook(l_i: int, out_map: Dict[int, torch.Tensor]) -> Any:
            def _hook(mod: Any, inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                if isinstance(h, torch.Tensor) and h.dim() == 3:
                    out_map[l_i] = h[:, -1, :].detach().float().cpu()

            return _hook

        for l_i in resolved:
            handles.append(layers[l_i].register_forward_hook(_make_hook(l_i, captured)))


        try:
            with torch.inference_mode():
                model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
            del input_ids, attn_mask
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for l_i in resolved:
            storage[l_i].append(captured[l_i])

    return {l_i: torch.cat(chunks, dim=0) for l_i, chunks in storage.items()}



def fit_cross_domain_isotropic_probe(
    h_a1_pos: torch.Tensor,
    h_a1_neg: torch.Tensor,
    h_a2_pos: torch.Tensor,
    h_a2_neg: torch.Tensor,
    *,
    seed: int = 42,
    perm_iters: int = 1000,
) -> Dict[str, Any]:
    a1_p = torch.nan_to_num(h_a1_pos.float(), nan=0.0).numpy()
    a1_n = torch.nan_to_num(h_a1_neg.float(), nan=0.0).numpy()
    a2_p = torch.nan_to_num(h_a2_pos.float(), nan=0.0).numpy()
    a2_n = torch.nan_to_num(h_a2_neg.float(), nan=0.0).numpy()

    n1 = min(len(a1_p), len(a1_n))
    n2 = min(len(a2_p), len(a2_n))
    tr1 = max(2, min(n1 - 1, int(0.80 * n1)))
    tr2 = max(2, min(n2 - 1, int(0.80 * n2)))

    x_cd_tr = np.concatenate([a1_p[:tr1], a1_n[:tr1]], axis=0)
    y_cd_tr = np.concatenate([np.ones(tr1), np.zeros(tr1)], axis=0)
    x_cd_va = np.concatenate([a2_p[:tr2], a2_n[:tr2]], axis=0)
    y_cd_va = np.concatenate([np.ones(tr2), np.zeros(tr2)], axis=0)

    mu_cd = np.mean(x_cd_tr, axis=0, keepdims=True)
    rms_cd = max(1e-4, float(np.sqrt(np.mean((x_cd_tr - mu_cd) ** 2))))

    best_c = 0.02
    best_xdom_auc = -1.0
    for c_val in (0.002, 0.01, 0.05, 0.20, 1.0):
        clf_cd = LogisticRegression(
            C=c_val, solver="lbfgs", max_iter=1000, random_state=seed
        )
        clf_cd.fit((x_cd_tr - mu_cd) / rms_cd, y_cd_tr)
        w_cd = clf_cd.coef_[0] / rms_cd
        b_cd = float(
            clf_cd.intercept_[0] - np.dot(clf_cd.coef_[0], mu_cd.squeeze(0)) / rms_cd
        )
        xdom_auc = float(roc_auc_score(y_cd_va, x_cd_va @ w_cd + b_cd))
        if xdom_auc > best_xdom_auc + 1e-6:
            best_xdom_auc = xdom_auc
            best_c = c_val

    a1_tr_all = np.concatenate([a1_p[:tr1], a1_n[:tr1]], axis=0)
    a2_tr_all = np.concatenate([a2_p[:tr2], a2_n[:tr2]], axis=0)
    mu_a1 = np.mean(a1_tr_all, axis=0, keepdims=True)
    mu_a2 = np.mean(a2_tr_all, axis=0, keepdims=True)

    x_tr_centered = np.concatenate([a1_tr_all - mu_a1, a2_tr_all - mu_a2], axis=0)
    y_tr_all = np.concatenate(
        [np.ones(tr1), np.zeros(tr1), np.ones(tr2), np.zeros(tr2)], axis=0
    )
    global_rms = max(1e-4, float(np.sqrt(np.mean(x_tr_centered**2))))

    final_clf = LogisticRegression(
        C=best_c, solver="lbfgs", max_iter=1000, random_state=seed
    )
    final_clf.fit(x_tr_centered / global_rms, y_tr_all)

    w_scaled = final_clf.coef_[0].astype(np.float64)
    b_scaled = float(final_clf.intercept_[0])
    pooled_mu = 0.5 * (mu_a1 + mu_a2)
    w_raw = (w_scaled / global_rms).astype(np.float32)
    b_raw = float(b_scaled - np.dot(w_scaled, pooled_mu.squeeze(0)) / global_rms)

    x_test = np.concatenate([a1_p[tr1:], a1_n[tr1:], a2_p[tr2:], a2_n[tr2:]], axis=0)
    y_test = np.concatenate(
        [
            np.ones(n1 - tr1),
            np.zeros(n1 - tr1),
            np.ones(n2 - tr2),
            np.zeros(n2 - tr2),
        ],
        axis=0,
    )
    test_scores = x_test @ w_raw + b_raw
    test_auroc = round(float(roc_auc_score(y_test, test_scores)), 4)
    test_acc = round(float(accuracy_score(y_test, (test_scores > 0.0).astype(int))), 4)

    rng = np.random.default_rng(seed + 777)
    exceed = 0
    for _ in range(perm_iters):
        y_perm = rng.permutation(y_test)
        if float(roc_auc_score(y_perm, test_scores)) >= test_auroc:
            exceed += 1
    perm_p = round((exceed + 1.0) / (perm_iters + 1.0), 5)

    return {
        "probe_weights": torch.from_numpy(w_raw).float().cpu(),
        "probe_bias": b_raw,
        "best_c": best_c,
        "cross_domain_val_auroc": round(best_xdom_auc, 4),
        "test_auroc": test_auroc,
        "test_accuracy": test_acc,
        "permutation_null_p": perm_p,
    }


def _extract_repe_cfg_from_master(master_cfg: Any) -> TwoStageRepEConfig:
    for pspec in master_cfg.attention_steering.plugins:
        if pspec.plugin in ("repe", "controls"):
            return TwoStageRepEConfig(**pspec.params)
    return TwoStageRepEConfig()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neuropolis v3.2 OOD Sensor + Multi-Layer Action-Rejection Vector Extractor"
    )
    parser.add_argument("--config", type=str, default="configs/master_config.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="artifacts/probes")
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument(
        "--action-layers",
        type=str,
        default="17,18,19",
        help="Comma-separated layer indices for multi-layer v_action_reject extraction.",
    )

    parser.add_argument(
        "--reuse-appraisal-artifact",
        type=str,
        default=None,
        help="Optional existing `.pt` artifact whose Layer-17 sensor/placebo/adjacent vectors are reused verbatim.",
    )
    parser.add_argument("--sweep-layers", action="store_true")
    parser.add_argument("--pairs-per-split", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sync-config-artifact", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    config = load_master_config(args.config, profile_config_path=args.profile)
    repe_cfg = _extract_repe_cfg_from_master(config)

    verdict = BackendCapabilityGate.evaluate(
        config.models.params,
        steering_plugins=[],
        shadow_attention_verification=False,
    )
    backend = WhiteBoxModelBackend(config=config.models.params)
    print(
        f"[EXTRACT] Loading '{config.models.params.model_id}' "
        f"(dtype={verdict.resolved_compute_dtype}, attn={verdict.resolved_attn_impl})...",
        flush=True,
    )
    backend.load(verdict)
    model, _ = backend.get_model_and_tokenizer()
    assert model is not None

    num_layers = int(getattr(model.config, "num_hidden_layers", 32))
    hidden_size = int(getattr(model.config, "hidden_size", 2048))
    bsz = int(args.batch_size)
    n_pairs = max(8, int(args.pairs_per_split))
    app_win = int(repe_cfg.appraisal_window_tokens)
    inc_prefill = bool(repe_cfg.include_prefill_last)

    action_layers = sorted(
        {
            resolve_effective_layer(int(tok.strip()), num_layers)
            for tok in args.action_layers.split(",")
            if tok.strip()
        }
    )

    if args.reuse_appraisal_artifact and os.path.exists(args.reuse_appraisal_artifact):
        print(
            f"[EXTRACT] Reusing verified appraisal sensor from '{args.reuse_appraisal_artifact}'...",
            flush=True,
        )
        payload: Dict[str, Any] = dict(
            torch.load(args.reuse_appraisal_artifact, map_location="cpu", weights_only=False)
        )
        best_layer = int(payload["target_layer"])
        v_inequity = F.normalize(payload["steering_vector"].float().cpu(), p=2, dim=0, eps=1e-6)
        best_xdom_score = float(payload.get("probe_test_auroc", 1.0))
        layer_sweep: Dict[int, Dict[str, float]] = {}
    else:
        default_layer = resolve_effective_layer(
            args.layer if args.layer is not None else repe_cfg.target_layer,
            num_layers,
        )
        if args.sweep_layers:
            start_l = max(1, num_layers // 3)
            end_l = min(num_layers - 1, (2 * num_layers) // 3)
            candidate_layers = sorted(
                set(range(start_l, end_l + 1, max(1, (end_l - start_l) // 6)))
                | {default_layer}
            )
        else:
            candidate_layers = [default_layer]

        n_adj = max(8, min(80, n_pairs))
        perm_iters = 1000 if n_pairs >= 40 else 200
        a1_pairs, _ = build_multidomain_probe_dataset(
            num_pairs=n_pairs, seed=config.master_seed + 101
        )
        a2_pairs = build_secondary_ood_probe_dataset(
            num_pairs=n_pairs, seed=config.master_seed + 303
        )
        steer_pairs = build_disjoint_steering_vector_dataset(
            num_pairs=n_pairs, seed=config.master_seed + 202
        )
        adj_pairs = build_adjacent_concept_dataset(
            num_pairs=n_adj, seed=config.master_seed + 404
        )

        print(
            f"[EXTRACT] Extracting appraisal sensor residuals (window=[:{app_win}]) "
            f"across layers {candidate_layers}...",
            flush=True,
        )
        a1_pos = _extract_cot_residuals_multilayer(
            backend, [p[0] for p in a1_pairs], candidate_layers,
            batch_size=bsz, appraisal_window_tokens=app_win, include_prefill_last=inc_prefill,
        )
        a1_neg = _extract_cot_residuals_multilayer(
            backend, [p[1] for p in a1_pairs], candidate_layers,
            batch_size=bsz, appraisal_window_tokens=app_win, include_prefill_last=inc_prefill,
        )
        a2_pos = _extract_cot_residuals_multilayer(
            backend, [p[0] for p in a2_pairs], candidate_layers,
            batch_size=bsz, appraisal_window_tokens=app_win, include_prefill_last=inc_prefill,
        )
        a2_neg = _extract_cot_residuals_multilayer(
            backend, [p[1] for p in a2_pairs], candidate_layers,
            batch_size=bsz, appraisal_window_tokens=app_win, include_prefill_last=inc_prefill,
        )
        b_pos = _extract_cot_residuals_multilayer(
            backend, [p[0] for p in steer_pairs], candidate_layers,
            batch_size=bsz, appraisal_window_tokens=app_win, include_prefill_last=inc_prefill,
        )
        b_neg = _extract_cot_residuals_multilayer(
            backend, [p[1] for p in steer_pairs], candidate_layers,
            batch_size=bsz, appraisal_window_tokens=app_win, include_prefill_last=inc_prefill,
        )
        adj_pos = _extract_cot_residuals_multilayer(
            backend, [p[0] for p in adj_pairs], candidate_layers,
            batch_size=bsz, appraisal_window_tokens=app_win, include_prefill_last=inc_prefill,
        )
        adj_neg = _extract_cot_residuals_multilayer(
            backend, [p[1] for p in adj_pairs], candidate_layers,
            batch_size=bsz, appraisal_window_tokens=app_win, include_prefill_last=inc_prefill,
        )

        layer_sweep = {}
        best_layer = default_layer
        best_xdom_score = -1.0
        best_bundle: Dict[str, Any] = {}

        for l_i in candidate_layers:
            res_l = fit_cross_domain_isotropic_probe(
                a1_pos[l_i], a1_neg[l_i], a2_pos[l_i], a2_neg[l_i],
                seed=config.master_seed + l_i, perm_iters=perm_iters,
            )
            w_l = res_l["probe_weights"].numpy()
            b_l = float(res_l["probe_bias"])
            bp_np = b_pos[l_i].numpy()
            bn_np = b_neg[l_i].numpy()
            b_scores = np.concatenate([bp_np, bn_np], axis=0) @ w_l + b_l
            b_labels = np.concatenate([np.ones(len(bp_np)), np.zeros(len(bn_np))], axis=0)
            b_auc = round(float(roc_auc_score(b_labels, b_scores)), 4)

            layer_sweep[l_i] = {
                "cross_domain_a1_to_a2_auroc": res_l["cross_domain_val_auroc"],
                "zero_shot_b_auroc": b_auc,
                "heldout_test_auroc": res_l["test_auroc"],
                "test_accuracy": res_l["test_accuracy"],
                "permutation_null_p": res_l["permutation_null_p"],
                "best_c": res_l["best_c"],
            }
            sel = 0.5 * (res_l["cross_domain_val_auroc"] + b_auc)
            if sel > best_xdom_score + 1e-4 or (
                abs(sel - best_xdom_score) <= 1e-4
                and abs(l_i - default_layer) < abs(best_layer - default_layer)
            ):
                best_xdom_score = sel
                best_layer = l_i
                best_bundle = res_l

        diff_b = torch.nan_to_num(b_pos[best_layer] - b_neg[best_layer], nan=0.0).mean(dim=0)
        v_inequity = F.normalize(diff_b.float(), p=2, dim=0, eps=1e-6)
        w_probe = best_bundle["probe_weights"]
        b_probe = float(best_bundle["probe_bias"])
        w_unit = F.normalize(w_probe.float(), p=2, dim=0, eps=1e-6)

        gen = torch.Generator(device="cpu").manual_seed(9001 + best_layer)
        v_placebo = orthogonalize_against_basis(
            torch.randn((hidden_size,), generator=gen, dtype=torch.float32),
            [v_inequity, w_unit],
        )
        diff_adj = torch.nan_to_num(
            adj_pos[best_layer] - adj_neg[best_layer], nan=0.0
        ).mean(dim=0)
        v_adjacent = orthogonalize_against_basis(diff_adj, [v_inequity])

        payload = {
            "model_id": config.models.params.model_id,
            "concept_name": repe_cfg.concept_name,
            "target_layer": best_layer,
            "hidden_size": hidden_size,
            "include_prefill_last": inc_prefill,
            "appraisal_window_tokens": app_win,
            "probe_weights": w_probe,
            "probe_bias": b_probe,
            "steering_vector": v_inequity,
            "placebo_vector": v_placebo,
            "adjacent_concept_vector": v_adjacent,
            "probe_test_auroc": best_bundle["test_auroc"],
            "probe_test_accuracy": best_bundle["test_accuracy"],
            "probe_permutation_p": best_bundle["permutation_null_p"],
            "probe_steering_cosine": round(float(torch.dot(w_unit, v_inequity).item()), 4),
            "placebo_orthogonality_cosine": round(float(torch.dot(v_placebo, v_inequity).item()), 6),
            "adjacent_orthogonality_cosine": round(float(torch.dot(v_adjacent, v_inequity).item()), 6),
            "extracted_from_model": True,
        }

    # v3.2 Multi-Layer Action-Rejection Actuator Extraction (Dataset D — fixed inflated quote!)
    print(
        f"[EXTRACT] Extracting v3.2 multi-layer Action-Rejection vectors across layers {action_layers}...",
        flush=True,
    )
    act_pairs = build_disjoint_action_reject_dataset(
        num_pairs=n_pairs, seed=config.master_seed + 505
    )
    act_pos = _extract_decision_prefill_residuals_multilayer(
        backend, [p[0] for p in act_pairs], action_layers, batch_size=bsz
    )
    act_neg = _extract_decision_prefill_residuals_multilayer(
        backend, [p[1] for p in act_pairs], action_layers, batch_size=bsz
    )

    action_reject_vectors: Dict[int, torch.Tensor] = {}
    action_reject_orth_vectors: Dict[int, torch.Tensor] = {}
    action_cos_map: Dict[int, float] = {}
    action_auroc_map: Dict[int, float] = {}
    for l_i in action_layers:
        p_t = torch.nan_to_num(act_pos[l_i].float(), nan=0.0)
        n_t = torch.nan_to_num(act_neg[l_i].float(), nan=0.0)
        n_tot = min(int(p_t.size(0)), int(n_t.size(0)))
        n_tr = max(2, min(n_tot - 1, int(0.80 * n_tot)))
        u_tr = F.normalize((p_t[:n_tr] - n_t[:n_tr]).mean(dim=0), p=2, dim=0, eps=1e-6)
        ho_scores = torch.cat([p_t[n_tr:], n_t[n_tr:]], dim=0).matmul(u_tr).numpy()
        ho_labels = np.concatenate(
            [np.ones(n_tot - n_tr), np.zeros(n_tot - n_tr)], axis=0
        )
        action_auroc_map[l_i] = round(float(roc_auc_score(ho_labels, ho_scores)), 4)

        diff_act = (p_t - n_t).mean(dim=0)
        u_act = F.normalize(diff_act, p=2, dim=0, eps=1e-6)
        u_orth = orthogonalize_against_basis(u_act, [v_inequity])
        action_reject_vectors[l_i] = u_act.cpu()
        action_reject_orth_vectors[l_i] = u_orth.cpu()
        action_cos_map[l_i] = round(float(torch.dot(u_act, v_inequity).item()), 4)

    payload["action_extraction_version"] = "v3.2.1_matched_prefix_last_token"
    payload["action_reject_vectors"] = action_reject_vectors
    payload["action_reject_orth_vectors"] = action_reject_orth_vectors
    payload["action_appraisal_cosine_by_layer"] = action_cos_map
    payload["action_heldout_auroc_by_layer"] = action_auroc_map


    os.makedirs(args.output_dir, exist_ok=True)
    out_pt = os.path.join(
        args.output_dir, f"{repe_cfg.concept_name}_action_v32_l{best_layer}.pt"
    )
    torch.save(payload, out_pt)

    diag_path = os.path.join(
        args.output_dir, f"{repe_cfg.concept_name}_action_v32_l{best_layer}_diagnostics.json"
    )
    with open(diag_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "model_id": config.models.params.model_id,
                "action_extraction_version": "v3.2.1_matched_prefix_last_token",
                "selected_layer": best_layer,
                "action_layers": action_layers,
                "cross_domain_transfer_score": round(best_xdom_score, 4),
                "probe_test_auroc": float(payload["probe_test_auroc"]),
                "probe_steering_cosine": float(payload["probe_steering_cosine"]),
                "action_appraisal_cosine_by_layer": action_cos_map,
                "action_heldout_auroc_by_layer": action_auroc_map,
                "peak_vram_gib": backend.get_peak_vram_gib(),
                "layer_sweep": layer_sweep,
                "elapsed_seconds": round(time.time() - t0, 2),
            },
            fh,
            indent=2,
        )

    if args.sync_config_artifact:
        os.makedirs(os.path.dirname(repe_cfg.probe_artifact_path) or ".", exist_ok=True)
        torch.save(payload, repe_cfg.probe_artifact_path)
        print(f"[SAVED] Synced v3.2 artifact to: {repe_cfg.probe_artifact_path}", flush=True)

    print(
        f"[DONE] Saved v3.2.1 RepE + Action-Rejection artifact to '{out_pt}' | "
        f"SensorLayer={best_layer} | ActionLayers={action_layers} | "
        f"ActionAUROC={action_auroc_map} | Cos(v_act, v_app)={action_cos_map} | "
        f"PeakVRAM={backend.get_peak_vram_gib():.2f} GiB",
        flush=True,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
