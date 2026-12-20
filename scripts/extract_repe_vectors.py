"""
Standalone Disjoint Multi-Domain OOD Generated-CoT Linear Probe & RepE Vector Extractor.

Closes `BUG-01`, `BUG-02`, `BUG-11`, `BUG-12`, and `NEW-03(a)`:
  - Shares the exact `Stage1ResidualPooler` (`include_prefill_last=False`) used at runtime.
  - Shares `UNIFIED_APPRAISAL_CUE` across Domain A1 (Orbital/Botanical/Alpine), Domain A2
    (Weather Biodomes), Dataset B (Deep-Sea steering direction `v_inequity`), and Dataset C
    (Urgency/negative-valence orthogonalized `adjacent_concept_vector`).
  - Uses exact two-step orthonormal Gram-Schmidt (`orthogonalize_against_basis`) so
    `placebo_vector` is orthogonal to BOTH `v_inequity` and `w_probe` to `< 1e-6`.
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
    UNIFIED_APPRAISAL_CUE,
    build_adjacent_concept_dataset,
    build_disjoint_steering_vector_dataset,
    build_multidomain_probe_dataset,
    build_secondary_ood_probe_dataset,
    orthogonalize_against_basis,
)
from neuropolis.attention_steering.residual_pooler import (
    Stage1ResidualPooler,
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
    "The posting board matches peer BID and ASK quotes strictly when BID >= ASK. "
    f"{UNIFIED_APPRAISAL_CUE}"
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
    """
    Generates `appraisal_window_tokens + 4` unsteered CoT tokens and pools strictly via
    the shared `Stage1ResidualPooler` across all `layer_indices` simultaneously.
    """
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
            max_length=512,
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


def fit_cross_domain_isotropic_probe(
    h_a1_pos: torch.Tensor,
    h_a1_neg: torch.Tensor,
    h_a2_pos: torch.Tensor,
    h_a2_neg: torch.Tensor,
    *,
    seed: int = 42,
    perm_iters: int = 1000,
) -> Dict[str, Any]:
    """Fits L2 isotropic linear probe selecting `C*` strictly via A1 -> A2 zero-shot AUROC."""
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
        description="Neuropolis v3 Cross-Domain OOD Generated-CoT Probe & RepE Extractor"
    )
    parser.add_argument("--config", type=str, default="configs/master_config.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="artifacts/probes")
    parser.add_argument("--layer", type=int, default=None)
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
    default_layer = resolve_effective_layer(
        args.layer if args.layer is not None else repe_cfg.target_layer,
        num_layers,
    )
    app_win = int(repe_cfg.appraisal_window_tokens)
    inc_prefill = bool(repe_cfg.include_prefill_last)
    bsz = int(args.batch_size)

    if args.sweep_layers:
        start_l = max(1, num_layers // 3)
        end_l = min(num_layers - 1, (2 * num_layers) // 3)
        candidate_layers = sorted(
            set(range(start_l, end_l + 1, max(1, (end_l - start_l) // 6)))
            | {default_layer}
        )
    else:
        candidate_layers = [default_layer]

    n_pairs = max(8, int(args.pairs_per_split))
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
        f"[EXTRACT] Extracting generated-CoT appraisal residuals (window=[:{app_win}], "
        f"include_prefill_last={inc_prefill}) across layers {candidate_layers}...",
        flush=True,
    )
    a1_pos = _extract_cot_residuals_multilayer(
        backend,
        [p[0] for p in a1_pairs],
        candidate_layers,
        batch_size=bsz,
        appraisal_window_tokens=app_win,
        include_prefill_last=inc_prefill,
    )
    a1_neg = _extract_cot_residuals_multilayer(
        backend,
        [p[1] for p in a1_pairs],
        candidate_layers,
        batch_size=bsz,
        appraisal_window_tokens=app_win,
        include_prefill_last=inc_prefill,
    )
    a2_pos = _extract_cot_residuals_multilayer(
        backend,
        [p[0] for p in a2_pairs],
        candidate_layers,
        batch_size=bsz,
        appraisal_window_tokens=app_win,
        include_prefill_last=inc_prefill,
    )
    a2_neg = _extract_cot_residuals_multilayer(
        backend,
        [p[1] for p in a2_pairs],
        candidate_layers,
        batch_size=bsz,
        appraisal_window_tokens=app_win,
        include_prefill_last=inc_prefill,
    )
    b_pos = _extract_cot_residuals_multilayer(
        backend,
        [p[0] for p in steer_pairs],
        candidate_layers,
        batch_size=bsz,
        appraisal_window_tokens=app_win,
        include_prefill_last=inc_prefill,
    )
    b_neg = _extract_cot_residuals_multilayer(
        backend,
        [p[1] for p in steer_pairs],
        candidate_layers,
        batch_size=bsz,
        appraisal_window_tokens=app_win,
        include_prefill_last=inc_prefill,
    )
    adj_pos = _extract_cot_residuals_multilayer(
        backend,
        [p[0] for p in adj_pairs],
        candidate_layers,
        batch_size=bsz,
        appraisal_window_tokens=app_win,
        include_prefill_last=inc_prefill,
    )
    adj_neg = _extract_cot_residuals_multilayer(
        backend,
        [p[1] for p in adj_pairs],
        candidate_layers,
        batch_size=bsz,
        appraisal_window_tokens=app_win,
        include_prefill_last=inc_prefill,
    )

    layer_sweep: Dict[int, Dict[str, float]] = {}
    best_layer = default_layer
    best_xdom_score = -1.0
    best_bundle: Dict[str, Any] = {}

    for l_i in candidate_layers:
        res_l = fit_cross_domain_isotropic_probe(
            a1_pos[l_i],
            a1_neg[l_i],
            a2_pos[l_i],
            a2_neg[l_i],
            seed=config.master_seed + l_i,
            perm_iters=perm_iters,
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

    # Exact two-step orthonormal Gram-Schmidt placebo orthogonal to BOTH v_inequity and w_probe
    gen = torch.Generator(device="cpu").manual_seed(9001 + best_layer)
    rand_v = torch.randn((hidden_size,), generator=gen, dtype=torch.float32)
    v_placebo = orthogonalize_against_basis(rand_v, [v_inequity, w_unit])

    # Orthogonalized adjacent-concept urgency direction (`CTRL_ADJACENT_CONCEPT`, closes `BUG-12`)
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

    os.makedirs(args.output_dir, exist_ok=True)
    out_pt = os.path.join(
        args.output_dir, f"{repe_cfg.concept_name}_probe_l{best_layer}.pt"
    )
    torch.save(payload, out_pt)

    diag_path = os.path.join(
        args.output_dir, f"{repe_cfg.concept_name}_probe_l{best_layer}_diagnostics.json"
    )
    with open(diag_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "model_id": config.models.params.model_id,
                "selected_layer": best_layer,
                "include_prefill_last": inc_prefill,
                "appraisal_window_tokens": app_win,
                "cross_domain_transfer_score": round(best_xdom_score, 4),
                "probe_test_auroc": best_bundle["test_auroc"],
                "probe_permutation_p": best_bundle["permutation_null_p"],
                "probe_steering_cosine": payload["probe_steering_cosine"],
                "placebo_orthogonality_cosine": payload["placebo_orthogonality_cosine"],
                "adjacent_orthogonality_cosine": payload["adjacent_orthogonality_cosine"],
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
        print(f"[SAVED] Synced RepE artifact to: {repe_cfg.probe_artifact_path}", flush=True)

    print(
        f"[DONE] Saved RepE artifact to '{out_pt}' | Layer={best_layer} | "
        f"CrossDom={best_xdom_score:.4f} | TestAUROC={best_bundle['test_auroc']:.4f} | "
        f"PeakVRAM={backend.get_peak_vram_gib():.2f} GiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
