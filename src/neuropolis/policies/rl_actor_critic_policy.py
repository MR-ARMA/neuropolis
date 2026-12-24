"""
Future-Proof PyTorch Actor-Critic RL Policy Plugin (`rl_actor_critic_policy`).

Consumes `[obs_vec (16), probe_lambda (1), projected_llm_cot_embedding (16)]` to emit
valid CDA/Two-Asset `Stage2ActionPayload`s and continuous price offsets, and executes
real Advantage Actor-Critic (`A2C`) gradient updates in `observe_transitions()` when
`training_enabled=True`. Demonstrates zero-refactor RL/MARL readiness atop `IBrain`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuropolis.agents.state import OBS_FEATURE_DIM
from neuropolis.core.contracts import (
    AgentActionType,
    AssetType,
    DeliberationArtifact,
    ObservationPacket,
    OrderSide,
    OrderType,
    Stage2ActionPayload,
    TransitionRecord,
)
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.economics.physics.needs_engine import NeedsEngine
from neuropolis.policies.zero_intelligence import _quantize_price


class _ActorCriticMLP(nn.Module):
    """Lightweight CPU/GPU Actor-Critic head over numeric state + LLM CoT representations."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_actions: int = 5) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.action_logits = nn.Linear(hidden_dim, num_actions)
        self.price_offset = nn.Linear(hidden_dim, 1)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return (
            self.action_logits(h),
            0.25 * torch.tanh(self.price_offset(h)).squeeze(-1),
            self.value_head(h).squeeze(-1),
        )


@register_plugin(PluginNamespace.POLICIES, "rl_actor_critic_policy")
class RLActorCriticPolicy:
    """PyTorch Advantage Actor-Critic policy implementing `IPolicy`."""

    plugin_name: str = "rl_actor_critic_policy"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        obs_dim: int = OBS_FEATURE_DIM,
        embed_dim: int = 16,
        hidden_dim: int = 64,
        learning_rate: float = 3e-4,
        discount_gamma: float = 0.95,
        training_enabled: bool = False,
        seed: int = 42,
        **params: Any,
    ) -> None:
        self.obs_dim: int = int(obs_dim)
        self.embed_dim: int = int(embed_dim)
        self.input_dim: int = self.obs_dim + 1 + self.embed_dim
        self.discount_gamma: float = float(discount_gamma)
        self.training_enabled: bool = bool(training_enabled)
        self.extra_params: Dict[str, Any] = dict(params)

        torch.manual_seed(int(seed))
        self.net = _ActorCriticMLP(
            input_dim=self.input_dim, hidden_dim=int(hidden_dim), num_actions=5
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=float(learning_rate))
        self.transitions_seen: int = 0
        self.gradient_steps_completed: int = 0
        self.last_loss: Optional[float] = None

    def _build_feature_tensor(
        self,
        obs_vec: Sequence[float],
        probe_lambda: float,
        residual_embedding: Optional[Sequence[float]],
    ) -> torch.Tensor:
        obs_pad = list(obs_vec[: self.obs_dim])
        if len(obs_pad) < self.obs_dim:
            obs_pad.extend([0.0] * (self.obs_dim - len(obs_pad)))

        emb_pad = (
            list(residual_embedding[: self.embed_dim])
            if residual_embedding is not None
            else []
        )
        if len(emb_pad) < self.embed_dim:
            emb_pad.extend([0.0] * (self.embed_dim - len(emb_pad)))

        vec = obs_pad + [float(probe_lambda)] + emb_pad
        return torch.tensor(vec, dtype=torch.float32)

    def predict_price_multiplier(
        self,
        obs: ObservationPacket,
        artifact: DeliberationArtifact,
    ) -> float:
        """Exposes continuous price refinement multiplier in `[0.75, 1.25]` for hybrid meta-policies."""
        lam = (
            float(artifact.probe_measurement.endogenous_lambda)
            if artifact.probe_measurement is not None
            else 0.0
        )
        feat = self._build_feature_tensor(
            obs.obs_vec, lam, artifact.residual_embedding
        ).unsqueeze(0)
        with torch.no_grad():
            _, price_off, _ = self.net(feat)
        return round(1.0 + float(price_off.item()), 4)

    @staticmethod
    def _action_type_to_index(act_type: AgentActionType) -> int:
        mapping = {
            AgentActionType.CONSUME_AND_HOLD: 0,
            AgentActionType.PLACE_ORDER: 1,
            AgentActionType.LIQUIDATE_CAPITAL: 3,
            AgentActionType.INVEST_CAPITAL: 4,
        }
        return mapping.get(act_type, 0)

    def select_actions_batch(
        self,
        observations: Sequence[ObservationPacket],
        deliberation_artifacts: Sequence[DeliberationArtifact],
        rng: np.random.Generator,
    ) -> List[Stage2ActionPayload]:
        if not observations:
            return []

        feats: List[torch.Tensor] = []
        for idx, obs in enumerate(observations):
            art = deliberation_artifacts[idx] if idx < len(deliberation_artifacts) else None
            lam = (
                float(art.probe_measurement.endogenous_lambda)
                if (art is not None and art.probe_measurement is not None)
                else 0.0
            )
            emb = art.residual_embedding if art is not None else None
            feats.append(self._build_feature_tensor(obs.obs_vec, lam, emb))

        batch_x = torch.stack(feats, dim=0)
        with torch.no_grad():
            logits, price_offs, _ = self.net(batch_x)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            offs = price_offs.cpu().numpy()

        actions: List[Stage2ActionPayload] = []
        for idx, obs in enumerate(observations):
            sheet = obs.balance_sheet
            if not NeedsEngine.is_alive(sheet):
                actions.append(Stage2ActionPayload(action_type=AgentActionType.ABSTAIN))
                continue

            c_snap = obs.board_snapshots[AssetType.CONSUMABLE]
            anchor = (
                c_snap.last_trade_price
                or c_snap.mid_price
                or c_snap.prior_close_price
            )
            spendable = max(0.0, sheet.liquid_cash - sheet.borrowing_limit_b_bar)
            price = _quantize_price(anchor * (1.0 + float(offs[idx])))

            p_row = probs[idx]
            act_idx = (
                int(rng.choice(5, p=p_row / np.sum(p_row)))
                if self.training_enabled
                else int(np.argmax(p_row))
            )

            if act_idx == 1 and spendable >= price:
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.PLACE_ORDER,
                        asset=AssetType.CONSUMABLE,
                        side=OrderSide.BID,
                        order_type=OrderType.LIMIT,
                        limit_price=price,
                        quantity=1.0,
                    )
                )
            elif act_idx == 2 and sheet.consumable_inventory >= 1.5:
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.PLACE_ORDER,
                        asset=AssetType.CONSUMABLE,
                        side=OrderSide.ASK,
                        order_type=OrderType.LIMIT,
                        limit_price=price,
                        quantity=1.0,
                    )
                )
            elif act_idx == 3 and sheet.illiquid_capital >= 1.0:
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.LIQUIDATE_CAPITAL,
                        asset=AssetType.CAPITAL,
                        capital_transfer_units=1.0,
                    )
                )
            elif act_idx == 4 and spendable >= (
                obs.economy_params.capital_unit_par_value + obs.kmv_one_unit_fee
            ):
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.INVEST_CAPITAL,
                        asset=AssetType.CAPITAL,
                        capital_transfer_units=1.0,
                    )
                )
            else:
                actions.append(
                    Stage2ActionPayload(action_type=AgentActionType.CONSUME_AND_HOLD)
                )
        return actions

    def observe_transitions(self, transitions: Sequence[TransitionRecord]) -> None:
        self.transitions_seen += len(transitions)
        if not self.training_enabled or not transitions:
            return

        x_cur = torch.stack(
            [
                self._build_feature_tensor(
                    tr.obs_vec, tr.probe_lambda, tr.residual_embedding
                )
                for tr in transitions
            ],
            dim=0,
        )
        x_nxt = torch.stack(
            [
                self._build_feature_tensor(
                    tr.next_obs_vec, tr.probe_lambda, tr.residual_embedding
                )
                for tr in transitions
            ],
            dim=0,
        )
        act_ids = torch.tensor(
            [self._action_type_to_index(tr.action_type) for tr in transitions],
            dtype=torch.long,
        )
        rewards = torch.tensor([float(tr.reward) for tr in transitions], dtype=torch.float32)
        not_done = torch.tensor(
            [0.0 if tr.done else 1.0 for tr in transitions], dtype=torch.float32
        )

        logits, _, values = self.net(x_cur)
        with torch.no_grad():
            _, _, next_values = self.net(x_nxt)
            td_targets = rewards + self.discount_gamma * not_done * next_values

        advantages = td_targets - values
        log_probs = F.log_softmax(logits, dim=-1)
        chosen_logp = log_probs.gather(1, act_ids.unsqueeze(1)).squeeze(1)

        policy_loss = -(chosen_logp * advantages.detach()).mean()
        value_loss = F.mse_loss(values, td_targets)
        total_loss = policy_loss + 0.5 * value_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.gradient_steps_completed += 1
        self.last_loss = round(float(total_loss.item()), 6)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "input_dim": self.input_dim,
            "training_enabled": self.training_enabled,
            "transitions_seen": self.transitions_seen,
            "gradient_steps_completed": self.gradient_steps_completed,
        }
