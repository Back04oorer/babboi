from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .actions import ACTION_TYPES, CALL_DETAIL_TYPES
from .features import FEATURE_SPEC, PLAYER_COUNT


DEFAULT_HIDDEN_DIM = 512
DEFAULT_NUM_BLOCKS = 4
DEFAULT_DROPOUT = 0.1
DEFAULT_RIVER_HIDDEN_DIM = 128
DEFAULT_RIVER_NUM_HEADS = 4
DEFAULT_RIVER_NUM_LAYERS = 2


class ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        outputs = self.net(self.norm(inputs))
        return residual + outputs


class PolicyNetwork(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_blocks: int = DEFAULT_NUM_BLOCKS,
        dropout: float = DEFAULT_DROPOUT,
        *,
        use_river_sequence: bool = True,
        river_hidden_dim: int = DEFAULT_RIVER_HIDDEN_DIM,
        river_num_heads: int = DEFAULT_RIVER_NUM_HEADS,
        river_num_layers: int = DEFAULT_RIVER_NUM_LAYERS,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.use_river_sequence = use_river_sequence
        self.river_hidden_dim = river_hidden_dim
        self.river_num_heads = river_num_heads
        self.river_num_layers = river_num_layers

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        if self.use_river_sequence:
            self.river_tile_embedding = nn.Embedding(FEATURE_SPEC.river_tile_vocab_size, river_hidden_dim, padding_idx=0)
            self.river_tsumogiri_embedding = nn.Embedding(2, river_hidden_dim)
            self.river_riichi_embedding = nn.Embedding(2, river_hidden_dim)
            self.river_red_embedding = nn.Embedding(2, river_hidden_dim)
            self.river_player_embedding = nn.Embedding(PLAYER_COUNT, river_hidden_dim)
            self.river_position_embedding = nn.Embedding(FEATURE_SPEC.river_seq_len_per_player, river_hidden_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=river_hidden_dim,
                nhead=river_num_heads,
                dim_feedforward=river_hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.river_encoder = nn.TransformerEncoder(encoder_layer, num_layers=river_num_layers)
            self.river_final_norm = nn.LayerNorm(river_hidden_dim)
            self.fusion_proj = nn.Sequential(
                nn.Linear(hidden_dim + river_hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
            )

            player_ids = torch.arange(PLAYER_COUNT, dtype=torch.long).repeat_interleave(FEATURE_SPEC.river_seq_len_per_player)
            position_ids = torch.arange(FEATURE_SPEC.river_seq_len_per_player, dtype=torch.long).repeat(PLAYER_COUNT)
            self.register_buffer("river_player_ids", player_ids, persistent=False)
            self.register_buffer("river_position_ids", position_ids, persistent=False)
        else:
            self.fusion_proj = nn.Identity()

        self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim=hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.action_type_head = nn.Linear(hidden_dim, len(ACTION_TYPES))
        self.discard_head = nn.Linear(hidden_dim, 34)
        self.call_detail_head = nn.Linear(hidden_dim, len(CALL_DETAIL_TYPES))

    def export_config(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "dropout": self.dropout,
            "use_river_sequence": self.use_river_sequence,
            "river_hidden_dim": self.river_hidden_dim,
            "river_num_heads": self.river_num_heads,
            "river_num_layers": self.river_num_layers,
        }

    def _encode_river_sequence(
        self,
        river_tile_ids: torch.Tensor,
        river_tsumogiri: torch.Tensor,
        river_riichi: torch.Tensor,
        river_red: torch.Tensor,
        river_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, sequence_length = river_tile_ids.shape
        pooled = torch.zeros(batch_size, self.river_hidden_dim, device=river_tile_ids.device, dtype=torch.float32)
        nonempty_rows = river_valid_mask.any(dim=1)
        if not bool(nonempty_rows.any()):
            return pooled

        active_tile_ids = river_tile_ids[nonempty_rows].long()
        active_tsumogiri = river_tsumogiri[nonempty_rows].long()
        active_riichi = river_riichi[nonempty_rows].long()
        active_red = river_red[nonempty_rows].long()
        active_valid_mask = river_valid_mask[nonempty_rows].bool()
        player_ids = self.river_player_ids[:sequence_length].unsqueeze(0).expand(active_tile_ids.shape[0], -1)
        position_ids = self.river_position_ids[:sequence_length].unsqueeze(0).expand(active_tile_ids.shape[0], -1)

        encoded = (
            self.river_tile_embedding(active_tile_ids)
            + self.river_tsumogiri_embedding(active_tsumogiri)
            + self.river_riichi_embedding(active_riichi)
            + self.river_red_embedding(active_red)
            + self.river_player_embedding(player_ids)
            + self.river_position_embedding(position_ids)
        )
        active_mask = active_valid_mask.unsqueeze(-1).to(encoded.dtype)
        encoded = encoded * active_mask
        encoded = self.river_encoder(encoded, src_key_padding_mask=~active_valid_mask)
        encoded = self.river_final_norm(encoded)
        encoded = encoded * active_mask
        pooled_active = encoded.sum(dim=1) / active_mask.sum(dim=1).clamp(min=1.0)
        pooled[nonempty_rows] = pooled_active.to(pooled.dtype)
        return pooled

    def forward(
        self,
        features: torch.Tensor | dict[str, torch.Tensor],
        river_tile_ids: torch.Tensor | None = None,
        river_tsumogiri: torch.Tensor | None = None,
        river_riichi: torch.Tensor | None = None,
        river_red: torch.Tensor | None = None,
        river_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if isinstance(features, dict):
            batch = features
            river_tile_ids = batch.get("river_tile_ids")
            river_tsumogiri = batch.get("river_tsumogiri")
            river_riichi = batch.get("river_riichi")
            river_red = batch.get("river_red")
            river_valid_mask = batch.get("river_valid_mask")
            features = batch["features"]

        hidden = self.input_proj(features.float())
        if self.use_river_sequence:
            if any(value is None for value in (river_tile_ids, river_tsumogiri, river_riichi, river_red, river_valid_mask)):
                raise ValueError("River-sequence inputs are required when use_river_sequence=True")
            river_hidden = self._encode_river_sequence(
                river_tile_ids=river_tile_ids,
                river_tsumogiri=river_tsumogiri,
                river_riichi=river_riichi,
                river_red=river_red,
                river_valid_mask=river_valid_mask,
            )
            hidden = self.fusion_proj(torch.cat([hidden, river_hidden.to(hidden.dtype)], dim=-1))

        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_norm(hidden)
        return {
            "action_type": self.action_type_head(hidden),
            "discard": self.discard_head(hidden),
            "call_detail": self.call_detail_head(hidden),
        }


def build_policy_network(input_dim: int, checkpoint: dict[str, Any] | None = None, **overrides) -> PolicyNetwork:
    config = {
        "input_dim": input_dim,
        "hidden_dim": DEFAULT_HIDDEN_DIM,
        "num_blocks": DEFAULT_NUM_BLOCKS,
        "dropout": DEFAULT_DROPOUT,
        "use_river_sequence": True,
        "river_hidden_dim": DEFAULT_RIVER_HIDDEN_DIM,
        "river_num_heads": DEFAULT_RIVER_NUM_HEADS,
        "river_num_layers": DEFAULT_RIVER_NUM_LAYERS,
    }
    if checkpoint is not None:
        model_config = checkpoint.get("model_config")
        if model_config:
            config.update(model_config)
        else:
            state_dict = checkpoint.get("model", checkpoint)
            config["use_river_sequence"] = any(key.startswith("river_tile_embedding.") for key in state_dict.keys())
    config.update(overrides)
    return PolicyNetwork(**config)
