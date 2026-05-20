from __future__ import annotations

import torch

from src.features import FEATURE_SPEC
from src.model import PolicyNetwork, build_policy_network


def test_policy_network_forward_accepts_global_and_river_sequence_inputs():
    model = PolicyNetwork(input_dim=FEATURE_SPEC.feature_dim)
    batch = {
        "features": torch.zeros(2, FEATURE_SPEC.feature_dim),
        "river_tile_ids": torch.zeros(2, FEATURE_SPEC.river_seq_len, dtype=torch.long),
        "river_tsumogiri": torch.zeros(2, FEATURE_SPEC.river_seq_len, dtype=torch.long),
        "river_riichi": torch.zeros(2, FEATURE_SPEC.river_seq_len, dtype=torch.long),
        "river_red": torch.zeros(2, FEATURE_SPEC.river_seq_len, dtype=torch.long),
        "river_valid_mask": torch.zeros(2, FEATURE_SPEC.river_seq_len, dtype=torch.bool),
    }
    batch["river_tile_ids"][0, 0] = 5
    batch["river_red"][0, 0] = 1
    batch["river_valid_mask"][0, 0] = True

    outputs = model(batch)

    assert outputs["action_type"].shape == (2, 8)
    assert outputs["discard"].shape == (2, 34)
    assert outputs["call_detail"].shape == (2, 6)


def test_build_policy_network_preserves_legacy_checkpoint_shape():
    legacy = PolicyNetwork(input_dim=FEATURE_SPEC.feature_dim, use_river_sequence=False)
    checkpoint = {"model": legacy.state_dict()}

    rebuilt = build_policy_network(input_dim=FEATURE_SPEC.feature_dim, checkpoint=checkpoint)

    assert not rebuilt.use_river_sequence
