from __future__ import annotations

import numpy as np

from src.features import FEATURE_SPEC, encode_model_inputs, encode_visible_state
from src.state import VisibleDiscard, VisiblePlayerPublicState, VisibleState


def test_encode_visible_state_layout_and_values():
    state = VisibleState(player_id=1)
    state.hand_counts[0] = 2
    state.hand_red_counts[1] = 1
    state.own_meld_counts[5] = 3
    state.own_meld_red_counts[2] = 1
    state.public_players = [VisiblePlayerPublicState() for _ in range(4)]
    state.public_players[0].discard_counts[3] = 1
    state.public_players[1].discard_red_counts[0] = 1
    state.public_players[2].meld_counts[7] = 2
    state.public_players[3].meld_red_counts[2] = 1
    state.public_players[1].riichi_declared = True
    state.dora_counts[9] = 1
    state.round_wind = 2
    state.seat_wind = 1
    state.kyoku = 3
    state.honba = 1
    state.kyotaku = 2
    state.scores[:] = np.asarray([25000, 26000, 24000, 25000], dtype=np.int32)
    state.turn_count = 11
    state.ippatsu_eligible = True
    state.menzen = False
    state.remaining_tiles_estimate = 42

    encoded = encode_visible_state(state)

    assert encoded.dtype == np.int16
    assert encoded.shape == (FEATURE_SPEC.feature_dim,)
    assert FEATURE_SPEC.feature_dim == 427
    assert encoded[0] == 2
    assert encoded[34 + 1] == 1
    assert encoded[37 + 5] == 3
    assert encoded[71 + 2] == 1
    assert encoded[-1] == 42
    assert encoded[-3] == 1
    assert encoded[-2] == 0


def test_encode_model_inputs_includes_ordered_river_sequence():
    state = VisibleState(player_id=0)
    state.public_players = [VisiblePlayerPublicState() for _ in range(4)]
    state.public_players[0].discard_sequence = [
        VisibleDiscard(tile34=0, is_red=False, tsumogiri=False, riichi_declared=False),
        VisibleDiscard(tile34=4, is_red=True, tsumogiri=True, riichi_declared=True),
    ]
    state.public_players[2].discard_sequence = [
        VisibleDiscard(tile34=27, is_red=False, tsumogiri=True, riichi_declared=False),
    ]

    encoded = encode_model_inputs(state)

    assert encoded["features"].shape == (FEATURE_SPEC.feature_dim,)
    assert encoded["river_tile_ids"].shape == (FEATURE_SPEC.river_seq_len,)
    assert encoded["river_valid_mask"].shape == (FEATURE_SPEC.river_seq_len,)
    assert encoded["river_tile_ids"][0] == 1
    assert encoded["river_tile_ids"][1] == 5
    assert encoded["river_red"][1] == 1
    assert encoded["river_tsumogiri"][1] == 1
    assert encoded["river_riichi"][1] == 1
    west_start = 2 * FEATURE_SPEC.river_seq_len_per_player
    assert encoded["river_tile_ids"][west_start] == 28
    assert not bool(encoded["river_valid_mask"][west_start - 1])
