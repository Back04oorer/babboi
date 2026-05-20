from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .state import VisibleState

TILE_DIM = 34
RED_DIM = 3
PLAYER_COUNT = 4
WIND_DIM = 4
PUBLIC_TILE_BLOCK = PLAYER_COUNT * TILE_DIM
PUBLIC_RED_BLOCK = PLAYER_COUNT * RED_DIM
FEATURE_DIM = (
    TILE_DIM
    + RED_DIM
    + TILE_DIM
    + RED_DIM
    + PUBLIC_TILE_BLOCK
    + PUBLIC_RED_BLOCK
    + PUBLIC_TILE_BLOCK
    + PUBLIC_RED_BLOCK
    + TILE_DIM
    + WIND_DIM
    + WIND_DIM
    + 3
    + PLAYER_COUNT
    + 1
    + PLAYER_COUNT
    + 2
    + 1
)
RIVER_SEQ_LEN_PER_PLAYER = 24
RIVER_SEQ_LEN = PLAYER_COUNT * RIVER_SEQ_LEN_PER_PLAYER
RIVER_TILE_VOCAB_SIZE = TILE_DIM + 1


@dataclass(frozen=True)
class FeatureSpec:
    feature_dim: int
    river_seq_len: int
    river_seq_len_per_player: int
    river_tile_vocab_size: int


def _write_one_hot(target: np.ndarray, offset: int, index: int) -> int:
    target[offset : offset + WIND_DIM] = 0
    if 0 <= index < WIND_DIM:
        target[offset + index] = 1
    return offset + WIND_DIM


def encode_visible_state(state: VisibleState) -> np.ndarray:
    feature = np.empty(FEATURE_DIM, dtype=np.int16)
    offset = 0

    feature[offset : offset + TILE_DIM] = state.hand_counts
    offset += TILE_DIM
    feature[offset : offset + RED_DIM] = state.hand_red_counts
    offset += RED_DIM

    feature[offset : offset + TILE_DIM] = state.own_meld_counts
    offset += TILE_DIM
    feature[offset : offset + RED_DIM] = state.own_meld_red_counts
    offset += RED_DIM

    for public_state in state.public_players:
        feature[offset : offset + TILE_DIM] = public_state.discard_counts
        offset += TILE_DIM
    for public_state in state.public_players:
        feature[offset : offset + RED_DIM] = public_state.discard_red_counts
        offset += RED_DIM
    for public_state in state.public_players:
        feature[offset : offset + TILE_DIM] = public_state.meld_counts
        offset += TILE_DIM
    for public_state in state.public_players:
        feature[offset : offset + RED_DIM] = public_state.meld_red_counts
        offset += RED_DIM

    feature[offset : offset + TILE_DIM] = state.dora_counts
    offset += TILE_DIM

    offset = _write_one_hot(feature, offset, state.round_wind)
    offset = _write_one_hot(feature, offset, state.seat_wind)

    feature[offset] = state.kyoku
    feature[offset + 1] = state.honba
    feature[offset + 2] = state.kyotaku
    offset += 3

    feature[offset : offset + PLAYER_COUNT] = state.scores // 100
    offset += PLAYER_COUNT

    feature[offset] = state.turn_count
    offset += 1

    for public_state in state.public_players:
        feature[offset] = int(public_state.riichi_declared)
        offset += 1

    feature[offset] = int(state.ippatsu_eligible)
    feature[offset + 1] = int(state.menzen)
    offset += 2

    feature[offset] = state.remaining_tiles_estimate
    offset += 1

    if offset != FEATURE_DIM:
        raise RuntimeError(f"Feature encoder wrote {offset} values, expected {FEATURE_DIM}")
    return feature


def encode_river_sequence(state: VisibleState) -> dict[str, np.ndarray]:
    river_tile_ids = np.zeros(RIVER_SEQ_LEN, dtype=np.int16)
    river_tsumogiri = np.zeros(RIVER_SEQ_LEN, dtype=np.int16)
    river_riichi = np.zeros(RIVER_SEQ_LEN, dtype=np.int16)
    river_red = np.zeros(RIVER_SEQ_LEN, dtype=np.int16)
    river_valid_mask = np.zeros(RIVER_SEQ_LEN, dtype=np.bool_)

    for player_index, public_state in enumerate(state.public_players):
        start = player_index * RIVER_SEQ_LEN_PER_PLAYER
        sequence = public_state.discard_sequence[-RIVER_SEQ_LEN_PER_PLAYER:]
        for offset, discard in enumerate(sequence):
            flat_index = start + offset
            river_tile_ids[flat_index] = discard.tile34 + 1
            river_tsumogiri[flat_index] = int(discard.tsumogiri)
            river_riichi[flat_index] = int(discard.riichi_declared)
            river_red[flat_index] = int(discard.is_red)
            river_valid_mask[flat_index] = True

    return {
        "river_tile_ids": river_tile_ids,
        "river_tsumogiri": river_tsumogiri,
        "river_riichi": river_riichi,
        "river_red": river_red,
        "river_valid_mask": river_valid_mask,
    }


def encode_model_inputs(state: VisibleState) -> dict[str, np.ndarray]:
    encoded = {"features": encode_visible_state(state)}
    encoded.update(encode_river_sequence(state))
    return encoded


FEATURE_SPEC = FeatureSpec(
    feature_dim=FEATURE_DIM,
    river_seq_len=RIVER_SEQ_LEN,
    river_seq_len_per_player=RIVER_SEQ_LEN_PER_PLAYER,
    river_tile_vocab_size=RIVER_TILE_VOCAB_SIZE,
)
