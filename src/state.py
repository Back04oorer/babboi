from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .utils import (
    CALL_EVENT_TYPES,
    KAN_EVENT_TYPES,
    add_red_counts,
    add_tile_counts,
    meld_tiles_from_event,
    remove_red_from_counts,
    remove_tile_from_counts,
    round_wind_index,
    seat_wind_index,
    tile_to_34,
    tile_to_encoding,
)


@dataclass(frozen=True)
class VisibleDiscard:
    tile34: int
    is_red: bool
    tsumogiri: bool
    riichi_declared: bool


@dataclass
class VisiblePlayerPublicState:
    discard_counts: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int16))
    meld_counts: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int16))
    discard_red_counts: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int16))
    meld_red_counts: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int16))
    discard_sequence: list[VisibleDiscard] = field(default_factory=list)
    riichi_declared: bool = False


@dataclass
class VisibleState:
    player_id: int
    hand_counts: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int16))
    hand_red_counts: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int16))
    own_meld_counts: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int16))
    own_meld_red_counts: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int16))
    public_players: list[VisiblePlayerPublicState] = field(
        default_factory=lambda: [VisiblePlayerPublicState() for _ in range(4)]
    )
    dora_counts: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int16))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.int32))
    round_wind: int = 0
    seat_wind: int = 0
    kyoku: int = 0
    honba: int = 0
    kyotaku: int = 0
    turn_count: int = 0
    remaining_tiles_estimate: int = 70
    menzen: bool = True
    ippatsu_eligible: bool = False

    def reset_for_kyoku(self, event: dict) -> None:
        self.hand_counts.fill(0)
        self.hand_red_counts.fill(0)
        self.own_meld_counts.fill(0)
        self.own_meld_red_counts.fill(0)
        self.public_players = [VisiblePlayerPublicState() for _ in range(4)]
        self.dora_counts.fill(0)
        self.scores[:] = np.asarray(event["scores"], dtype=np.int32)
        self.round_wind = round_wind_index(event["bakaze"])
        self.kyoku = int(event["kyoku"])
        self.honba = int(event.get("honba", 0))
        self.kyotaku = int(event.get("kyotaku", 0))
        self.turn_count = 0
        self.remaining_tiles_estimate = 70
        self.menzen = True
        self.ippatsu_eligible = False
        self.seat_wind = seat_wind_index(int(event["oya"]), self.player_id)
        add_tile_counts(self.dora_counts, [event["dora_marker"]])

        own_tiles = event["tehais"][self.player_id]
        add_tile_counts(self.hand_counts, own_tiles)
        add_red_counts(self.hand_red_counts, own_tiles)

    def apply_event(self, event: dict) -> None:
        event_type = event["type"]

        if event_type == "start_game":
            return
        if event_type == "start_kyoku":
            self.reset_for_kyoku(event)
            return
        if event_type == "dora":
            marker = event.get("dora_marker")
            if marker:
                add_tile_counts(self.dora_counts, [marker])
            return
        if event_type == "reach":
            actor = int(event["actor"])
            self.public_players[actor].riichi_declared = True
            return
        if event_type == "reach_accepted":
            scores = event.get("scores")
            if scores is not None:
                self.scores[:] = np.asarray(scores, dtype=np.int32)
            actor = int(event["actor"])
            if actor == self.player_id:
                self.ippatsu_eligible = True
            return

        if event_type == "tsumo":
            actor = int(event["actor"])
            self.turn_count += 1
            self.remaining_tiles_estimate = max(0, self.remaining_tiles_estimate - 1)
            if actor == self.player_id and event.get("pai") not in (None, "?"):
                tile = event["pai"]
                self.hand_counts[tile_to_34(tile)] += 1
                add_red_counts(self.hand_red_counts, [tile])
                self.ippatsu_eligible = False
            return

        if event_type == "dahai":
            actor = int(event["actor"])
            tile = event["pai"]
            public_state = self.public_players[actor]
            encoding = tile_to_encoding(tile)
            public_state.discard_counts[encoding.tile34] += 1
            add_red_counts(public_state.discard_red_counts, [tile])
            public_state.discard_sequence.append(
                VisibleDiscard(
                    tile34=encoding.tile34,
                    is_red=encoding.is_red,
                    tsumogiri=bool(event.get("tsumogiri", False)),
                    riichi_declared=bool(public_state.riichi_declared),
                )
            )
            if actor == self.player_id:
                remove_tile_from_counts(self.hand_counts, tile)
                remove_red_from_counts(self.hand_red_counts, tile)
            return

        if event_type in {"chi", "pon", "daiminkan"}:
            actor = int(event["actor"])
            meld_tiles = meld_tiles_from_event(event)
            public_state = self.public_players[actor]
            add_tile_counts(public_state.meld_counts, meld_tiles)
            add_red_counts(public_state.meld_red_counts, meld_tiles)
            if actor == self.player_id:
                consumed = event.get("consumed", []) or []
                for tile in consumed:
                    remove_tile_from_counts(self.hand_counts, tile)
                    remove_red_from_counts(self.hand_red_counts, tile)
                add_tile_counts(self.own_meld_counts, meld_tiles)
                add_red_counts(self.own_meld_red_counts, meld_tiles)
                self.menzen = False
                self.ippatsu_eligible = False
            else:
                self.ippatsu_eligible = False
            return

        if event_type == "ankan":
            actor = int(event["actor"])
            meld_tiles = event.get("consumed", []) or []
            public_state = self.public_players[actor]
            add_tile_counts(public_state.meld_counts, meld_tiles)
            add_red_counts(public_state.meld_red_counts, meld_tiles)
            if actor == self.player_id:
                for tile in meld_tiles:
                    remove_tile_from_counts(self.hand_counts, tile)
                    remove_red_from_counts(self.hand_red_counts, tile)
                add_tile_counts(self.own_meld_counts, meld_tiles)
                add_red_counts(self.own_meld_red_counts, meld_tiles)
            self.ippatsu_eligible = False
            return

        if event_type == "kakan":
            actor = int(event["actor"])
            tile = event["pai"]
            public_state = self.public_players[actor]
            add_tile_counts(public_state.meld_counts, [tile])
            add_red_counts(public_state.meld_red_counts, [tile])
            if actor == self.player_id:
                remove_tile_from_counts(self.hand_counts, tile)
                remove_red_from_counts(self.hand_red_counts, tile)
                add_tile_counts(self.own_meld_counts, [tile])
                add_red_counts(self.own_meld_red_counts, [tile])
            self.ippatsu_eligible = False
            return

        if event_type in {"hora", "ryukyoku", "end_kyoku", "end_game"}:
            scores = event.get("scores")
            if scores is not None:
                self.scores[:] = np.asarray(scores, dtype=np.int32)
            self.ippatsu_eligible = False
            return

        if event_type in CALL_EVENT_TYPES | KAN_EVENT_TYPES:
            self.ippatsu_eligible = False

    @property
    def discard_matrix(self) -> np.ndarray:
        return np.stack([player.discard_counts for player in self.public_players], axis=0)

    @property
    def meld_matrix(self) -> np.ndarray:
        return np.stack([player.meld_counts for player in self.public_players], axis=0)

    @property
    def discard_red_matrix(self) -> np.ndarray:
        return np.stack([player.discard_red_counts for player in self.public_players], axis=0)

    @property
    def meld_red_matrix(self) -> np.ndarray:
        return np.stack([player.meld_red_counts for player in self.public_players], axis=0)

    @property
    def riichi_flags(self) -> np.ndarray:
        return np.asarray([player.riichi_declared for player in self.public_players], dtype=np.int16)
