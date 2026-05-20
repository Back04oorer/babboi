from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from riichienv import ActionType

from .utils import tile_to_34

ACTION_TYPES = ["discard", "chi", "pon", "kan", "riichi", "ron", "tsumo", "pass"]
ACTION_TYPE_TO_INDEX = {name: idx for idx, name in enumerate(ACTION_TYPES)}
CALL_DETAIL_TYPES = ["none", "chi", "pon", "daiminkan", "kakan", "ankan"]
CALL_DETAIL_TO_INDEX = {name: idx for idx, name in enumerate(CALL_DETAIL_TYPES)}
IGNORE_INDEX = -100


@dataclass(frozen=True)
class EncodedLabel:
    action_type: int
    discard_tile: int
    call_detail: int


@dataclass(frozen=True)
class LegalActionMask:
    action_type: np.ndarray
    discard_tile: np.ndarray
    call_detail: np.ndarray


def _mask(shape: int) -> np.ndarray:
    return np.zeros(shape, dtype=np.bool_)


def _action_to_mjai_dict(action) -> dict:
    payload = action.to_mjai()
    if isinstance(payload, str):
        return json.loads(payload)
    return payload


def build_legal_action_mask(observation) -> LegalActionMask:
    action_type_mask = _mask(len(ACTION_TYPES))
    discard_mask = _mask(34)
    call_detail_mask = _mask(len(CALL_DETAIL_TYPES))

    for action in observation.legal_actions():
        action_type = action.action_type
        payload = _action_to_mjai_dict(action)
        if action_type == ActionType.DISCARD:
            action_type_mask[ACTION_TYPE_TO_INDEX["discard"]] = True
            discard_mask[tile_to_34(payload["pai"])] = True
        elif action_type == ActionType.RIICHI:
            action_type_mask[ACTION_TYPE_TO_INDEX["riichi"]] = True
        elif action_type == ActionType.CHI:
            action_type_mask[ACTION_TYPE_TO_INDEX["chi"]] = True
            call_detail_mask[CALL_DETAIL_TO_INDEX["chi"]] = True
        elif action_type == ActionType.PON:
            action_type_mask[ACTION_TYPE_TO_INDEX["pon"]] = True
            call_detail_mask[CALL_DETAIL_TO_INDEX["pon"]] = True
        elif action_type == ActionType.DAIMINKAN:
            action_type_mask[ACTION_TYPE_TO_INDEX["kan"]] = True
            call_detail_mask[CALL_DETAIL_TO_INDEX["daiminkan"]] = True
        elif action_type == ActionType.ANKAN:
            action_type_mask[ACTION_TYPE_TO_INDEX["kan"]] = True
            call_detail_mask[CALL_DETAIL_TO_INDEX["ankan"]] = True
        elif action_type == ActionType.KAKAN:
            action_type_mask[ACTION_TYPE_TO_INDEX["kan"]] = True
            call_detail_mask[CALL_DETAIL_TO_INDEX["kakan"]] = True
        elif action_type == ActionType.RON:
            action_type_mask[ACTION_TYPE_TO_INDEX["ron"]] = True
        elif action_type == ActionType.TSUMO:
            action_type_mask[ACTION_TYPE_TO_INDEX["tsumo"]] = True
        elif action_type == ActionType.PASS:
            action_type_mask[ACTION_TYPE_TO_INDEX["pass"]] = True

    return LegalActionMask(
        action_type=action_type_mask,
        discard_tile=discard_mask,
        call_detail=call_detail_mask,
    )


def encode_action_event(event: dict, next_event: dict | None = None) -> EncodedLabel:
    event_type = event["type"]
    if event_type == "dahai":
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX["discard"],
            discard_tile=tile_to_34(event["pai"]),
            call_detail=IGNORE_INDEX,
        )
    if event_type == "reach":
        if next_event is None or next_event["type"] != "dahai":
            raise ValueError("Riichi label requires the following discard event")
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX["riichi"],
            discard_tile=tile_to_34(next_event["pai"]),
            call_detail=IGNORE_INDEX,
        )
    if event_type == "chi":
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX["chi"],
            discard_tile=IGNORE_INDEX,
            call_detail=CALL_DETAIL_TO_INDEX["chi"],
        )
    if event_type == "pon":
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX["pon"],
            discard_tile=IGNORE_INDEX,
            call_detail=CALL_DETAIL_TO_INDEX["pon"],
        )
    if event_type == "daiminkan":
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX["kan"],
            discard_tile=IGNORE_INDEX,
            call_detail=CALL_DETAIL_TO_INDEX["daiminkan"],
        )
    if event_type == "kakan":
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX["kan"],
            discard_tile=IGNORE_INDEX,
            call_detail=CALL_DETAIL_TO_INDEX["kakan"],
        )
    if event_type == "ankan":
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX["kan"],
            discard_tile=IGNORE_INDEX,
            call_detail=CALL_DETAIL_TO_INDEX["ankan"],
        )
    if event_type == "hora":
        action_name = "tsumo" if event.get("actor") == event.get("target") else "ron"
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX[action_name],
            discard_tile=IGNORE_INDEX,
            call_detail=IGNORE_INDEX,
        )
    if event_type in {"none", "pass"}:
        return EncodedLabel(
            action_type=ACTION_TYPE_TO_INDEX["pass"],
            discard_tile=IGNORE_INDEX,
            call_detail=IGNORE_INDEX,
        )
    raise ValueError(f"Unsupported label event type: {event_type}")


def masks_to_float(mask: np.ndarray) -> np.ndarray:
    return mask.astype(np.float32)


def apply_mask_to_logits(logits, mask, fill_value: float = -1.0e9):
    if mask.dtype != logits.dtype:
        mask = mask.to(dtype=logits.dtype)
    valid = mask > 0
    return logits.masked_fill(~valid, fill_value)
