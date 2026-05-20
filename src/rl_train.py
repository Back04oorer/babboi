from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import torch
from riichienv import RiichiEnv
from riichienv.game_mode import GameType

from .features import FEATURE_SPEC, encode_model_inputs
from .model import build_policy_network
from .selfplay import (
    GREEDY_AGENT_ID,
    MORTAL_AGENT_ID,
    RANDOM_AGENT_ID,
    ActionSignature,
    SelfPlayService,
    _action_signature,
)
from .state import VisibleState
from .utils import LOGGER, configure_logging, count_parameters, ensure_dir

CURRENT_POLICY_ID = "current"
GAME_MODE_BY_NAME = {
    "ikkyoku": GameType.YON_IKKYOKU,
    "tonpu": GameType.YON_TONPUSEN,
    "hanchan": GameType.YON_HANCHAN,
}
AGENT_ALIASES = {
    "current": CURRENT_POLICY_ID,
    "self": CURRENT_POLICY_ID,
    "random": RANDOM_AGENT_ID,
    "greedy": GREEDY_AGENT_ID,
    "mortal": MORTAL_AGENT_ID,
}
RANK_REWARDS = {1: 1.0, 2: 0.3, 3: -0.3, 4: -1.0}


@dataclass
class Transition:
    model_inputs: dict[str, np.ndarray]
    signatures: list[ActionSignature]
    chosen_index: int
    player_id: int
    reward: float = 0.0


@dataclass
class RolloutResult:
    transitions: list[Transition]
    scores: list[int]
    ranks: list[int]
    steps: int
    events: int
    visible_state_failures: list[int]
    unsupported_actions: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL fine-tune a Mahjong policy with terminal-reward self-play")
    parser.add_argument("--init_checkpoint", required=True, help="BC checkpoint to initialize from")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--players", nargs=4, default=None, help="Four seat specs; use 'current' for trainable policy")
    parser.add_argument(
        "--opponent_pool",
        nargs="+",
        default=["random"],
        help="Opponent specs sampled when --players is omitted",
    )
    parser.add_argument("--train_seats", nargs="+", type=int, default=[0], help="Seats controlled by current policy")
    parser.add_argument("--rotate_train_seat", action="store_true", help="Rotate one current-policy seat across matches")
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--rollout_matches", type=int, default=8)
    parser.add_argument(
        "--log_every_rollout_matches",
        type=int,
        default=1,
        help="Log every N rollout matches while collecting experience; use 0 to disable per-match logs",
    )
    parser.add_argument(
        "--log_every_rollout_steps",
        type=int,
        default=200,
        help="Log in-match rollout progress every N env steps; use 0 to disable step heartbeats",
    )
    parser.add_argument("--policy_epochs", type=int, default=1)
    parser.add_argument("--minibatch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.0e-5)
    parser.add_argument("--weight_decay", type=float, default=1.0e-5)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument(
        "--bc_anchor_coef",
        type=float,
        default=0.0,
        help="KL regularization weight that keeps the policy near the init checkpoint; use 0 to disable",
    )
    parser.add_argument("--score_reward_weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--game_mode", choices=sorted(GAME_MODE_BY_NAME.keys()), default="hanchan")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--save_every_updates", type=int, default=10)
    parser.add_argument(
        "--rank_curve_every_matches",
        type=int,
        default=40,
        help="Overwrite the rank curve SVG every N rollout matches; use 0 to disable",
    )
    parser.add_argument(
        "--rank_curve_path",
        default=None,
        help="Optional rank curve SVG path; defaults to <output_dir>/rank_curve.svg",
    )
    parser.add_argument("--log_level", default="INFO")
    return parser.parse_args()


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def normalize_agent_spec(spec: str) -> str:
    return AGENT_ALIASES.get(spec, spec)


def validate_agent_specs(service: SelfPlayService, specs: list[str]) -> list[str]:
    valid_options = {option["value"] for option in service.checkpoint_options()}
    normalized = [normalize_agent_spec(spec) for spec in specs]
    for spec in normalized:
        if spec == CURRENT_POLICY_ID:
            continue
        if spec not in valid_options:
            raise ValueError(f"Unsupported agent spec: {spec}")
    return normalized


def build_match_specs(args: argparse.Namespace, service: SelfPlayService, rng: random.Random, match_index: int) -> list[str]:
    if args.players is not None:
        return validate_agent_specs(service, list(args.players))

    opponent_pool = validate_agent_specs(service, list(args.opponent_pool))
    specs = [rng.choice(opponent_pool) for _ in range(4)]
    if args.rotate_train_seat:
        train_seats = [match_index % 4]
    else:
        train_seats = args.train_seats
    for seat in train_seats:
        if seat < 0 or seat >= 4:
            raise ValueError(f"train seat must be between 0 and 3, got {seat}")
        specs[seat] = CURRENT_POLICY_ID
    return specs


def model_inputs_to_tensors(model_inputs: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for key, value in model_inputs.items():
        tensor = torch.from_numpy(value).unsqueeze(0).to(device)
        if key == "features":
            tensor = tensor.float()
        tensors[key] = tensor
    return tensors


def action_scores_from_logits(logits: dict[str, torch.Tensor], signatures: list[ActionSignature]) -> torch.Tensor:
    action_logits = logits["action_type"][0]
    discard_logits = logits["discard"][0]
    call_logits = logits["call_detail"][0]
    scores = []
    for signature in signatures:
        score = action_logits[signature.action_type]
        if signature.discard_tile is not None:
            score = score + discard_logits[signature.discard_tile]
        if signature.call_detail is not None:
            score = score + call_logits[signature.call_detail]
        scores.append(score)
    return torch.stack(scores)


def legal_action_signatures(legal_actions) -> tuple[list[Any], list[ActionSignature]]:
    supported_actions = []
    signatures = []
    for action in legal_actions:
        signature = _action_signature(action)
        if signature is None:
            continue
        supported_actions.append(action)
        signatures.append(signature)
    return supported_actions, signatures


def sample_current_action(
    *,
    model: torch.nn.Module,
    obs,
    visible_state: VisibleState,
    device: torch.device,
    temperature: float,
) -> tuple[Any, Transition | None]:
    legal_actions = list(obs.legal_actions())
    supported_actions, signatures = legal_action_signatures(legal_actions)
    if not supported_actions:
        return random.choice(legal_actions), None

    model_inputs = encode_model_inputs(visible_state)
    tensors = model_inputs_to_tensors(model_inputs, device)
    with torch.no_grad():
        logits = model(tensors)
        scores = action_scores_from_logits(logits, signatures) / max(temperature, 1.0e-6)
        distribution = torch.distributions.Categorical(logits=scores)
        chosen_index = int(distribution.sample().item())

    transition = Transition(
        model_inputs={key: value.copy() for key, value in model_inputs.items()},
        signatures=signatures,
        chosen_index=chosen_index,
        player_id=int(getattr(obs, "player_id", -1)),
    )
    if transition.player_id < 0:
        # riichienv observations are normally keyed by player id; keep a fallback for
        # unusual versions where obs does not expose player_id.
        transition.player_id = -1
    return supported_actions[chosen_index], transition


def terminal_rewards(scores: list[int], ranks: list[int], score_reward_weight: float) -> list[float]:
    rewards = []
    for score, rank in zip(scores, ranks, strict=True):
        rank_reward = RANK_REWARDS[int(rank)]
        score_reward = (int(score) - 25000) / 10000.0
        rewards.append(float(rank_reward + score_reward_weight * score_reward))
    return rewards


def run_rollout_match(
    *,
    service: SelfPlayService,
    model: torch.nn.Module,
    player_specs: list[str],
    seed: int,
    game_mode: GameType,
    device: torch.device,
    temperature: float,
    score_reward_weight: float,
    log_every_steps: int = 0,
    progress_label: str = "",
) -> RolloutResult:
    agents = []
    for seat, spec in enumerate(player_specs):
        if spec == CURRENT_POLICY_ID:
            agents.append(None)
        else:
            agents.append(service._create_agent(spec, seat_index=seat, seed=seed))

    transitions: list[Transition] = []
    unsupported_actions = 0
    try:
        env = RiichiEnv(game_mode=game_mode, seed=seed)
        obs_map = env.reset(seed=seed)
        visible_states: list[VisibleState | None] = [VisibleState(player_id=i) for i in range(4)]
        visible_state_failures = [0, 0, 0, 0]
        processed_log_len = 0
        agent_log_offsets = [0, 0, 0, 0]
        steps = 0
        processed_log_len = service._apply_new_events(
            env.mjai_log,
            processed_log_len,
            visible_states,
            visible_state_failures,
        )

        while not env.done():
            actions = {}
            for player_id, obs in obs_map.items():
                if player_specs[player_id] == CURRENT_POLICY_ID:
                    visible_state = visible_states[player_id]
                    if visible_state is None:
                        legal_actions = list(obs.legal_actions())
                        actions[player_id] = random.choice(legal_actions)
                        unsupported_actions += 1
                        continue
                    action, transition = sample_current_action(
                        model=model,
                        obs=obs,
                        visible_state=visible_state,
                        device=device,
                        temperature=temperature,
                    )
                    if transition is not None:
                        transition.player_id = player_id
                        transitions.append(transition)
                    else:
                        unsupported_actions += 1
                    actions[player_id] = action
                else:
                    visible_state = visible_states[player_id]
                    mjai_events = service._masked_events_for_player(
                        env.mjai_log,
                        player_id,
                        agent_log_offsets[player_id],
                    )
                    agent_log_offsets[player_id] = len(env.mjai_log)
                    action, _ = agents[player_id].choose_action(obs, visible_state, mjai_events=mjai_events)
                    actions[player_id] = action

            obs_map = env.step(actions) or {}
            processed_log_len = service._apply_new_events(
                env.mjai_log,
                processed_log_len,
                visible_states,
                visible_state_failures,
            )
            steps += 1
            if log_every_steps > 0 and steps % log_every_steps == 0:
                LOGGER.info(
                    "Rollout match progress: %s steps=%s events=%s transitions=%s "
                    "visible_state_failures=%s unsupported_current_actions=%s",
                    progress_label,
                    steps,
                    len(env.mjai_log),
                    len(transitions),
                    visible_state_failures,
                    unsupported_actions,
                )

        scores = list(env.scores())
        ranks = list(env.ranks())
        rewards = terminal_rewards(scores, ranks, score_reward_weight=score_reward_weight)
        for transition in transitions:
            transition.reward = rewards[transition.player_id]
        return RolloutResult(
            transitions=transitions,
            scores=scores,
            ranks=ranks,
            steps=steps,
            events=len(env.mjai_log),
            visible_state_failures=visible_state_failures,
            unsupported_actions=unsupported_actions,
        )
    finally:
        for agent in agents:
            close_method = getattr(agent, "close", None)
            if callable(close_method):
                close_method()


def kl_to_anchor_loss(policy_scores: torch.Tensor, anchor_scores: torch.Tensor) -> torch.Tensor:
    policy_log_probs = torch.log_softmax(policy_scores, dim=0)
    anchor_log_probs = torch.log_softmax(anchor_scores.detach(), dim=0)
    anchor_probs = anchor_log_probs.exp()
    return torch.sum(anchor_probs * (anchor_log_probs - policy_log_probs))


def optimize_policy(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    transitions: list[Transition],
    device: torch.device,
    entropy_coef: float,
    anchor_model: torch.nn.Module | None,
    bc_anchor_coef: float,
    max_grad_norm: float,
    minibatch_size: int,
    policy_epochs: int,
    rng: random.Random,
) -> dict[str, float]:
    if not transitions:
        return {
            "loss": 0.0,
            "policy_loss": 0.0,
            "entropy": 0.0,
            "bc_anchor_loss": 0.0,
            "reward_mean": 0.0,
            "reward_std": 0.0,
        }

    rewards = torch.tensor([transition.reward for transition in transitions], dtype=torch.float32)
    reward_mean = float(rewards.mean().item())
    reward_std = float(rewards.std(unbiased=False).item())
    advantages = rewards - rewards.mean()
    if reward_std > 1.0e-6:
        advantages = advantages / (reward_std + 1.0e-8)

    indexed = list(enumerate(transitions))
    total_loss = 0.0
    total_policy_loss = 0.0
    total_entropy = 0.0
    total_anchor_loss = 0.0
    total_batches = 0

    model.train()
    for _ in range(policy_epochs):
        rng.shuffle(indexed)
        for start in range(0, len(indexed), max(1, minibatch_size)):
            chunk = indexed[start : start + max(1, minibatch_size)]
            losses = []
            entropies = []
            anchor_losses = []
            for transition_index, transition in chunk:
                tensors = model_inputs_to_tensors(transition.model_inputs, device)
                logits = model(tensors)
                scores = action_scores_from_logits(logits, transition.signatures)
                distribution = torch.distributions.Categorical(logits=scores)
                chosen = torch.tensor(transition.chosen_index, device=device)
                log_prob = distribution.log_prob(chosen)
                advantage = advantages[transition_index].to(device)
                losses.append(-log_prob * advantage)
                entropies.append(distribution.entropy())
                if anchor_model is not None and bc_anchor_coef > 0:
                    with torch.no_grad():
                        anchor_logits = anchor_model(tensors)
                        anchor_scores = action_scores_from_logits(anchor_logits, transition.signatures)
                    anchor_losses.append(kl_to_anchor_loss(scores, anchor_scores))

            policy_loss = torch.stack(losses).mean()
            entropy = torch.stack(entropies).mean()
            anchor_loss = (
                torch.stack(anchor_losses).mean()
                if anchor_losses
                else torch.zeros((), device=device)
            )
            loss = policy_loss - entropy_coef * entropy + bc_anchor_coef * anchor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            total_policy_loss += float(policy_loss.detach().cpu())
            total_entropy += float(entropy.detach().cpu())
            total_anchor_loss += float(anchor_loss.detach().cpu())
            total_batches += 1

    return {
        "loss": total_loss / max(total_batches, 1),
        "policy_loss": total_policy_loss / max(total_batches, 1),
        "entropy": total_entropy / max(total_batches, 1),
        "bc_anchor_loss": total_anchor_loss / max(total_batches, 1),
        "reward_mean": reward_mean,
        "reward_std": reward_std,
    }


def save_rl_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    update: int,
    init_checkpoint: str,
    args: argparse.Namespace,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update": update,
            "init_checkpoint": init_checkpoint,
            "rl_config": vars(args),
            "model_config": model.export_config() if hasattr(model, "export_config") else None,
        },
        path,
    )



def rate(count: int, total: int) -> float:
    return float(count / total) if total > 0 else 0.0


def rank_histogram_dict(histogram: list[int]) -> dict[str, int]:
    return {str(rank): int(histogram[rank - 1]) for rank in range(1, 5)}


def load_rank_curve_history(log_path: Path) -> list[dict[str, float]]:
    if not log_path.exists():
        return []
    rows: list[dict[str, float]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "current_avg_rank" not in record or "current_player_matches" not in record:
            continue
        current_matches = int(record["current_player_matches"])
        if current_matches <= 0:
            continue
        rows.append(
            {
                "update": int(record["update"]),
                "cumulative_matches": int(record.get("cumulative_matches", len(rows) + 1)),
                "current_player_matches": current_matches,
                "current_avg_rank": float(record["current_avg_rank"]),
            }
        )
    return rows


def rolling_avg_ranks(rows: list[dict[str, float]], window_matches: int) -> list[float]:
    rolling: list[float] = []
    window_matches = max(1, int(window_matches))
    for end_index in range(len(rows)):
        total_matches = 0
        weighted_rank = 0.0
        for row in reversed(rows[: end_index + 1]):
            matches = max(1, int(row["current_player_matches"]))
            weighted_rank += float(row["current_avg_rank"]) * matches
            total_matches += matches
            if total_matches >= window_matches:
                break
        rolling.append(weighted_rank / max(total_matches, 1))
    return rolling


def write_rank_curve_svg(path: Path, rows: list[dict[str, float]], rolling_window_matches: int) -> None:
    rows = [row for row in rows if int(row.get("current_player_matches", 0)) > 0]
    if not rows:
        return

    width = 960
    height = 540
    left = 78
    right = 34
    top = 72
    bottom = 78
    plot_width = width - left - right
    plot_height = height - top - bottom

    xs = [float(row["cumulative_matches"]) for row in rows]
    per_update = [float(row["current_avg_rank"]) for row in rows]
    rolling = rolling_avg_ranks(rows, window_matches=rolling_window_matches)
    x_min = min(xs)
    x_max = max(xs)
    if x_min == x_max:
        x_min -= 1.0
        x_max += 1.0

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def sy(rank: float) -> float:
        bounded = min(4.0, max(1.0, rank))
        return top + (bounded - 1.0) / 3.0 * plot_height

    def points(values: list[float]) -> str:
        return " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, values, strict=True))

    x_ticks = [x_min, (x_min + x_max) / 2.0, x_max]
    y_ticks = [1, 2, 3, 4]
    latest = rows[-1]
    latest_rank = float(latest["current_avg_rank"])
    latest_update = int(latest["update"])
    latest_match = int(latest["cumulative_matches"])
    latest_rolling = rolling[-1]

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="78" y="34" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#1f2937">RL current-policy rank curve</text>',
        f'<text x="78" y="58" font-family="Arial, sans-serif" font-size="13" fill="#4b5563">Latest update {latest_update}, match {latest_match}, avg rank {latest_rank:.3f}, rolling rank {latest_rolling:.3f}. Lower is better.</text>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="#f9fafb" stroke="#d1d5db"/>',
    ]

    for rank in y_ticks:
        y = sy(float(rank))
        svg_parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        svg_parts.append(f'<text x="{left - 16}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">{rank}</text>')
    for tick in x_ticks:
        x = sx(tick)
        label = int(round(tick))
        svg_parts.append(f'<line x1="{x:.1f}" y1="{top + plot_height}" x2="{x:.1f}" y2="{top + plot_height + 6}" stroke="#9ca3af"/>')
        svg_parts.append(f'<text x="{x:.1f}" y="{top + plot_height + 24}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">{label}</text>')

    svg_parts.extend(
        [
            f'<text x="{left + plot_width / 2:.1f}" y="{height - 22}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#374151">rollout matches</text>',
            f'<text x="24" y="{top + plot_height / 2:.1f}" transform="rotate(-90 24 {top + plot_height / 2:.1f})" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#374151">average rank</text>',
            f'<polyline points="{points(per_update)}" fill="none" stroke="#9ca3af" stroke-width="2" opacity="0.7"/>',
            f'<polyline points="{points(rolling)}" fill="none" stroke="#2563eb" stroke-width="3"/>',
        ]
    )
    for x, y in zip(xs, per_update, strict=True):
        svg_parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="#6b7280" opacity="0.75"/>')
    svg_parts.extend(
        [
            f'<rect x="{left + 18}" y="{top + 14}" width="270" height="50" fill="#ffffff" stroke="#d1d5db"/>',
            f'<line x1="{left + 34}" y1="{top + 32}" x2="{left + 78}" y2="{top + 32}" stroke="#2563eb" stroke-width="3"/>',
            f'<text x="{left + 88}" y="{top + 36}" font-family="Arial, sans-serif" font-size="12" fill="#374151">rolling ~{int(rolling_window_matches)} matches</text>',
            f'<line x1="{left + 34}" y1="{top + 52}" x2="{left + 78}" y2="{top + 52}" stroke="#9ca3af" stroke-width="2"/>',
            f'<text x="{left + 88}" y="{top + 56}" font-family="Arial, sans-serif" font-size="12" fill="#374151">per update</text>',
            f'<text x="{width - 34}" y="{height - 16}" text-anchor="end" font-family="Arial, sans-serif" font-size="11" fill="#6b7280">{escape(str(path))}</text>',
            '</svg>',
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(svg_parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_dir = ensure_dir(args.output_dir)
    (output_dir / "rl_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    log_path = output_dir / "train_log.jsonl"
    rank_curve_path = Path(args.rank_curve_path) if args.rank_curve_path is not None else output_dir / "rank_curve.svg"
    rank_curve_history = load_rank_curve_history(log_path)
    next_rank_curve_match_at = args.rank_curve_every_matches if args.rank_curve_every_matches > 0 else None
    if next_rank_curve_match_at is not None and rank_curve_history:
        latest_plotted_match = int(rank_curve_history[-1]["cumulative_matches"])
        while next_rank_curve_match_at <= latest_plotted_match:
            next_rank_curve_match_at += args.rank_curve_every_matches

    device = resolve_device(args.device)
    repo_root = Path.cwd()
    service = SelfPlayService(repo_root=repo_root, device=device)
    checkpoint = torch.load(args.init_checkpoint, map_location="cpu")
    model = build_policy_network(input_dim=FEATURE_SPEC.feature_dim, checkpoint=checkpoint).to(device)
    model.load_state_dict(checkpoint["model"])
    model.train()
    anchor_model = None
    if args.bc_anchor_coef > 0:
        anchor_model = build_policy_network(input_dim=FEATURE_SPEC.feature_dim, checkpoint=checkpoint).to(device)
        anchor_model.load_state_dict(checkpoint["model"])
        anchor_model.eval()
        for parameter in anchor_model.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    LOGGER.info("Initialized RL policy from %s", args.init_checkpoint)
    LOGGER.info("Model parameters: %s", count_parameters(model))
    LOGGER.info("Device: %s", device)
    LOGGER.info(
        "RL config: updates=%s rollout_matches=%s game_mode=%s players=%s opponent_pool=%s "
        "train_seats=%s rotate_train_seat=%s lr=%s entropy_coef=%s bc_anchor_coef=%s "
        "temperature=%s output_dir=%s rank_curve_every_matches=%s rank_curve_path=%s",
        args.updates,
        args.rollout_matches,
        args.game_mode,
        args.players,
        args.opponent_pool,
        args.train_seats,
        args.rotate_train_seat,
        args.lr,
        args.entropy_coef,
        args.bc_anchor_coef,
        args.temperature,
        output_dir,
        args.rank_curve_every_matches,
        rank_curve_path,
    )

    game_mode = GAME_MODE_BY_NAME[args.game_mode]
    global_match_index = 0
    started_at = time.monotonic()

    for update in range(1, args.updates + 1):
        transitions: list[Transition] = []
        score_totals = [0.0, 0.0, 0.0, 0.0]
        rank_totals = [0.0, 0.0, 0.0, 0.0]
        current_score_total = 0.0
        current_rank_total = 0.0
        current_rank_histogram = [0, 0, 0, 0]
        current_player_matches = 0
        total_steps = 0
        total_events = 0
        visible_failures = [0, 0, 0, 0]
        unsupported_actions = 0
        player_specs_seen: list[list[str]] = []

        LOGGER.info(
            "Starting RL update %s/%s: collecting %s rollout match(es)",
            update,
            args.updates,
            args.rollout_matches,
        )
        model.eval()
        for rollout_index in range(args.rollout_matches):
            player_specs = build_match_specs(args, service, rng, global_match_index)
            player_specs_seen.append(player_specs)
            seed = args.seed + global_match_index
            match_id = global_match_index
            should_log_rollout = args.log_every_rollout_matches > 0 and (
                rollout_index == 0
                or rollout_index + 1 == args.rollout_matches
                or (rollout_index + 1) % args.log_every_rollout_matches == 0
            )
            if should_log_rollout:
                LOGGER.info(
                    "Rollout match start: update=%s/%s match=%s/%s global_match=%s seed=%s player_specs=%s",
                    update,
                    args.updates,
                    rollout_index + 1,
                    args.rollout_matches,
                    match_id,
                    seed,
                    player_specs,
                )
            rollout_started_at = time.monotonic()
            try:
                result = run_rollout_match(
                    service=service,
                    model=model,
                    player_specs=player_specs,
                    seed=seed,
                    game_mode=game_mode,
                    device=device,
                    temperature=args.temperature,
                    score_reward_weight=args.score_reward_weight,
                    log_every_steps=args.log_every_rollout_steps,
                    progress_label=(
                        f"update={update}/{args.updates} match={rollout_index + 1}/{args.rollout_matches} "
                        f"global_match={match_id}"
                    ),
                )
            except Exception:
                LOGGER.exception(
                    "Rollout match failed: update=%s/%s match=%s/%s global_match=%s seed=%s player_specs=%s",
                    update,
                    args.updates,
                    rollout_index + 1,
                    args.rollout_matches,
                    match_id,
                    seed,
                    player_specs,
                )
                raise
            transitions.extend(result.transitions)
            total_steps += result.steps
            total_events += result.events
            unsupported_actions += result.unsupported_actions
            for seat in range(4):
                score_totals[seat] += float(result.scores[seat])
                rank_totals[seat] += float(result.ranks[seat])
                visible_failures[seat] += int(result.visible_state_failures[seat])
                if player_specs[seat] == CURRENT_POLICY_ID:
                    rank = int(result.ranks[seat])
                    current_score_total += float(result.scores[seat])
                    current_rank_total += float(rank)
                    if 1 <= rank <= 4:
                        current_rank_histogram[rank - 1] += 1
                    current_player_matches += 1
            global_match_index += 1
            if should_log_rollout:
                LOGGER.info(
                    "Rollout match done: update=%s/%s match=%s/%s global_match=%s elapsed_sec=%.2f "
                    "steps=%s events=%s transitions=%s scores=%s ranks=%s visible_state_failures=%s "
                    "unsupported_current_actions=%s",
                    update,
                    args.updates,
                    rollout_index + 1,
                    args.rollout_matches,
                    match_id,
                    time.monotonic() - rollout_started_at,
                    result.steps,
                    result.events,
                    len(result.transitions),
                    result.scores,
                    result.ranks,
                    result.visible_state_failures,
                    result.unsupported_actions,
                )

        LOGGER.info(
            "Optimizing RL update %s/%s: transitions=%s avg_steps_per_match=%.2f unsupported_current_actions=%s",
            update,
            args.updates,
            len(transitions),
            total_steps / max(args.rollout_matches, 1),
            unsupported_actions,
        )
        metrics = optimize_policy(
            model=model,
            optimizer=optimizer,
            transitions=transitions,
            device=device,
            entropy_coef=args.entropy_coef,
            anchor_model=anchor_model,
            bc_anchor_coef=args.bc_anchor_coef,
            max_grad_norm=args.max_grad_norm,
            minibatch_size=args.minibatch_size,
            policy_epochs=args.policy_epochs,
            rng=rng,
        )
        elapsed = time.monotonic() - started_at
        current_avg_score = current_score_total / max(current_player_matches, 1)
        current_avg_rank = current_rank_total / max(current_player_matches, 1)
        summary = {
            "update": update,
            "matches": args.rollout_matches,
            "cumulative_matches": global_match_index,
            "transitions": len(transitions),
            "avg_scores_by_seat": [value / max(args.rollout_matches, 1) for value in score_totals],
            "avg_ranks_by_seat": [value / max(args.rollout_matches, 1) for value in rank_totals],
            "current_player_matches": current_player_matches,
            "current_avg_score": current_avg_score,
            "current_avg_rank": current_avg_rank,
            "current_rank_histogram": rank_histogram_dict(current_rank_histogram),
            "current_top1_rate": rate(current_rank_histogram[0], current_player_matches),
            "current_top2_rate": rate(current_rank_histogram[0] + current_rank_histogram[1], current_player_matches),
            "current_last_rate": rate(current_rank_histogram[3], current_player_matches),
            "avg_steps_per_match": total_steps / max(args.rollout_matches, 1),
            "avg_events_per_match": total_events / max(args.rollout_matches, 1),
            "visible_state_failures": visible_failures,
            "unsupported_current_actions": unsupported_actions,
            "elapsed_sec": elapsed,
            "player_specs_sample": player_specs_seen[:4],
            **metrics,
        }
        LOGGER.info("RL update: %s", json.dumps(summary, sort_keys=True))
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, sort_keys=True) + "\n")

        if current_player_matches > 0:
            rank_curve_history.append(
                {
                    "update": update,
                    "cumulative_matches": global_match_index,
                    "current_player_matches": current_player_matches,
                    "current_avg_rank": current_avg_rank,
                }
            )
        should_write_rank_curve = (
            args.rank_curve_every_matches > 0
            and bool(rank_curve_history)
            and (
                update == args.updates
                or (next_rank_curve_match_at is not None and global_match_index >= next_rank_curve_match_at)
            )
        )
        if should_write_rank_curve:
            write_rank_curve_svg(
                rank_curve_path,
                rank_curve_history,
                rolling_window_matches=args.rank_curve_every_matches,
            )
            LOGGER.info("Wrote rank curve: %s", rank_curve_path)
            while next_rank_curve_match_at is not None and next_rank_curve_match_at <= global_match_index:
                next_rank_curve_match_at += args.rank_curve_every_matches

        save_rl_checkpoint(
            output_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            update=update,
            init_checkpoint=args.init_checkpoint,
            args=args,
        )
        if args.save_every_updates > 0 and update % args.save_every_updates == 0:
            save_rl_checkpoint(
                output_dir / f"update_{update:06d}.pt",
                model=model,
                optimizer=optimizer,
                update=update,
                init_checkpoint=args.init_checkpoint,
                args=args,
            )


if __name__ == "__main__":
    main()
