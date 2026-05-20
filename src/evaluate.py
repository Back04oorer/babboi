from __future__ import annotations

import argparse
import json
import math

import torch
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from .dataset import MJAIIterableDataset
from .features import FEATURE_SPEC
from .model import build_policy_network
from .train import compute_action_type_weights, configure_logging, device_for_training, run_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Riichi Mahjong SL baseline")
    parser.add_argument("--index", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--years", nargs="+", type=int, required=True)
    parser.add_argument("--max_games", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--persistent_workers", dest="persistent_workers", action="store_true")
    parser.add_argument("--no_persistent_workers", dest="persistent_workers", action="store_false")
    parser.set_defaults(persistent_workers=True)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--cache_games", type=int, default=256)
    parser.add_argument("--log_every_batches", type=int, default=0)
    parser.add_argument("--log_level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    dataset = MJAIIterableDataset(
        index_root=args.index,
        data_dir=args.data_dir,
        years=args.years,
        cache_games=args.cache_games,
        shuffle=False,
        max_games=args.max_games,
    )

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.persistent_workers and args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    dataloader = DataLoader(dataset, **loader_kwargs)
    total_batches_hint = math.ceil(len(dataset.decisions) / max(args.batch_size, 1))

    device = device_for_training()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = build_policy_network(input_dim=FEATURE_SPEC.feature_dim, checkpoint=checkpoint).to(device)
    model.load_state_dict(checkpoint["model"])
    scaler = GradScaler(enabled=False)
    action_type_weights = compute_action_type_weights(dataset.decisions).to(device)

    with torch.no_grad():
        loss, metrics = run_epoch(
            model=model,
            dataloader=dataloader,
            device=device,
            optimizer=None,
            scaler=scaler,
            precision=args.precision,
            action_type_weights=action_type_weights,
            phase="eval",
            epoch=0,
            log_every_batches=args.log_every_batches,
            total_batches_hint=total_batches_hint,
        )
    print(json.dumps({"loss": loss, **metrics}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
