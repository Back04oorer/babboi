from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from .actions import ACTION_TYPES, CALL_DETAIL_TYPES, IGNORE_INDEX, apply_mask_to_logits
from .config import TrainConfig
from .dataset import MJAIIterableDataset
from .features import FEATURE_SPEC
from .model import build_policy_network
from .utils import LOGGER, configure_logging, count_parameters, ensure_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Riichi Mahjong SL baseline")
    parser.add_argument("--index", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--train_years", nargs="+", type=int, required=True)
    parser.add_argument("--val_years", nargs="+", type=int, required=True)
    parser.add_argument("--max_train_games", type=int, default=None)
    parser.add_argument("--max_val_games", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--persistent_workers", dest="persistent_workers", action="store_true")
    parser.add_argument("--no_persistent_workers", dest="persistent_workers", action="store_false")
    parser.set_defaults(persistent_workers=True)
    parser.add_argument("--log_every_batches", type=int, default=20)
    parser.add_argument("--save_every_minutes", type=float, default=30.0)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=1.0e-4)
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--cache_games", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init_checkpoint", default=None)
    parser.add_argument(
        "--outcome_rank_weights",
        nargs=4,
        type=float,
        default=None,
        metavar=("R1", "R2", "R3", "R4"),
        help="Optional per-sample weights by final rank for the training split, e.g. 1.3 1.1 0.7 0.4",
    )
    parser.add_argument("--log_level", default="INFO")
    args = parser.parse_args(argv)
    if args.resume and args.init_checkpoint:
        parser.error("--resume and --init_checkpoint are mutually exclusive")
    if args.outcome_rank_weights is not None and any(weight < 0 for weight in args.outcome_rank_weights):
        parser.error("--outcome_rank_weights values must be non-negative")
    return args


def device_for_training() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def compute_action_type_weights(decisions: pd.DataFrame) -> torch.Tensor:
    counts = decisions["label_action_type"].value_counts().to_dict()
    weights = []
    total = max(len(decisions), 1)
    for action_type in range(len(ACTION_TYPES)):
        count = counts.get(action_type, 0)
        weight = 1.0 if count == 0 else (total / count) ** 0.5
        weights.append(weight)
    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    weights_tensor = weights_tensor / weights_tensor.mean()
    return weights_tensor


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=(device.type == "cuda"))
        else:
            moved[key] = value
    return moved


def safe_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int | None = None,
    weight: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    valid_mask = None
    if ignore_index is not None:
        valid_mask = targets != ignore_index
        if not bool(valid_mask.any()):
            return logits.sum() * 0.0

    if sample_weight is None:
        if ignore_index is None:
            return F.cross_entropy(logits, targets, weight=weight)
        return F.cross_entropy(logits, targets, weight=weight, ignore_index=ignore_index)

    losses = F.cross_entropy(
        logits,
        targets,
        weight=weight,
        ignore_index=ignore_index if ignore_index is not None else -100,
        reduction="none",
    )
    sample_weight = sample_weight.to(device=logits.device, dtype=losses.dtype)
    if valid_mask is not None:
        sample_weight = sample_weight * valid_mask.to(device=logits.device, dtype=losses.dtype)
    weight_sum = sample_weight.sum()
    if float(weight_sum.detach().cpu()) <= 0.0:
        return logits.sum() * 0.0
    return (losses * sample_weight).sum() / weight_sum.clamp_min(1.0e-8)


def compute_losses(model: nn.Module, batch: dict, action_type_weights: torch.Tensor | None = None) -> tuple[dict, dict]:
    logits = model(batch)

    masked_action_logits = apply_mask_to_logits(logits["action_type"], batch["action_type_mask"])
    masked_discard_logits = apply_mask_to_logits(logits["discard"], batch["discard_mask"])
    masked_call_logits = apply_mask_to_logits(logits["call_detail"], batch["call_detail_mask"])

    sample_weight = batch.get("sample_weight")
    action_type_loss = safe_cross_entropy(
        masked_action_logits,
        batch["action_type_target"],
        weight=action_type_weights,
        sample_weight=sample_weight,
    )
    discard_loss = safe_cross_entropy(
        masked_discard_logits,
        batch["discard_target"],
        ignore_index=IGNORE_INDEX,
        sample_weight=sample_weight,
    )
    call_detail_loss = safe_cross_entropy(
        masked_call_logits,
        batch["call_detail_target"],
        ignore_index=IGNORE_INDEX,
        sample_weight=sample_weight,
    )

    losses = {
        "action_type": action_type_loss,
        "discard": discard_loss,
        "call_detail": call_detail_loss,
    }
    total_loss = action_type_loss + discard_loss + call_detail_loss
    outputs = {
        "logits": logits,
        "masked_action_logits": masked_action_logits,
        "masked_discard_logits": masked_discard_logits,
        "masked_call_logits": masked_call_logits,
        "total_loss": total_loss,
    }
    return losses, outputs


def update_metrics(metrics: dict, batch: dict, outputs: dict) -> None:
    raw_action_pred = outputs["logits"]["action_type"].argmax(dim=-1)
    action_pred = outputs["masked_action_logits"].argmax(dim=-1)
    discard_pred = outputs["masked_discard_logits"].argmax(dim=-1)

    action_target = batch["action_type_target"]
    discard_target = batch["discard_target"]

    metrics["samples"] += action_target.numel()
    metrics["action_type_correct"] += (action_pred == action_target).sum().item()
    metrics["raw_legal_action_rate_num"] += batch["action_type_mask"].gather(1, raw_action_pred.unsqueeze(1)).sum().item()
    metrics["raw_legal_action_rate_den"] += action_target.numel()

    decode_legal = batch["action_type_mask"].gather(1, action_pred.unsqueeze(1)).sum().item()
    metrics["decoded_legal_action_rate_num"] += decode_legal
    metrics["decoded_legal_action_rate_den"] += action_target.numel()

    discard_valid = discard_target != IGNORE_INDEX
    if discard_valid.any():
        metrics["discard_correct"] += (discard_pred[discard_valid] == discard_target[discard_valid]).sum().item()
        metrics["discard_total"] += discard_valid.sum().item()

    for action_index, action_name in enumerate(ACTION_TYPES):
        pred_mask = action_pred == action_index
        target_mask = action_target == action_index
        metrics[f"{action_name}_tp"] += (pred_mask & target_mask).sum().item()
        metrics[f"{action_name}_fp"] += (pred_mask & ~target_mask).sum().item()
        metrics[f"{action_name}_fn"] += (~pred_mask & target_mask).sum().item()


def summarize_metrics(metrics: dict) -> dict[str, float]:
    summary = {
        "action_type_accuracy": metrics["action_type_correct"] / max(metrics["samples"], 1),
        "discard_accuracy": metrics["discard_correct"] / max(metrics["discard_total"], 1),
        "raw_legal_action_rate": metrics["raw_legal_action_rate_num"] / max(metrics["raw_legal_action_rate_den"], 1),
        "decoded_legal_action_rate": metrics["decoded_legal_action_rate_num"] / max(
            metrics["decoded_legal_action_rate_den"], 1
        ),
    }
    for action_name in ACTION_TYPES:
        tp = metrics[f"{action_name}_tp"]
        fp = metrics[f"{action_name}_fp"]
        fn = metrics[f"{action_name}_fn"]
        summary[f"{action_name}_precision"] = tp / max(tp + fp, 1)
        summary[f"{action_name}_recall"] = tp / max(tp + fn, 1)
    return summary


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: GradScaler,
    precision: str,
    action_type_weights: torch.Tensor | None,
    *,
    phase: str,
    epoch: int,
    start_batch: int = 0,
    batch_callback=None,
    log_every_batches: int = 0,
    total_batches_hint: int | None = None,
) -> tuple[float, dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_batches = 0
    metrics = defaultdict(float)
    epoch_start = time.monotonic()

    for batch_index, batch in enumerate(dataloader):
        if batch_index < start_batch:
            continue
        batch = move_batch_to_device(batch, device)
        with autocast_context(device=device, precision=precision):
            losses, outputs = compute_losses(model, batch, action_type_weights=action_type_weights)
        loss = outputs["total_loss"]

        if training:
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        total_loss += float(loss.detach().cpu())
        total_batches += 1
        update_metrics(metrics, batch, outputs)

        processed_batch = batch_index + 1
        if training and batch_callback is not None:
            batch_callback(processed_batch)

        if log_every_batches > 0 and processed_batch % log_every_batches == 0:
            elapsed = max(time.monotonic() - epoch_start, 1e-6)
            avg_loss = total_loss / max(total_batches, 1)
            batches_per_s = total_batches / elapsed
            samples_per_s = metrics["samples"] / elapsed
            batch_total = total_batches_hint if total_batches_hint is not None else "?"
            LOGGER.info(
                "%s epoch=%s batch=%s/%s avg_loss=%.4f batch_loss=%.4f samples=%s batches_per_s=%.2f samples_per_s=%.1f elapsed=%.1fs",
                phase,
                epoch,
                processed_batch,
                batch_total,
                avg_loss,
                float(loss.detach().cpu()),
                int(metrics["samples"]),
                batches_per_s,
                samples_per_s,
                elapsed,
            )

    return total_loss / max(total_batches, 1), summarize_metrics(metrics)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    config: TrainConfig,
    *,
    batch_in_epoch: int = 0,
    epoch_complete: bool = True,
) -> None:
    model_config = model.export_config() if hasattr(model, "export_config") else None
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "batch_in_epoch": batch_in_epoch,
            "epoch_complete": epoch_complete,
            "config": config.__dict__,
            "model_config": model_config,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    config = TrainConfig(
        index_root=args.index,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        train_years=args.train_years,
        val_years=args.val_years,
        max_train_games=args.max_train_games,
        max_val_games=args.max_val_games,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=args.persistent_workers,
        log_every_batches=args.log_every_batches,
        lr=args.lr,
        weight_decay=args.weight_decay,
        precision=args.precision,
        cache_games=args.cache_games,
        save_every_minutes=args.save_every_minutes,
        seed=args.seed,
        resume=args.resume,
        init_checkpoint=args.init_checkpoint,
        outcome_rank_weights=args.outcome_rank_weights,
    )

    output_dir = ensure_dir(config.output_dir)
    (output_dir / "train_config.json").write_text(json.dumps(config.__dict__, indent=2), encoding="utf-8")

    train_dataset = MJAIIterableDataset(
        index_root=config.index_root,
        data_dir=config.data_dir,
        years=config.train_years,
        cache_games=config.cache_games,
        shuffle=True,
        seed=config.seed,
        max_games=config.max_train_games,
        outcome_rank_weights=config.outcome_rank_weights,
    )
    val_dataset = MJAIIterableDataset(
        index_root=config.index_root,
        data_dir=config.data_dir,
        years=config.val_years,
        cache_games=config.cache_games,
        shuffle=False,
        seed=config.seed,
        max_games=config.max_val_games,
    )

    loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": True,
        "persistent_workers": config.persistent_workers and config.num_workers > 0,
    }
    if config.num_workers > 0:
        loader_kwargs["prefetch_factor"] = config.prefetch_factor

    train_loader = DataLoader(train_dataset, **loader_kwargs)
    val_loader = DataLoader(val_dataset, **loader_kwargs)

    LOGGER.info(
        "Loaded train split: games=%s decisions=%s | val split: games=%s decisions=%s",
        len(train_dataset.games),
        len(train_dataset.decisions),
        len(val_dataset.games),
        len(val_dataset.decisions),
    )
    if config.outcome_rank_weights is not None:
        LOGGER.info("Using outcome rank sample weights for train split: rank1=%s rank2=%s rank3=%s rank4=%s", *config.outcome_rank_weights)

    train_total_batches_hint = math.ceil(len(train_dataset.decisions) / max(config.batch_size, 1))
    val_total_batches_hint = math.ceil(len(val_dataset.decisions) / max(config.batch_size, 1))

    resume_checkpoint = torch.load(config.resume, map_location="cpu") if config.resume else None
    init_checkpoint = torch.load(config.init_checkpoint, map_location="cpu") if config.init_checkpoint else None
    model_checkpoint = resume_checkpoint if resume_checkpoint is not None else init_checkpoint

    device = device_for_training()
    model = build_policy_network(input_dim=FEATURE_SPEC.feature_dim, checkpoint=model_checkpoint).to(device)
    LOGGER.info("Model parameters: %s", count_parameters(model))

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scaler = GradScaler(enabled=(device.type == "cuda" and config.precision == "fp16"))
    action_type_weights = compute_action_type_weights(train_dataset.decisions).to(device)

    start_epoch = 0
    resume_batch = 0
    best_val_loss = float("inf")
    if init_checkpoint is not None:
        model.load_state_dict(init_checkpoint["model"])
        LOGGER.info("Initialized model weights from %s", config.init_checkpoint)
    if resume_checkpoint is not None:
        checkpoint = resume_checkpoint
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_val_loss = float(checkpoint["best_val_loss"])
        checkpoint_epoch = int(checkpoint["epoch"])
        checkpoint_complete = bool(checkpoint.get("epoch_complete", True))
        checkpoint_batch = int(checkpoint.get("batch_in_epoch", 0))
        if checkpoint_complete:
            start_epoch = checkpoint_epoch + 1
            resume_batch = 0
        else:
            start_epoch = checkpoint_epoch
            resume_batch = checkpoint_batch
        LOGGER.info(
            "Resumed from %s at epoch=%s batch=%s epoch_complete=%s",
            config.resume,
            start_epoch,
            resume_batch,
            checkpoint_complete,
        )

    save_interval_seconds = max(config.save_every_minutes, 0.0) * 60.0
    last_periodic_save = time.monotonic()

    for epoch in range(start_epoch, config.epochs):
        train_dataset.set_epoch(epoch)

        def maybe_save_periodic(batch_in_epoch: int) -> None:
            nonlocal last_periodic_save
            if save_interval_seconds <= 0:
                return
            now = time.monotonic()
            if now - last_periodic_save < save_interval_seconds:
                return
            save_checkpoint(
                output_dir / "latest.pt",
                model,
                optimizer,
                epoch,
                best_val_loss,
                config,
                batch_in_epoch=batch_in_epoch,
                epoch_complete=False,
            )
            last_periodic_save = now
            LOGGER.info("Saved periodic checkpoint at epoch=%s batch=%s", epoch, batch_in_epoch)

        train_loss, train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            precision=config.precision,
            action_type_weights=action_type_weights,
            phase="train",
            epoch=epoch,
            start_batch=resume_batch if epoch == start_epoch else 0,
            batch_callback=maybe_save_periodic,
            log_every_batches=config.log_every_batches,
            total_batches_hint=train_total_batches_hint,
        )
        with torch.no_grad():
            val_loss, val_metrics = run_epoch(
                model=model,
                dataloader=val_loader,
                device=device,
                optimizer=None,
                scaler=scaler,
                precision=config.precision,
                action_type_weights=action_type_weights,
                phase="val",
                epoch=epoch,
                log_every_batches=config.log_every_batches,
                total_batches_hint=val_total_batches_hint,
            )

        LOGGER.info("Epoch %s train_loss=%.4f val_loss=%.4f", epoch, train_loss, val_loss)
        LOGGER.info("Train metrics: %s", json.dumps(train_metrics, sort_keys=True))
        LOGGER.info("Val metrics: %s", json.dumps(val_metrics, sort_keys=True))

        latest_path = output_dir / "latest.pt"
        save_checkpoint(
            latest_path,
            model,
            optimizer,
            epoch,
            best_val_loss,
            config,
            batch_in_epoch=0,
            epoch_complete=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                output_dir / "best.pt",
                model,
                optimizer,
                epoch,
                best_val_loss,
                config,
                batch_in_epoch=0,
                epoch_complete=True,
            )
        last_periodic_save = time.monotonic()
        resume_batch = 0


if __name__ == "__main__":
    main()
