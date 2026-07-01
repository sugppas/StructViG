"""Training script for StructViG.

The script is written for a standard ImageFolder dataset:

    DATA_ROOT/
    ├── train/
    ├── val/
    └── test/

Example:
    python train.py \
        --data-path /path/to/soil_dataset \
        --model structvig_ti_224_gelu \
        --num-classes 16 \
        --batch-size 32 \
        --epochs 100 \
        --output-dir ./outputs/structvig_ti
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from timm.models import create_model

import structvig  # noqa: F401  # register StructViG models in timm


class AverageMeter:
    """Track the current value and running average of a scalar metric."""

    def __init__(self, name: str, fmt: str = ":.4f") -> None:
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __str__(self) -> str:
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(name=self.name, val=self.val, avg=self.avg)


class ProgressMeter:
    """Print a compact training or evaluation progress line."""

    def __init__(self, num_batches: int, meters: Iterable[AverageMeter], prefix: str = "") -> None:
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = list(meters)
        self.prefix = prefix

    def display(self, batch: int) -> None:
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print("\t".join(entries))

    @staticmethod
    def _get_batch_fmtstr(num_batches: int) -> str:
        num_digits = len(str(num_batches // 1))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("StructViG training and evaluation", add_help=True)

    # Dataset settings
    parser.add_argument("--data-path", default="./data/soil", type=str, help="Dataset root containing train/val/test folders.")
    parser.add_argument("--train-split", default="train", type=str, help="Training split folder name.")
    parser.add_argument("--val-split", default="val", type=str, help="Validation split folder name.")
    parser.add_argument("--test-split", default="test", type=str, help="Test split folder name.")
    parser.add_argument("--num-classes", default=16, type=int, help="Number of target classes.")
    parser.add_argument("--img-size", default=224, type=int, help="Input image size.")
    parser.add_argument("--workers", default=4, type=int, help="Number of data loading workers.")

    # Model settings
    parser.add_argument("--model", default="structvig_ti_224_gelu", type=str, help="StructViG model name.")
    parser.add_argument("--k", default=7, type=int, help="Neighbour number used by GFSA.")
    parser.add_argument("--gfsa-groups", default=3, type=int, help="Number of graded field strength groups.")
    parser.add_argument("--lambda-dis", default=0.5, type=float, help="Direction modulation coefficient lambda_dis used by GFSA.")
    parser.add_argument("--drop-path", default=0.0, type=float, help="Stochastic depth rate.")
    parser.add_argument("--dropout", default=0.0, type=float, help="Classifier dropout rate.")

    # Optimization settings
    parser.add_argument("--epochs", default=100, type=int, help="Number of total training epochs.")
    parser.add_argument("--batch-size", default=32, type=int, help="Mini-batch size per process.")
    parser.add_argument("--lr", default=0.01, type=float, help="Initial learning rate.")
    parser.add_argument("--min-lr", default=1e-6, type=float, help="Minimum learning rate for cosine schedule.")
    parser.add_argument("--momentum", default=0.9, type=float, help="SGD momentum.")
    parser.add_argument("--weight-decay", default=1e-4, type=float, help="Weight decay.")
    parser.add_argument("--label-smoothing", default=0.0, type=float, help="Label smoothing factor.")
    parser.add_argument("--warmup-epochs", default=0, type=int, help="Number of warmup epochs.")
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision training.")
    parser.add_argument("--clip-grad", default=0.0, type=float, help="Clip gradient norm. 0 disables clipping.")

    # Runtime settings
    parser.add_argument("--device", default="cuda", type=str, help="Training device.")
    parser.add_argument("--seed", default=42, type=int, help="Random seed.")
    parser.add_argument("--output-dir", default="./outputs/structvig_ti", type=str, help="Directory for checkpoints and logs.")
    parser.add_argument("--resume", default="", type=str, help="Resume checkpoint path.")
    parser.add_argument("--checkpoint", default="", type=str, help="Checkpoint used by --eval-only.")
    parser.add_argument("--eval-only", action="store_true", help="Run evaluation only.")
    parser.add_argument("--eval-split", default="test", choices=["val", "test"], help="Split used by --eval-only.")
    parser.add_argument("--save-freq", default=1, type=int, help="Checkpoint saving frequency in epochs.")
    parser.add_argument("--print-freq", default=50, type=int, help="Print frequency in iterations.")

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(device_name: str) -> torch.device:
    if device_name == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available. Use CPU instead.")
        return torch.device("cpu")
    return torch.device(device_name)


def build_transform(is_train: bool, img_size: int) -> transforms.Compose:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def build_dataset(data_path: str, split: str, img_size: int, is_train: bool) -> datasets.ImageFolder:
    split_path = Path(data_path) / split
    if not split_path.exists():
        raise FileNotFoundError(f"Dataset split not found: {split_path}")
    return datasets.ImageFolder(split_path, transform=build_transform(is_train, img_size))


def build_loader(dataset: datasets.ImageFolder, batch_size: int, workers: int, is_train: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=workers,
        pin_memory=True,
        drop_last=is_train,
    )


def build_model(args: argparse.Namespace) -> nn.Module:
    return create_model(
        args.model,
        pretrained=False,
        num_classes=args.num_classes,
        k=args.k,
        gfsa_groups=args.gfsa_groups,
        lambda_dis=args.lambda_dis,
        drop_path_rate=args.drop_path,
        dropout=args.dropout,
    )


def build_optimizer(args: argparse.Namespace, model: nn.Module) -> torch.optim.Optimizer:
    trainable_weights = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.SGD(
        trainable_weights,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )


def adjust_learning_rate(optimizer: torch.optim.Optimizer, epoch: int, args: argparse.Namespace) -> float:
    """Warmup + cosine schedule at epoch level."""
    if args.warmup_epochs > 0 and epoch <= args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs
    else:
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        lr = args.min_lr + (args.lr - args.min_lr) * cosine

    for group in optimizer.param_groups:
        group["lr"] = lr
    return float(lr)


def top1_accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    pred = output.argmax(dim=1)
    return float((pred == target).float().mean().item() * 100.0)


def mean_class_accuracy(output: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    pred = output.argmax(dim=1)
    acc_sum = 0.0
    valid_cls = 0
    for cls_id in range(num_classes):
        cls_mask = target == cls_id
        if cls_mask.any():
            cls_acc = (pred[cls_mask] == target[cls_mask]).float().mean().item()
            acc_sum += cls_acc
            valid_cls += 1
    return float(100.0 * acc_sum / max(valid_cls, 1))


def save_json(path: Path, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv_header(csv_path: Path) -> None:
    if csv_path.exists():
        return
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "lr",
                "train_loss",
                "train_top1",
                "val_loss",
                "val_top1",
                "val_macc",
                "best_val_top1",
            ]
        )


def append_csv(csv_path: Path, row: Iterable) -> None:
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[GradScaler],
    epoch: int,
    best_top1: float,
    args: argparse.Namespace,
) -> None:
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_top1": best_top1,
        "args": vars(args),
    }
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    torch.save(state, checkpoint_path)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[GradScaler] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[int, float]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_state = checkpoint.get("model", checkpoint)
    model.load_state_dict(model_state, strict=True)

    start_epoch = 0
    best_top1 = 0.0
    if "epoch" in checkpoint:
        start_epoch = int(checkpoint["epoch"])
    if "best_top1" in checkpoint:
        best_top1 = float(checkpoint["best_top1"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    return start_epoch, best_top1


def train_one_epoch(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    device: torch.device,
    epoch: int,
    args: argparse.Namespace,
    scaler: Optional[GradScaler],
) -> Tuple[float, float]:
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4e")
    top1 = AverageMeter("Top1", ":6.2f")
    progress = ProgressMeter(len(data_loader), [batch_time, data_time, losses, top1], prefix=f"Epoch: [{epoch}]")

    model.train()
    end = time.time()

    for batch_idx, (images, targets) in enumerate(data_loader):
        data_time.update(time.time() - end)

        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            if args.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()

        acc1 = top1_accuracy(outputs.detach(), targets)
        batch_size = images.size(0)
        losses.update(loss.item(), batch_size)
        top1.update(acc1, batch_size)

        batch_time.update(time.time() - end)
        end = time.time()

        if args.print_freq > 0 and batch_idx % args.print_freq == 0:
            progress.display(batch_idx)

    return losses.avg, top1.avg


@torch.no_grad()
def evaluate(
    model: nn.Module,
    criterion: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    num_classes: int,
    split_name: str,
) -> Dict[str, float]:
    batch_time = AverageMeter("Time", ":6.3f")
    losses = AverageMeter("Loss", ":.4e")
    top1 = AverageMeter("Top1", ":6.2f")
    progress = ProgressMeter(len(data_loader), [batch_time, losses, top1], prefix=f"{split_name}: ")

    model.eval()
    all_outputs = []
    all_targets = []
    end = time.time()

    for batch_idx, (images, targets) in enumerate(data_loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        acc1 = top1_accuracy(outputs, targets)
        batch_size = images.size(0)
        losses.update(loss.item(), batch_size)
        top1.update(acc1, batch_size)

        all_outputs.append(outputs.detach().cpu())
        all_targets.append(targets.detach().cpu())

        batch_time.update(time.time() - end)
        end = time.time()

        if batch_idx == 0:
            progress.display(batch_idx)

    outputs = torch.cat(all_outputs, dim=0)
    targets = torch.cat(all_targets, dim=0)
    macc = mean_class_accuracy(outputs, targets, num_classes)

    print(f"{split_name}: loss={losses.avg:.4f}, top1={top1.avg:.2f}, mAcc={macc:.2f}")
    return {"loss": losses.avg, "top1": top1.avg, "macc": macc}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "args.json", vars(args))

    device = get_device(args.device)

    train_set = build_dataset(args.data_path, args.train_split, args.img_size, is_train=True)
    val_set = build_dataset(args.data_path, args.val_split, args.img_size, is_train=False)
    test_path = Path(args.data_path) / args.test_split
    test_set = build_dataset(args.data_path, args.test_split, args.img_size, is_train=False) if test_path.exists() else None

    save_json(output_dir / "class_to_idx.json", train_set.class_to_idx)

    train_loader = build_loader(train_set, args.batch_size, args.workers, is_train=True)
    val_loader = build_loader(val_set, args.batch_size, args.workers, is_train=False)
    test_loader = build_loader(test_set, args.batch_size, args.workers, is_train=False) if test_set is not None else None

    print(f"Dataset root: {Path(args.data_path).resolve()}")
    print(f"Train images: {len(train_set)} | Val images: {len(val_set)}")
    if test_set is not None:
        print(f"Test images: {len(test_set)}")
    print(f"Classes: {len(train_set.classes)}")

    model = build_model(args).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(args, model)
    scaler = GradScaler() if args.amp and device.type == "cuda" else None

    start_epoch = 0
    best_top1 = 0.0
    if args.resume:
        start_epoch, best_top1 = load_checkpoint(args.resume, model, optimizer, scaler, device)
        print(f"Resume from epoch {start_epoch}. Best val Top-1: {best_top1:.2f}")

    eval_checkpoint = args.checkpoint or args.resume
    if args.eval_only:
        if not eval_checkpoint:
            raise ValueError("--eval-only requires --checkpoint or --resume.")
        load_checkpoint(eval_checkpoint, model, device=device)
        if args.eval_split == "test" and test_loader is not None:
            evaluate(model, criterion, test_loader, device, args.num_classes, "Test")
        else:
            evaluate(model, criterion, val_loader, device, args.num_classes, "Val")
        return

    csv_path = output_dir / "log.csv"
    write_csv_header(csv_path)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        lr = adjust_learning_rate(optimizer, epoch, args)
        train_loss, train_top1 = train_one_epoch(model, criterion, optimizer, train_loader, device, epoch, args, scaler)
        val_metrics = evaluate(model, criterion, val_loader, device, args.num_classes, "Val")

        is_best = val_metrics["top1"] > best_top1
        best_top1 = max(best_top1, val_metrics["top1"])

        if epoch % args.save_freq == 0 or epoch == args.epochs:
            save_checkpoint(output_dir / "last.pth", model, optimizer, scaler, epoch, best_top1, args)
        if is_best:
            save_checkpoint(output_dir / "best.pth", model, optimizer, scaler, epoch, best_top1, args)

        append_csv(
            csv_path,
            [
                epoch,
                f"{lr:.8f}",
                f"{train_loss:.6f}",
                f"{train_top1:.4f}",
                f"{val_metrics['loss']:.6f}",
                f"{val_metrics['top1']:.4f}",
                f"{val_metrics['macc']:.4f}",
                f"{best_top1:.4f}",
            ],
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"lr={lr:.6f} | "
            f"train_loss={train_loss:.4f} train_top1={train_top1:.2f} | "
            f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1']:.2f} "
            f"val_mAcc={val_metrics['macc']:.2f} | "
            f"best_val_top1={best_top1:.2f}"
        )

    best_ckpt = output_dir / "best.pth"
    if test_loader is not None and best_ckpt.exists():
        load_checkpoint(str(best_ckpt), model, device=device)
        test_metrics = evaluate(model, criterion, test_loader, device, args.num_classes, "Test")
        with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
