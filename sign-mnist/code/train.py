"""Sign-MNIST CNN 训练脚本。

用法：
    python train.py --data data --epochs 15 --model simple
    python train.py --data data --epochs 20 --model deep --lr 1e-3 --device cpu
"""

import argparse
import csv
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn as nn
from torch.optim import Adam

from dataset import get_dataloaders
from model import build_model


def accuracy_from(logits, labels):
    preds = logits.argmax(dim=1)
    return (preds == labels).sum().item(), labels.size(0)


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device, memory_format=torch.channels_last)
        labels = labels.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        c, n = accuracy_from(logits, labels)
        correct += c
        total += n

    return total_loss / total, correct / total


def main():
    ap = argparse.ArgumentParser(description="训练 Sign-MNIST CNN")
    ap.add_argument("--data", default="data", help="CSV 所在目录")
    ap.add_argument("--model", choices=["simple", "deep"], default="simple")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda")
    ap.add_argument("--save-dir", default="checkpoints")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    loaders, sizes = get_dataloaders(
        args.data, batch_size=args.batch_size,
        val_ratio=args.val_ratio, seed=args.seed
    )
    print(f"数据规模：train={sizes['train']}, val={sizes['val']}, test={sizes['test']}")
    print(f"模型：{args.model} | 设备：{device} | 学习率：{args.lr}")

    model = build_model(args.model).to(device, memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"{args.model}_best.pt"
    history_path = save_dir / f"{args.model}_history.csv"

    history = []
    best_val = 0.0
    t0 = time.time()

    with history_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

        for epoch in range(1, args.epochs + 1):
            tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, optimizer, device)
            va_loss, va_acc = run_epoch(model, loaders["val"], criterion, None, device)
            writer.writerow([epoch, tr_loss, tr_acc, va_loss, va_acc])
            fp.flush()
            history.append({
                "epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                "val_loss": va_loss, "val_acc": va_acc,
            })

            marker = ""
            if va_acc > best_val:
                best_val = va_acc
                with NamedTemporaryFile(dir=save_dir, suffix=".tmp", delete=False) as output:
                    temporary = Path(output.name)
                try:
                    torch.save({
                        "model_state": model.state_dict(),
                        "model_name": args.model,
                        "val_acc": va_acc,
                        "epoch": epoch,
                    }, temporary)
                    temporary.replace(ckpt_path)
                finally:
                    temporary.unlink(missing_ok=True)
                marker = "  <- 已保存最佳"
            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                f"val loss {va_loss:.4f} acc {va_acc:.4f}{marker}"
            )

    elapsed = time.time() - t0
    print(f"\n训练完成，耗时 {elapsed/60:.1f} 分钟")
    print(f"最佳验证准确率：{best_val:.4f}")
    print(f"最佳权重：{ckpt_path}")
    print(f"训练历史：{history_path}")


if __name__ == "__main__":
    main()
