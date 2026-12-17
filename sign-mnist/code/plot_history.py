"""绘制训练历史曲线（train/val 的 loss 与 accuracy）。

用法：
    python plot_history.py --csv checkpoints/simple_history.csv --output checkpoints/history.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description="绘制训练曲线")
    ap.add_argument("--csv", type=Path, required=True, help="train.py 产出的 history csv")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    epochs, tr_loss, va_loss, tr_acc, va_acc = [], [], [], [], []
    with args.csv.open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            epochs.append(int(row["epoch"]))
            tr_loss.append(float(row["train_loss"]))
            va_loss.append(float(row["val_loss"]))
            tr_acc.append(float(row["train_acc"]))
            va_acc.append(float(row["val_acc"]))

    output = args.output or args.csv.with_name("history.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, tr_loss, "o-", label="Train loss")
    axes[0].plot(epochs, va_loss, "o-", label="Val loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss curve"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, tr_acc, "o-", label="Train acc")
    axes[1].plot(epochs, va_acc, "o-", label="Val acc")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy curve"); axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    print(f"训练曲线已保存：{output}")


if __name__ == "__main__":
    main()
