"""可视化数据集样本：每个字母随机抽 5 张，拼成网格图。

用法：
    python visualize.py --data data --output samples.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import LABELS, LETTERS, NUM_CLASSES, load_csv


def main():
    ap = argparse.ArgumentParser(description="可视化 Sign-MNIST 样本")
    ap.add_argument("--data", default="data")
    ap.add_argument("--output", default="samples.png")
    ap.add_argument("--per-class", type=int, default=5)
    args = ap.parse_args()

    images, labels = load_csv(Path(args.data) / "sign_mnist_train.csv")
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(NUM_CLASSES, args.per_class,
                             figsize=(args.per_class * 1.1, NUM_CLASSES * 1.1))
    for row, letter in enumerate(LETTERS):
        idxs = np.where(labels == LABELS[row])[0]
        picks = rng.choice(idxs, size=args.per_class, replace=False)
        for col, idx in enumerate(picks):
            ax = axes[row, col]
            ax.imshow(images[idx, 0], cmap="gray")
            ax.axis("off")
            if col == 0:
                ax.set_title(f"{letter} ({row})", fontsize=9)
    fig.suptitle("Sign-MNIST 24 classes (A-Y, no J/Z; label skips J)", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"样本网格已保存：{args.output}")


if __name__ == "__main__":
    main()
