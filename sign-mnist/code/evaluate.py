"""在独立测试集上评估 Sign-MNIST 模型，并生成混淆矩阵。

用法：
    python evaluate.py --weights checkpoints/simple_best.pt
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from dataset import LABELS, LETTERS, NUM_CLASSES, get_dataloaders
from model import build_model


def plot_confusion(cm, save_path):
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(NUM_CLASSES), yticks=np.arange(NUM_CLASSES),
        xticklabels=LETTERS, yticklabels=LETTERS,
        xlabel="Predicted", ylabel="True label",
        title="Sign-MNIST Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=0)
    thresh = cm.max() / 2.0
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=7)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="评估 Sign-MNIST 模型")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location=args.device)
    model = build_model(ckpt.get("model_name", "simple")).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    loaders, sizes = get_dataloaders(args.data, batch_size=args.batch_size)
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in loaders["test"]:
            images = images.to(args.device)
            preds = model(images).argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())

    y_pred = np.concatenate(all_preds)
    # Dataset 已把 CSV 标签映射为模型索引 0~23，这里直接用
    y_true = np.concatenate(all_labels)
    acc = (y_pred == y_true).mean()

    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
    report = classification_report(
        y_true, y_pred, labels=range(NUM_CLASSES),
        target_names=LETTERS, output_dict=True, zero_division=0
    )

    out_dir = args.weights.parent
    plot_confusion(cm, out_dir / "confusion_matrix.png")
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fp:
        json.dump({"accuracy": float(acc), "report": report}, fp,
                  ensure_ascii=False, indent=2)

    print(f"\n测试集规模：{len(y_true)} 张")
    print(f"测试集准确率：{acc:.4f}")
    print("\n各类别指标：")
    print(classification_report(
        y_true, y_pred, labels=range(NUM_CLASSES),
        target_names=LETTERS, zero_division=0
    ))
    print(f"混淆矩阵已保存：{out_dir / 'confusion_matrix.png'}")
    print(f"指标 JSON 已保存：{out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
