"""用训练好的模型做单张图片预测。

图片来源：本地图片文件（自动转灰度、缩放到 28×28）。

用法：
    python predict.py --weights checkpoints/simple_best.pt --image my_hand.png
    python predict.py --weights checkpoints/simple_best.pt --csv data/sign_mnist_test.csv --row 0
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from dataset import LETTERS, NUM_CLASSES, csv_label_to_letter, load_csv
from model import build_model

PREPROCESS = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


def load_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("L")


def predict_tensor(model, tensor, device):
    model.eval()
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(device))
        probs = torch.softmax(logits, dim=1)[0]
        top = torch.topk(probs, k=3)
    results = []
    for idx, p in zip(top.indices.cpu().numpy(), top.values.cpu().numpy()):
        results.append((LETTERS[int(idx)], float(p)))
    return results


def main():
    ap = argparse.ArgumentParser(description="Sign-MNIST 单图预测")
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--image", type=Path, help="待预测图片路径")
    ap.add_argument("--csv", type=Path, help="从 CSV 取一行预测")
    ap.add_argument("--row", type=int, default=0, help="配合 --csv 使用的行号")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location=args.device)
    model = build_model(ckpt.get("model_name", "simple")).to(args.device)
    model.load_state_dict(ckpt["model_state"])

    if args.image:
        tensor = PREPROCESS(load_image(args.image))
        print(f"图片：{args.image}")
    elif args.csv:
        images, labels = load_csv(args.csv)
        arr = images[args.row].transpose(1, 2, 0).squeeze(-1)
        tensor = PREPROCESS(Image.fromarray(arr))
        print(f"CSV 第 {args.row} 行（真实标签：{csv_label_to_letter(labels[args.row])}）")
    else:
        raise SystemExit("请指定 --image 或 --csv")

    results = predict_tensor(model, tensor, args.device)
    print("\n预测结果 Top-3：")
    for letter, prob in results:
        print(f"  {letter}: {prob:.4f}")
    print(f"\n最终字母：{results[0][0]}  (置信度 {results[0][1]:.4f})")


if __name__ == "__main__":
    main()
