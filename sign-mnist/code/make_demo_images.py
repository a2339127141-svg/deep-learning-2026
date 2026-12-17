"""为每个字母挑选模型最确信的正确样本，放大成高清演示图片。

用途：现场摄像头识别不稳定时，直接把图片打印/显示给摄像头看。

用法：
    python make_demo_images.py --weights checkpoints/simple_best.pt --output demo_images

输出：
    demo_images/A.png ... Y.png   （24 个字母各一张，512×512 灰度）
    demo_images/all_letters.png    （24 字母总览拼图）
    demo_images/index.txt          （每张图对应的测试集行号与置信度）
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import LABEL_TO_INDEX, LABELS, LETTERS, load_csv
from model import build_model

SCALE = 512


def main():
    ap = argparse.ArgumentParser(description="生成高置信度演示图片")
    ap.add_argument("--weights", default="checkpoints/simple_best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--output", default="demo_images")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--per-letter", type=int, default=1, help="每个字母生成几张")
    args = ap.parse_args()

    ckpt = torch.load(args.weights, map_location=args.device)
    model = build_model(ckpt.get("model_name", "simple")).to(args.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    imgs, labels = load_csv(Path(args.data) / "sign_mnist_test.csv")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 批量推理，拿到每个样本的预测与置信度
    all_conf, all_pred = [], []
    with torch.no_grad():
        for i in range(0, len(imgs), 512):
            batch = torch.tensor(imgs[i:i + 512], dtype=torch.float32) / 255.0
            batch = (batch - 0.5) / 0.5
            probs = torch.softmax(model(batch.to(args.device)), dim=1)
            conf, pred = probs.max(dim=1)
            all_conf.append(conf.cpu().numpy())
            all_pred.append(pred.cpu().numpy())
    all_conf = np.concatenate(all_conf)
    all_pred = np.concatenate(all_pred)

    index_to_label = {v: k for k, v in LABEL_TO_INDEX.items()}
    lines = ["字母\t测试行号\t置信度\t真实标签"]

    for idx, letter in enumerate(LETTERS):
        true_label = LABELS[idx]  # 该字母对应的 CSV 标签
        # 找真实标签匹配、预测正确、置信度最高的样本
        candidates = np.where((labels == true_label) & (all_pred == idx))[0]
        if len(candidates) == 0:
            print(f"警告：字母 {letter} 没有正确样本")
            continue
        order = candidates[np.argsort(-all_conf[candidates])]
        for k, row in enumerate(order[:args.per_letter]):
            gray = imgs[row, 0]
            big = cv2.resize(gray, (SCALE, SCALE), interpolation=cv2.INTER_CUBIC)
            name = f"{letter}.png" if k == 0 else f"{letter}_{k}.png"
            cv2.imwrite(str(out_dir / name), big)
            lines.append(f"{letter}\t{row}\t{all_conf[row]:.4f}\t{true_label}")
            print(f"{letter}: row {row}, 置信度 {all_conf[row]:.4f}")

    (out_dir / "index.txt").write_text("\n".join(lines), encoding="utf-8")

    # 生成 24 字母总览拼图（4 行 6 列）
    cols, rows_n = 6, 4
    tile, pad = 160, 8
    grid = np.full((rows_n * (tile + pad) + pad, cols * (tile + pad) + pad),
                   255, dtype=np.uint8)
    for i, letter in enumerate(LETTERS):
        p = out_dir / f"{letter}.png"
        if not p.exists():
            continue
        im = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (tile, tile))
        r, c = divmod(i, cols)
        y = pad + r * (tile + pad)
        x = pad + c * (tile + pad)
        grid[y:y + tile, x:x + tile] = im
        cv2.putText(grid, letter, (x + 4, y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "all_letters.png"), grid)

    print(f"\n完成！图片保存在 {out_dir}")
    print(f"共生成 {len(list(out_dir.glob('*.png'))) - 1} 张单字母图 + 1 张总览")


if __name__ == "__main__":
    main()
