#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sign-MNIST 交互式演示菜单（答辩 / 老师面前演示用）。

训练完成后运行本脚本，进入一个连贯的中文交互界面：
    1. 单图识别      输入任意手语图片路径，输出字母与置信度
    2. 测试集抽签    随机抽一张测试图，对比"真实字母 vs 预测字母"
    3. 24 字母连测   逐个演示全部 24 个字母，展示全类别覆盖
    4. 摄像头拍照    调用 demo_photo.py（需摄像头）
    5. 摄像头实时    调用 demo_camera.py（需摄像头）
    6. 模型信息      参数量 / 最佳轮次 / 测试准确率
    0. 退出

用法：
    python interactive_demo.py --weights checkpoints/simple_best.pt
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset import csv_label_to_letter, load_csv
from model import build_model
from predict import PREPROCESS, predict_tensor

ROOT = Path(__file__).resolve().parent


class DemoSession:
    """加载一次模型，供整个交互会话复用。"""

    def __init__(self, weights: Path, device: str = "cpu"):
        self.weights = Path(weights).resolve()
        self.device = device
        ckpt = torch.load(self.weights, map_location=device)
        self.model = build_model(ckpt.get("model_name", "simple")).to(device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.ckpt = ckpt
        self.params = sum(v.numel() for v in ckpt["model_state"].values())

        # 读取评估指标（若存在）
        self.metrics: dict = {}
        metric_path = self.weights.parent / "metrics.json"
        if metric_path.exists():
            try:
                self.metrics = json.loads(metric_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        self._test_data = None

    @property
    def test_data(self):
        if self._test_data is None:
            csv_path = ROOT / "data" / "sign_mnist_test.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"找不到测试集：{csv_path}")
            self._test_data = load_csv(str(csv_path))
        return self._test_data

    def predict_image(self, img: Image.Image):
        """输入 PIL 图像，返回 [(字母, 置信度), ...] Top-3。"""
        return predict_tensor(self.model, PREPROCESS(img), self.device)

    def predict_array(self, arr):
        """输入 uint8 灰度数组 (28,28) 或 (1,28,28)。"""
        a = np.asarray(arr).squeeze()
        return self.predict_image(Image.fromarray(a.astype(np.uint8)))


def show_result(top3):
    """统一的结果展示格式。"""
    print("\n  ┌──────────────────────────────")
    print(f"  │  预测字母：{top3[0][0]}    置信度：{top3[0][1]:.2%}")
    print("  │  Top-3：", end="")
    print("   ".join(f"{c}({p:.0%})" for c, p in top3))
    print("  └──────────────────────────────")


def action_single(session: DemoSession):
    raw = input("\n  请输入图片路径（可直接把文件拖进窗口）：").strip().strip('"').strip("'")
    if not raw:
        print("  未输入路径，已取消。")
        return
    path = Path(raw)
    if not path.exists():
        alt = ROOT / raw
        if alt.exists():
            path = alt
    if not path.exists():
        print(f"  找不到文件：{raw}")
        return
    try:
        img = Image.open(path).convert("L")
    except Exception as e:
        print(f"  图片打开失败：{e}")
        return
    print(f"  图片：{path.name}  尺寸：{img.size}")
    show_result(session.predict_image(img))


def action_random(session: DemoSession):
    imgs, labels = session.test_data
    row = random.randrange(len(imgs))
    truth = csv_label_to_letter(labels[row])
    top3 = session.predict_array(imgs[row])
    print(f"\n  测试集第 {row} 张（模型训练时从未见过）")
    print(f"  真实字母：{truth}")
    show_result(top3)
    mark = "正确 ✓" if top3[0][0] == truth else "错误 ✗"
    print(f"  判定：{mark}")


def action_24(session: DemoSession):
    demo_dir = ROOT / "demo_images"
    files = sorted(
        f for f in demo_dir.glob("*.png") if f.stem != "all_letters"
    ) if demo_dir.exists() else []
    if not files:
        print("  找不到 demo_images 目录，请确认演示图片已解压。")
        return
    print(f"\n  逐张演示 {len(files)} 个字母（高置信度样本）：\n")
    ok = 0
    for f in files:
        top3 = session.predict_image(Image.open(f).convert("L"))
        good = top3[0][0] == f.stem
        ok += good
        flag = "✓" if good else "✗"
        print(f"    {f.stem:>2} → {top3[0][0]:>2}  ({top3[0][1]:5.1%})  {flag}")
    print(f"\n  合计：{ok}/{len(files)} 正确")


def action_camera(session: DemoSession, script: str, title: str):
    target = ROOT / script
    if not target.exists():
        print(f"  找不到 {script}，请确认文件已解压。")
        return
    # 摄像头依赖 OpenCV，先检查，避免抛一堆看不懂的红色报错
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("\n  ┌────────────────────────────────────────────┐")
        print("  │  摄像头功能缺少依赖：OpenCV（cv2）          │")
        print("  │  请在命令行执行下面这行命令安装：           │")
        print("  │      pip install opencv-python             │")
        print("  │  装好后重新运行本菜单，选项 4 / 5 即可用。  │")
        print("  └────────────────────────────────────────────┘")
        print("  ※ 不影响其它功能：选项 1 / 2 / 3 / 6 都能正常用。")
        return
    print(f"\n  正在启动{title}……窗口中按提示操作，关闭窗口后返回菜单。")
    try:
        subprocess.run([sys.executable, str(target),
                        "--weights", str(session.weights)], cwd=str(ROOT))
    except Exception as e:
        print(f"  启动失败：{e}")


def action_info(session: DemoSession):
    ck = session.ckpt
    acc = session.metrics.get("accuracy")
    print("\n  ┌────────────────────────────────")
    print("  │  模型名称  ：", ck.get("model_name", "simple"), "(SignCNN)")
    print(f"  │  参数量    ：{session.params:,}")
    print(f"  │  最佳轮次  ：第 {ck.get('epoch', '?')} 轮")
    va = ck.get("val_acc")
    if isinstance(va, (int, float)):
        print(f"  │  验证准确率：{va:.2%}")
    print(f"  │  测试准确率：{acc:.2%}" if isinstance(acc, float) else "  │  测试准确率：见评估报告")
    print("  │  类别      ：24 类（A-Y，跳过 J / Z）")
    print("  └────────────────────────────────")


def main():
    ap = argparse.ArgumentParser(description="Sign-MNIST 交互式演示菜单")
    ap.add_argument("--weights", default="checkpoints/simple_best.pt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.is_absolute() and not (Path.cwd() / weights).exists():
        weights = ROOT / weights

    print("\n  正在加载模型……", end="", flush=True)
    try:
        session = DemoSession(weights, args.device)
    except Exception as e:
        print(f"失败：{e}")
        return
    print("完成 ✓")

    actions = {
        "1": ("单图识别", lambda: action_single(session)),
        "2": ("测试集抽签", lambda: action_random(session)),
        "3": ("24 字母连测", lambda: action_24(session)),
        "4": ("摄像头拍照", lambda: action_camera(session, "demo_photo.py", "拍照识别")),
        "5": ("摄像头实时", lambda: action_camera(session, "demo_camera.py", "实时识别")),
        "6": ("模型信息", lambda: action_info(session)),
    }

    while True:
        print("\n" + "=" * 46)
        print("   Sign-MNIST 手语字母识别 · 交互演示")
        print("=" * 46)
        for key, (name, _) in actions.items():
            print(f"    {key}   {name}")
        print("    0   退出")
        print("-" * 46)
        choice = input("  请选择 [0-6]：").strip()
        if choice == "0":
            print("  演示结束，谢谢！")
            break
        if choice in actions:
            try:
                actions[choice][1]()
            except Exception as e:
                print(f"  出错了：{e}")
        else:
            print("  无效选择，请输入 0-6。")
        if choice != "0":
            input("\n  按回车返回菜单……")


if __name__ == "__main__":
    main()
