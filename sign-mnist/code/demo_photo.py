"""拍照识别演示（最稳的展示方式）。

摆好手势 → 按空格拍照 → 大字体显示识别结果。
每次都由你主动控制，不会因为实时抖动而乱输出。

用法：
    python demo_photo.py --weights checkpoints/simple_best.pt

按键：
    空格 = 拍照识别（冻结画面并显示结果）
    C    = 清空历史
    Q    = 退出
"""

import argparse

try:
    import cv2
except ImportError:
    raise SystemExit(
        "缺少 OpenCV（cv2）。请在命令行执行：pip install opencv-python\n"
        "提示：文件预测等功能不需要它，只有摄像头演示才需要。"
    )

import numpy as np

from demo_utils import HandROICropper, SignRecognizer

# 大字体显示配置
BIG = cv2.FONT_HERSHEY_SIMPLEX


def show_result(frame, letter, conf, top3, history):
    """在冻结画面上显示超大的识别结果。"""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # 半透明黑色遮罩
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.65, frame, 1, 0.35)

    # 超大字母
    cv2.putText(frame, f"= {letter} =", (w // 2 - 110, h // 2 - 10),
                BIG, 3.5, (0, 255, 0), 6, cv2.LINE_AA)
    cv2.putText(frame, f"confidence: {conf:.1%}", (w // 2 - 130, h // 2 + 55),
                BIG, 1.0, (255, 255, 255), 2, cv2.LINE_AA)

    # Top3
    top3_text = "  ".join(f"{c} {p:.0%}" for c, p in top3)
    cv2.putText(frame, f"Top3: {top3_text}", (30, h - 90),
                BIG, 0.8, (200, 220, 255), 2, cv2.LINE_AA)

    # 历史
    if history:
        cv2.putText(frame, "History: " + " ".join(history[-12:]),
                    (30, h - 45), BIG, 0.9, (255, 200, 100), 2, cv2.LINE_AA)

    cv2.putText(frame, "SPACE: next shot   C: clear   Q: quit",
                (30, 35), BIG, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser(description="拍照识别演示")
    ap.add_argument("--weights", default="checkpoints/simple_best.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    recognizer = SignRecognizer(args.weights, device=args.device)
    cropper = HandROICropper()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"打不开摄像头 {args.camera}，试 --camera 1")

    history = []
    frozen = None
    print("=" * 50)
    print("拍照识别演示：")
    print("  1. 把手放进绿色框（不是脸！），手尽量填满框")
    print("  2. 按空格拍照识别")
    print("  3. 结果会大字显示在屏幕上")
    print("=" * 50)

    while True:
        if frozen is None:
            ok, frame = cap.read()
            if not ok:
                break
            display = frame.copy()
        else:
            display = frozen.copy()

        # 画取景框和提示（未冻结时）
        if frozen is None:
            h, w = display.shape[:2]
            side = int(min(h, w) * 0.6)
            x1 = (w - side) // 2
            y1 = (h - side) // 2
            cv2.rectangle(display, (x1, y1), (x1 + side, y1 + side),
                          (0, 255, 0), 2)
            cv2.putText(display, "PUT YOUR HAND HERE (not face!)",
                        (x1, y1 - 12), BIG, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(display, "SPACE = take photo",
                        (20, 35), BIG, 0.9, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(display, "Q = quit", (20, 70),
                        BIG, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Photo Mode - Sign Recognition", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            if frozen is not None:
                frozen = None  # 再次按空格，回到实时画面
                continue
            ok, frame = cap.read()
            if not ok:
                continue
            gray, box = cropper.crop(frame)
            letter, conf, top3 = recognizer.predict(gray)
            history.append(letter)
            print(f"拍照识别：{letter}  置信度 {conf:.1%}  Top3: {top3}")
            frozen = show_result(frame.copy(), letter, conf, top3, history)

        elif key == ord("c"):
            history.clear()
            frozen = None
            print("历史已清空")

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n识别历史：{' '.join(history) if history else '(空)'}")


if __name__ == "__main__":
    main()
