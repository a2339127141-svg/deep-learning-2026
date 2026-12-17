"""本地摄像头实时演示（OpenCV 窗口）。

用法：
    python demo_camera.py --weights checkpoints/simple_best.pt
    python demo_camera.py --weights checkpoints/simple_best.pt --camera 1 --no-clahe

操作：把手放进画面中央白框 → 保持稳定约 0.5 秒 → 字母出现在 Sentence
按键：q 退出 | c 清空句子 | 空格 暂停/继续识别
"""

import argparse

try:
    import cv2
except ImportError:
    raise SystemExit(
        "缺少 OpenCV（cv2）。请在命令行执行：pip install opencv-python\n"
        "提示：文件预测等功能不需要它，只有摄像头演示才需要。"
    )

from demo_utils import HandROICropper, SignRecognizer, VoteSmoother, draw_hud


def main():
    ap = argparse.ArgumentParser(description="Sign-MNIST 摄像头实时演示")
    ap.add_argument("--weights", default="checkpoints/simple_best.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--box-ratio", type=float, default=0.6)
    ap.add_argument("--window", type=int, default=7)
    ap.add_argument("--min-votes", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    recognizer = SignRecognizer(args.weights, device=args.device)
    cropper = HandROICropper(box_ratio=args.box_ratio)
    smoother = VoteSmoother(window=args.window, min_votes=args.min_votes)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"无法打开摄像头 {args.camera}，试试 --camera 1")

    sentence = []
    paused = False
    print("演示开始：把手放进中央白框，保持稳定约 0.5 秒。")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("摄像头读取失败")
            break

        gray, box = cropper.crop(frame)
        if not paused:
            letter, conf, top3 = recognizer.predict(gray)
            stable, count = smoother.update(letter)
            if stable and (not sentence or sentence[-1] != stable):
                sentence.append(stable)
                print(f"识别：{stable}  (置信度 {conf:.2f}, {count} 票)")
                if len(sentence) > 20:
                    sentence.pop(0)
        else:
            letter, conf, top3 = "--", 0.0, []
            stable = False

        display = frame.copy()
        draw_hud(display, box, letter, conf, top3, " ".join(sentence), stable)
        if paused:
            cv2.putText(display, "PAUSED", (display.shape[1] - 140, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow("Sign-MNIST Camera Demo", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence.clear()
            smoother.clear()
            print("句子已清空")
        elif key == ord(" "):
            paused = not paused
            smoother.clear()
            print("已暂停" if paused else "已继续")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n最终句子：{' '.join(sentence) if sentence else '(空)'}")


if __name__ == "__main__":
    main()
