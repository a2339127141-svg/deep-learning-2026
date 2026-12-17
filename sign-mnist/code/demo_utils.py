"""手语识别、全画面手部追踪、实时预处理与画面标注。"""

import logging
from collections import Counter, deque
from contextlib import closing
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from dataset import LETTERS
from model import build_model

HAND_MODEL = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


PREPROCESS = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


class SignRecognizer:
    """封装模型加载与预测，单次前向比较原图和反色。"""

    def __init__(self, weights_path, device="cpu"):
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        self.model = build_model(ckpt.get("model_name", "simple")).to(
            device, memory_format=torch.channels_last
        )
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.device = device

    @torch.inference_mode()
    def _predict(self, gray_roi, *, allow_inversion=True):
        original = PREPROCESS(Image.fromarray(gray_roi))
        candidates = original.unsqueeze(0)
        if allow_inversion:
            inverted = PREPROCESS(Image.fromarray(255 - gray_roi))
            candidates = torch.stack((original, inverted))
        inputs = candidates.to(self.device, memory_format=torch.channels_last)
        probabilities = self.model(inputs).softmax(dim=1).cpu()
        choice = 0
        if allow_inversion:
            original_peak, inverted_peak = probabilities.amax(dim=1).tolist()
            choice = int(inverted_peak > original_peak + 0.15 and inverted_peak > 0.75)
        top = torch.topk(probabilities[choice], k=3)
        top3 = [(LETTERS[index], score)
                for index, score in zip(top.indices.tolist(), top.values.tolist())]
        return (top3[0][0], top3[0][1], top3), candidates[choice]

    def predict(self, gray_roi):
        """返回 (字母, 置信度, Top 3)，供已有摄像头调用方使用。"""
        return self._predict(gray_roi)[0]

    def predict_with_preview(self, gray_roi, *, allow_inversion=True):
        """同时返回本次分类实际选用的 28×28 灰度输入。"""
        prediction, tensor = self._predict(gray_roi, allow_inversion=allow_inversion)
        pixels = ((tensor.squeeze(0) + 1) * 127.5).round().clamp(0, 255)
        return (*prediction, pixels.numpy().astype(np.uint8))


def image_to_rgb_gray(image):
    """统一 PIL 和 NumPy 输入，灰度输出始终为 H×W uint8。"""
    if isinstance(image, Image.Image):
        image = ImageOps.exif_transpose(image)
        if image.mode not in ("L", "RGB", "RGBA", "I", "F"):
            image = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
        elif "transparency" in image.info:
            image = image.convert("RGBA")

    pixels = np.asarray(image)
    if (pixels.ndim not in (2, 3) or not pixels.size
            or (pixels.ndim == 3 and pixels.shape[2] not in (1, 3, 4))):
        raise ValueError("请提供有效的灰度、RGB 或 RGBA 图片。")
    if np.issubdtype(pixels.dtype, np.floating):
        if not np.isfinite(pixels).all():
            raise ValueError("图片像素包含无效数值。")
        if pixels.min() >= 0 and pixels.max() <= 1:
            pixels = pixels * 255
        pixels = np.rint(pixels)
    elif pixels.dtype == np.bool_:
        pixels = pixels.astype(np.uint8) * 255
    elif not np.issubdtype(pixels.dtype, np.integer):
        raise ValueError("图片像素类型无效。")
    if pixels.dtype != np.uint8:
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    pixels = np.ascontiguousarray(pixels)
    if pixels.ndim == 2 or pixels.shape[2] == 1:
        gray = pixels.reshape(pixels.shape[:2])
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), gray
    if pixels.shape[2] == 4:
        # 在白底上合成透明图片，避免透明区域的隐藏颜色影响识别。
        alpha = pixels[:, :, 3:4].astype(np.float32) / 255
        pixels = np.rint(pixels[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return pixels, cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)


def is_upscaled_sample(rgb, gray):
    """识别 make_demo_images.py 从 28×28 生成的方形灰度演示图。"""
    if gray.shape != (512, 512) or np.ptp(gray) <= 32 or np.any(np.ptp(rgb, axis=2) > 2):
        return False
    reduced = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    reference = cv2.resize(reduced, (64, 64), interpolation=cv2.INTER_CUBIC)
    scaled = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    return float(cv2.absdiff(reference, scaled).mean()) <= 3.5


class HandROICropper:
    """从摄像头帧中提取中心取景框内的手部区域。"""

    def __init__(self, box_ratio=0.6):
        self.box_ratio = box_ratio

    def crop(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        side = int(min(h, w) * self.box_ratio)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        x2, y2 = x1 + side, y1 + side
        roi = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # 关键修复：画面明显偏暗/偏灰时把灰度拉回训练数据的对比度。
        # 正常画面自动跳过，避免把背景噪声放大。
        gray = self._normalize_contrast(gray)
        return gray, (x1, y1, x2, y2)

    @staticmethod
    def _normalize_contrast(gray, lo=2.0, hi=98.0):
        """仅在画面明显偏暗/偏灰时做百分位拉伸，正常画面保持原样。

        注意：无条件拉伸会破坏正常图像的灰度分布（实测会把 100% 准确率
        拉到 75%）。因此只在整体过暗或跨度过窄时才修复。
        """
        p_lo, p_hi = np.percentile(gray, lo), np.percentile(gray, hi)
        span = p_hi - p_lo
        mean = gray.mean()
        # 只有"过暗"或"灰蒙蒙跨度过窄"才算异常
        too_dark = mean < 85
        too_flat = span < 90
        if not (too_dark or too_flat):
            return gray
        if span < 1:
            return gray
        stretched = np.clip((gray.astype(np.float32) - p_lo)
                            / span * 255.0, 0, 255)
        return stretched.astype(np.uint8)

    @staticmethod
    def _ensure_polarity(gray):
        """训练数据是"深色背景 + 浅色手"。若明显相反才反色。

        只有在中心与边缘亮度差足够大时才判定，避免误伤正常图像。
        """
        h, w = gray.shape
        cy, cx = h // 4, w // 4
        center = float(gray[cy:cy + h // 2, cx:cx + w // 2].mean())
        edge = float(np.concatenate([
            gray[:h // 8].ravel(), gray[-h // 8:].ravel()
        ]).mean())
        # 差距小于 30 灰度级视为不确定，不处理
        if abs(center - edge) < 30:
            return gray
        if center < edge:          # 中心(手)比边缘(背景)暗 -> 反色
            return 255 - gray
        return gray


@dataclass
class HandDetection:
    box: tuple[int, int, int, int]
    landmarks: np.ndarray | None = None
    contour: np.ndarray | None = None
    handedness: str | None = None
    pose: np.ndarray | None = None
    crop_box: tuple[int, int, int, int] | None = None

    def aligned_pose(self, alignment="auto", mirrored=False):
        if self.pose is None:
            return None
        if should_flip(self.handedness, alignment, mirrored):
            return self.pose * np.array([-1, 1, 1], dtype=np.float32)
        return self.pose


def should_flip(handedness, alignment, mirrored):
    return alignment == "flip" or (alignment == "auto" and (mirrored ^ (handedness == "Left")))


def tight_hand_box(points, width, height, margin=0.12):
    """显示框独立于 CNN 裁剪区域，按每个轴扩边。"""
    low, high = points.min(axis=0), points.max(axis=0) + 1
    pad = (high - low) * margin
    x1, y1 = np.maximum(np.floor(low - pad), (0, 0)).astype(int)
    x2, y2 = np.minimum(np.ceil(high + pad), (width, height)).astype(int)
    return int(x1), int(y1), int(x2), int(y2)


def square_hand_box(points, width, height, margin=0.28):
    """将外接框每侧扩展 margin，触边时向内平移并保持正方形。"""
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    side = min(width, height, ceil((float(max(high - low)) + 1) * (1 + 2 * margin)))
    x = min(max(0, round(float(center[0]) - side / 2)), width - side)
    y = min(max(0, round(float(center[1]) - side / 2)), height - side)
    return x, y, x + side, y + side


class FullScreenHandTracker:
    """以独立的静态图片或视频会话追踪一只手。"""

    def __init__(self, model_path=HAND_MODEL, *, static_image=False):
        self._static_image = static_image
        self.backend = "OpenCV"
        self.detector = None
        self._mp = None
        self._last_timestamp = -1
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        try:
            import mediapipe as mp

            if hasattr(mp, "solutions"):
                self.detector = mp.solutions.hands.Hands(
                    static_image_mode=static_image, max_num_hands=1,
                    model_complexity=0, min_detection_confidence=0.6,
                )
                self.backend = "MediaPipe Hands"
            else:
                vision = mp.tasks.vision
                options = vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_buffer=model_path.read_bytes()),
                    running_mode=vision.RunningMode.IMAGE if static_image else vision.RunningMode.VIDEO,
                    num_hands=1,
                    min_hand_detection_confidence=0.6,
                )
                self.detector = vision.HandLandmarker.create_from_options(options)
                self.backend = "MediaPipe Hand Landmarker"
            self._mp = mp
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logging.getLogger(__name__).warning("MediaPipe 不可用，使用 OpenCV 手部轮廓：%s", exc)

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    @property
    def supports_landmarks(self):
        return self.detector is not None

    def detect(self, frame_rgb, *, mirrored=False):
        if self.detector is None:
            return self._detect_contour(frame_rgb)
        try:
            points, world, handedness = self._detect_landmarks(frame_rgb, mirrored)
        except (OSError, RuntimeError, ValueError) as exc:
            logging.getLogger(__name__).warning("MediaPipe 检测失败，改用 OpenCV：%s", exc)
            self.close()
            self.backend = "OpenCV"
            return self._detect_contour(frame_rgb)

        if points is None or points.shape != (21, 3) or not np.isfinite(points).all():
            return None
        height, width = frame_rgb.shape[:2]
        # 归一化图像坐标的 Z 与 X 同量纲；把 X/Y/Z 转成同一单位作为备用。
        axes = np.array([width - 1, height - 1, width - 1], dtype=np.float32)
        projected = points * axes
        xy = np.clip(projected[:, :2], 0, axes[:2])
        if max(np.ptp(xy, axis=0)) < 8:
            return None
        pose = world if world is not None and world.shape == (21, 3) and np.isfinite(world).all() else projected
        return HandDetection(tight_hand_box(xy, width, height), xy, handedness=handedness,
                             pose=pose, crop_box=square_hand_box(xy, width, height))

    @staticmethod
    def _coordinates(points):
        return np.asarray([(point.x, point.y, point.z) for point in points], dtype=np.float32)

    def _detect_landmarks(self, frame_rgb, mirrored):
        if self.backend == "MediaPipe Hands":
            # 旧版 Hands 以镜像自拍画面判断左右手。
            image = frame_rgb if mirrored else cv2.flip(frame_rgb, 1)
            result = self.detector.process(image)
            if not result.multi_hand_landmarks:
                return None, None, None
            points = self._coordinates(result.multi_hand_landmarks[0].landmark)
            world_hands = result.multi_hand_world_landmarks
            world = self._coordinates(world_hands[0].landmark) if world_hands else None
            handedness = result.multi_handedness
            label = handedness[0].classification[0].label if handedness else None
            if not mirrored:
                points[:, 0] = 1 - points[:, 0]
                if world is not None:
                    world[:, 0] *= -1
            return points, world, label

        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        if self._static_image:
            result = self.detector.detect(image)
        else:
            timestamp = max(self._last_timestamp + 1, monotonic_ns() // 1_000_000)
            self._last_timestamp = timestamp
            result = self.detector.detect_for_video(image, timestamp)
        if not result.hand_landmarks:
            return None, None, None
        handedness = result.handedness
        label = handedness[0][0].category_name if handedness and handedness[0] else None
        if mirrored and label in ("Left", "Right"):
            label = "Right" if label == "Left" else "Left"
        world = self._coordinates(result.hand_world_landmarks[0]) if result.hand_world_landmarks else None
        return self._coordinates(result.hand_landmarks[0]), world, label

    def _skin_mask(self, frame_rgb):
        chroma = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2YCrCb)
        mask = cv2.inRange(chroma, (28, 132, 77), (255, 180, 135))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

    def _detect_contour(self, frame_rgb):
        height, width = frame_rgb.shape[:2]
        contours, _ = cv2.findContours(self._skin_mask(frame_rgb), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea, default=None)
        if contour is None or not 0.007 <= cv2.contourArea(contour) / (width * height) <= 0.55:
            return None
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 12 or max(w, h) > 3 * min(w, h):
            return None
        points = np.array([(x, y), (x + w - 1, y + h - 1)])
        return HandDetection(tight_hand_box(points, width, height), contour=contour,
                             crop_box=square_hand_box(points, width, height))

    def _foreground(self, crop, detection):
        x, y, _, _ = detection.crop_box or detection.box
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        if detection.contour is not None:
            contour = detection.contour - np.array([x, y], dtype=np.int32)
            cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
            return mask

        points = np.rint(detection.landmarks - (x, y)).astype(np.int32)
        cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)
        pad = max(3, round(crop.shape[0] * 0.10)) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad, pad))
        region = cv2.dilate(mask, kernel)
        skin = cv2.bitwise_and(region, self._skin_mask(crop))
        contours, _ = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea, default=None)
        if contour is None or cv2.contourArea(contour) < cv2.countNonZero(mask) * 0.55:
            return region
        mask.fill(0)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        return mask

    def prepare(self, frame_rgb, detection, *, alignment="auto", soften_background=False, mirrored=False):
        x1, y1, x2, y2 = detection.crop_box or detection.box
        crop = frame_rgb[y1:y2, x1:x2]
        gray = self._clahe.apply(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY))
        if soften_background:
            gray[self._foreground(crop, detection) == 0] = 155
        gray = cv2.GaussianBlur(gray, (3, 3), 0.65)

        flip = should_flip(detection.handedness, alignment, mirrored)
        return cv2.flip(gray, 1) if flip else gray


def prepare_sign_photo(rgb):
    """用静态关键点定位、裁剪并增强照片中的手。"""
    with closing(FullScreenHandTracker(static_image=True)) as tracker:
        if not tracker.supports_landmarks:
            raise ValueError("MediaPipe 手部检测暂不可用，请检查项目环境。")
        hand = tracker.detect(rgb)
        if hand is None or hand.landmarks is None:
            raise ValueError("照片中未检测到完整的手势，请上传手指和手腕清晰可见的单手照片。")
        height, width = rgb.shape[:2]
        crop_box = square_hand_box(hand.landmarks, width, height, margin=0.22)
        hand = replace(hand, crop_box=crop_box)
        return tracker.prepare(rgb, hand), hand


class VoteSmoother:
    """N 帧多数投票，避免单帧抖动。"""

    def __init__(self, window=7, min_votes=4):
        self.queue = deque(maxlen=window)
        self.min_votes = min_votes

    def update(self, letter):
        self.queue.append(letter)
        if not self.queue:
            return None, 0
        candidate, count = Counter(self.queue).most_common(1)[0]
        if count >= self.min_votes:
            return candidate, count
        return None, count

    def clear(self):
        self.queue.clear()


def draw_hud(frame_bgr, box, letter, conf, top3, sentence, stable, *, web=False, landmarks=None):
    """在画面上绘制取景框、识别状态与提示。"""
    x1, y1, x2, y2 = box
    color = (0, 255, 0) if stable else (255, 255, 255)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)
    if web:
        if landmarks is not None:
            for x, y in np.rint(landmarks).astype(int):
                cv2.circle(frame_bgr, (x, y), 2, color, -1, cv2.LINE_AA)
    else:
        cv2.putText(frame_bgr, "Put your hand here", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

    lines = [
        f"Letter: {letter}  conf {conf:.2f}",
        f"Top3: " + "  ".join(f"{c}({p:.2f})" for c, p in top3),
        f"Sentence: {sentence}",
    ]
    if not web:
        lines.append("q quit | c clear | SPACE pause")
    y = 24
    for text in lines:
        cv2.putText(frame_bgr, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    return frame_bgr
