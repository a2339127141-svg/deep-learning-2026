"""手掌几何特征、样本存储和 MLP / RBF SVM 融合分类。"""

import csv
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from warnings import catch_warnings, filterwarnings

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, _libsvm
from torch import nn

from dataset import LETTERS


RAW_SIZE = 63
FEATURE_SIZE = 124
CHECKPOINT_VERSION = 2
MLP_WEIGHT = 0.45
CSV_COLUMNS = ("label", *(f"{axis}{index}" for index in range(21) for axis in "xyz"))
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
           (13, 14, 15, 16), (17, 18, 19, 20))
TIPS = np.array([finger[-1] for finger in FINGERS])
TIP_PAIRS = np.triu_indices(5, k=1)
SVM_ARRAYS = {
    "support": "support_", "vectors": "support_vectors_", "counts": "_n_support",
    "dual": "_dual_coef_", "intercept": "_intercept_", "prob_a": "_probA", "prob_b": "_probB",
}


def extract_features(landmarks):
    """录制格式为腕部平移和等比缩放后的 21 个 XYZ 点。"""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("需要 21 个有效的三维手部关键点。")
    centered = points - points[0]
    scale = np.linalg.norm(centered, axis=1).max()
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("手部关键点的尺度无效。")
    return (centered / scale).reshape(RAW_SIZE)


def _palm_coordinates(poses):
    centered = poses - poses[:, :1, :]
    direction = centered[:, 9]
    palm_scale = np.linalg.norm(direction, axis=1, keepdims=True)
    y_axis = direction / np.maximum(palm_scale, 1e-8)
    across = centered[:, 17] - centered[:, 5]
    x_axis = across - (across * y_axis).sum(axis=1, keepdims=True) * y_axis
    palm_width = np.linalg.norm(x_axis, axis=1, keepdims=True)
    if np.any(palm_scale <= 1e-8) or np.any(palm_width <= 1e-4 * palm_scale):
        raise ValueError("部分手部关键点无法确定掌面，请补录对应手势。")
    x_axis /= palm_width
    z_axis = np.cross(x_axis, y_axis)
    basis = np.stack((x_axis, y_axis, z_axis), axis=2)
    aligned = (centered @ basis) / palm_scale[:, :, None]
    aligned[:, 0] = 0
    aligned[:, 9] = (0, 1, 0)
    return aligned


def _geometry(poses):
    local = _palm_coordinates(poses)
    angles = []
    for finger in FINGERS:
        bones = np.diff(local[:, (0, *finger)], axis=1)
        before, after = -bones[:, :-1], bones[:, 1:]
        lengths = np.linalg.norm(before, axis=2) * np.linalg.norm(after, axis=2)
        cosine = np.sum(before * after, axis=2) / np.maximum(lengths, 1e-8)
        angles.append(np.clip(cosine, -1, 1))

    tips = local[:, TIPS]
    tip_distances = np.linalg.norm(tips[:, TIP_PAIRS[0]] - tips[:, TIP_PAIRS[1]], axis=2)
    thumb_differences = local[:, 5:] - local[:, 4:5]
    thumb_distances = np.linalg.norm(thumb_differences, axis=2)
    # 保留全部指节相对拇指的有符号深度差，以及四个指尖沿掌长方向的差值。
    thumb_depth = thumb_differences[:, :, 2]
    thumb_lengthwise = local[:, TIPS[1:], 1] - local[:, 4:5, 1]
    return np.concatenate((local.reshape(len(local), RAW_SIZE), *angles, tip_distances,
                           thumb_distances, thumb_depth, thumb_lengthwise), axis=1)


def extract_hand_features(landmarks):
    """从已完成左右手对齐的 21 个 XYZ 点生成 124 维特征。"""
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape == (RAW_SIZE,):
        points = points.reshape(21, 3)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("需要 21 个有效的三维手部关键点。")
    return _geometry(points[None])[0]


def _augmented_features(poses, rng):
    local = _palm_coordinates(poses)
    variants = [_geometry(local)]
    count = len(poses)
    for _ in range(3):
        noisy = local.copy()
        for base, *joints in FINGERS:
            pivot = noisy[:, base:base + 1]
            rotation = Rotation.from_rotvec(rng.normal(0, 0.025, size=(count, 3))).as_matrix()
            variation = rng.normal(1, 0.015, size=(count, 1, 1))
            noisy[:, joints] = pivot + ((noisy[:, joints] - pivot) @ rotation) * variation
        noisy *= rng.normal(1, 0.025, size=(count, 1, 1)).astype(np.float32)
        noisy += rng.normal(0, 0.008, size=noisy.shape).astype(np.float32)
        variants.append(_geometry(noisy))
    return np.concatenate(variants)


class LandmarkMLP(nn.Module):
    def __init__(self, num_classes, *, legacy=False):
        super().__init__()
        if legacy:
            self.layers = nn.Sequential(
                nn.Linear(RAW_SIZE, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.20),
                nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.15),
                nn.Linear(64, num_classes),
            )
        else:
            self.layers = nn.Sequential(
                nn.Linear(FEATURE_SIZE, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.20),
                nn.Linear(192, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.12),
                nn.Linear(96, num_classes),
            )

    def forward(self, features):
        return self.layers(features)


class LandmarkRecognizer:
    def __init__(self, model, classes, *, scaler=None, svm=None):
        self.model = model.eval()
        self.classes = tuple(classes)
        self.scaler = scaler
        self.svm = svm

    @classmethod
    def load(cls, path):
        with Path(path).open("rb") as source:
            payload = torch.load(source, map_location="cpu", weights_only=True)
        classes = tuple(payload["classes"])
        version = payload.get("version")
        if (version not in (1, CHECKPOINT_VERSION) or len(classes) < 2
                or any(label not in LETTERS for label in classes)
                or len(set(classes)) != len(classes)):
            raise ValueError("关键点模型的版本或类别映射不匹配。")
        model = LandmarkMLP(len(classes), legacy=version == 1)
        model.load_state_dict(payload["model_state"])
        if version == 1:
            return cls(model, classes)
        scaler = {key: value.numpy() for key, value in payload["scaler"].items()}
        svm = {key: value.numpy() if torch.is_tensor(value) else value
               for key, value in payload["svm"].items()}
        return cls(model, classes, scaler=scaler, svm=svm)

    @torch.inference_mode()
    def probabilities(self, poses):
        raw = np.asarray(poses, dtype=np.float32).reshape(-1, 21, 3)
        if self.scaler is None:
            inputs = torch.from_numpy(raw.reshape(-1, RAW_SIZE))
            return self.model(inputs).softmax(dim=1).numpy().astype(np.float64)

        geometric = _geometry(raw)
        standardized = (geometric - self.scaler["mean"]) / self.scaler["scale"]
        inputs = torch.from_numpy(standardized.astype(np.float32))
        neural = self.model(inputs).softmax(dim=1).numpy()
        svm = self.svm
        # 保存 libsvm 的数值状态，以 weights_only=True 加载，不反序列化 Python 对象。
        kernel = _libsvm.predict_proba(
            np.ascontiguousarray(standardized, dtype=np.float64),
            svm["support"], svm["vectors"], svm["counts"], svm["dual"], svm["intercept"],
            svm["prob_a"], svm["prob_b"], kernel="rbf", gamma=svm["gamma"],
        )
        return MLP_WEIGHT * neural + (1 - MLP_WEIGHT) * kernel

    def predict_top(self, features):
        scores = self.probabilities(features)[0]
        indices = np.argsort(-scores, kind="stable")[:2]
        return [(self.classes[index], float(scores[index])) for index in indices]

    def predict(self, features):
        return self.predict_top(features)[0]


class LandmarkSamples:
    """使用同一把锁保护录制、删除与训练快照。"""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = Lock()
        self._version = None
        self._rows = []
        self._counts = Counter()

    def _refresh(self):
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self._rows = []
            self._counts.clear()
            self._version = None
            return
        version = (stat.st_mtime_ns, stat.st_size)
        if version == self._version:
            return
        with self.path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            if tuple(next(reader, ())) != CSV_COLUMNS:
                raise ValueError("custom_landmarks.csv 的格式不兼容。请先备份并移走该文件，再重新录制 21 个 XYZ 关键点。")
            rows = []
            for row in reader:
                if len(row) != RAW_SIZE + 1 or row[0] not in LETTERS:
                    raise ValueError(f"录制文件第 {reader.line_num} 行的字母或列数无效。请备份文件后重新录制。")
                features = np.asarray(row[1:], dtype=np.float32)
                if not np.isfinite(features).all():
                    raise ValueError(f"录制文件第 {reader.line_num} 行包含无效关键点。")
                rows.append((row[0], features))
        self._rows, self._version = rows, version
        self._counts = Counter(label for label, _ in rows)

    def _write(self, rows):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=self.path.parent,
                                    suffix=".tmp", delete=False) as target:
                temporary = Path(target.name)
                writer = csv.writer(target)
                writer.writerow(CSV_COLUMNS)
                writer.writerows((label, *features) for label, features in rows)
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        stat = self.path.stat()
        self._rows, self._version = rows, (stat.st_mtime_ns, stat.st_size)
        self._counts = Counter(label for label, _ in rows)

    def counts(self):
        with self._lock:
            self._refresh()
            return self._counts.copy()

    def append(self, label, features):
        if label not in LETTERS:
            raise ValueError("请选择有效的手势字母。")
        with self._lock:
            self._refresh()
            self._write([*self._rows, *((label, feature) for feature in features)])

    def delete(self, label=None):
        with self._lock:
            self._refresh()
            remaining = [row for row in self._rows if label is not None and row[0] != label]
            deleted = len(self._rows) - len(remaining)
            if deleted:
                self._write(remaining)
            return deleted

    def training_data(self):
        with self._lock:
            self._refresh()
            if not self._rows:
                raise ValueError("请先录制至少两个不同字母。")
            labels, features = zip(*self._rows)
            return np.stack(features), labels


def train_landmark_model(features, labels, path, epochs=60):
    recorded = set(labels)
    classes = tuple(letter for letter in LETTERS if letter in recorded)
    if len(classes) < 2:
        raise ValueError("请先录制至少两个不同字母，再训练分类模型。")

    index = {label: i for i, label in enumerate(classes)}
    labels = np.tile(np.array([index[label] for label in labels], dtype=np.int64), 4)
    poses = np.asarray(features, dtype=np.float32).reshape(-1, 21, 3)
    scaler = StandardScaler()
    geometry = _augmented_features(poses, np.random.default_rng(42))
    scaler.fit(geometry)
    # 极低方差来自固定轴和追踪噪声，避免标准化把数值误差放大。
    scaler.scale_ = np.maximum(scaler.scale_, 0.008)
    standardized = scaler.transform(geometry)
    inputs = torch.from_numpy(standardized.astype(np.float32, copy=False))
    targets = torch.from_numpy(labels)
    model = LandmarkMLP(len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    counts = torch.bincount(targets).float()
    criterion = nn.CrossEntropyLoss(weight=counts.mean() / counts, label_smoothing=0.035)
    shuffle = torch.Generator().manual_seed(42)
    model.train()
    with torch.enable_grad():
        for _ in range(epochs):
            for batch in torch.randperm(len(inputs), generator=shuffle).split(256):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs[batch]), targets[batch])
                loss.backward()
                optimizer.step()

    with catch_warnings():
        # 训练使用 SVC 的内置概率校准；当前项目依赖仍支持这个参数。
        filterwarnings("ignore", message="The `probability` parameter was deprecated", category=FutureWarning)
        svc = SVC(kernel="rbf", probability=True, C=5.0, class_weight="balanced", random_state=42)
        svc.fit(standardized, labels)
    scaling = {"mean": scaler.mean_, "scale": scaler.scale_}
    svm = {key: np.ascontiguousarray(getattr(svc, attr)) for key, attr in SVM_ARRAYS.items()}
    svm["gamma"] = float(svc._gamma)
    recognizer = LandmarkRecognizer(model, classes, scaler=scaling, svm=svm)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as target:
            temporary = Path(target.name)
        torch.save({
            "version": CHECKPOINT_VERSION, "classes": list(classes), "model_state": model.state_dict(),
            "scaler": {key: torch.from_numpy(value) for key, value in scaling.items()},
            "svm": {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                    for key, value in svm.items()},
        }, temporary)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return recognizer
