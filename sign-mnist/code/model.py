"""Sign-MNIST 的 CNN 模型定义（与 MNIST 同源，CPU 友好）。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import NUM_CLASSES


class SignCNN(nn.Module):
    """经典两层卷积网络：28×28 -> 池化 14×14 -> 7×7 -> 全连接分类。"""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # (B,32,14,14)
        x = self.pool(F.relu(self.conv2(x)))   # (B,64,7,7)
        x = torch.flatten(x, 1)                # (B,64*7*7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class SignCNNDeep(nn.Module):
    """可选：三层卷积的更强基线，参数量仍很小。"""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 14×14
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                   # 7×7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str = "simple", num_classes: int = NUM_CLASSES):
    """按名称构建模型。name: simple | deep"""
    models = {"simple": SignCNN, "deep": SignCNNDeep}
    if name not in models:
        raise ValueError(f"未知模型 {name}，可选：{list(models.keys())}")
    return models[name](num_classes=num_classes)


if __name__ == "__main__":
    for name in ("simple", "deep"):
        m = build_model(name)
        n = sum(p.numel() for p in m.parameters())
        out = m(torch.randn(2, 1, 28, 28))
        print(f"{name}: 参数量 {n:,}, 输出形状 {tuple(out.shape)}")
