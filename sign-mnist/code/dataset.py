"""Sign-MNIST 数据加载模块。

数据集为 CSV：每行 = 1 个标签 + 784 个像素值（28×28 灰度）。
标签 0~24 对应 A-Y 共 24 个字母，跳过 J 和 Z（动态手势无法用静态图表示）。

标签映射规则（关键，极易出错）：
    label 0~8   -> A~I   （chr(65 + label)）
    label 9~24  -> K~Y   （chr(65 + label + 1)，因为跳过了 J）
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_SIZE = 28
NUM_CLASSES = 24


def label_to_letter(index: int) -> str:
    """把模型索引 0~23 还原为字母（跳过 J）。

    索引 0~8 -> A~I，索引 9~23 -> K~Y。
    注意这里的入参是模型输出索引，不是 CSV 里的原始标签。
    """
    index = int(index)
    if index < 0 or index >= NUM_CLASSES:
        raise ValueError(f"模型索引超出范围 0~23：{index}")
    offset = index if index < 9 else index + 1
    return chr(ord("A") + offset)


def csv_label_to_letter(label: int) -> str:
    """把 CSV 原始标签(0~8,10~24)还原为字母。"""
    label = int(label)
    if label == 9:
        raise ValueError("CSV 中不存在标签 9（J 被跳过）")
    return label_to_letter(LABEL_TO_INDEX[label])


LETTERS = [label_to_letter(i) for i in range(NUM_CLASSES)]

# 模型输出索引 0~23 与 CSV 真实标签的对应关系。
# 注意 CSV 里没有标签 9（J 被跳过），所以索引 9 对应真实标签 10。
# 可视化与混淆矩阵必须用这个列表，不能用 range(24)，否则字母会错位。
LABELS = [i if i < 9 else i + 1 for i in range(NUM_CLASSES)]

# 真实标签 -> 模型索引的映射。训练时模型输出 0~23，
# 所以必须把 CSV 标签(0~8,10~24)转成 0~23，否则 CrossEntropyLoss 会越界。
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}


def load_csv(csv_path: str | Path):
    """读取 CSV，返回 (images, labels)。

    images: uint8 numpy 数组，形状 (N, 1, 28, 28)
    labels: int64 numpy 数组，形状 (N,)
    """
    df = pd.read_csv(csv_path)
    labels = df.iloc[:, 0].to_numpy(dtype=np.int64)
    pixels = df.iloc[:, 1:].to_numpy(dtype=np.uint8)
    images = pixels.reshape(-1, 1, IMAGE_SIZE, IMAGE_SIZE)
    return images, labels


def get_transforms(train: bool):
    """训练期做轻量数据增强，测试期只做归一化。"""
    if train:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.ColorJitter(brightness=0.35, contrast=0.35),
            transforms.RandomAffine(
                degrees=15, translate=(0.1, 0.1), scale=(0.82, 1.15)
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


class SignMNISTDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool = False):
        self.images = images
        self.labels = labels
        self.transform = get_transforms(train=train)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # ToPILImage 需要二维 (H, W)，不能传 CHW 的 (1, 28, 28)
        image = self.transform(self.images[idx].squeeze(0))
        # 把 CSV 真实标签映射为模型索引 0~23
        label = torch.tensor(LABEL_TO_INDEX[int(self.labels[idx])], dtype=torch.long)
        return image, label


def get_dataloaders(data_dir, batch_size=64, val_ratio=0.1, seed=42, num_workers=0):
    """加载 CSV 并划分 train / val / test 三个 DataLoader。"""
    data_dir = Path(data_dir)
    train_csv = data_dir / "sign_mnist_train.csv"
    test_csv = data_dir / "sign_mnist_test.csv"

    for p in (train_csv, test_csv):
        if not p.exists():
            raise FileNotFoundError(
                f"找不到 {p}。请把 sign_mnist_train.csv 与 sign_mnist_test.csv 放到 {data_dir}"
            )

    train_imgs, train_lbls = load_csv(train_csv)
    test_imgs, test_lbls = load_csv(test_csv)

    # 从训练集分层抽样出验证集
    tr_idx, va_idx = train_test_split(
        np.arange(len(train_lbls)),
        test_size=val_ratio,
        random_state=seed,
        stratify=train_lbls,
    )

    train_set = SignMNISTDataset(train_imgs[tr_idx], train_lbls[tr_idx], train=True)
    val_set = SignMNISTDataset(train_imgs[va_idx], train_lbls[va_idx], train=False)
    test_set = SignMNISTDataset(test_imgs, test_lbls, train=False)

    loaders = {
        "train": DataLoader(train_set, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers),
        "val": DataLoader(val_set, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers),
        "test": DataLoader(test_set, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers),
    }
    sizes = {"train": len(train_set), "val": len(val_set), "test": len(test_set)}
    return loaders, sizes


if __name__ == "__main__":
    print("标签映射：")
    for i, ch in enumerate(LETTERS):
        print(f"  {i:2d} -> {ch}")
