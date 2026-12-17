"""实验三 全连接网络与卷积神经网络分类
姓名：陈少庆  学号：0243124065  班级：电信产教1班  日期：2026-11-28
补全带编号的 TODO，保留编号注释。运行方法见对应实验说明。
"""
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from lab_utils import arguments, start, standardize, tensor_loader, fit


class IrisMLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        # TODO L3-01：构建 4→hidden→3 的网络，中间使用 ReLU
        self.net = nn.Sequential(nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        # END TODO L3-01

    def forward(self, x):
        # TODO L3-02：返回三分类 logits，形状 [B,3]
        return self.net(x)
        # END TODO L3-02


class SmallCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # TODO L3-03：创建 channels→16 的 3×3 卷积，padding=1
        self.conv1 = nn.Conv2d(channels, 16, 3, padding=1)
        # END TODO L3-03
        # TODO L3-04：创建 16→32 的 3×3 卷积，padding=1
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        # END TODO L3-04
        self.pool = nn.MaxPool2d(2)
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        # TODO L3-05：创建展平后 32×4×4 到 10 类的线性层
        self.fc = nn.Linear(32 * 4 * 4, 10)
        # END TODO L3-05

    def forward(self, x):
        # TODO L3-06：两次执行卷积、ReLU、2×2 最大池化
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        # END TODO L3-06
        # TODO L3-07：自适应池化后保留批次维展平，并输出 logits
        x = self.avgpool(x).flatten(1)
        return self.fc(x)
        # END TODO L3-07


def iris_loaders(args):
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    data = load_iris()
    x = torch.tensor(data.data, dtype=torch.float32)
    y = torch.tensor(data.target, dtype=torch.long)
    a, rest = train_test_split(list(range(150)), test_size=.4,
                              stratify=data.target, random_state=args.seed)
    b, c = train_test_split(rest, test_size=.5,
                           stratify=data.target[rest], random_state=args.seed)
    train_x, val_x, test_x = standardize(x[a], x[b], x[c])
    return (tensor_loader(train_x, y[a], args.batch_size, True, args.seed),
            tensor_loader(val_x, y[b], args.batch_size),
            tensor_loader(test_x, y[c], args.batch_size))


def image_loaders(args):
    from torchvision import datasets, transforms
    channels, size = (1, 28) if args.dataset == "mnist" else (3, 32)
    # TODO L3-08：转为张量，再用各通道 mean=0.5、std=0.5 做固定归一化
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * channels, (0.5,) * channels),
    ])
    # END TODO L3-08
    if args.smoke:
        # 只检验形状和训练链路，不下载数据；结果不能当成真实数据集性能。
        train = datasets.FakeData(64, (channels,size,size), 10, transform, random_offset=0)
        val = datasets.FakeData(32, (channels,size,size), 10, transform, random_offset=1000)
        test = datasets.FakeData(32, (channels,size,size), 10, transform, random_offset=2000)
    else:
        cls = datasets.MNIST if args.dataset == "mnist" else datasets.CIFAR10
        full = cls(args.data_root, train=True, download=args.download, transform=transform)
        test = cls(args.data_root, train=False, download=args.download, transform=transform)
        ids = torch.randperm(len(full), generator=torch.Generator().manual_seed(args.seed))
        nval = 5000
        val = Subset(full, ids[:nval].tolist())
        train_ids = ids[nval:]
        if args.train_limit:
            train_ids = train_ids[:args.train_limit]
        train = Subset(full, train_ids.tolist())
    g = torch.Generator().manual_seed(args.seed)
    return (DataLoader(train, args.batch_size, shuffle=True, generator=g, num_workers=0),
            DataLoader(val, args.batch_size, num_workers=0),
            DataLoader(test, args.batch_size, num_workers=0))


def main():
    parser = arguments(3, 5)
    parser.set_defaults(lr=.001)
    parser.add_argument("--dataset", choices=["iris", "mnist", "cifar10"], default="iris")
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--train-limit", type=int, default=5000, help="图像训练集上限；0 表示全部")
    args = parser.parse_args()
    if args.hidden < 1 or args.train_limit < 0:
        parser.error("hidden 必须为正数；train-limit 不能为负")
    if args.smoke:
        args.epochs = 1
    out, device = start(args)
    if args.dataset == "iris":
        loaders = iris_loaders(args)
        model = IrisMLP(args.hidden).to(device)
    else:
        loaders = image_loaders(args)
        model = SmallCNN(1 if args.dataset == "mnist" else 3).to(device)
    # TODO L3-09：选择接收多分类 logits 和整数标签的损失函数
    criterion = nn.CrossEntropyLoss()
    # END TODO L3-09
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(fit(model, *loaders, criterion, optimizer, args, out, device))


if __name__ == "__main__":
    main()
