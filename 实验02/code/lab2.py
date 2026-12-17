"""实验二 多元线性回归与逻辑回归
姓名：陈少庆  学号：0243124065  班级：电信产教1班  日期：2026-11-28
补全带编号的 TODO，保留编号注释。运行方法见对应实验说明。
"""
import torch
from torch import nn
from lab_utils import arguments, start, standardize, tensor_loader, fit


class RegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO L2-01：创建输入为 3、输出为 1 的线性层
        self.linear = nn.Linear(3, 1)
        # END TODO L2-01

    def forward(self, x):
        # TODO L2-02：返回形状 [B] 的连续预测值
        return self.linear(x).squeeze(-1)
        # END TODO L2-02


class LogisticModel(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO L2-03：创建输入为 3、输出为 1 的线性层
        self.linear = nn.Linear(3, 1)
        # END TODO L2-03

    def forward(self, x):
        # TODO L2-04：返回形状 [B] 的原始 logits，不在这里计算 sigmoid
        return self.linear(x).squeeze(-1)
        # END TODO L2-04


def train_step(model, x, y, optimizer, criterion):
    # TODO L2-05：清空梯度，前向计算并得到标量损失 loss
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    # END TODO L2-05
    # TODO L2-06：反向传播并更新参数
    loss.backward()
    optimizer.step()
    # END TODO L2-06
    return loss.item()


def main():
    parser = arguments(2, 30)
    parser.add_argument("--task", choices=["regression", "binary"], default="regression")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 2
    out, device = start(args)
    x = torch.randn(1000, 3) * torch.tensor([1., 5., .2])
    if args.task == "regression":
        y = x @ torch.tensor([2., -.5, 4.]) + 1 + .2*torch.randn(1000)
        model = RegressionModel().to(device)
        # TODO L2-07：选择多元线性回归使用的均方误差损失
        criterion = nn.MSELoss()
        # END TODO L2-07
    else:
        y = (x @ torch.tensor([1.5, -.4, 3.]) + .8*torch.randn(1000) > 0).float()
        model = LogisticModel().to(device)
        # TODO L2-08：选择直接接收 logits 的二分类交叉熵损失
        criterion = nn.BCEWithLogitsLoss()
        # END TODO L2-08
    indices = torch.randperm(1000)
    a, b, c = indices[:600], indices[600:800], indices[800:]
    train_x, val_x, test_x = standardize(x[a], x[b], x[c])
    if args.smoke:
        train_x, a = train_x[:64], a[:64]
    train = tensor_loader(train_x, y[a], args.batch_size, True, args.seed)
    val = tensor_loader(val_x, y[b], args.batch_size)
    test = tensor_loader(test_x, y[c], args.batch_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    metrics = fit(model, train, val, test, criterion, optimizer, args, out, device,
                  task=args.task, step=train_step)
    print(metrics)


if __name__ == "__main__":
    main()
