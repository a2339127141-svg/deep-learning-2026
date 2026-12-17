"""四次实验共用的已提供工具。无需挖空；与实验脚本放在同一目录。"""
import argparse
import csv
import json
import platform
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def arguments(lab, epochs):
    p = argparse.ArgumentParser(description=f"深度学习实验 {lab}")
    p.add_argument("--epochs", type=int, default=epochs)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    p.add_argument("--out", default=f"outputs/lab{lab}_baseline")
    p.add_argument("--smoke", action="store_true", help="小规模调试，不能代替正式实验")
    return p


def start(args):
    if args.epochs < 1 or args.lr <= 0 or args.batch_size < 1:
        raise ValueError("epochs、lr 和 batch-size 必须为正数")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请改用 --device cpu")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS 不可用，请改用 --device cpu")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} 已有结果，请用 --out 指定新的目录")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), python=platform.python_version(), torch=torch.__version__)
    write_json(out / "config.json", config)
    return out, torch.device(args.device)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_curve(path, rows, keys, ylabel="Loss"):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for key in keys:
        ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], label=key)
    ax.set(xlabel="Epoch", ylabel=ylabel)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def tensor_loader(x, y, batch_size, shuffle=False, seed=42):
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)


def standardize(train, val, test):
    # 统计量只从训练集估计，防止验证集和测试集泄漏。
    mean = train.mean(0)
    std = train.std(0).clamp_min(1e-6)
    return tuple((x - mean) / std for x in (train, val, test))


def update_batch(model, x, y, optimizer, criterion):
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, loader, criterion, device, task):
    model.eval()
    loss_sum = correct = count = 0
    truth, predictions = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        output = model(x)
        loss = criterion(output, y)
        n = y.numel() if task == "sequence" else len(y)
        loss_sum += loss.item() * n
        count += n
        if task == "binary":
            pred = (output >= 0).long()
        elif task in ("multiclass", "sequence"):
            pred = output.argmax(1)
        else:
            pred = output
        if task != "regression":
            correct += (pred == y).sum().item()
            truth.extend(y.reshape(-1).cpu().tolist())
            predictions.extend(pred.reshape(-1).cpu().tolist())
    return loss_sum / count, correct / count if task != "regression" else None, truth, predictions


def fit(model, train, val, test, criterion, optimizer, args, out, device,
        task="multiclass", step=update_batch):
    history, best_loss, best_epoch = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            loss = step(model, x, y, optimizer, criterion)
            if not np.isfinite(loss):
                raise RuntimeError("损失非有限值：检查学习率、输入尺度和空缺实现")
            n = y.numel() if task == "sequence" else len(y)
            total += loss * n
            count += n
        vl, va, _, _ = evaluate(model, val, criterion, device, task)
        row = dict(epoch=epoch, train_loss=total / count, val_loss=vl)
        if va is not None:
            row["val_accuracy"] = va
        history.append(row)
        if vl < best_loss:
            best_loss, best_epoch = vl, epoch
            torch.save(model.state_dict(), out / "best.pt")
        print(row)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    tl, ta, truth, pred = evaluate(model, test, criterion, device, task)
    save_csv(out / "history.csv", history)
    save_curve(out / "loss.png", history, ["train_loss", "val_loss"])
    metrics = dict(best_epoch=best_epoch, best_val_loss=best_loss, test_loss=tl,
                   test_accuracy=ta, smoke=args.smoke,
                   train_samples=len(train.dataset), val_samples=len(val.dataset),
                   test_samples=len(test.dataset),
                   parameters=sum(p.numel() for p in model.parameters()))
    if ta is not None:
        save_curve(out / "accuracy.png", history, ["val_accuracy"], "Accuracy")
    if task in ("binary", "multiclass"):
        nclass = 2 if task == "binary" else max(truth + pred) + 1
        cm = np.zeros((nclass, nclass), dtype=int)
        for y, p in zip(truth, pred):
            cm[int(y), int(p)] += 1
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set(xlabel="Predicted", ylabel="True", xticks=range(nclass), yticks=range(nclass))
        fig.tight_layout()
        fig.savefig(out / "confusion.png", dpi=160)
        plt.close(fig)
        save_csv(out / "predictions.csv", [dict(index=i, true=y, predicted=p)
                                          for i, (y, p) in enumerate(zip(truth, pred))])
    write_json(out / "metrics.json", metrics)
    return metrics
