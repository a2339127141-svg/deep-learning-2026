"""实验四 RNN 与 LSTM 字符级文本生成
姓名：陈少庆  学号：0243124065  班级：电信产教1班  日期：2026-11-28
补全带编号的 TODO，保留编号注释。运行方法见对应实验说明。
"""
from pathlib import Path
import math
import torch
from torch import nn
from lab_utils import arguments, start, tensor_loader, fit, write_json


def windows(ids, seq_len):
    xs, ys = [], []
    for i in range(0, len(ids)-seq_len, seq_len):
        # TODO L4-01：输入取连续 seq_len 个字符，目标整体右移一位
        xs.append(ids[i:i+seq_len])
        ys.append(ids[i+1:i+seq_len+1])
        # END TODO L4-01
    if not xs:
        raise ValueError("序列过短，请减小 seq-len 或增加语料")
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


class CharModel(nn.Module):
    def __init__(self, vocab_size, hidden, layers, kind):
        super().__init__()
        # TODO L4-02：将字符编号映射成 32 维向量
        self.embedding = nn.Embedding(vocab_size, 32)
        # END TODO L4-02
        if kind == "rnn":
            # TODO L4-03：构建 nn.RNN，输入 32 维，指定 hidden、layers 和 batch_first
            self.rnn = nn.RNN(32, hidden, layers, batch_first=True)
            # END TODO L4-03
        else:
            # TODO L4-04：构建参数对应的 nn.LSTM
            self.rnn = nn.LSTM(32, hidden, layers, batch_first=True)
            # END TODO L4-04
        # TODO L4-05：将 hidden 维输出投影到词表大小
        self.fc = nn.Linear(hidden, vocab_size)
        # END TODO L4-05

    def tokens(self, ids, state=None):
        # TODO L4-06：嵌入后送入循环层，返回每步 logits [B,T,V] 和新状态
        out, state = self.rnn(self.embedding(ids), state)
        return self.fc(out), state
        # END TODO L4-06

    def forward(self, ids):
        logits, _ = self.tokens(ids)
        # TODO L4-07：变为交叉熵要求的 [B,V,T]
        return logits.transpose(1, 2)
        # END TODO L4-07


def train_step(model, x, y, optimizer, criterion):
    optimizer.zero_grad()
    # TODO L4-08：计算所有时间步的交叉熵并反向传播
    loss = criterion(model(x), y)
    loss.backward()
    # END TODO L4-08
    # TODO L4-09：在更新前将梯度范数裁剪到 1.0
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    # END TODO L4-09
    optimizer.step()
    return loss.item()


@torch.no_grad()
def generate(model, prompt, stoi, itos, length, temperature, device):
    model.eval()
    ids = torch.tensor([[stoi.get(c, 0) for c in prompt]], device=device)
    state, result = None, prompt
    for _ in range(length):
        logits, state = model.tokens(ids, state)
        # TODO L4-10：取末时间步 logits，按 temperature 缩放并 softmax 后抽样
        probs = torch.softmax(logits[:, -1, :] / temperature, dim=-1)
        ids = torch.multinomial(probs, 1)
        # END TODO L4-10
        result += itos[ids.item()]
    return result


def main():
    parser = arguments(4, 10)
    parser.set_defaults(lr=.003)
    parser.add_argument("--model", choices=["rnn", "lstm"], default="lstm")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=.8)
    parser.add_argument("--prompt", default="今天")
    parser.add_argument("--corpus", default=str(Path(__file__).with_name("corpus.txt")))
    args = parser.parse_args()
    if min(args.hidden, args.layers, args.seq_len, args.temperature) <= 0 or not args.prompt:
        parser.error("hidden、layers、seq-len、temperature 必须为正，prompt 不能为空")
    if args.smoke:
        args.epochs = 1
    out, device = start(args)
    lines = Path(args.corpus).read_text(encoding="utf-8").splitlines(keepends=True)
    n = len(lines)
    parts = ["".join(lines[:int(.7*n)]), "".join(lines[int(.7*n):int(.85*n)]),
             "".join(lines[int(.85*n):])]
    itos = ["<unk>"] + sorted(set(parts[0]))
    stoi = {c:i for i,c in enumerate(itos)}
    write_json(out / "vocab.json", itos)
    loaders = []
    for i, text in enumerate(parts):
        x, y = windows([stoi.get(c, 0) for c in text], args.seq_len)
        if args.smoke:
            x, y = x[:32], y[:32]
        loaders.append(tensor_loader(x, y, args.batch_size, i == 0, args.seed))
    model = CharModel(len(itos), args.hidden, args.layers, args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    metrics = fit(model, *loaders, criterion, optimizer, args, out, device,
                  task="sequence", step=train_step)
    metrics["test_perplexity"] = math.exp(metrics["test_loss"])
    metrics["unknown_rates"] = [sum(c not in stoi for c in text)/len(text) for text in parts]
    write_json(out / "metrics.json", metrics)
    samples = []
    for j in range(3):
        torch.manual_seed(args.seed + j)
        text = generate(model, args.prompt, stoi, itos, 100, args.temperature, device)
        samples.append(f"样例 {j+1}，采样 seed={args.seed+j}\n{text}")
    (out / "generated.txt").write_text("\n\n".join(samples), encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
