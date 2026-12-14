# -*- coding: utf-8 -*-
"""
day10 · 优化器对比：SGD / Momentum / Nesterov / Adam / AdamW / RMSprop

任务顺序：1 手写一步 SGD 对齐库 → 2 单步位移看三种更新规则 → 3 病态函数上的轨迹图
        → 4 真实数据六组 6 轮 → 5 lr 敏感性 + weight decay 耦合 → 6 收束结论

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     Windows 上整脚本包在 main() 里（day9 的 spawn 坑，别删）。
"""
import os, json, time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")          # 不弹窗，只存图（Windows 上 plt.show() 会卡住）
import matplotlib.pyplot as plt

DATA_ROOT = r"D:\cv_study\data\pets_voc"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "notes")
os.makedirs(OUT_DIR, exist_ok=True)

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ============================================================
# 抄读材料：模型 / 数据 / 一轮训练（day8 的结构，不用你填）
# ============================================================
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """97,938 参数，和 day8 完全一致 —— 只换优化器，别的不动。"""

    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_opt(name, params, lr=1e-3, wd=0.0, mom=0.9):
    """一个名字 → 一个优化器对象。改超参就改这里，别在循环里到处改。"""
    if name == "SGD":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd)
    if name == "Momentum":
        return torch.optim.SGD(params, lr=lr, momentum=mom, weight_decay=wd)
    if name == "Nesterov":
        return torch.optim.SGD(params, lr=lr, momentum=mom, nesterov=True, weight_decay=wd)
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "RMSprop":
        return torch.optim.RMSprop(params, lr=lr, weight_decay=wd)
    raise ValueError(name)


def train_one(name, lr, epochs, dev, tl, vl, crit, wd=0.0, mom=0.9, tag=""):
    """同 seed、同数据、同模型，只换优化器。返回每轮的 (tr_loss, tr_acc, va_loss, va_acc)。"""
    torch.manual_seed(0)                       # 每次实验从同一个初始权重出发
    model = SmallCNN().to(dev)
    opt = build_opt(name, model.parameters(), lr, wd, mom)
    hist = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total = correct = 0
        ls = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            ls += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
        model.eval()
        vt = vc = vl_sum = 0.0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                out = model(x)
                vl_sum += crit(out, y).item() * x.size(0)
                vc += (out.argmax(1) == y).sum().item()
                vt += x.size(0)
        hist.append(dict(ep=ep, tr_loss=ls / total, tr_acc=correct / total,
                         va_loss=vl_sum / vt, va_acc=vc / vt))
    wnorm = sum(p.detach().pow(2).sum().item() for p in model.parameters()) ** 0.5
    print(f"  {tag or name:<10} lr={lr:<7} wd={wd:<6} | "
          + " ".join(f"ep{h['ep']}:{h['tr_loss']:.3f}/{h['va_acc']:.4f}" for h in hist)
          + f" | 权重模 {wnorm:.3f} | {time.time() - t0:.1f}s")
    return hist, wnorm, model


# ============================================================
# 任务 1：手写一步 SGD，和 torch.optim.SGD 对一下
# ============================================================
def task1(dev):
    print("\n--- 任务 1: 手写一步 SGD vs torch.optim.SGD ---")
    torch.manual_seed(0)
    w = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    # 空1：算一次"假损失"的梯度，然后手写更新 w = w - lr * w.grad
    #   提示：loss = (w ** 2).sum()  →  w.grad = 2w；lr 取 0.1
    #   然后另起一个张量 w2，用 torch.optim.SGD(lr=0.1) 走一步，比两组数是否逐位相同
    loss = (w ** 2).sum()
    loss.backward()
    with torch.no_grad():
        w -= 0.1 * w.grad

    w2 = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    opt = torch.optim.SGD([w2], lr=0.1)
    opt.zero_grad()
    loss = (w2 ** 2).sum()
    loss.backward()
    opt.step()

    print("  手写一步:", [round(v, 6) for v in w.detach().tolist()])
    print("  库  一步:", [round(v, 6) for v in w2.detach().tolist()])
    print("  逐位相同:", torch.allclose(w, w2))
    # 期望：起点 [1,-2,3] → [0.8, -1.6, 2.4]（2w = [2,-4,6]，乘 lr 0.1）


# ============================================================
# 任务 2：梯度"恒为 5"时，三种规则每步挪多远
# ============================================================
def task2():
    print("\n--- 任务 2: 梯度恒为 5，看单步位移 ---")
    g_const = 5.0
    for kind in ("SGD", "Momentum", "Adam"):
        w = torch.tensor([0.0])
        v = torch.zeros(1)
        m = torch.zeros(1)
        s = torch.zeros(1)
        steps = []
        for t in range(1, 6):
            # 空2：按讲义第二节的公式手算三种规则的 w
            #   SGD:      w = w - lr * g
            #   Momentum: v = mom*v + g;  w = w - lr * v
            #   Adam:     m = 0.9*m + 0.1*g; s = 0.999*s + 0.001*g**2
            #             w = w - lr * (m/(1-0.9**t)) / (sqrt(s/(1-0.999**t)) + 1e-8)
            #   lr：SGD/Momentum 用 1e-2；Adam 用 1e-3（自适应系本来就该小 10 倍）
            if kind == "SGD":
                w -= 1e-2 * g_const
            elif kind == "Momentum":
                v = 0.9 * v + g_const
                w -= 1e-2 * v
            elif kind == "Adam":
                m = 0.9 * m + 0.1 * g_const
                s = 0.999 * s + 0.001 * g_const**2
                w -= 1e-3 * (m/(1-0.9**t)) / (torch.sqrt(s/(1-0.999**t)) + 1e-8)
            else:
                raise ValueError(kind)
            steps.append(round(w.item(), 5))
        print(f"  {kind:<9} 5 步累计位移: {steps}")
    # 期望：SGD [-0.05,-0.1,-0.15,-0.2,-0.25]（等距）
    #      Momentum 越来越快，到 [-0.05,-0.145,-0.2805,-0.45245,-0.6572]
    #      Adam [-0.001,...,-0.005]（每步几乎一样长：步长≈lr，和梯度大小无关）


# ============================================================
# 任务 3：病态二次函数上的轨迹（为什么 SGD 会"之字形"）
# ============================================================
def f2d(x, y):
    return x ** 2 + 50.0 * y ** 2          # x 方向平缓，y 方向陡 50 倍


def grad2d(x, y):
    return torch.tensor([2.0 * x, 100.0 * y])


def task3():
    print("\n--- 任务 3: 病态函数上的轨迹 ---")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    xs = torch.linspace(-1.2, 1.2, 120)
    X, Y = torch.meshgrid(xs, xs, indexing="xy")
    Z = f2d(X, Y)
    trajs = {}
    for i, (kind, color) in enumerate((("SGD", "tab:red"), ("Momentum", "tab:blue"),
                                       ("Adam", "tab:green"))):
        p = torch.tensor([1.0, 1.0])
        v, m, s = torch.zeros(2), torch.zeros(2), torch.zeros(2)
        path = [p.clone()]
        for t in range(1, 41):
            g = grad2d(p[0].item(), p[1].item())
            # 空3：写三种规则各一步（公式同任务 2），lr 都取 1e-2
            if kind == "SGD":
                p -= 1e-2 * g   
            elif kind == "Momentum":
                v = 0.9 * v + g
                p -= 1e-2 * v
            elif kind == "Adam":
                m = 0.9 * m + 0.1 * g
                s = 0.999 * s + 0.001 * g**2
                p -= 1e-2 * (m/(1-0.9**t)) / (torch.sqrt(s/(1-0.999**t)) + 1e-8)
            else:
                raise ValueError(kind)
            path.append(p.clone())
        P = torch.stack(path)
        trajs[kind] = P
        axes[i].contour(X.numpy(), Y.numpy(), Z.numpy(), levels=12, cmap="Greys", linewidths=0.6)
        axes[i].plot(P[:, 0].numpy(), P[:, 1].numpy(), "-o", ms=3, lw=1.2, color=color)
        axes[i].set_title(f"{kind}  lr=1e-2")
        axes[i].set_xlabel("x (flat dir)")
        axes[i].set_ylabel("y (steep dir, curvature 50x)")
        axes[i].set_xlim(-1.25, 1.25)
        axes[i].set_ylim(-1.25, 1.25)
        axes[i].grid(alpha=0.3)
        print(f"  {kind}: 40 步后 ({P[-1,0]:.4f}, {P[-1,1]:.4f})，最小 f = "
              f"{min(f2d(P[:,0], P[:,1])):.5f}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "day10_optimizer_trajectory.png"), dpi=130)
    plt.close()
    print("  已存 notes/day10_optimizer_trajectory.png")
    return trajs
    # 期望：SGD 收敛到 (0.4457, 0.0000)，最小 f≈0.199（y 方向被震荡卡住）
    #      Momentum (0.0497, 0.1258)，最小 f≈0.001（惯性把 y 方向推过去了）
    #      Adam lr=1e-2 (0.6198, 0.6198)，最小 f≈19.59（步长≈lr 与梯度无关，lr 大了照样冲过头）


# ============================================================
# 任务 4：真实数据上六组优化器各 6 轮
# ============================================================
def task4(dev, tl, vl):
    print("\n--- 任务 4: 六组优化器 6 轮（同 seed / 同模型 / 同数据）---")
    crit = nn.CrossEntropyLoss()
    runs = [("SGD", 1e-2), ("Momentum", 1e-2), ("Nesterov", 1e-2),
            ("Adam", 1e-3), ("AdamW", 1e-3), ("RMSprop", 1e-3)]
    res = {}
    for name, lr in runs:
        # 空4：调 train_one，把结果存进 res[name]
        hist, wnorm, _ = train_one(name, lr, 6, dev, tl, vl, crit)
        res[name] = hist


    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for name, lr in runs:
        h = res[name]
        ax[0].plot([d["ep"] for d in h], [d["tr_loss"] for d in h], "-o", label=f"{name} (lr={lr})")
        ax[1].plot([d["ep"] for d in h], [d["va_acc"] for d in h], "-o", label=f"{name} (lr={lr})")
    ax[0].set_title("train loss")
    ax[1].set_title("val acc")
    ax[0].set_xlabel("epoch")
    ax[1].set_xlabel("epoch")
    ax[0].grid(alpha=0.3)
    ax[1].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "day10_optimizer_curves.png"), dpi=130)
    plt.close()
    print("  已存 notes/day10_optimizer_curves.png")

    for name, lr in runs:
        best = max(res[name], key=lambda d: d["va_acc"])
        print(f"  {name:<9} 第 6 轮 tr_loss {res[name][-1]['tr_loss']:.3f}，"
              f"best val {best['va_acc']:.4f}（ep{best['ep']}，{round(best['va_acc']*141)}/141）")
    return res
    # 期望（会有 ±1~2 张的抖动）：6 轮末 tr_loss 最低的是 Adam/AdamW（≈0.653），最高的是 Momentum（≈0.69）；
    #   best val 大致 0.65~0.68，全猜狗基线是 0.6383


# ============================================================
# 任务 5：lr 敏感性 + weight decay 的耦合
# ============================================================
def task5(dev, tl, vl):
    print("\n--- 任务 5: lr 敏感性 + weight decay 耦合 ---")
    crit = nn.CrossEntropyLoss()
    for name, lrs in (("SGD", [1e-1, 1e-2, 1e-3]), ("Adam", [1e-2, 1e-3, 1e-4])):
        for lr in lrs:
            # 空5：每个 lr 只跑 2 轮，记录最后一轮 val_acc 和权重模
            hist, wnorm, _ = train_one(name, lr, 2, dev, tl, vl, crit)
            print(f"  {name:<9} lr={lr:.3f} 第 2 轮 val_acc {hist[-1]['va_acc']:.4f}，权重模 {wnorm:.4f}")



    print("\n  weight decay 的耦合（wd=1e-2，3 轮）")
    for name in ("Adam", "AdamW"):
        # 空6：wd 传 1e-2 各跑 3 轮，重点是最后的"权重模"
        hist, wnorm, _ = train_one(name, 1e-3, 3, dev, tl, vl, crit, wd=1e-2)
        print(f"  {name:<9} wd=1e-2 第 3 轮 val_acc {hist[-1]['va_acc']:.4f}，权重模 {wnorm:.4f}")
    # 期望：Adam wd=1e-2 的权重模 ≈16.3，AdamW 同样 wd ≈18.0
    #   同样 wd，Adam 缩得更狠 —— 因为 wd 进了梯度、又被 1/sqrt(v) 放大；AdamW 直接把 wd 乘在权重上（解耦）


# ============================================================
# 任务 6：把结论写成字（能背出来才算过）
# ============================================================
def task6():
    print("\n--- 任务 6: 结论 ---")
    # 空7 结论：按"步长机制 → 看哪个指标 → wd 耦合 → 本机实测"的顺序写
    print("  1. 判断收敛要看 train loss；val acc 在 141 张上会因为预测整体翻面而剧烈跳动")
    print("  2. 同样的 lr，Adam 一步挪的相对距离更大（每个参数除以自己的梯度尺度），但 lr 给大了照样炸")
    print("  3. Adam 里的 weight_decay 被自适应步长放大，要真衰减就用 AdamW")
    print("  4. AdamW 里的 weight_decay 不会被自适应步长放大，所以更稳定")
    print('SGD 的甜区在 1e-2：1e-1 太猛（ep1 loss 0.936，抖动大），1e-3 太慢（ep2 loss 0.686，欠训练）')
    print('Adam 的 lr=1e-2 已经发散 —— 但 train_loss 只要 0.687，看着还行，靠"权重模 25.34"才抓出来 → 判断发散要看权重模，不要只看 loss')
    print('权重模的健康区是 17.8~18.0（初始量级）。凡是跑到 25 以上，不管 loss 多好看，基本都是 lr 太大了')    



def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_tf)
    va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)
    tl = DataLoader(tr, batch_size=32, shuffle=True, num_workers=0)
    vl = DataLoader(va, batch_size=32, shuffle=False, num_workers=0)
    print("数据:", len(tr), len(va), "| 参数:", sum(p.numel() for p in SmallCNN().parameters()))

    task1(dev)
    task2()
    task3()
    res = task4(dev, tl, vl)
    task5(dev, tl, vl)
    task6()


if __name__ == "__main__":
    main()
