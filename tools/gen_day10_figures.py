# -*- coding: utf-8 -*-
r"""day10 教学图生成脚本（可复现）
产出两张图：
  notes/day10_optimizer_trajectory.png  三种优化器在 f=x^2+50y^2 上的 40 步轨迹（lr=1e-2）
  notes/day10_optimizer_curves.png      六组优化器在猫狗数据上各 6 轮的 train_loss / val_acc

用法：
  Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
  & D:\Anaconda\anaconda3\python.exe D:\cv_study\tools\gen_day10_figures.py
注意：图上文字全部用英文，中文在默认字体下会缺字形（day9 踩过 Glyph missing from font）。
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_ROOT = r"D:\cv_study\data\pets_voc"
OUT = r"D:\cv_study\notes"
os.makedirs(OUT, exist_ok=True)

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
val_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

# ---------------- ① 轨迹图 ----------------
def f2d(x, y):
    return x ** 2 + 50.0 * y ** 2


def grad2d(x, y):
    return torch.tensor([2.0 * x, 100.0 * y])


def traj(kind, steps=40, lr=1e-2, mom=0.9):
    p = torch.tensor([1.0, 1.0])
    v, m, s = torch.zeros(2), torch.zeros(2), torch.zeros(2)
    path = [p.clone()]
    for t in range(1, steps + 1):
        g = grad2d(p[0].item(), p[1].item())
        if kind == "SGD":
            p = p - lr * g
        elif kind == "Momentum":
            v = mom * v + g
            p = p - lr * v
        else:
            m = 0.9 * m + 0.1 * g
            s = 0.999 * s + 0.001 * g * g
            mh = m / (1 - 0.9 ** t)
            sh = s / (1 - 0.999 ** t)
            p = p - lr * mh / (sh.sqrt() + 1e-8)
        path.append(p.clone())
    return torch.stack(path)


fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
xs = torch.linspace(-1.2, 1.2, 120)
X, Y = torch.meshgrid(xs, xs, indexing="xy")
Z = f2d(X, Y)
for i, (kind, c) in enumerate((("SGD", "tab:red"), ("Momentum", "tab:blue"), ("Adam", "tab:green"))):
    P = traj(kind)
    ax[i].contour(X.numpy(), Y.numpy(), Z.numpy(), levels=12, cmap="Greys", linewidths=0.6)
    ax[i].plot(P[:, 0].numpy(), P[:, 1].numpy(), "-o", ms=3, lw=1.2, color=c)
    ax[i].set_title(f"{kind}  lr=1e-2")
    ax[i].set_xlabel("x (flat dir)")
    ax[i].set_ylabel("y (steep dir, curvature 50x)")
    ax[i].set_xlim(-1.25, 1.25)
    ax[i].set_ylim(-1.25, 1.25)
    ax[i].grid(alpha=0.3)
    print(f"{kind}: end=({P[-1,0]:.4f},{P[-1,1]:.4f})  min f={min(f2d(P[:,0],P[:,1])):.5f}")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "day10_optimizer_trajectory.png"), dpi=130)
plt.close()

# ---------------- ② 六组曲线 ----------------
def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self, n=2):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 16), conv_block(16, 32),
                                      conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, n))

    def forward(self, x):
        return self.head(self.features(x))


TR = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_tf)
VA = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)
TL = DataLoader(TR, batch_size=32, shuffle=True, num_workers=0)
VL = DataLoader(VA, batch_size=32, shuffle=False, num_workers=0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
crit = nn.CrossEntropyLoss()


def build(name, p, lr):
    table = {
        "SGD": lambda: torch.optim.SGD(p, lr=lr),
        "Momentum": lambda: torch.optim.SGD(p, lr=lr, momentum=0.9),
        "Nesterov": lambda: torch.optim.SGD(p, lr=lr, momentum=0.9, nesterov=True),
        "Adam": lambda: torch.optim.Adam(p, lr=lr),
        "AdamW": lambda: torch.optim.AdamW(p, lr=lr),
        "RMSprop": lambda: torch.optim.RMSprop(p, lr=lr),
    }
    return table[name]()


def run(name, lr, epochs=6):
    torch.manual_seed(0)
    model = SmallCNN().to(dev)
    opt = build(name, model.parameters(), lr)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        tot = cor = 0
        ls = 0.0
        for x, y in TL:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            ls += loss.item() * x.size(0)
            cor += (out.argmax(1) == y).sum().item()
            tot += x.size(0)
        model.eval()
        vt = vc = vls = 0.0
        with torch.no_grad():
            for x, y in VL:
                x, y = x.to(dev), y.to(dev)
                out = model(x)
                vls += crit(out, y).item() * x.size(0)
                vc += (out.argmax(1) == y).sum().item()
                vt += x.size(0)
        hist.append(dict(ep=ep, tr_loss=ls / tot, tr_acc=cor / tot, va_acc=vc / vt))
        print(f"  {name:<9} ep{ep} loss={ls/tot:.3f} val={vc/vt:.4f}", flush=True)
    return hist


runs = [("SGD", 1e-2), ("Momentum", 1e-2), ("Nesterov", 1e-2),
        ("Adam", 1e-3), ("AdamW", 1e-3), ("RMSprop", 1e-3)]
res = {n: run(n, lr) for n, lr in runs}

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
plt.savefig(os.path.join(OUT, "day10_optimizer_curves.png"), dpi=130)
plt.close()
print("done: day10_optimizer_trajectory.png / day10_optimizer_curves.png")
