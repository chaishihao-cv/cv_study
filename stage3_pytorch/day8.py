import os
import time
from collections import Counter

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {dev}")
DATA_ROOT = r"D:\cv_study\data\pets_voc"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "notes")
os.makedirs(OUT_DIR, exist_ok=True)
train_ds = datasets.ImageFolder(r'D:\cv_study\data\pets_voc\train', transform=transforms.ToTensor())
print(train_ds.classes)
print(train_ds.class_to_idx)
print(train_ds[0])

for split in ('train', 'val'):
    for cls in ('cat', 'dog'):
        d = os.path.join(r'D:\cv_study\data\pets_voc', split, cls)
        print(split, cls, len(os.listdir(d)))
# 1.2 先不加载图，只看目录结构（ImageFolder 的 classes 由文件夹名字母序决定）
probe = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"))
print("  classes      =", probe.classes)
print("  class_to_idx =", probe.class_to_idx)

from PIL import Image

sample_path = probe.samples[0][0]
with Image.open(sample_path) as im:
    print("  原图 size/mode =", im.size, im.mode)

x,y = train_ds[0]
print(x.shape,x.dtype, round(x.min().item(), 3), round(x.max().item(), 3))
print(y)

# ============================================================
# 任务 2：两套 transform + DataLoader
# ============================================================
print("\n--- 任务 2: transform 与 DataLoader ---")
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6,1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2,0.2,0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
#验证链：必须确定，不许有随机性
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_tf)
val_ds = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)

train_ld = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_ld = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

print(' train/val 张数 =', len(train_ds), len(val_ds))
print(' len(train_ld) =', len(train_ld),'(应为20 = 19 整批 + 1 尾批)')


try:
    x, y = next(iter(train_ld))
    print("  x.shape =", tuple(x.shape), " y.shape =", tuple(y.shape))
    print("  x range =", round(x.min().item(), 3), "~", round(x.max().item(), 3))
except TypeError as e:
    print("  [任务2 未完成] transform 里还缺 ToTensor（拿到的是 PIL 图像，batch 拼不起来）")
    print("  ->", str(e).splitlines()[0])

# 摆烂基线：全猜验证集里的多数类能得到多少
cnt = Counter([label for _, label in val_ds.samples])
majority = max(cnt, key=cnt.get)
print("  验证集分布 =", {train_ds.classes[k]: v for k, v in cnt.items()})
print(f"  摆烂基线 acc = {cnt[majority]}/{len(val_ds)} = {cnt[majority] / len(val_ds):.4f}")


# def unnorm(t):
#     """把 Normalize 过的 tensor 还原成 0~1，用于可视化"""
#     mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
#     std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
#     return (t * std + mean).clamp(0, 1)


# x, y = next(iter(train_ld))          # 取一个 batch（32 张）
# x = x.cpu()                          # 如果模型在 GPU 上，tensor 可能在 GPU

# fig, axes = plt.subplots(1, 4, figsize=(11, 3.6))
# for ax, i in zip(axes, range(4)):
#     im = unnorm(x[i]).permute(1, 2, 0).cpu().numpy()   # CHW → HWC，numpy 才画得出来
#     ax.imshow(im)
#     ax.set_title(train_ds.classes[y[i]])
#     ax.axis("off")
# fig.tight_layout()
# fig.savefig(os.path.join(OUT_DIR, "pets_sample.png"), dpi=110)


# ============================================================
# 任务 3：SmallCNN（4 个 conv-BN-ReLU-Pool + 全局池化 + 1 个 FC）
# ============================================================
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 16),      # 224 -> 112
            conv_block(16, 32),     # 112 -> 56
            conv_block(32, 64),     # 56  -> 28
            conv_block(64, 128),    # 28  -> 14
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


model = SmallCNN().to(dev)
n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("\n--- 任务 3: 参数量 ---")
print("  可学参数量 =", n_params, "（标准答案 97,938）")

# ============================================================
# 任务 4：训练 / 评估两个函数
# ============================================================
def train_one_epoch(model, loader, crit, opt):
    model.train()
    total = correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        out  = model(x)
        loss = crit(out, y)
        loss.backward()
        opt.step()
        

        loss_sum += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)

    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, crit):
    model.eval()
    total = correct = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        loss_sum += crit(out, y).item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


def run_experiment(name, train_transform, lr, epochs, weight_decay=1e-4, log=True):
    """任务 5 用：只改 transform / lr / 轮数，其他一律不动"""
    torch.manual_seed(0)
    tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_transform)
    va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)
    tl = DataLoader(tr, batch_size=32, shuffle=True, num_workers=0)
    vl = DataLoader(va, batch_size=32, shuffle=False, num_workers=0)

    m = SmallCNN().to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()

    hist = {"train_acc": [], "val_acc": []}
    best = 0.0
    if log:
        print(f"\n=== {name}  lr={lr}  epochs={epochs} ===")
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(m, tl, crit, opt)
        va_loss, va_acc = evaluate(m, vl, crit)
        hist["train_acc"].append(tr_acc)
        hist["val_acc"].append(va_acc)
        best = max(best, va_acc)
        if log:
            print(f"  ep{ep:02d}  train_loss {tr_loss:.4f}  train_acc {tr_acc:.4f}  "
                  f"val_loss {va_loss:.4f}  val_acc {va_acc:.4f}  {time.time() - t0:.1f}s")
    if log:
        print(f"  best val_acc = {best:.4f}")
    return hist, best, m


def save_badcase(model, ds, k=6, out_name="day8_badcase.png"):
    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(dev)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(dev)
    name_of = {v: k for k, v in ds.class_to_idx.items()}

    wrong = []
    with torch.no_grad():
        for idx in range(len(ds)):
            img, label = ds[idx]
            pred = model(img.unsqueeze(0).to(dev)).argmax(1).item()
            if pred != label:
                wrong.append((idx, label, pred))

    print(f"  分错 {len(wrong)} / {len(ds)} 张")
    cat_as_dog = sum(1 for _, t, p in wrong if t == ds.class_to_idx["cat"])
    print(f"  猫猜成狗 {cat_as_dog} 张，狗猜成猫 {len(wrong) - cat_as_dog} 张")

    if not wrong:
        return wrong

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for ax in axes.flatten():
        ax.axis("off")
    for ax, (idx, label, pred) in zip(axes.flatten(), wrong[:k]):
        img, _ = ds[idx]
        im = (img.to(dev) * std + mean).clamp(0, 1).cpu()
        ax.imshow(im.permute(1, 2, 0).numpy())
        ax.set_title(f"true:{name_of[label]}  pred:{name_of[pred]}", fontsize=9)
    path = os.path.join(OUT_DIR, out_name)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("  已保存", path)
    return wrong


def plot_curves(hist_dict, out_name="day8_curves.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, hist in hist_dict.items():
        ax.plot(range(1, len(hist["val_acc"]) + 1), hist["val_acc"], marker="o", label=name)
    ax.axhline(0.6383, ls="--", c="grey", lw=1, label="all-dog baseline 0.6383")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val_acc")
    ax.legend()
    ax.grid(alpha=0.3)
    path = os.path.join(OUT_DIR, out_name)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("  已保存", path)


if __name__ == "__main__":
    # ---------------- 任务 4：lr=1e-3，8 轮 ----------------
    print("\n--- 任务 4: 8 轮基线 ---")
    hist_a, best_a, model_a = run_experiment("A lr=1e-3 有增强 8 轮", train_tf, 1e-3, 8)

    # ---------------- 任务 5：三组对照 ----------------
    # TODO 空7：C 组要"无增强"，先把训练链换成和 val_tf 一样的确定变换
    no_aug_tf = val_tf  # 占位：理解后自己确认这一行对不对
    hist_b, best_b, model_b = run_experiment("B lr=3e-4 有增强 15 轮", train_tf, 3e-4, 15)
    hist_c, best_c, model_c = run_experiment("C lr=3e-4 无增强 10 轮", no_aug_tf, 3e-4, 10)

    print("\n--- 任务 5: 三组汇总 ---")
    print(f"  A best {best_a:.4f}   B best {best_b:.4f}   C best {best_c:.4f}")
    print("  参考值：A 0.6667   B 0.7163（第 7 轮）   C 0.6879")

    # ---------------- 任务 6：找 badcase ----------------
    print("\n--- 任务 6: badcase ---")
    best_model = max([(best_a, model_a), (best_b, model_b), (best_c, model_c)],
                     key=lambda t: t[0])[1]
    save_badcase(best_model, val_ds)

    # ---------------- 推理速度 ----------------
    best_model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=dev)
    with torch.no_grad():
        for _ in range(5):
            best_model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(30):
            best_model(dummy)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    print(f"\n  单张 224 推理 {(time.time() - t0) / 30 * 1000:.2f} ms")

    # ---------------- 训练曲线（任务 5.2，空8）----------------
    plot_curves({"A": hist_a, "B": hist_b, "C": hist_c})