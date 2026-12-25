# -*- coding: utf-8 -*-
"""day15 配图：① 输入→7×7 网格 ② 每格 30 个数 ③ 网络结构与参数占比 ④ 损失与权重"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import font_manager
from PIL import Image
import xml.etree.ElementTree as ET

FONT = r"C:\Windows\Fonts\msyh.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\cv_study\notes"
VOC = r"D:\YOLO\VOC"
S = 7
NAMES = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair",
         "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant",
         "sheep", "sofa", "train", "tvmonitor"]

# ---------------- 图 1：输入 → 7×7 网格 ----------------
name = "000030"
root = ET.parse(os.path.join(VOC, "Annotations", name + ".xml")).getroot()
W, H = int(root.find("size/width").text), int(root.find("size/height").text)
objs = []
for o in root.findall("object"):
    cls = o.find("name").text.lower()
    b = o.find("bndbox")
    x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
    objs.append((cls, x1, y1, x2, y2))

fig, ax = plt.subplots(figsize=(9, 7.2), dpi=150)
img = Image.open(os.path.join(VOC, "JPEGImages", name + ".jpg"))
ax.imshow(img)

cols = ["#00e676", "#2979ff", "#ff5252"]
cells = {}
for i, (cls, x1, y1, x2, y2) in enumerate(objs):
    cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
    col, row = min(int(cx * S), S - 1), min(int(cy * S), S - 1)
    cells.setdefault((row, col), []).append(cls)
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor=cols[i], lw=2.2, zorder=3))
    ax.plot([cx * W], [cy * H], marker="o", ms=9, mfc=cols[i], mec="white", mew=1.5, zorder=4)
    ax.annotate(f"{cls}  ({cx:.2f},{cy:.2f})\n→ 格({row},{col})",
                xy=(cx * W, cy * H), xytext=(8, -26), textcoords="offset points",
                fontsize=9, color="white", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25", fc=cols[i], ec="none", alpha=0.88))

for i in range(S + 1):
    ax.axvline(i * W / S, color="#ffe082", lw=0.8, alpha=0.75, zorder=2)
    ax.axhline(i * H / S, color="#ffe082", lw=0.8, alpha=0.75, zorder=2)

for (r, c), v in cells.items():
    if len(v) >= 2:
        ax.add_patch(plt.Rectangle((c * W / S, r * H / S), W / S, H / S,
                                   fc="#ff1744", alpha=0.32, zorder=2))

ax.set_xlim(0, W); ax.set_ylim(H, 0)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title(f"{name}.jpg → 7×7 网格：3 个目标只占 2 个格子\n"
             f"红色高亮格(4,1) 同时挤进 bicycle 和 person —— 一格只能输出一组类别",
             fontsize=12.5, pad=10)
ax.text(0.01, -0.055, "黄线 = 7×7 网格边界（每格约 71×54 像素）｜ 圆点 = 框中心，落在哪个格就由哪个格负责",
        transform=ax.transAxes, fontsize=9.5, color="#455a64")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "day15_input_grid.png"), bbox_inches="tight")
plt.close(fig)

# ---------------- 图 2：一个格子的 30 个数 ----------------
fig = plt.figure(figsize=(12, 5.6), dpi=150)
gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.16)

ax1 = fig.add_subplot(gs[0])
for i in range(S + 1):
    ax1.plot([i, i], [0, S], color="#90a4ae", lw=1)
    ax1.plot([0, S], [i, i], color="#90a4ae", lw=1)
ax1.add_patch(plt.Rectangle((1, 4), 1, 1, fc="#ffca28", alpha=0.55))
ax1.annotate("格(col=1, row=4)\n30 个数", xy=(1.5, 4.5), ha="center", va="center", fontsize=10, weight="bold")
for i, (cls, *_) in enumerate(objs):
    ax1.text(3.5, 4.5 - 0.18 - 0.16 * i, "", fontsize=8)
ax1.set_xlim(-0.2, 7.2); ax1.set_ylim(7.2, -0.2)
ax1.set_aspect("equal"); ax1.axis("off")
ax1.set_title("一张图切成 7×7 = 49 个格子\n每个格子输出 30 个数", fontsize=12)

ax2 = fig.add_subplot(gs[1])
ax2.axis("off")
ax2.set_xlim(0, 10); ax2.set_ylim(0, 10)
ax2.set_title("30 = 2 个框 × 5 + 20 个类别", fontsize=12)

labels1 = ["x", "y", "w", "h", "conf"]
labels2 = ["x", "y", "w", "h", "conf"]
for i, lab in enumerate(labels1):
    ax2.add_patch(plt.Rectangle((0.2 + i * 0.85, 7.4), 0.8, 1.1, fc="#4fc3f7", ec="none"))
    ax2.text(0.6 + i * 0.85, 7.95, lab, ha="center", va="center", fontsize=10, weight="bold")
ax2.text(0.2, 6.95, "框 1（下标 0~4）", fontsize=10, color="#0277bd")
for i, lab in enumerate(labels2):
    ax2.add_patch(plt.Rectangle((0.2 + i * 0.85, 5.4), 0.8, 1.1, fc="#81d4fa", ec="none"))
    ax2.text(0.6 + i * 0.85, 5.95, lab, ha="center", va="center", fontsize=10, weight="bold")
ax2.text(0.2, 4.95, "框 2（下标 5~9）", fontsize=10, color="#0277bd")

for i, nm in enumerate(NAMES):
    ax2.add_patch(plt.Rectangle((0.2 + (i % 5) * 0.85, 3.7 - (i // 5) * 0.72), 0.8, 0.62,
                                fc="#c5e1a5", ec="none"))
    ax2.text(0.6 + (i % 5) * 0.85, 4.01 - (i // 5) * 0.72, str(i), ha="center", va="center", fontsize=9)
ax2.text(0.2, 4.35, "20 个类别概率（下标 10~29，字母序固定）", fontsize=10, color="#33691e")

ax2.annotate("", xy=(4.9, 7.3), xytext=(4.9, 6.6), arrowprops=dict(arrowstyle="->", color="#546e7a"))
ax2.text(5.05, 6.75, "x,y 是格内偏移 ∈[0,1)\nw,h 是整图比例", fontsize=9.5, color="#37474f")
ax2.text(0.2, 0.55, "推理：score = conf × 该类概率 → 阈值 → NMS", fontsize=11, color="#c62828",
         weight="bold")
ax2.text(0.2, 0.05, "训练标签：有目标格 conf=1、类别 one-hot；其余 47 格全 0", fontsize=9.5, color="#455a64")
fig.savefig(os.path.join(OUT, "day15_cell30.png"), bbox_inches="tight")
plt.close(fig)

# ---------------- 图 3：网络结构 + 参数占比 ----------------
R = json.load(open(os.path.join(OUT, "day15_prep_result.json"), encoding="utf-8"))
conv_p = 53600064
fc_p = 228328894
fig = plt.figure(figsize=(12.5, 5.4), dpi=150)
ax = fig.add_subplot(1, 2, 1)
ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
blocks = [
    ("输入 448×448×3", "#eceff1"),
    ("conv 7×7×64 s2 → 224×224", "#b3e5fc"),
    ("池化×2 → 112   conv 3×3×192 → 112", "#81d4fa"),
    ("池化 → 56   conv×4（1×1/3×3 交替）→ 56", "#4fc3f7"),
    ("池化 → 28   conv×8 → 28", "#29b6f6"),
    ("池化 → 14   conv×4 → 14", "#039be5"),
    ("conv 3×3×1024 s2 → 7   conv×3 → 7", "#0288d1"),
    ("全连接 50176→4096→4096→1470", "#ffb74d"),
    ("重排成 7×7×30", "#ff8a65"),
]
y = 9.4
for txt, c in blocks:
    ax.add_patch(plt.Rectangle((0.4, y - 0.78), 9.2, 0.78, fc=c, ec="none"))
    ax.text(5.0, y - 0.39, txt, ha="center", va="center", fontsize=9.5)
    y -= 1.02
ax.set_title("YOLOv1 前向：448 → 降采样 64 倍 → 7×7×1024 → FC → 7×7×30", fontsize=11.5)

ax2 = fig.add_subplot(1, 2, 2)
tot = conv_p + fc_p
ax2.barh(["卷积骨干"], [conv_p / 1e6], color="#29b6f6", height=0.42)
ax2.barh(["全连接"], [fc_p / 1e6], color="#ff7043", height=0.42)
ax2.text(conv_p / 1e6 - 6, 0, f"{conv_p/1e6:.1f} M（{conv_p/tot:.1%}）",
         ha="right", va="center", fontsize=11, color="white", weight="bold")
ax2.text(fc_p / 1e6 - 6, 1, f"{fc_p/1e6:.1f} M（{fc_p/tot:.1%}）",
         ha="right", va="center", fontsize=11, color="white", weight="bold")
ax2.set_xlabel("参数量（百万）", fontsize=10)
ax2.set_title(f"总参数 {tot/1e6:.1f} M：八成在最后的全连接层\n（v2 换全卷积就是为了砍掉它）", fontsize=11.5)
ax2.set_xlim(0, fc_p / 1e6 * 1.12)
ax2.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "day15_arch_params.png"), bbox_inches="tight")
plt.close(fig)

# ---------------- 图 4：损失五项 + 权重 + sqrt ----------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=150)

ax = axes[0]
parts = [("coord ×5", 0.0660, "#ef5350"), ("conf_obj", 0.0800, "#ffa726"),
         ("conf_noobj ×0.5", 0.4700, "#66bb6a"), ("cls", 0.2750, "#42a5f5")]
xs = range(len(parts))
ax.bar(xs, [p[1] for p in parts], color=[p[2] for p in parts], width=0.6)
for i, (lab, v, _) in enumerate(parts):
    ax.text(i, v + 0.012, f"{v:.3f}\n{v/0.891:.0%}", ha="center", fontsize=9)
ax.set_xticks(list(xs)); ax.set_xticklabels([p[0] for p in parts], fontsize=9)
ax.set_ylabel("损失值")
ax.set_ylim(0, 0.62)
ax.set_title("五项损失（图 000030）\n负样本项占一半以上", fontsize=11)

ax = axes[1]
ln = [0.1, 0.5, 1.0]
vals = [0.8, 1.176, 1.646]
ax.plot(ln, vals, "o-", color="#7e57c2", lw=2)
for x, y in zip(ln, vals):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=9)
ax.axvline(0.5, ls="--", color="#9e9e9e")
ax.text(0.52, 0.9, "论文取 0.5", fontsize=9, color="#616161")
ax.set_xlabel("lambda_noobj"); ax.set_ylabel("总损失")
ax.set_title("不压负样本，损失被空格子推着走", fontsize=11)
ax.grid(alpha=0.3)

ax = axes[2]
ws = [i / 100 for i in range(5, 96, 1)]
dw = 0.05
ax.plot(ws, [(math.sqrt(w + dw) - math.sqrt(w)) ** 2 for w in ws], color="#d81b60",
        lw=2, label="sqrt 损失")
ax.plot(ws, [dw ** 2 for w in ws], "--", color="#546e7a", lw=1.6, label="线性损失")
ax.set_xlabel("框宽 w（整图比例）"); ax.set_ylabel("偏 0.05 的惩罚")
ax.set_title("同样偏 0.05：小框罚得重、大框罚得轻\n（w=0.2 时是 w=0.8 的 3.68 倍）", fontsize=11)
ax.legend(fontsize=9); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "day15_loss_weight.png"), bbox_inches="tight")
plt.close(fig)

print("出图完成:")
for f in ("day15_input_grid.png", "day15_cell30.png", "day15_arch_params.png", "day15_loss_weight.png"):
    p = os.path.join(OUT, f)
    print(" ", f, os.path.getsize(p) // 1024, "KB")