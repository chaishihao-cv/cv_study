# -*- coding: utf-8 -*-
"""day17 四张讲义配图（matplotlib，Agg 后端）
图 1 流水线：VOC xml → 8 道工序 → 可训练的 YOLO 目录
图 2 一行 txt：真实图上的框 + 归一化 5 个字段
图 3 不平衡与分层：20 类分布 + 分层 vs 随机偏差
图 4 尺寸分布：COCO 口径 + 长宽比
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib import font_manager
from PIL import Image

FONT = r"C:\Windows\Fonts\msyh.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\cv_study\notes"
VOC_IMG = r"D:\YOLO\VOC\JPEGImages"

CLASS_NAMES = ["aeroplane", "bicycle", "bird", "boat", "bottle",
               "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person",
               "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
CNT = [331, 418, 599, 398, 634, 272, 1644, 389, 1432, 356,
       310, 538, 406, 390, 5447, 625, 353, 425, 328, 367]


# ---------------- 图 1：流水线 ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(14.6, 4.9))
    ax.set_xlim(0, 13.7)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    steps = [
        ("① 体检\n5011 xml\n0 异常", "#8FA8C8"),
        ("② 解析 xml\nDOM → (W,H,框)", "#7D9BC1"),
        ("③ 归一化\ncls cx cy w h", "#E9A46B"),
        ("④ 写 txt\n一框一行", "#E9A46B"),
        ("⑤ 分层划分\n4001 / 1010", "#88BB88"),
        ("⑥ data.yaml\npath/nc/names", "#88BB88"),
        ("⑦ 校验\n5 类问题全 0", "#C97B7B"),
        ("⑧ 可训练目录\nimages+labels", "#9B7EB8"),
    ]

    x0, y = 0.30, 2.30
    w, h, gap = 1.50, 1.30, 0.16
    for i, (t, c) in enumerate(steps):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=c, edgecolor="white", linewidth=1.6, alpha=0.92))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.2,
                color="white", linespacing=1.55, fontweight="bold")
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, y + h / 2),
                                         (x + w + gap - 0.02, y + h / 2),
                                         arrowstyle="-|>", mutation_scale=13,
                                         color="#666666", linewidth=1.4))

    ax.text(6.85, 4.42, "day17 数据准备流水线：8 道工序，任何一步出错，训练都不会报错，只会 mAP 莫名低",
            ha="center", fontsize=12.5, fontweight="bold", color="#333333")

    # 三组标注：前半（解析/归一化）→ 中段（划分/配置）→ 末尾（校验）
    groups = [(0, 3, "【数据清洗】xml → 干净的内存结构"),
              (4, 5, "【划分 + 配置】决定训练怎么跑"),
              (6, 7, "【守门】唯一能救命的一步")]
    for s, e, label in groups:
        xs = x0 + s * (w + gap)
        xe = x0 + e * (w + gap) + w
        ax.plot([xs, xe], [y - 0.42, y - 0.42], color="#999999", linewidth=1.2)
        ax.text((xs + xe) / 2, y - 0.68, label, ha="center", fontsize=10,
                color="#555555")

    ax.text(0.30, 0.45, "输入：D:\\YOLO\\VOC（5011 图 / 15,662 框 / 20 类）",
            fontsize=9.5, color="#444444")
    ax.text(6.6, 0.45, "输出：D:\\YOLO\\yolo_dataset（images + labels + data.yaml）",
            fontsize=9.5, color="#444444")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "day17_pipeline.png"), dpi=140)
    plt.close(fig)


# ---------------- 图 2：一行 txt 的五个字段 ----------------
def fig2():
    img_path = os.path.join(VOC_IMG, "000005.jpg")
    im = Image.open(img_path)
    W, H = im.size                                    # 500 × 375
    box = (263.0, 211.0, 324.0, 339.0)                # 样例框（chair）

    fig = plt.figure(figsize=(13.5, 5.6))
    ax1 = fig.add_axes([0.02, 0.10, 0.46, 0.80])
    ax2 = fig.add_axes([0.52, 0.06, 0.46, 0.86])
    ax2.axis("off")

    ax1.imshow(im)
    ax1.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1],
                            fill=False, edgecolor="#E24A4A", linewidth=2.4, zorder=5))
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    ax1.plot(cx, cy, "o", color="#2E86C1", markersize=9, zorder=6)
    bbox_w = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2)
    ax1.annotate("中心 (cx, cy)", xy=(cx, cy), xytext=(cx + 52, cy - 62),
                 fontsize=9, color="#1F6BA8", bbox=bbox_w, zorder=7,
                 arrowprops=dict(arrowstyle="->", color="#2E86C1", lw=1.3))
    ax1.annotate("宽 w = x2 − x1 = 61 px", xy=(cx, box[1]), xytext=(cx - 42, box[1] - 30),
                 fontsize=9, color="#6C3483", bbox=bbox_w, zorder=7,
                 arrowprops=dict(arrowstyle="<->", color="#8E44AD", lw=1.3))
    ax1.annotate("高 h = y2 − y1 = 128 px", xy=(box[2], cy), xytext=(box[2] + 14, cy - 6),
                 fontsize=9, color="#117A65", bbox=bbox_w, zorder=7,
                 arrowprops=dict(arrowstyle="<->", color="#16A085", lw=1.3))
    ax1.text(6, 22, f"000005.jpg   {W}×{H}", fontsize=9.5, color="white",
             bbox=dict(facecolor="#333333", alpha=0.7, pad=3), zorder=10)
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title("一张真实图上的框：像素坐标 (263, 211, 324, 339)", fontsize=11.5, pad=8)

    # 右侧：逐步算出来的一行
    lines = [
        ("原始像素框", "(x1, y1, x2, y2) = (263, 211, 324, 339)", "#333333"),
        ("① 中心 x", f"cx = (263+324)/2 / 500 = {cx/W:.6f}", "#2E86C1"),
        ("② 中心 y", f"cy = (211+339)/2 / 375 = {cy/H:.6f}", "#2E86C1"),
        ("③ 宽", f"w = (324−263) / 500 = {(box[2]-box[0])/W:.6f}", "#8E44AD"),
        ("④ 高", f"h = (339−211) / 375 = {(box[3]-box[1])/H:.6f}", "#16A085"),
    ]
    ax2.text(0.02, 0.97, "从像素到一行 txt", fontsize=13, fontweight="bold", color="#222222",
             transform=ax2.transAxes)
    ypos = 0.87
    for name, val, color in lines:
        ax2.text(0.02, ypos, name, fontsize=10.2, color="#666666", transform=ax2.transAxes)
        ax2.text(0.013, ypos - 0.068, val, fontsize=10.8, color=color, family="monospace",
                 transform=ax2.transAxes)
        ypos -= 0.142

    ax2.text(0.02, 0.175, '最终写进 txt 的一行（class id 8 = chair）：', fontsize=10,
             color="#666666", transform=ax2.transAxes)
    ax2.text(0.02, 0.075, "8 0.587000 0.733333 0.122000 0.341333", fontsize=12.5,
             color="#C0392B", family="monospace", fontweight="bold", transform=ax2.transAxes)
    ax2.text(0.02, -0.02, "5 个数全部落在 0~1：换任何分辨率的图，网络都能吃",
             fontsize=9.3, color="#777777", transform=ax2.transAxes)

    fig.savefig(os.path.join(OUT, "day17_yolo_format.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------- 图 3：类别不平衡 + 分层价值 ----------------
def fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.55, 1]})

    order = sorted(range(20), key=lambda i: CNT[i], reverse=True)
    names = [CLASS_NAMES[i] for i in order]
    vals = [CNT[i] for i in order]
    colors = ["#E24A4A" if n == "person" else ("#4C72B0" if n == "bus" else "#9DB4CE")
              for n in names]
    bars = ax1.barh(range(20), vals, color=colors, height=0.72)
    ax1.set_yticks(range(20))
    ax1.set_yticklabels(names, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("框数", fontsize=10)
    ax1.set_title("20 类分布：person 5447 vs bus 272 → 20.03 倍", fontsize=11.5, pad=9)
    for i, v in enumerate(vals):
        ax1.text(v + 70, i, str(v), va="center", fontsize=8, color="#444444")
    ax1.set_xlim(0, 6300)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")
    ax1.text(3200, 17.6, "20 倍差距 = 训练时\nperson 学得飞快、bus 学不动",
             fontsize=9, color="#E24A4A",
             bbox=dict(facecolor="#FFF5F5", edgecolor="#E24A4A", alpha=0.85, pad=5))

    # 右：分层 vs 随机，最大占比偏差
    labels = ["纯随机切 8:2", "按主类分层"]
    devs = [0.0343, 0.0102]
    cs = ["#C97B7B", "#5EA05E"]
    bars = ax2.bar(labels, devs, color=cs, width=0.5)
    for b, v in zip(bars, devs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.0012, f"{v:.4f}", ha="center",
                 fontsize=11, fontweight="bold", color="#333333")
    ax2.set_ylabel("val 与 train 的类别占比最大偏差", fontsize=9.5)
    ax2.set_title("分层让 val 的类别比例更贴近 train", fontsize=11.5, pad=9)
    ax2.set_ylim(0, 0.042)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.annotate("", xy=(0, 0.0343), xytext=(1, 0.0343),
                 arrowprops=dict(arrowstyle="-", color="#999999", lw=1, ls="--"))
    ax2.text(0.5, 0.0362, "差 3.4 倍", ha="center", fontsize=9.5, color="#444444")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "day17_imbalance_split.png"), dpi=140)
    plt.close(fig)


# ---------------- 图 4：目标尺寸与长宽比 ----------------
def fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # 左：COCO 三档
    sizes = ["small\n<32²", "mid\n32²~96²", "large\n>96²"]
    pcts = [11.20, 34.50, 54.30]
    ns = [1754, 5404, 8504]
    bars = ax1.bar(sizes, pcts, color=["#C97B7B", "#E9B96B", "#5E9E5E"], width=0.55)
    for b, p, n in zip(bars, pcts, ns):
        ax1.text(b.get_x() + b.get_width() / 2, p + 1.2, f"{p:.2f}%\n({n:,})",
                 ha="center", fontsize=10, fontweight="bold", color="#333333")
    ax1.set_ylabel("框数占比 (%)", fontsize=10)
    ax1.set_ylim(0, 66)
    ax1.set_title("目标尺寸（COCO 口径，按像素面积）", fontsize=11.5, pad=9)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.text(1, 46, "11.2% 的小目标\n= YOLOv1 的 7×7 网格基本抓不到\n（一格 64×64 像素）",
             fontsize=9, color="#A53838", ha="center",
             bbox=dict(facecolor="#FFF5F5", edgecolor="#C97B7B", alpha=0.9, pad=5))

    # 右：长宽比分布（真实统计：68.51 / 21.52 / 8.86 / 1.10）
    ar_bins = ["1~2", "2~3", "3~5", ">5"]
    ar_pcts = [68.51, 21.52, 8.86, 1.10]
    bars = ax2.bar(ar_bins, ar_pcts, color=["#9DB4CE", "#8FA8C8", "#E9B96B", "#C0392B"],
                   width=0.55)
    for b, p in zip(bars, ar_pcts):
        ax2.text(b.get_x() + b.get_width() / 2, p + 1.5, f"{p:.2f}%", ha="center",
                 fontsize=10, fontweight="bold", color="#333333")
    ax2.set_xlabel("长宽比 max(w/h, h/w)", fontsize=10)
    ax2.set_ylabel("占比 (%)", fontsize=10)
    ax2.set_ylim(0, 84)
    ax2.set_title("VOC 里只有 1.10% 是极细长框（173 个）", fontsize=11.5, pad=9)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.text(3, 24, "煤矿撕裂目标\n长宽比常到 20:1\nVOC 里几乎没有样本",
             fontsize=9, color="#8B1A1A", ha="center",
             bbox=dict(facecolor="#FFF5F5", edgecolor="#C0392B", alpha=0.9, pad=5))

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "day17_size_dist.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    for f in ("day17_pipeline.png", "day17_yolo_format.png",
              "day17_imbalance_split.png", "day17_size_dist.png"):
        p = os.path.join(OUT, f)
        print(f"{f:34s} {os.path.getsize(p)/1024:6.1f} KB")
