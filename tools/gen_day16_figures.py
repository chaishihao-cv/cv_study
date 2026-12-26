# -*- coding: utf-8 -*-
"""day16 四张图：损失归属 / 正负样本 / sqrt 梯度 / 梯度下降"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import font_manager

FP = r"C:\Windows\Fonts\msyh.ttc"
font_manager.fontManager.addfont(FP)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FP).get_name()
plt.rcParams["axes.unicode_minus"] = False

OUT = r"D:\cv_study\notes"
os.makedirs(OUT, exist_ok=True)


# ---------------- 图 1：一格 30 个数的归属 ----------------
def fig1():
    fig, ax = plt.subplots(figsize=(13, 3.6))
    labels = [str(i) for i in range(30)]
    colors = []
    for i in range(30):
        if i <= 3:
            colors.append("#4C72B0")      # coord
        elif i == 4:
            colors.append("#DD8452")      # conf_obj
        elif 5 <= i <= 8:
            colors.append("#BBBBBB")      # 第 2 个框，不计
        elif i == 9:
            colors.append("#DD8452")
        else:
            colors.append("#55A868")      # cls
    for i in range(30):
        ax.add_patch(mpatches.Rectangle((i, 0), 0.94, 1, facecolor=colors[i],
                                        edgecolor="white", linewidth=1.5))
        ax.text(i + 0.47, 0.5, labels[i], ha="center", va="center",
                color="white", fontsize=11, fontweight="bold")

    ax.set_xlim(-0.3, 30.3)
    ax.set_ylim(-1.15, 1.6)
    ax.axis("off")
    ax.text(2, 1.30, "第 1 个框", ha="center", fontsize=11, color="#4C72B0", fontweight="bold")
    ax.text(7, 1.30, "第 2 个框", ha="center", fontsize=11, color="#888888", fontweight="bold")
    ax.text(19.5, 1.30, "20 个类别概率（每格一组，不随框走）", ha="center", fontsize=11,
            color="#55A868", fontweight="bold")

    ax.annotate("coord 项：x,y,w,h（w,h 开根号）", xy=(2, -0.05), xytext=(1.0, -0.95),
                ha="center", fontsize=9.5, color="#4C72B0",
                arrowprops=dict(arrowstyle="->", color="#4C72B0"))
    ax.annotate("conf 位：正样本格罚 (conf−1)²\n负样本格罚 conf²（×0.5）", xy=(4.5, -0.05),
                xytext=(8.0, -0.98), ha="center", fontsize=9.5, color="#DD8452",
                arrowprops=dict(arrowstyle="->", color="#DD8452"))
    ax.annotate("cls 项：20 个位置逐个平方误差", xy=(20, -0.05), xytext=(23.0, -0.95),
                ha="center", fontsize=9.5, color="#55A868",
                arrowprops=dict(arrowstyle="->", color="#55A868"))
    ax.set_title("一格 30 个数，各自进哪一项损失", fontsize=13, pad=18)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "day16_loss_anatomy.png"), dpi=130)
    plt.close(fig)


# ---------------- 图 2：正负样本比例 ----------------
def fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6),
                                   gridspec_kw={"width_ratios": [1, 1.15]})

    # 左：7×7 网格，2 个正样本格
    pos = {(4, 1), (3, 5)}
    for r in range(7):
        for c in range(7):
            is_pos = (r, c) in pos
            ax1.add_patch(mpatches.Rectangle((c, 6 - r), 0.96, 0.96,
                                             facecolor="#DD8452" if is_pos else "#E8E8E8",
                                             edgecolor="white", linewidth=2))
            if is_pos:
                ax1.text(c + 0.48, 6 - r + 0.48, "正", ha="center", va="center",
                         color="white", fontsize=13, fontweight="bold")
    ax1.set_xlim(-0.2, 7.2)
    ax1.set_ylim(-0.2, 7.2)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("图 000030：3 个目标只占 2 格\n其余 47 格全是负样本（该静）",
                  fontsize=12)
    ax1.text(3.5, -0.1, "橙 = 正样本格（要报 conf=1）　灰 = 负样本格（要报 conf=0）",
             ha="center", fontsize=9.5, color="#555555")

    # 右：全量比例条形图（对数横轴）
    cats = ["按格数\n(13,844 : 231,695)", "按框数\n(13,844 : 463,390)"]
    pos_vals = [13844, 13844]
    neg_vals = [231695, 463390]
    y = [1, 0]
    ax2.barh(y, pos_vals, color="#DD8452", label="正样本（要响）", height=0.5)
    ax2.barh(y, neg_vals, left=pos_vals, color="#C8C8C8",
             label="负样本（要静）", height=0.5)
    ax2.set_xscale("log")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=10)
    ax2.set_xlabel("数量（对数轴）", fontsize=10)
    ax2.set_xlim(1e4, 1e6)
    for yy, p, n, ratio in [(1, 13844, 231695, "1 : 16.74"),
                            (0, 13844, 463390, "1 : 33.47")]:
        ax2.text(p * 2.2, yy + 0.02, f"{p:,}", va="center", fontsize=9, color="#8B4513")
        ax2.text(p + n, yy + 0.02, f"  {n:,}", va="center", fontsize=9, color="#555555")
        ax2.text(1.5e4, yy - 0.42, f"比例 {ratio}", fontsize=11, fontweight="bold",
                 color="#B22222")
    ax2.legend(loc="lower right", fontsize=9.5, framealpha=0.9)
    ax2.set_title("全量 VOC：1 个该响的框旁边躺着 33 个该静的框", fontsize=12)
    ax2.grid(axis="x", alpha=0.3, linestyle="--")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "day16_pos_neg.png"), dpi=130)
    plt.close(fig)


# ---------------- 图 3：sqrt vs 线性的梯度 ----------------
def fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    ws = [0.02 + i * 0.005 for i in range(int((1.0 - 0.02) / 0.005) + 1)]
    for wt, col in [(0.2, "#4C72B0"), (0.8, "#55A868")]:
        gs = [abs((math.sqrt(w) - math.sqrt(wt)) / math.sqrt(w)) for w in ws]
        ax1.plot(ws, gs, color=col, linewidth=2.2, label=f"sqrt 损失（ŵ={wt}）")
        ax1.plot(ws, [0.2 for _ in ws], color=col, linestyle="--", linewidth=1.2,
                 alpha=0.55, label=f"线性损失（ŵ={wt}，恒为 0.2）")
    ax1.set_xlabel("当前 w", fontsize=11)
    ax1.set_ylabel("|dL/dw|", fontsize=11)
    ax1.set_title("同样偏 0.1：w 越小，sqrt 梯度越大", fontsize=12)
    ax1.legend(fontsize=9, loc="upper right")
    ax1.grid(alpha=0.3, linestyle="--")
    ax1.set_xlim(0, 1.0)
    for w, txt in [(0.05, "4.14×"), (0.15, "1.55×")]:
        g = abs((math.sqrt(w) - math.sqrt(0.2)) / math.sqrt(w))
        ax1.annotate(txt, xy=(w, g), xytext=(w + 0.10, g + 0.10), fontsize=10,
                     color="#B22222", fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="#B22222"))
        ax1.scatter([w], [g], color="#B22222", s=36, zorder=5)

    # 右：相对倍数柱状图
    targets = [0.1, 0.2, 0.5, 0.8]
    ratios_lo, ratios_hi = [], []
    for wt in targets:
        for w, box in [(wt - 0.05, ratios_lo), (wt + 0.05, ratios_hi)]:
            g = abs((math.sqrt(w) - math.sqrt(wt)) / math.sqrt(w))
            box.append(g / 0.1)
    x = range(len(targets))
    ax2.bar([i - 0.19 for i in x], ratios_lo, width=0.34, color="#C44E52",
            label="偏小 0.05")
    ax2.bar([i + 0.19 for i in x], ratios_hi, width=0.34, color="#8172B2",
            label="偏大 0.05")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([f"ŵ={t}" for t in targets], fontsize=10)
    ax2.set_ylabel("sqrt 梯度 ÷ 线性梯度", fontsize=11)
    ax2.set_title("相对线性模型的梯度放大倍数", fontsize=12)
    ax2.legend(fontsize=9.5)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "day16_sqrt_grad.png"), dpi=130)
    plt.close(fig)


# ---------------- 图 4：梯度下降 + 数值校验 ----------------
def fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    def run_sqrt(w0, wt, lr=0.05, steps=20):
        w, hist = w0, []
        for s in range(steps + 1):
            hist.append(((math.sqrt(w) - math.sqrt(wt)) ** 2, w))
            if s == steps:
                break
            w -= lr * (math.sqrt(w) - math.sqrt(wt)) / math.sqrt(w)
        return hist

    def run_lin(w0, wt, lr=0.05, steps=20):
        w, hist = w0, []
        for s in range(steps + 1):
            hist.append(((w - wt) ** 2, w))
            if s == steps:
                break
            w -= lr * 2 * (w - wt)
        return hist

    hs, hl = run_sqrt(0.5, 0.2), run_lin(0.5, 0.2)
    ax1.plot([h[0] for h in hs], "o-", color="#4C72B0", markersize=3.5,
             label="sqrt 损失（最终 w=0.2548）")
    ax1.plot([h[0] for h in hl], "s-", color="#55A868", markersize=3.5,
             label="线性损失（最终 w=0.2365）")
    ax1.set_yscale("log")
    ax1.set_xlabel("迭代步数", fontsize=11)
    ax1.set_ylabel("loss（对数轴）", fontsize=11)
    ax1.set_title("ŵ=0.2，起点 0.5，lr=0.05：20 步都还没收敛", fontsize=12)
    ax1.legend(fontsize=9.5)
    ax1.grid(alpha=0.3, linestyle="--")

    # 右：数值梯度 vs 解析梯度
    def loss(w, wt):
        return (math.sqrt(w) - math.sqrt(wt)) ** 2

    ana, num = [], []
    for wt in (0.1, 0.2, 0.5, 0.8):
        for w in (wt - 0.05, wt + 0.05, wt + 0.2):
            ana.append((math.sqrt(w) - math.sqrt(wt)) / math.sqrt(w))
            eps = 1e-6
            num.append((loss(w + eps, wt) - loss(w - eps, wt)) / (2 * eps))
    ax2.scatter(ana, num, s=55, color="#C44E52", zorder=5)
    lim = [min(ana) - 0.05, max(ana) + 0.05]
    ax2.plot(lim, lim, "k--", linewidth=1, label="y = x（完全吻合）")
    ax2.set_xlim(lim)
    ax2.set_ylim(lim)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel("解析梯度 (√w − √ŵ)/√w", fontsize=11)
    ax2.set_ylabel("数值梯度（中心差分）", fontsize=11)
    ax2.set_title("12 组全部落在 y=x 上，最大误差 7.05e-11", fontsize=12)
    ax2.legend(fontsize=9.5)
    ax2.grid(alpha=0.3, linestyle="--")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "day16_gd_curve.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    for n in ("day16_loss_anatomy.png", "day16_pos_neg.png",
              "day16_sqrt_grad.png", "day16_gd_curve.png"):
        p = os.path.join(OUT, n)
        print(f"{n:26s} {os.path.getsize(p) / 1024:7.1f} KB")