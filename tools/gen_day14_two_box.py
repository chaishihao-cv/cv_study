# -*- coding: utf-8 -*-
"""day14 补图：两个框 + 交集（所有文字数字都由同一组变量算出，不可能和数据打架）"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

NOTES = r"D:\cv_study\notes"
for f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

# ---- 唯一的输入：两个框。后面所有数字、文字、图形都从这四个数推出来 ----
A = [100, 50, 300, 200]
B = [200, 120, 420, 320]

ix1, iy1 = max(A[0], B[0]), max(A[1], B[1])
ix2, iy2 = min(A[2], B[2]), min(A[3], B[3])
iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
inter = iw * ih
areaA = (A[2] - A[0]) * (A[3] - A[1])
areaB = (B[2] - B[0]) * (B[3] - B[1])
union = areaA + areaB - inter
iou = inter / union if union > 0 else 0.0

fig, ax = plt.subplots(figsize=(9.2, 6.6))
ax.set_xlim(0, 500)
ax.set_ylim(375, 0)          # y 向下：图像坐标

ax.add_patch(Rectangle((ix1, iy1), iw, ih, fc="#ffd54f", ec="none", alpha=.85, zorder=1))
ax.add_patch(Rectangle((A[0], A[1]), A[2] - A[0], A[3] - A[1], fill=False,
                       ec="#1f77b4", lw=2.4, zorder=3))
ax.add_patch(Rectangle((B[0], B[1]), B[2] - B[0], B[3] - B[1], fill=False,
                       ec="#d62728", lw=2.4, ls="--", zorder=3))

# 框名
ax.text(A[0] + 22, A[1] + 18, "A", color="#1f77b4", fontsize=15, weight="bold")
ax.text(B[2] - 22, B[3] - 16, "B", color="#d62728", fontsize=15, weight="bold",
        ha="right")
# 交集中心：直接印出坐标
ax.text((ix1 + ix2) / 2, (iy1 + iy2) / 2,
        f"交集\n[{ix1},{iy1},{ix2},{iy2}]\n{iw}×{ih}={inter}",
        fontsize=10, ha="center", va="center", zorder=6)

# ---- 四条边：文字里的数就是从 max/min 算出来的值 ----
ax.annotate(f"max({A[0]},{B[0]})={ix1}", xy=(ix1, iy1 + ih * 0.35), xytext=(18, 250),
            fontsize=10, color="#2ca02c",
            arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.8,
                            connectionstyle="arc3,rad=-0.15"))
ax.annotate(f"max({A[1]},{B[1]})={iy1}", xy=(ix1 + iw * 0.3, iy1), xytext=(150, 22),
            fontsize=10, color="#2ca02c",
            arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.8))
ax.annotate(f"min({A[2]},{B[2]})={ix2}", xy=(ix2, iy1 + ih * 0.65), xytext=(330, 95),
            fontsize=10, color="#9467bd",
            arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.8))
ax.annotate(f"min({A[3]},{B[3]})={iy2}", xy=(ix1 + iw * 0.7, iy2), xytext=(330, 250),
            fontsize=10, color="#9467bd",
            arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.8))

# 刻度就钉在框的边界上，不给"看起来偏移"的机会
ax.set_xticks([A[0], B[0], A[2], B[2]])
ax.set_xticklabels([str(A[0]), str(B[0]), str(A[2]), str(B[2])], fontsize=10)
ax.set_yticks([A[1], B[1], A[3], B[3]])
ax.set_yticklabels([str(A[1]), str(B[1]), str(A[3]), str(B[3])], fontsize=10)
ax.tick_params(direction="in", length=6)
ax.grid(alpha=.3, ls=":")
ax.set_xlabel("x（向右增大）", fontsize=11)
ax.set_ylabel("y（向下增大 · 图像坐标）", fontsize=11)
ax.set_aspect("equal")

ax.set_title(
    f"A=[{A[0]},{A[1]},{A[2]},{A[3]}]   B=[{B[0]},{B[1]},{B[2]},{B[3]}]\n"
    f"IoU = inter / (A + B − inter) = {inter} / ({areaA} + {areaB} − {inter}) "
    f"= {inter} / {union} = {iou:.4f}",
    fontsize=11.5)

fig.tight_layout()
out = os.path.join(NOTES, "day14_iou_two_box.png")
fig.savefig(out, dpi=150)
print("saved:", out, os.path.getsize(out), "bytes")
print(f"A 面积 {areaA} | B 面积 {areaB} | 交集 {inter} | 并集 {union} | IoU {iou:.4f}")