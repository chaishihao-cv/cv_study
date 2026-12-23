# -*- coding: utf-8 -*-
"""day14 出图：
   1) day14_iou_curves.png  —— IoU 四组手算样例 + 平移/缩放敏感性
   2) day14_nms_ap.png      —— NMS 合成样例示意 + NMS 阈值-AP + IoU 阈值-AP
数据来自 notes/day14_prep_result.json（与骨架脚本输出一致）
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

NOTES = r"D:\cv_study\notes"
data = json.load(open(os.path.join(NOTES, "day14_prep_result.json"), encoding="utf-8"))

for f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 图 1：IoU 样例 + 敏感性
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
cases = [
    ("完全重合  IoU=1.0",      [0, 0, 10, 10], [0, 0, 10, 10]),
    ("对角错开一半  IoU=0.1429", [0, 0, 10, 10], [5, 5, 15, 15]),
    ("小框在大框里  IoU=0.04",  [0, 0, 10, 10], [1, 1, 3, 3]),
    ("不相交  IoU=0.0",        [0, 0, 10, 10], [20, 20, 30, 30]),
]
for ax, (title, a, b) in zip(axes[0], cases[:3]):
    ax.add_patch(Rectangle((a[0], a[1]), a[2] - a[0], a[3] - a[1],
                           fill=False, ec="#1f77b4", lw=2))
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                           fill=False, ec="#d62728", lw=2, ls="--"))
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 > ix1 and iy2 > iy1:
        ax.add_patch(Rectangle((ix1, iy1), ix2 - ix1, iy2 - iy1, fc="#ffd54f", alpha=.55, ec="none"))
    ax.set_xlim(-2, 33); ax.set_ylim(-2, 33); ax.set_aspect("equal")
    ax.set_title(title, fontsize=10); ax.grid(alpha=.25)
    ax.set_xlabel("x"); ax.set_ylabel("y")
# 第 4 个样例（不相交）并到图注里；上排三格每个标题下方补一句说明
axes[0][0].text(0.02, -0.22, "无关：不相交 IoU=0.0；只贴一条边 IoU=0.0（交集宽 0）",
                transform=axes[0][0].transAxes, fontsize=8.5)

# 下排左：敏感性曲线（横轴 = 偏离程度 %：平移 dx/200，缩放 1−s）
ax = axes[1][0]
dxs = [0, 10, 20, 40, 60, 100]
ax.plot([d / 200 * 100 for d in dxs], [data["shift"][f"dx={d}"] for d in dxs],
        "o-", color="#1f77b4", label="平移（dx 占边长 %）")
ss = [1.0, 0.9, 0.8, 0.5]
ax.plot([(1 - s) * 100 for s in ss], [data["scale"][f"s={s}"] for s in ss],
        "s--", color="#d62728", label="缩放（边长缩水 %）")
ax.axhline(0.5, ls=":", c="k", lw=1)
ax.text(2, 0.52, "0.5 阈值", fontsize=8)
ax.set_xlabel("偏离程度 (%)"); ax.set_ylabel("IoU"); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("IoU 敏感性：面积差比位置差更致命", fontsize=10)

# 下排中：同图 GT 框 IoU 直方图（用 prep json 里前 15 对）
ax = axes[1][1]
vals = [v[0] for v in data["same_img_iou"]]
ax.bar(range(len(vals)), vals, color="#1f77b4")
ax.axhline(0.5, ls=":", c="r", lw=1)
ax.set_xlabel("同图 GT 框对（前 15 对）"); ax.set_ylabel("IoU")
ax.set_title("正常实例几乎不重叠（中位 0.035）", fontsize=10); ax.grid(alpha=.3, axis="y")

# 下排右：猫狗同图 IoU（10 张）排序
ax = axes[1][2]
cd = [v[0] for v in data["catdog_iou"]]
ax.bar(range(len(cd)), cd, color="#9467bd")
ax.axhline(0.5, ls=":", c="r", lw=1)
ax.text(0.1, 0.52, "类无关 NMS 0.5 → 误杀", fontsize=8, color="r")
ax.set_xlabel("猫狗同图（按 IoU 降序）"); ax.set_ylabel("IoU")
ax.set_title("001825.xml：猫 0.5698 被狗包住", fontsize=10); ax.grid(alpha=.3, axis="y")

fig.suptitle("day14 · IoU 手算样例 / 敏感性 / 真实 VOC 框分布", fontsize=12)
fig.tight_layout()
out1 = os.path.join(NOTES, "day14_iou_curves.png")
fig.savefig(out1, dpi=140)
print("saved:", out1, os.path.getsize(out1))

# ============================================================
# 图 2：NMS 示意 + 阈值扫描
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

# (a) NMS 合成样例
ax = axes[0]
boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [2, 2, 10, 10], [50, 50, 60, 60]]
scores = [0.9, 0.8, 0.7, 0.6]
cols = ["#2ca02c", "#d62728", "#d62728", "#2ca02c"]
for b, s, c in zip(boxes, scores, cols):
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                           fill=False, ec=c, lw=2))
    ax.text(b[0] + 0.5, b[3] + 1.2, f"{s}", color=c, fontsize=9)
ax.set_xlim(-3, 66); ax.set_ylim(-3, 66); ax.set_aspect("equal"); ax.grid(alpha=.25)
ax.set_title("合成样例：绿=0.5 阈值下保留，红=被砍\n两两 IoU：0-1=0.81  0-2=0.64  1-2=0.79", fontsize=9.5)

# (b) NMS 阈值 → AP（类内 vs 类无关）
ax = axes[1]
sw = data["sweep_aware"]
ts = [0.3, 0.4, 0.5, 0.6, 0.7]
aps = [sw[f"nms={t}"]["ap"] for t in ts]
ax.plot(ts, aps, "o-", color="#1f77b4", label="类内 NMS")
ag = data["sweep_agnostic"]
ax.plot([0.3, 0.5, 0.7], [ag["nms=0.3"]["ap"], ag["nms=0.5"]["ap"], ag["nms=0.7"]["ap"]],
        "s--", color="#d62728", label="类无关 NMS")
ax.set_ylim(0.975, 1.003)
for t, a in zip(ts, aps):
    ax.text(t, a - 0.004, f"{a:.4f}", ha="center", fontsize=8)
ax.set_xlabel("NMS 阈值"); ax.set_ylabel("AP@0.5"); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("NMS 阈值 → AP（0.3 时误杀同图多实例）", fontsize=10)

# (c) IoU 匹配阈值 → AP
ax = axes[2]
iws = [0.3, 0.5, 0.7]
iaps = [data["iou_sweep"][f"iou={t}"] for t in iws]
bars = ax.bar([str(t) for t in iws], iaps, color=["#1f77b4", "#1f77b4", "#d62728"])
for b, v in zip(bars, iaps):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}", ha="center", fontsize=9)
ax.set_ylim(0, 1.12); ax.set_xlabel("匹配 IoU 阈值"); ax.set_ylabel("AP")
ax.grid(alpha=.3, axis="y")
ax.set_title("IoU 阈值 0.7：6% 抖动的框挂了一半", fontsize=10)

fig.suptitle("day14 · 手写 NMS 与阈值扫描（927 个 GT，1227 个模拟预测）", fontsize=12)
fig.tight_layout()
out2 = os.path.join(NOTES, "day14_nms_ap.png")
fig.savefig(out2, dpi=140)
print("saved:", out2, os.path.getsize(out2))