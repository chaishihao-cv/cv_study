# -*- coding: utf-8 -*-
"""day14 补图：001825.jpg 真实的「猫框被狗框包住」IoU=0.5698"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image

VOC = r"D:\YOLO\VOC"
NOTES = r"D:\cv_study\notes"

for f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

cat = [1, 39, 403, 300]
dog = [1, 3, 500, 372]
inter = (cat[2] - cat[0]) * (cat[3] - cat[1])          # 交集 = 猫框
union = (dog[2] - dog[0]) * (dog[3] - dog[1])          # 并集 = 狗框
iou = inter / union

img = Image.open(os.path.join(VOC, "JPEGImages", "001825.jpg"))
print("image size:", img.size, " IoU =", round(iou, 4), f"({inter}/{union})")

fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

# 左：真实图 + 两个框
ax = axes[0]
ax.imshow(img)
ax.add_patch(Rectangle((dog[0], dog[1]), dog[2] - dog[0], dog[3] - dog[1],
                       fill=False, ec="#d62728", lw=2.4, ls="--"))
ax.add_patch(Rectangle((cat[0], cat[1]), cat[2] - cat[0], cat[3] - cat[1],
                       fill=False, ec="#1f77b4", lw=2.4))
ax.text(dog[0] + 8, dog[1] + 30, "dog [1,3,500,372]  0.90",
        color="#d62728", fontsize=10, weight="bold")
ax.text(cat[0] + 8, cat[3] - 15, "cat [1,39,403,300]  0.80",
        color="#1f77b4", fontsize=10, weight="bold")
ax.set_title("001825.jpg：猫整个蹲在狗框里面", fontsize=11)
ax.axis("off")

# 右：数字怎么来的
ax = axes[1]
ax.axis("off")
ax.add_patch(Rectangle((0.03, 0.52), 0.94, 0.44, transform=ax.transAxes,
                       fc="#eaf3fb", ec="#1f77b4", lw=1.4))
ax.text(0.06, 0.90, "cat 框四条边全在 dog 框内：", transform=ax.transAxes, fontsize=11)
ax.text(0.08, 0.83, "左 1 ≥ 1    上 39 ≥ 3    右 403 ≤ 500    下 300 ≤ 372",
        transform=ax.transAxes, fontsize=9.6)
ax.text(0.06, 0.74, "→ 交集 = cat 框本身", transform=ax.transAxes, fontsize=11, color="#1f77b4")
ax.text(0.08, 0.67, "402 × 261 = 104,922", transform=ax.transAxes, fontsize=10.5,
        )
ax.text(0.06, 0.58, "→ 并集 = dog 框本身", transform=ax.transAxes, fontsize=11, color="#d62728")
ax.text(0.08, 0.52, "499 × 369 = 184,131", transform=ax.transAxes, fontsize=10.5,
        )

ax.text(0.06, 0.40, "IoU = 104,922 / 184,131 = 0.5698", transform=ax.transAxes,
        fontsize=13.5, weight="bold")
ax.text(0.06, 0.33, "= 小框面积 ÷ 大框面积（包含关系的固定形态）", transform=ax.transAxes,
        fontsize=10, style="italic")

ax.add_patch(Rectangle((0.03, 0.06), 0.94, 0.20, transform=ax.transAxes,
                       fc="#fdecea", ec="#d62728", lw=1.4))
ax.text(0.06, 0.19, "0.5698 > 0.5（NMS 默认阈值）", transform=ax.transAxes,
        fontsize=11.5, color="#c0392b", weight="bold")
ax.text(0.06, 0.10, "类无关 NMS：dog 0.90 留下，cat 0.80 被当重复框删掉 → 猫消失",
        transform=ax.transAxes, fontsize=10)
ax.text(0.06, 0.03, "按类 NMS：cat / dog 各一队，互不比 IoU → 两个都留",
        transform=ax.transAxes, fontsize=10, color="#27ae60")

fig.suptitle("day14 · IoU 0.5698 是怎么来的、它为什么危险", fontsize=12)
fig.tight_layout()
out = os.path.join(NOTES, "day14_001825_catdog.png")
fig.savefig(out, dpi=140)
print("saved:", out, os.path.getsize(out), "bytes")
