# -*- coding: utf-8 -*-
"""day13 出图：A/B/C/D 四组的 val_acc 与 tr_loss 曲线（带全猜狗基线）"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

NOTES = r"D:\cv_study\notes"
data = json.load(open(os.path.join(NOTES, "day13_prep_result.json"), encoding="utf-8"))

# 中文字体
for f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

order = ["A_scratch_lr3e4", "B_head_only", "C_finetune_lr1e4", "D_finetune_lr1e3"]
label = {"A_scratch_lr3e4": "A 从零训（lr=3e-4）",
         "B_head_only": "B 只训头（1026 个参数）",
         "C_finetune_lr1e4": "C 微调 layer3/4（lr=1e-4）",
         "D_finetune_lr1e3": "D 微调 layer3/4（lr=1e-3）"}
color = {"A_scratch_lr3e4": "#888888", "B_head_only": "#1f77b4",
         "C_finetune_lr1e4": "#d62728", "D_finetune_lr1e3": "#2ca02c"}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for k in order:
    h = data[k]["hist"]
    ep = [d["ep"] for d in h]
    axes[0].plot(ep, [d["tr_loss"] for d in h], marker="o", color=color[k], label=label[k])
    axes[1].plot(ep, [d["va_acc"] for d in h], marker="o", color=color[k], label=label[k])

axes[0].set_title("train loss"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
axes[1].set_title("val acc"); axes[1].set_xlabel("epoch"); axes[1].set_ylabel("acc")
axes[1].axhline(0.6383, ls="--", c="k", lw=1, label="全猜狗基线 0.6383")
axes[1].axhline(1 / 2, ls=":", c="orange", lw=1, label="随机 0.5")
for ax in axes:
    ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_xticks([1, 2, 3])
fig.suptitle("day13 · ResNet18 微调四组对照（160×160，batch 24，3 轮）", fontsize=11)
fig.tight_layout()
out = os.path.join(NOTES, "day13_finetune_compare.png")
fig.savefig(out, dpi=140)
print("saved:", out, os.path.getsize(out), "bytes")
