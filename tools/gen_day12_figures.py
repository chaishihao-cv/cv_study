# -*- coding: utf-8 -*-
"""day12 出图：深度扫描的梯度范数 + plain/res 训练曲线

数据来自 notes/day12_prep_result.json。
图中文字用英文：本机 matplotlib 缺中文字形，写中文会报 Glyph missing。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NOTES = os.path.join(HERE, "..", "notes")
R = json.load(open(os.path.join(NOTES, "day12_prep_result.json"), encoding="utf-8"))

fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.3))

# ---- (a) 梯度范数 vs 深度 ----
gc = R["grad_curve"]
ax[0].plot(gc["depths"], gc["plain"], "-o", color="tab:red", label="plain (no shortcut)")
ax[0].plot(gc["depths"], gc["res"], "-s", color="tab:blue", label="residual")
ax[0].set_yscale("log")
ax[0].set_xlabel("number of blocks")
ax[0].set_ylabel("||grad|| of first conv (log)")
ax[0].set_title("Gradient at the stem vs depth")
ax[0].grid(alpha=0.3, which="both")
ax[0].legend(fontsize=8)
ratio = gc["plain"][-1] / gc["res"][-1]
ax[0].text(0.03, 0.06, f"depth {gc['depths'][-1]}: plain / res = {ratio:.0f}x",
           transform=ax[0].transAxes, fontsize=9)

# ---- (b) train loss ----
for kind, color, mark in (("plain", "tab:red", "o"), ("res", "tab:blue", "s")):
    h = R["train"][kind]["hist"]
    ax[1].plot([d["ep"] for d in h], [d["tr_loss"] for d in h], "-" + mark, color=color, label=kind)
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("train loss")
ax[1].set_title("Train loss (6 blocks, 16 ch)")
ax[1].grid(alpha=0.3)
ax[1].legend(fontsize=8)

# ---- (c) val acc ----
for kind, color, mark in (("plain", "tab:red", "o"), ("res", "tab:blue", "s")):
    h = R["train"][kind]["hist"]
    ax[2].plot([d["ep"] for d in h], [d["va_acc"] for d in h], "-" + mark, color=color, label=kind)
ax[2].axhline(0.6383, color="k", ls=":", lw=1)
ax[2].text(1.02, 0.641, "all-dog baseline", fontsize=8)
ax[2].set_xlabel("epoch")
ax[2].set_ylabel("val acc")
ax[2].set_title("Val acc (141 imgs, noisy)")
ax[2].grid(alpha=0.3)
ax[2].legend(fontsize=8)

plt.tight_layout()
out = os.path.join(NOTES, "day12_residual_compare.png")
plt.savefig(out, dpi=130)
print("已存", out)
