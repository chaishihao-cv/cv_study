# -*- coding: utf-8 -*-
"""day11 出图：断点续训三条曲线 + 恢复后第一步的位移对比

数据来自 notes/day11_prep_result.json（由 day11 备课脚本生成）。
图中文字一律用英文：本机 matplotlib 缺中文字形，写中文会报 Glyph missing。
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NOTES = os.path.join(HERE, "..", "notes")
R = json.load(open(os.path.join(NOTES, "day11_prep_result.json"), encoding="utf-8"))

A = R["resume"]["A"]
B1 = R["resume"]["B1"]
B2 = R["resume"]["B2"]
C2 = R["resume"]["C2"]

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))

# ---- 左：train_loss 三条 ----
ax[0].plot([d["ep"] for d in A], [d["tr_loss"] for d in A], "-o", color="tab:gray",
           lw=2, label="A: 4 epochs in one run")
ax[0].plot([d["ep"] for d in B1] + [d["ep"] for d in B2],
           [d["tr_loss"] for d in B1] + [d["tr_loss"] for d in B2], "-o", color="tab:blue",
           label="B: 2 + resume with optimizer state")
ax[0].plot([d["ep"] for d in B1] + [d["ep"] for d in C2],
           [d["tr_loss"] for d in B1] + [d["tr_loss"] for d in C2], "s--", color="tab:red",
           label="C: 2 + resume weights only")
ax[0].axvline(2.5, color="k", ls=":", lw=1)
ax[0].text(2.55, 0.699, "save / reload here", fontsize=8)
ax[0].set_xlabel("epoch")
ax[0].set_ylabel("train loss")
ax[0].set_title("Checkpoint resume: loss")
ax[0].grid(alpha=0.3)
ax[0].legend(fontsize=8, loc="lower left")

# ---- 右：恢复后第一步的 ||dtheta|| ----
sn = R["resume_step_norm"]
bars = ax[1].bar(["with\noptimizer state", "weights\nonly"],
                 [sn["with_opt"], sn["weight_only"]],
                 color=["tab:blue", "tab:red"], width=0.55)
for b, v in zip(bars, [sn["with_opt"], sn["weight_only"]]):
    ax[1].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", fontsize=10)
ax[1].set_ylabel("||delta theta|| after 1 step")
ax[1].set_title(f"First step size after resume  (x{sn['ratio']:.1f} bigger)")
ax[1].set_ylim(0, 0.36)
ax[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
out = os.path.join(NOTES, "day11_resume_compare.png")
plt.savefig(out, dpi=130)
print("已存", out)
