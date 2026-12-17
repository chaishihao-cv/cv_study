# day11 任务卡（已填）· 保存 / 加载模型

脚本：`D:\cv_study\stage3_pytorch\day11_save_load_model.py`（10 个空，已全部填完）
运行日志：`notes/day11_run_log.txt`（108.4 s）
状态：**6 个任务全跑通**，两处任务卡期望值已按实测更正

---

## 一、10 个空的填法

### 空1 — state_dict 解剖（任务 1）

```python
n_param_items = len(list(m.named_parameters()))                    # 14
n_buf_items   = len(list(m.named_buffers()))                       # 12
n_param_numel = sum(t.numel() for _, t in m.named_parameters())    # 97,938
n_buf_numel   = sum(t.numel() for _, t in m.named_buffers())       # 484
buf_names     = [n for n, _ in m.named_buffers()]                  # 12 个名字
```

实测：`26 项 = 14 + 12`，`97,938 + 484`，buffer 全是 4 组 BN 的三件套。✅

### 空2 — 三种保存（任务 2）

```python
torch.save(m.state_dict(), p_a)                                   # 393.4 KB
torch.save(m, p_b)                                                # 399.6 KB
torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "epoch": 1}, p_c)   # 1170.5 KB
```

理论下限 `97,938×4B = 382.6 KB`；checkpoint ≈ 权重 + 2 倍权重（Adam 双动量）。✅

### 空3、空4 — 断点续训（任务 3）

```python
# 空3：存断点 + 重建 + 加载（带优化器）
torch.save({"model": mB.state_dict(), "opt": oB.state_dict()}, ck)
mB2 = SmallCNN().to(dev)
oB2 = torch.optim.AdamW(mB2.parameters(), lr=1e-3)
d = torch.load(ck, map_location=dev, weights_only=False)
mB2.load_state_dict(d["model"])
oB2.load_state_dict(d["opt"])
train_epochs(mB2, oB2, 2, tlB, vl, crit, dev, "B 续 2 轮")

# 空4：同样重建，但只恢复权重（复用 d，不重新 load）
mC2 = SmallCNN().to(dev)
oC2 = torch.optim.AdamW(mC2.parameters(), lr=1e-3)
mC2.load_state_dict(d["model"])
train_epochs(mC2, oC2, 2, tlC, vl, crit, dev, "C 续 2 轮")
```

实测：

| 组 | ep3 | ep4 | 末权重模 |
|---|---|---|---|
| A 一口气 4 轮 | 0.671 / 0.6454 | 0.666 / 0.6241 | 18.016 |
| B 带优化器续 | 0.674 / 0.6170 | 0.667 / 0.6879 | 18.017 |
| C 只恢复权重 | 0.688 / 0.5816 | 0.681 / 0.6454 | 18.091 |

同一断点走一步：**0.0412 vs 0.3129 → 7.59 倍**，后者 ≈ `lr·√97,938 = 0.3130`。✅

### 空5、空6、空7 — 三种加载不匹配（任务 4）

```python
m2.load_state_dict(sd3)          # 空5：3 类 → 2 类，shape 报错
m3b.load_state_dict(sd2)         # 空6：2 类 → 3 类，实测仍是 shape 报错（不是 Missing key）
ret = m3b.load_state_dict(sd2_missing, strict=False)   # 空7
```

实测原文：

```text
[1] size mismatch for head.2.weight: copying a param with shape torch.Size([3, 128])
    from checkpoint, the shape in current model is torch.Size([2, 128]).
[2] size mismatch for head.2.weight: copying a param with shape torch.Size([2, 128])
    from checkpoint, the shape in current model is torch.Size([3, 128]).
[3] _IncompatibleKeys(missing_keys=['head.2.weight', 'head.2.bias'], unexpected_keys=[])
```

> ⚠ **任务卡原来的期望写错了**：它说 [2] 会报 `Missing key(s)`。实际上 `sd2` 是完整的 26 项，只是形状不同，所以报的还是 shape。**真正报 Missing key 的场景是"字典里少 key"**（即把 `head.2.*` 删掉后用 `strict=True`）。

### 空8、空9 — 少 buffer 的后果（任务 5）

```python
only_params = {k: v for k, v in full.items()
               if not (k.endswith("running_mean") or k.endswith("running_var")
                       or k.endswith("num_batches_tracked"))}      # 14 个 key
m_par.load_state_dict(only_params, strict=False)
```

实测：完整 **0.6596**（93/141）→ 只参数 **0.5887**（83/141），低于全猜狗基线 0.6383。

> ⚠ **口径修正**：讲义原写 0.4965 / 0.6383（当时探针训得更久）。本次 2 轮时完整加载只有 0.6312，与基线重合、看不出差异；改成 6 轮差距才显形。对照实验要留足预算。

### 空10 — 结论（任务 6）

见 `notes/day11.md` 第二节五条，已能背。

---

## 二、自测三问

**Q1：`state_dict` 里有什么？**
A：14 个参数张量（97,938 标量）+ 12 个 buffer（484 标量，4 组 BN 的 running_mean / running_var / num_batches_tracked）。

**Q2：断点续训为什么必须存优化器？**
A：Adam 冷启动 `√v̂ ≈ 0`，步长退化成 `lr·sign(g)`，每参数迈满一步；实测位移 0.3129 = 7.59 倍于带状态的 0.0412，且 ≈ `lr·√N`。

**Q3：加载完 acc 掉了，怎么查？**
A：查 BN 的 buffer 是否一起存/load，是否 `model.eval()`；实测只加载参数 0.6596 → 0.5887。

---

## 三、收工清单

- [x] 10 个空全填，脚本跑完 108.4 s
- [x] 任务 1：26 = 14 + 12、97,938 + 484
- [x] 任务 2：三种大小 393.4 / 399.6 / 1170.5 KB
- [x] 任务 3：A/B/C 三组对比 + 7.59 倍位移
- [x] 任务 4：看到两种 shape 报错 + strict=False 的返回值，知道它救不了 shape
- [x] 任务 5：看到 0.6596 → 0.5887，能解释为什么低于基线
- [x] 空10 五条结论能背
- [x] day11 三件套整理完毕、推 git、同步课件
