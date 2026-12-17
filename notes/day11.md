# day11 · 保存 / 加载模型（state_dict 里到底装了什么）

> 日期：2026-12-15 备课 / 2026-12-17 填空跑通　｜　脚本：`stage3_pytorch/day11_save_load_model.py`（10 个空，已全部填完）
> 数据：`D:\cv_study\data\pets_voc`（train 613 / val 141）　｜　模型：`SmallCNN`（97,938 参数，4 组 BN）
> 环境：RTX 3050 Laptop 4GB / torch 2.4.1+cu118 / Python 3.12.4
> 运行日志：`notes/day11_run_log.txt`（全脚本 108.4 s，任务 3 与任务 5 占大头）

---

## 一、今天到底做了什么

| 任务 | 做的事 | 本次实测 |
|---|---|---|
| 1 | 解剖 `state_dict` | **26 项 = 14 个参数张量（97,938 标量）+ 12 个 buffer（484 标量）** |
| 2 | 三种保存方式的文件大小 | state_dict 393.4 KB / 整个对象 399.6 KB / checkpoint 1170.5 KB |
| 3 | 断点续训 A/B/C + 走一步测位移 | A 0.666/0.6241、B 0.667/0.6879、C 0.681/0.6454；**0.0412 vs 0.3129（7.59 倍）** |
| 4 | 三种加载不匹配 | shape 报错 ×2、`strict=False` 返回 missing_keys |
| 5 | 只加载参数（丢 buffer） | 完整 0.6596 → **只参数 0.5887（低于全猜狗基线 0.6383）** |
| 6 | 结论五条 | 见第二节 |

---

## 二、结论（五条，能背出来才算过）

```text
① 存什么：state_dict = 参数（14 项 / 97,938 个）+ buffer（12 项 / 484 个）。
   BN 的 running_mean / running_var / num_batches_tracked 也在里面，它们不是参数，但是"状态"。

② 存多大：纯权重 393.4 KB（理论 97,938×4B = 382.6 KB，多出约 10 KB 是 zip 头 + buffer）；
   整个对象 399.6 KB；checkpoint（含 AdamW 双动量）1170.5 KB ≈ 权重 + 2 倍权重。

③ 为什么不能存整个对象：torch.save(model) 把 "__main__.SmallCNN" 这个类路径写进 pickle，
   换脚本名 / 改类名 / 升级 torch 都可能加载不回来，而且 pickle 可执行任意代码。

④ 续训必须存优化器：只恢复权重时，冷启动的 Adam 每个参数迈满一步 lr，
   ‖Δθ‖ = 0.3129 ≈ lr·√N = 1e-3×√97,938 = 0.3130，是带状态那组 0.0412 的 7.59 倍 —— 等于把热身重做一遍。

⑤ 坑：strict=False 只放过"缺 key / 多 key"，救不了 shape 不匹配；
   只加载参数不加载 buffer，权重"都在"，acc 却掉到 baseline 以下。
```

---

## 三、state_dict 里到底有什么

```python
sd = model.state_dict()                                   # OrderedDict: 名字 → 张量
n_param_items = len(list(m.named_parameters()))           # 14
n_buf_items = len(list(m.named_buffers()))                # 12
n_param_numel = sum(t.numel() for _, t in m.named_parameters())   # 97,938
n_buf_numel = sum(t.numel() for _, t in m.named_buffers())        # 484
```

| 类别 | 项数 | 标量数 | 是什么 |
|---|---|---|---|
| 参数 | 14 | 97,938 | 4 组 conv/linear 的 weight + 4 组 BN 的 gamma/beta |
| buffer | 12 | 484 | 4 组 BN × (running_mean, running_var, num_batches_tracked) |

484 怎么来的：`(16+32+64+128) × 2 + 4 = 480 + 4`。

**为什么 buffer 也算"状态"**：`train()` 时 BN 用当前 batch 的统计量、同时滑动更新 running stats；`eval()` 时**只用** running stats。丢掉 buffer，eval 就用初始值（mean=0, var=1）去归一化 —— 后面几层权重再准也没用。

---

## 四、三种保存方式与文件大小

```python
torch.save(m.state_dict(), p_a)                     # 393.4 KB：纯张量，跨环境稳定
torch.save(m, p_b)                                  # 399.6 KB：整个对象，多写"类路径"
torch.save({"model": ..., "opt": ..., "epoch": 1}, p_c)   # 1170.5 KB：断点续训标准包
```

- A 的理论下限 `97,938 × 4B = 382.6 KB`，实际 393.4 KB，差的是 zip 头 + 484 个 buffer；
- B 只比 A 大 6 KB —— **多出来的不是数据，是"怎么重建这个对象"的指令**；
- C ≈ A + 2×权重：Adam 每个参数还要存 `exp_avg`、`exp_avg_sq` 两份动量。

⚠ Adam/AdamW 的 `state` 是**懒创建**的：没 `step()` 过，`optimizer.state_dict()["state"]` 是空的。所以任务 2 里先造一批假数据走一步。

---

## 五、断点续训 A/B/C（今天最值钱的一节）

同样的初始权重（`manual_seed(0)`）、同样的批次顺序（`make_train_loader(seed=1234)`）、同样的 AdamW lr=1e-3：

| 组 | 做法 | ep1 | ep2 | ep3 | ep4 | 末权重模 |
|---|---|---|---|---|---|---|
| A | 一口气 4 轮 | 0.710 / 0.3688 | 0.689 / 0.6312 | 0.671 / 0.6454 | 0.666 / 0.6241 | 18.016 |
| B | 2 轮 → 存 → 带优化器续 2 轮 | 0.710 / 0.3688 | 0.689 / 0.6312 | 0.674 / 0.6170 | **0.667 / 0.6879** | 18.017 |
| C | 2 轮 → 存 → 只恢复权重续 2 轮 | 0.710 / 0.3688 | 0.689 / 0.6241 | 0.688 / 0.5816 | **0.681 / 0.6454** | 18.091 |

**直接证据**（从同一个断点各走一步，测 ‖Δθ‖）：

```text
带优化器状态  0.0412
只恢复权重    0.3129     → 7.59 倍，且 0.3129 ≈ lr·√N = 0.3130
```

为什么冷启动会迈这么大：`v = 0` → `√v̂` 也 ≈ 0 → 分母只剩 ε，`w -= lr·m̂/(√v̂+ε) ≈ lr·sign(m̂)`，即**每个参数都朝梯度方向迈满整步 lr**，整条向量的位移就是 `lr·√N`。而带状态时 `√v` 是历史梯度尺度的滑动平均，步长被压回正常量级。

**为什么 B 和 A 还差 0.002**：新建 `SmallCNN()` 本身要消耗全局 RNG，数据增强序列跟"一口气跑完"错位了。要逐位复现，checkpoint 里还得存 `torch.get_rng_state()`。C 组 ep2 的 0.6241 ≠ B 的 0.6312 也是同一个原因。

---

## 六、三种加载不匹配（实测原文）

| 场景 | 实测 |
|---|---|
| 3 类权重 → 2 类模型 | `size mismatch for head.2.weight: copying a param with shape torch.Size([3, 128]) from checkpoint, the shape in current model is torch.Size([2, 128]).` |
| 2 类权重 → 3 类模型 | `size mismatch for head.2.weight: copying a param with shape torch.Size([2, 128]) from checkpoint, the shape in current model is torch.Size([3, 128]).` |
| 删掉 `head.2.*` 后 `strict=False` | `_IncompatibleKeys(missing_keys=['head.2.weight', 'head.2.bias'], unexpected_keys=[])` |

**两处要纠正的认知（本日实测发现）**：

1. 任务卡原写"2 类字典灌 3 类模型会报 Missing key"——**错**。那份字典是完整的 26 项，只是 shape 不同，所以报的还是 `size mismatch`。真正报 `Missing key(s)` 的是"字典里压根没有这个 key"，也就是第三种场景用 `strict=True`。
2. `strict=False` **只放过缺 key / 多 key，救不了 shape 不匹配**。加载别人改过分类头的权重，正确姿势是：先自己删掉不匹配的 key（`{k:v for k,v in sd.items() if not k.startswith("head.2.")}`），再 `strict=False`，并检查返回的 `missing_keys`。

---

## 七、少存 buffer 的后果（任务 5）

探针模型训 6 轮（取 val 0.6596 那一刻的 state_dict），然后两种加载：

| 加载内容 | val_acc | 说明 |
|---|---|---|
| 完整 state_dict（14 参数 + 12 buffer） | **0.6596**（93/141） | 复现训练结束时的成绩 |
| 只加载 14 个参数张量 | **0.5887**（83/141） | **低于全猜狗基线 0.6383（90/141）** |

**口径修正**：原始讲义写的是 0.4965 / 0.6383，那是探针训更久时的数字。本次跑 2 轮时完整加载只有 0.6312，和基线几乎重合，看不出差异；改成 6 轮差距才显形。**这本身就是个教训：对照实验要留足预算，否则结论会被噪声吃掉。**

结论一句话：**权重都在，模型却是坏的**。这是检测项目里最典型的翻车姿势之一——导出只存了 `model.state_dict()` 却忘了 BN buffer，或者用了没 `eval()` 的模型。

---

## 八、工程规范

```python
ckpt = {
    "epoch": ep,
    "model": model.state_dict(),
    "opt": opt.state_dict(),
    "scheduler": sch.state_dict(),
    "best_acc": best,
    "config": {"arch": "smallcnn", "lr": 1e-3, "wd": 1e-2},
}
torch.save(ckpt, f"ckpt_ep{ep}.pt")
```

- **last**（每轮覆盖）用于续训，**best**（按 val_acc 存）用于导出；
- 文件名带 epoch / 指标，别叫 `model_final_final.pt`；
- 推理三件套：`model.eval()` + `torch.no_grad()` + `load_state_dict(..., strict=True)`；
- 跨设备：`map_location="cpu"` 或 `map_location=dev`；
- 加载完**必须**在验证集跑一遍，acc 对不上就是 buffer 出问题了。

---

## 九、今天踩的坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 优化器 state 为空 | `optimizer.state_dict()["state"]` 是 `{}` | Adam 系懒创建，先 `step()` 一次再存 |
| `strict=False` 救不了 shape | 照样 `RuntimeError` | 先过滤不匹配的 key，再 `strict=False` |
| 任务卡期望写错 | "2 类→3 类报 Missing key" 实测是 shape | 已在讲义与任务卡更正 |
| 对照实验预算不足 | 2 轮时 0.6312 与基线 0.6383 重合，看不出差异 | 探针改 6 轮 |
| torch.load 的 `weights_only` | torch 2.6 起默认 True，加载 dict 会报错 | 显式 `weights_only=False` |

---

## 十、面试话术（三问三答）

**Q1：`state_dict` 里有什么？为什么它比整个模型对象好？**
A：14 个参数张量（97,938 个标量）+ 12 个 buffer（484 个，BN 的滑动统计量）。它只是"名字 → 张量"的字典，不含类路径，所以跨脚本、跨环境、跨 torch 版本都稳定；`torch.save(model)` 走 pickle 存了 `__main__.SmallCNN`，换脚本就 `AttributeError`，还有执行任意代码的风险。

**Q2：断点续训为什么必须存优化器状态？给数字。**
A：Adam 的 `exp_avg_sq` 归零后分母只剩 ε，步长退化成 `lr·sign(g)`。实测同一断点走一步：带状态 0.0412，只权重 0.3129（7.59 倍），而 0.3129 ≈ `lr·√N = 1e-3×√97,938 = 0.3130`，正好是"每参数迈满一步"的理论值。

**Q3：模型加载完 acc 掉了一大截，权重明明都在，怎么查？**
A：先查 BN 的 buffer（`running_mean` / `running_var` / `num_batches_tracked`）有没有一起存、一起 load；再确认推理时 `model.eval()` 了。实测只加载 14 个参数时 val_acc 从 0.6596 掉到 0.5887，比全猜狗基线 0.6383 还低。

---

## 十一、待办

- [x] 10 个空全填，脚本从头跑到尾（108.4 s）
- [x] 任务 1：26 = 14 + 12，97,938 + 484
- [x] 任务 2：393.4 / 399.6 / 1170.5 KB
- [x] 任务 3：A/B/C 三组 + 7.59 倍位移
- [x] 任务 4：两种 shape 报错 + strict=False 返回值
- [x] 任务 5：0.6596 → 0.5887（低于基线）
- [ ] day13：ResNet18 微调（要频繁存 checkpoint，今天的 ckpt 结构直接复用）
