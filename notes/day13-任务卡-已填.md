# day13 任务卡（已填）· ResNet18 微调

脚本：`D:\cv_study\stage3_pytorch\day13_resnet_finetune.py`（9 个空，已全部填完）
运行日志：`notes/day13_run_log.txt`
数据：`D:\cv_study\data\pets_voc`（613 / 141，缩到 160×160）
状态：**6 个任务全跑通**，本次耗时 38.9 s（四组各 3 轮）

---

## 一、完成情况

| # | 任务 | 空 | 填法 | 期望 | 实测 | 判定 |
|---|---|---|---|---|---|---|
| 1 | 换头 + 参数账 | 空1 | `net.fc = nn.Linear(512, 2)` | 11,177,538 / fc 1,026 / layer4 75.1% | 完全一致 | ✅ |
| 2 | 三档冻结 | 空2 | `for p in net.parameters(): p.requires_grad=False` → `for p in net.fc.parameters(): p.requires_grad=True` | 1,026（0.009%） | 1,026 | ✅ |
| 2 | | 空3 | **先全局冻结**，再 `for m in (net.layer3, net.layer4, net.fc): for p in m.parameters(): p.requires_grad=True` | 10,494,466（93.9%） | 第一次 11,177,538（100%）→ 补上全局冻结后 **10,494,466** | ⚠→✅ |
| 3 | 只训头（B） | 空5 | `run("B_head_only", build(True,"head"), tl, vl, lr=1e-3)` | ~0.85，约 12 s | 0.7801 / 0.8369 / **0.8440**，11.3 s | ✅ |
| 4 | 微调 lr 对照 | 空6 | C `lr=1e-4`、D `lr=1e-3`，均 `build(True,"finetune")` | C ~0.87；D 0.6383 | C 0.8865 / 0.8156 / 0.8085（best **0.8865**）；D 0.6383 / 0.6383 / 0.6383 | ✅ |
| 5 | BN 辅助函数 | 空4 | `for m in net.modules(): if isinstance(m, nn.BatchNorm2d): m.eval()` | — | — | ✅ |
| 5 | BN train/eval | 空7 | 同一张图打 `p_train.tolist()` / `p_eval.tolist()` | 两模式概率不同 | train [0.5272, 0.4728]；eval [0.4955, 0.5045] | ✅ |
| 6 | 存 best + 复现 | 空8 | `torch.save({"model": state, ...})` → 新模型 `load_state_dict(..., strict=True)` → `eval()` + `no_grad()` | acc = best | **0.8440** = B best | ✅ |
| 6 | | 空9 | 五条结论（迁移学什么 / 三档冻结 / lr / BN / 工程落地） | 五条齐 | 五条齐 | ✅ |

**9 个空，8 个一次通过；空3 漏了"先全局冻结"，已修正并重跑。**

---

## 二、三处需要改的地方（已改）

### 1. 空3 漏了全局冻结（最隐蔽）

```python
# 写成了：只把 layer3/4/fc 设成 True —— 其余层本来就是 True
for m in (net.layer3, net.layer4, net.fc):
    for p in m.parameters(): p.requires_grad = True
# 任务2 打出：finetune 可训 11,177,538 / 总 11,177,538 (100.000%)  ← 没冻住

# 正确：先全局冻，再放开
for p in net.parameters(): p.requires_grad = False
for m in (net.layer3, net.layer4, net.fc):
    for p in m.parameters(): p.requires_grad = True
# → finetune 可训 10,494,466 / 总 11,177,538 (93.889%)
```

教训：**`n_trainable()` 是唯一判据** —— 看到 100% 就说明冻结没生效。

### 2. `task6(vl, None)` 导致 `TypeError`

```
TypeError: expected state_dict to be dict-like, got <class 'NoneType'>
```

`torch.save({"model": None, ...})` 存进去的是 None。改法：`task3_4` 末尾 `return stateB`，`main()` 里 `stateB = task3_4(tl, vl)` → `task6(vl, stateB)`。

### 3. acc 算成了"6 个批次准确率之和"

```python
# 错：每批 (对/批大小) 再相加 → 6 个 ~0.84 相加 = 5.0655
acc += (p.argmax(1) == yb).sum().item() / len(xb)

# 对：累加答对张数，最后除以总张数
correct += (net(xb).argmax(1) == yb).sum().item(); total += yb.size(0)
# → 0.8440
```

另：外层已有 `with torch.no_grad():` 就不必在内层再套一层；`argmax` 前也不需要 `softmax`。

---

## 三、实测数字存档

```text
device: cuda | 数据: 613 141 | 总耗时 38.9s

任务 1：1000 类 总 11,689,512 | fc 513,000
        2 类 总 11,177,538 | fc 1,026 | backbone 11,176,512 | layer4 占比 75.1%

任务 2：scratch  可训 11,177,538 / 11,177,538 (100.000%)
        head     可训      1,026 / 11,177,538 (0.009%)
        finetune 可训 10,494,466 / 11,177,538 (93.889%)

任务 3：B_head_only ep1 0.4463/0.7801  ep2 0.2711/0.8369  ep3 0.2432/0.8440  | 11.3s | best 0.8440

任务 4：C_finetune(lr 1e-4) ep1 0.4214/0.8865  ep2 0.1863/0.8156  ep3 0.1173/0.8085 | 12.4s | best 0.8865
        D_finetune(lr 1e-3) ep1 0.7964/0.6383  ep2 0.6964/0.6383  ep3 0.6927/0.6383 | 12.5s | best 0.6383

任务 5：train(): [0.5272, 0.4728]
        eval() : [0.4955, 0.5045]

任务 6：acc: 0.8440   （与 B 组 best 完全一致）
        ckpt: notes/day13_ckpt/best_head.pt
        基线：随机 0.5；全猜狗 90/141 = 0.6383
```

---

## 四、三问三答（自测，已能背）

**Q1：迁移学习到底"迁移"的是什么？**
A：ImageNet 128 万张图学到的**通用视觉特征**：浅层边缘/颜色块，中层纹理/局部形状，深层物体部件。猫狗和 ImageNet 的 1000 类分布不同，但边缘纹理共用，所以换掉最后的分类头、保留 backbone 就够。

**Q2：什么时候只训头，什么时候微调，什么时候从零训？**
A：数据小、域像 → 只训头（1,026 参数，11 秒到 0.844）；数据中等 → 解冻最后 1~2 个 stage（10.5M 参数，0.8865）；数据量大或域差得远 → 全量微调 / 从零训（本日 3 轮从零训停在 0.6383）。

**Q3：微调时 lr 为什么必须降？**
A：预训练权重已在好的极小值附近，`lr=1e-3` 的冷启动步长约 `lr·√N ≈ 3.2`，权重模才 10~15，一步推走两三成。实测同结构 1e-4 得 0.8865，1e-3 直接崩回 0.6383。经验：backbone 1e-4~1e-5，新头 1e-3（分组 lr）。

---

## 五、收工清单

- [x] 9 个空全填，脚本从 `device:` 跑到总耗时
- [x] 任务 1 看到 11,177,538 / 1,026 / layer4 75.1%
- [x] 任务 2 三个可训数 11,177,538 / 1,026 / 10,494,466 都对
- [x] 任务 3 B 组 11.3 秒 best 0.8440，能说出"这 0.84 是预训练送的"
- [x] 任务 4 亲眼看到 C 0.8865 与 D 0.6383 的差距；能解释 D 为什么崩
- [x] 任务 5 两种模式概率不同，能解释 batch=1 时 BN 在干什么
- [x] 任务 6 复现 acc 0.8440 = best
- [x] 空9 五条结论能不看讲义背出来