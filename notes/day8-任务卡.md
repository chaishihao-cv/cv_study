# day8 任务卡 · 第一次用真实照片训练 CNN

> 日期：2026-12-07　｜　预计 3.5 小时　｜　讲义：`notes/day8-详细讲义.md`
> 代码：`D:\cv_study\stage3_pytorch\day8_cnn_cat_dog.py`（骨架已建好，6 个任务按顺序填）
> 数据：`D:\cv_study\data\pets_voc\`（已切好，不用下载不用标注）
> 规矩：**先自己填 → 再跑 → 数字对不上就查**。今天所有"标准答案数字"讲义里都有，但先别看。

**时间预算**

| 环节 | 时间 |
|---|---|
| 任务 1 数清数据 + 算基线 | 20 分钟 |
| 任务 2 写 transform 和 DataLoader | 30 分钟 |
| 任务 3 搭 SmallCNN + 数参数量 | 30 分钟 |
| 任务 4 写训练循环 + 双曲线 | 40 分钟 |
| 任务 5 三组对照实验（最长） | 60 分钟 |
| 任务 6 找 badcase | 30 分钟 |
| 思考题 + 记笔记 | 30 分钟 |

---

## 任务 1 · 数清今天的家底，并算出"摆烂基线"（20 分钟）

**1.1** 打印四个子目录的图片数量，填表：

```python
import os
for split in ("train", "val"):
    for cls in ("cat", "dog"):
        d = os.path.join(r"D:\cv_study\data\pets_voc", split, cls)
        print(split, cls, len(os.listdir(d)))
```

| | cat | dog | 合计 |
|---|---|---|---|
| train |  |  |  |
| val |  |  |  |
| 全部 |  |  |  |

**1.2** 建 `ImageFolder`，打印 `classes` 和 `class_to_idx`，写下来：

```text
classes        = ?
class_to_idx   = ?
```

**1.3** 取一张图，看它的原始尺寸和模式（`Image.open(path).size`、`.mode`），再取 `train_ds[0]`，看 tensor 的 `shape`、`dtype`、`min()`、`max()`。

| 项 | 结果 |
|---|---|
| 原图 size |  |
| 原图 mode |  |
| tensor shape |  |
| tensor dtype |  |
| tensor 取值范围 |  |

**1.4（关键）** 算"全猜多数类"的准确率。验证集里哪个类多？占多少？

```text
多数类 = ?    张数 = ?
摆烂基线 acc = ? / 141 = ?
```

**这个数今天要记住**，它是判断"模型到底学没学到东西"的唯一尺子。

---

## 任务 2 · 写两套 transform + DataLoader（30 分钟）

**2.1** 训练链（`train_tf`），按顺序写这四个：

| 步骤 | 你写的 | 作用一句话 |
|---|---|---|
| 1 | `RandomResizedCrop(224, scale=(0.6, 1.0))` |  |
| 2 | `RandomHorizontalFlip()` |  |
| 3 | `ColorJitter(0.2, 0.2, 0.2)` |  |
| 4 | `ToTensor()` + `Normalize(...)` |  |

**2.2** 验证链（`val_tf`）为什么必须**确定**？写出你的三条步骤，并回答：`Resize(256)` 之后再 `CenterCrop(224)`，和直接 `Resize((224,224))` 有什么不同？

**2.3** 建两个 `DataLoader`，`batch_size=32`、**`num_workers=0`**（Windows 上先别开多进程）。

取一个 batch，检查：

| 检查项 | 期望值 | 你的结果 |
|---|---|---|
| `x.shape` | `(32, 3, 224, 224)` |  |
| `y.shape` | `(32,)` |  |
| `x.min()` / `x.max()` | 归一化后约 `-2.1` / `+2.6` 量级（不是 0~1） |  |
| `len(train_loader)` | 20（19 整批 + 1 尾批） |  |
| 最后一个 batch 的 `x.shape[0]` | **5**（613 = 19×32 + 5） |  |
| `len(val_loader)` | **5**（141 = 4×32 + 13，尾批 13） |  |

**2.4** 取 4 张训练图（同一个 batch 里的），反归一化还原成 0~1，存成 `pets_sample.png` 看一眼增强效果：有没有被裁掉半个身子、有没有被镜像成"左撇子猫"。

```python
def unnorm(t):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1)
```

---

## 任务 3 · 搭 SmallCNN，并数清参数量（30 分钟）

**3.1** 按这个结构写（和 day5 同思路，只是通道翻倍、输入变大）：

```text
输入 3×224×224
conv(3→16, 3×3, pad=1, bias=False) → BN → ReLU → MaxPool(2)      → 16×112×112
conv(16→32, ...) → BN → ReLU → MaxPool(2)                          → 32×56×56
conv(32→64, ...) → BN → ReLU → MaxPool(2)                          → 64×28×28
conv(64→128, ...) → BN → ReLU → MaxPool(2)                         → 128×14×14
AdaptiveAvgPool2d(1) → Flatten → Linear(128→2)
```

四个 `conv_block` 用一个函数复用（别写四遍）。

**3.2** 数参数量，填表（这是今天唯一的手算题，day5 的方法直接用）：

| 层 | 参数量算式 | 数值 |
|---|---|---|
| conv1 (3→16) | 16 × 3 × 3 × 3 |  |
| BN1 | 16 × 2 | 32 |
| conv2 (16→32) |  |  |
| BN2 |  |  |
| conv3 (32→64) |  |  |
| BN3 |  |  |
| conv4 (64→128) |  |  |
| BN4 |  |  |
| Linear(128→2) |  |  |
| **合计** | | **?** |

**标准答案**：`sum(p.numel() for p in model.parameters() if p.requires_grad)` = **97,938**。对不上就回去查哪一层算错了（`bias=False` 的卷积别忘了）。

**3.3** 回答：`AdaptiveAvgPool2d(1)` 为什么比 `Flatten()` 更安全？（提示：换个输入尺寸还会不会报形状错）

---

## 任务 4 · 写训练循环，记两条曲线（40 分钟）

**4.1** 训练循环里五个动作，按顺序写在下面（每个一句话）：

```text
1. opt.zero_grad()
2.
3.
4.
5.
```

**4.2** 每个 epoch 记 4 个数：`train_loss`、`train_acc`、`val_loss`、`val_acc`。**评估前必须做的两件事**：

```python
model.eval()
with torch.no_grad():
    ...
```

回答：漏掉 `model.eval()` 会怎样？（提示：BN + 一个 batch 只有 32 张）

**4.3** 跑 8 轮（`lr=1e-3`, `Adam`, `batch_size=32`），填你的实际结果：

| epoch | train_loss | train_acc | val_acc | 耗时 s |
|---|---|---|---|---|
| 1 |  |  |  |  |
| 2 |  |  |  |  |
| 3 |  |  |  |  |
| 4 |  |  |  |  |
| 5 |  |  |  |  |
| 6 |  |  |  |  |
| 7 |  |  |  |  |
| 8 |  |  |  |  |

**4.4** 和基线比：

```text
你的 best val_acc = ?
摆烂基线        = ?
差多少          = ?
```

如果 best 只比基线高不到 3 个点，**不要怀疑代码**，先在讲义第六节看对照实验。

---

## 任务 5 · 三组对照：lr 和增强各值多少（60 分钟）

只改两个开关，其他全不动（同一个模型结构、同一份数据、同一个 seed）。

| 组 | lr | 增强 | 轮数 | 你的 best val_acc | 出现在第几轮 |
|---|---|---|---|---|---|
| A | 1e-3 | 有 | 8 |  |  |
| B | 3e-4 | 有 | 15 |  |  |
| C | 3e-4 | 无 | 10 |  |  |

**C 组的"无增强"怎么实现**：把 `train_tf` 换成和 `val_tf` 一样（`Resize(256)+CenterCrop(224)`），只改这一行。

**参考值**（我这边实测，你的可以有小幅出入，但趋势必须一致）：

```text
A → 0.6667      B → 0.7163（第 7 轮）      C → 0.6879
```

**5.1** 三条结论写进注释：

1. lr 1e-3 → 3e-4，best 变化多少？为什么？
2. 增强带来多少？为什么这份数据上增益不大？
3. best 为什么不在最后一轮？说明"选模型"要看什么指标？

**5.2** 每组跑完把 `epoch, train_acc, val_acc` 存成一个 list，最后画一张三条线的曲线图（`matplotlib`，横轴 epoch，纵轴 acc，三条线标 A/B/C）。这是你**第一张真实图像任务的训练曲线**，存成 `day8_curves.png`，day13 微调之后要拿它做对比。

---

## 任务 6 · 找 badcase，看看模型到底在"看什么"（30 分钟）

**6.1** 用 best 那轮的权重（或 B 组最后一轮），在验证集上逐张推理，收集**分错的样本**（预测 ≠ 标签）。

**6.2** 存下至少 3 张分错的图（反归一化后保存），每张写一句话分析，例如：

| 文件名 | 真标签 | 预测 | 我认为的原因 |
|---|---|---|---|
| xxx.jpg | cat | dog | 猫只占画面一小角，背景是草地，看起来像狗在远处 |
| ... |  |  |  |

**6.3** 统计：分错的图里，**"猫被猜成狗"和"狗被猜成猫"各多少张**？和训练集的 283:330 不平衡有关系吗？

**6.4（重要）** 回答：如果这三张图在训练集里也有类似难度的样本，"加数据"和"改模型"哪个更有效？为什么？

---

## 思考题（写进 `day8.md` 的"今天想不通的"一节）

1. 为什么 `RandomResizedCrop(scale=(0.6,1.0))` 的下限不能再低（比如 0.3）？在猫狗数据上会发生什么？
2. 如果把 `batch_size` 从 32 改成 8，BN 的统计量会怎么变？对 val_acc 有什么影响？（结合 day7 的 running_mean）
3. 今天 `best val_acc = 0.7163`，但 `train_acc` 也只有 0.66。这说明模型是**过拟合**还是**欠拟合**？两者的区别用一句话讲清，并说明各自该改什么。

---

## 收工检查（全对上才算过）

- [ ] `task1` 表填完，`classes` / `class_to_idx` / 基线 0.6383 对上
- [ ] `x.shape` = `(32,3,224,224)`，`len(train_loader)` = 20，尾批 **5** 张（val 尾批 13 张）
- [ ] `参数量 = 97,938`
- [ ] 8 轮表填完，best val_acc 明确写出来
- [ ] A/B/C 三行填完，趋势和参考值一致
- [ ] `day8_curves.png` 生成，三条线都在
- [ ] 至少 3 张 badcase + 一句原因
- [ ] `notes/day8.md` 写完整，提交并 push
