# day9 任务卡 · 自定义 Dataset / DataLoader

> 日期：2026-12-09　｜　预计 3 小时　｜　讲义：`notes/day9-详细讲义.md`
> 脚本：`D:\cv_study\stage3_pytorch\day9_custom_dataset.py`（8 个 TODO，按任务顺序填）
> 数据：分类用 `D:\cv_study\data\pets_voc`，bbox 用 `D:\YOLO\VOC`
> 规矩：**先自己填 → 再跑 → 数字对不上就查**。标准答案在讲义里，但先别看。

**时间预算**

| 环节 | 时间 |
|---|---|
| 任务 1 写 `CatDogDataset` 三方法 | 40 分钟 |
| 任务 2 与 ImageFolder 逐条对齐 | 20 分钟 |
| 任务 3 DataLoader 三旋钮 + num_workers 计时 | 30 分钟 |
| 任务 4 VOC bbox + `collate_fn` | 50 分钟 |
| 任务 5 换接口训练 3 轮，对比结果 | 30 分钟 |
| 任务 6 `WeightedRandomSampler` | 30 分钟 |
| 思考题 + 记笔记 | 30 分钟 |

---

## 任务 1 · 写 `CatDogDataset` 的三个方法（40 分钟）

**1.1** 填 `__init__`：只做"列清单"，**不许读图**。

```python
for cls in CLASSES:                       # CLASSES = ["cat", "dog"]
    d = os.path.join(root, cls)
    for name in sorted(os.listdir(d)):    # 为什么要 sorted？写在注释里
        # 填空：过滤扩展名 + 存 (路径, 标签)
```

自检：跑完打印 `len(ds)`，train 应为 **613**、val 应为 **141**。

| 项 | 你看到的 |
|---|---|
| `len(train_ds)` | |
| `len(val_ds)` | |
| `ds.samples[0]` | |
| `ds.samples[-1]` | |

**1.2** 填 `__len__` 和 `__getitem__`（五步：取路径 → `with Image.open` → `convert("RGB")` → transform → 返回）。

**1.3** 回答两问（写在注释里）：

```text
① 为什么 __init__ 里不能 Image.open？
② 不写 convert("RGB")，什么图会炸？炸在 DataLoader 的哪一步？
```

---

## 任务 2 · 和 ImageFolder 逐条对齐（20 分钟）

**2.1** 用**确定的 `val_tf`** 比，不要用 `train_tf`：

```python
ref  = datasets.ImageFolder(split_dir, val_tf)
mine = CatDogDataset(split_dir, val_tf)
# 比 len → 比 label → 比 tensor（torch.allclose atol=1e-5）
```

填表：

| split | len(ref) | len(mine) | 张量不一致 | 标签不一致 |
|---|---|---|---|---|
| train | | | | |
| val | | | | |

**2.2** 做这个实验并回答：

```python
# val_tf 下，同一索引取两次
a, _ = ref[0]; b, _ = ref[0]; torch.allclose(a, b)   → ?
# train_tf 下，同一索引取两次
p, _ = mine[0]; q, _ = mine[0]; (p-q).abs().max()     → ?
```

```text
val_tf 两次结果 = ?
train_tf 两次 max diff = ?
为什么两者不同？这说明了验证"等价"时该用哪条链？
```

---

## 任务 3 · DataLoader 三个旋钮 + `num_workers` 计时（30 分钟）

**3.1** 建两个 DataLoader（`batch_size=32`、训练 `shuffle=True`、验证 `shuffle=False`），检查：

| 检查项 | 期望 | 你的结果 |
|---|---|---|
| `len(train_ld)` | 20（19 整批 + 尾批 5） | |
| `len(val_ld)` | 5（4 整批 + 尾批 13） | |
| 一个 batch 的 `x.shape` | `(32,3,224,224)` | |
| `y.dtype` | `torch.int64` | |

**3.2** 填这张计时表（遍历 train 613 张，**只读取+变换，不训练**）：

```python
light_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
for nw in (0, 2, 4):
    ld = DataLoader(light_ds, batch_size=32, shuffle=False, num_workers=nw)
    # 计时 for _ in ld: pass
```

| `num_workers` | 耗时 | 相对 0 是快还是慢 |
|---|---|---|
| 0 | | |
| 2 | | |
| 4 | | |

**3.3** 回答：

```text
① 本机哪个最快？为什么 Windows 上会"越开越慢"？
② 如果没写 if __name__ == "__main__" 会报什么错？（贴报错第一行）
```

---

## 任务 4 · VOC bbox + 手写 `collate_fn`（50 分钟，今天最值钱）

**4.1** 写 `VocBBoxDataset`：从 `D:\YOLO\VOC\Annotations\*.xml` 里读出
`filename`、`size(width,height)`、每个 `object` 的 `name` + `bndbox(xmin,ymin,xmax,ymax)`。
**只保留 cat / dog**，返回 `(img, boxes(N,4) float32, labels(N,) int64)`。

**4.2** 写 `voc_collate`：图 `stack`，框和标签保持 `list`。

**4.3** 先**故意不写** `collate_fn`，跑一次 DataLoader，把报错原文抄下来：

```text
（报错原文）
```

**4.4** 填统计表（全量 5011 个 xml）：

| 项 | 数值 |
|---|---|
| 含 cat 或 dog 的图 | |
| 框总数（cat / dog 各多少） | |
| 多目标图（≥2 个框） | |
| 面积 <10% 的小框占比 | |
| 最小的框占画面面积 | |

**4.5** 打开 `notes/day9_voc_bbox.png`，看三张图（2 框 / 1 框 / 1 小框），回答：

```text
① 为什么 boxes 不能用 tensor 拼 batch？
② 框的坐标是原图尺度（如 500×375），图被缩到 224×224 后，框该怎么办？
   （今天脚本没做这一步，故意留口子 —— 你会怎么改？）
```

---

## 任务 5 · 换接口训练 3 轮，看结果变不变（30 分钟）

同 seed、同模型、同超参（`lr=3e-4`、`bs=32`、`weight_decay=1e-4`、有增强），跑两次：

```python
train_ds = datasets.ImageFolder(...)     # 第一次
train_ds = CatDogDataset(...)            # 第二次
# 每次跑之前都要 torch.manual_seed(0)
```

| epoch | ImageFolder train / val | MyDataset train / val |
|---|---|---|
| 1 | | |
| 2 | | |
| 3 | | |

回答：

```text
两次结果是否一致？如果不完全一致，差在哪一轮、差几个点？
这算"接口写错了"还是"正常波动"？怎么判断？
```

---

## 任务 6 · `WeightedRandomSampler`（30 分钟）

**6.1** 算权重并建 sampler：

```python
cnt = Counter(labels)
w_per_cls = {c: 1.0 / cnt[c] for c in cnt}       # 填空：为什么是 1/数量？
weights = [w_per_cls[y] for y in labels]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
```

填表：

| 项 | 数值 |
|---|---|
| 训练集类别计数 | cat ? / dog ? |
| 每类权重 | cat ? / dog ? |
| 一个 epoch 采样分布 | cat ? / dog ? |

**6.2** 用 sampler 跑 3 轮（**注意：`shuffle` 不能和 `sampler` 同时用**），填：

| 配置 | best val_acc | 猫→狗 | 狗→猫 |
|---|---|---|---|
| 不加权（任务 5 结果） | | | |
| 加权采样 | | | |

**6.3** 回答（这是今天的思考题重点，也是"单次实验不可信"的现场教材）：

```text
加权后 best 提高了吗？提高了多少点？
"分错方向"（猫→狗 / 狗→猫）变成什么了？和你预期的一样吗？
如果你重跑一次，这两个数字还一样吗？—— 这说明"3 轮 + 141 张验证集"能得出可靠结论吗？
```

---

## 思考题（写进 `day9.md`）

1. `Dataset` 的 `__init__` / `__len__` / `__getitem__` 各自会被调用多少次？为什么这个次数决定了"重活该放哪"？
2. Windows 上 `num_workers=2` 比 `0` 慢 7 倍，Linux 服务器上却常常反过来。原因是什么？你怎么在自己的机器上快速判断该用几？
3. 检测任务为什么必须写 `collate_fn`？如果硬要用 `torch.stack` 拼 boxes，除了"报错"，还有什么更隐蔽的坏处？

---

## 收工检查（全对上才算过）

- [ ] `CatDogDataset` 跑通，`len` = 613 / 141
- [ ] 与 ImageFolder 逐条比：**613 条 0 不一致、141 条 0 不一致**
- [ ] `val_tf` 两次取同一索引相同 = True；`train_tf` max diff ≈ 3.5（不是 0 才对）
- [ ] `len(train_ld)=20`、`len(val_ld)=5`
- [ ] `num_workers` 三档计时填完，知道本机 0 最快
- [ ] 抄下"不开 `__main__` 保护"的报错原文
- [ ] 抄下"不写 collate_fn"的报错原文
- [ ] bbox 统计 5 项填完（764 图 / 927 框 / 128 多目标 / 20.7% 小框）
- [ ] 3 轮对比表填完，能解释"为什么两次运行会差 1 张"（GPU 非确定性）
- [ ] 加权采样表填完，能说出"单次 3 轮结果不可靠、要多跑几次"
- [ ] `notes/day9.md` 写完整，提交并 push
