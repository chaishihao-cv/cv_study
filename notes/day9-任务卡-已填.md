# day9 任务卡 · 已填（实测版）

> 填写依据：2026-12-10 本机完整运行 `stage3_pytorch/day9_custom_dataset.py`（终端输出）+ 12-09 备课时的对照实验
> 设备：RTX 3050 Laptop 4GB，`torch 2.4.1+cu118`，`torchvision 0.19.1`，`num_workers=0`（计时实验除外）
> 数据：分类 `D:\cv_study\data\pets_voc`（train 613 / val 141）｜ 检测 `D:\YOLO\VOC`（5011 图 + 5011 xml）
> 结论一句话：**接口写对了（与 ImageFolder 逐条 0 差异）；Windows 上 `num_workers` 越大越慢；检测必须自己写 `collate_fn`；加权把 val 从 80/141 拉到 91/141，但两者都还是欠训练。**

---

## 任务 1 · 写 `CatDogDataset` 的三个方法

**1.1 `__init__`（列清单，不读图）**

```python
for cls in CLASSES:
    d = os.path.join(root, cls)
    for name in sorted(os.listdir(d)):
        if name.lower().endswith(IMG_EXT):
            self.samples.append((os.path.join(d, name), CLASS_TO_IDX[cls]))
```

| 项 | 实测 |
|---|---|
| `len(train_ds)` | **613** |
| `len(val_ds)` | **141** |
| `ds.samples[0]` | `('D:\\cv_study\\data\\pets_voc\\train\\cat\\000019.jpg', 0)` |
| `ds.samples[-1]` | `('D:\\cv_study\\data\\pets_voc\\train\\dog\\009961.jpg', 1)` |

**为什么要 `sorted`**：`os.listdir` 的返回顺序不保证，不排序则 `samples[0]` 随机，与 `ImageFolder` 逐条对齐时永远比不齐。

**1.2 `__len__` / `__getitem__`**

```python
def __len__(self):
    return len(self.samples)          # 唯一数据源，和 __getitem__ 用同一个列表

def __getitem__(self, i):
    path, label = self.samples[i]
    with Image.open(path) as im:
        img = im.convert("RGB")
    if self.transform:
        img = self.transform(img)
    return img, label
```

`tr[0]` 实测：`(3, 224, 224) torch.float32`，label `0` = `cat`。

**1.3 两问**

> **① 为什么 `__init__` 里不能 `Image.open`？**
> 因为 `__init__` 只跑 1 次，`__getitem__` 每样本每 epoch 跑 1 次（613 次/轮）。在 `__init__` 里全开 754 张 500×375 的位图约 1.1 GB，而且每次 transform 都要重新变换；放到 `__getitem__` 才是"用到哪张开哪张"。

> **② 不写 `convert("RGB")` 会怎样？**
> 灰度图（`L`，1 通道）、带 alpha 的图（`RGBA`，4 通道）、调色板图（`P`）会变成 `(1,H,W)` / `(4,H,W)`，**在 DataLoader 拼批那一步**报 `stack expects each tensor to be equal size`，不是在 `Image.open` 那一步。VOC 里就有灰度图，所以这一行不能省。

---

## 任务 2 · 和 ImageFolder 逐条对齐

**2.1 逐条比（必须用 `val_tf`，不能用 `train_tf`）**

| split | len(ref) | len(mine) | 张量不一致 | 标签不一致 |
|---|---|---|---|---|
| train | 613 | 613 | **0 / 613** | **0 / 613** |
| val | 141 | 141 | **0 / 141** | **0 / 141** |

比较用的是 `torch.allclose(x1, x2, atol=1e-5)`；不用 `==`，因为归一化后的浮点乘法在不同实现顺序下会有末位差异。

**2.2 确定性 vs 随机性**

```text
val_tf   同一索引取两次相同 = True
train_tf 同一索引取两次 max diff = 3.562
```

> 验证"接口等价"必须用**确定性链**（`val_tf`）。`train_tf` 里的 `RandomResizedCrop` / `HorizontalFlip` / `ColorJitter` 每次都随机，比了也白比——这不是"代码不一致"，是"题目本身就随机"。

---

## 任务 3 · DataLoader 三个旋钮 + `num_workers` 计时

**3.1 三个检查项**

| 检查项 | 期望 | 实测 |
|---|---|---|
| `len(train_ld)` | 20（19 整批 + 尾批 5） | **20** |
| `len(val_ld)` | 5（4 整批 + 尾批 13） | **5** |
| 一个 batch 的 `x.shape` | `(32, 3, 224, 224)` | ✅ |
| `y.dtype` | `torch.int64` | ✅ |

`20 = ceil(613/32)`，`5 = ceil(141/32)`。`ceil` = 向上取整，因为"不满一批的尾巴也要给你"；换成 `floor` 会静默丢掉尾批 5 张，不报错。

**3.2 计时表（遍历 train 613 张，只读 + 变换，不训练）**

| `num_workers` | 耗时（本次） | 耗时（备课那次） | 相对 0 |
|---|---|---|---|
| 0 | **2.30 s** | 2.34 ~ 2.39 s | 基准 |
| 2 | **12.36 s** | 15.6 ~ 16.7 s | 慢 5~7 倍 |
| 4 | **22.80 s** | 30.5 ~ 30.9 s | 慢 10~13 倍 |

**3.3 两问**

> **① 本机哪个最快？为什么 Windows 上会"越开越慢"？**
> `num_workers=0` 最快。Windows 用 `spawn` 起子进程：每个 worker 都要重新 `import` 整个模块（含 torch，1~2 s）并重建数据集索引。613 张小图解码总共 2.3 s，启动费比干活贵得多。Linux 用 `fork` 直接继承内存，几乎无启动费，所以那边常反过来。

> **② 没写 `if __name__ == "__main__"` 会报什么？**
> ```text
> An attempt has been made to start a new process before the current process
> has finished its bootstrapping phase.
> ```
> 子进程重新 import 模块时又执行一遍主流程 → 无限递归 spawn。

---

## 任务 4 · VOC bbox + 手写 `collate_fn`

**4.1 `VocBBoxDataset` 返回什么**

`(img, boxes(N,4) float32, labels(N,) int64)`，坐标已缩放到 224 坐标系。实测第一个样本：`img (3,224,224)`，`boxes (2,4) float32`，`labels int64`。

**4.2 `voc_collate`**

```python
def voc_collate(batch):
    imgs = torch.stack([b[0] for b in batch], 0)   # 图尺寸统一 → 能 stack
    boxes = [b[1] for b in batch]                  # 框数不等长 → 留 list
    labels = [b[2] for b in batch]
    return imgs, boxes, labels
```

实测：`imgs (4, 3, 224, 224)`；`boxes` 是 `list` 长度 `4`，`boxes[0].shape (2, 4)`，`labels[0] [0, 0]`（两只猫）。

**4.3 不写 `collate_fn` 的报错原文**

```text
RuntimeError: stack expects each tensor to be equal size, but got [2, 4] at entry 0 and [1, 4] at entry 1
```

**4.4 全量统计（5011 个 xml）**

| 项 | 数值 |
|---|---|
| 含 cat 或 dog 的图 | **764**（cat 344 / dog 430 / 同框 10，占 15%） |
| 框总数（cat / dog） | **927**（cat **389** / dog **538**） |
| 多目标图（≥2 个框） | **128** |
| 面积 <10% 的小框占比 | **192 个 = 20.7%** |
| 最小的框占画面面积 | **0.4%**（缩到 224 后边长 9.41 px） |

前 200 张：框数 min 1 / max 5 / 平均 **1.22** / ≥2 框 **32 张**。全量 764 张的每图框数 min 0 / max **6**（两个数都对，别混：max 6 是全量，max 5 是前 200 张）。

**4.5 两问**

> **① 为什么 boxes 不能用 tensor 拼 batch？**
> 每张图的框数是可变的（1~6），形状 `(2,4)` 与 `(1,4)` 不同，`torch.stack` 要求形状完全一致。硬要拼就得 padding，而 padding 出来的 0 框是假的，loss 会把"无目标"当成"(0,0) 处有目标"来惩罚。

> **② 框是原图尺度，图缩到 224 后怎么办？**
> 按 `sx = 224/W`、`sy = 224/H` 分别乘四个坐标（`[x1,y1,x2,y2] * [sx,sy,sx,sy]`）。**sx 和 sy 必须分开**，因为 `img.resize((224,224))` 是非等比拉伸。实测 `000019.jpg`（500×375，框 48,240,195,371）→ `[21.51, 143.36, 87.36, 221.61]`；全量 764 张缩放后 **0 越界、0 退化框**，最小框边长 9.41 px。

---

## 任务 5 · 换接口训练 3 轮

同 seed、同模型（97,938 参数）、同超参（`lr=3e-4`、`bs=32`、`wd=1e-4`、有增强）：

| epoch | ImageFolder train / val | MyDataset train / val |
|---|---|---|
| 1 | 0.5661 / **0.3617** | 0.5661 / **0.3617** |
| 2 | 0.5759 / 0.5552 | 0.5759 / 0.5552 |
| 3 | 0.5755 / **0.5603** | 0.5755 / **0.5674** |

> **两次结果是否一致？** 前两轮逐位相同，第 3 轮 val 差 `0.0071` = **1/141**。
> **这算"接口写错了"还是"正常波动"？** 正常波动。判断依据：① 前两轮完全重合，说明顺序/变换/标签都一致；② 只差 1 张且出现在最后一轮；③ GPU 的 cudnn 卷积反向用 `atomicAdd`，累加顺序不确定，同代码同 seed 重跑也不可能逐位一致。
> **口径**：差 1 张以内算达标；要逐位复现需 `cudnn.deterministic=True`（会更慢）。

---

## 任务 6 · `WeightedRandomSampler`

**6.1 权重与 sampler**

```python
w_per_cls = {c: 1.0 / cnt[c] for c in cnt}
weights = [w_per_cls[y] for y in labels]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
```

| 项 | 数值 |
|---|---|
| 训练集类别计数 | cat **283** / dog **330** |
| 每类权重 | cat **0.003534** / dog **0.003030** |
| 一个 epoch 采样分布 | cat **311** / dog **302**（期望各 306.5，二项 std≈12.4） |

> **为什么是 1/数量？** 让每类总权重都等于 1：`283 × (1/283) = 330 × (1/330) = 1`，两类各占 50%。写成 `cnt[c]` 等于把不平衡放大，正好写反。
> **为什么 `replacement=True`？** 少数类只有 283 张，要凑满 306 个位置必须重复抽。
> **为什么 `num_samples=len(weights)`？** 保持每 epoch 613 个样本、步数不变，才能和不加权版公平对比。

**6.2 两组对照**

| 配置 | best val_acc | 换算张数 | 猫→狗 | 狗→猫 |
|---|---|---|---|---|
| 不加权（任务 5） | **0.5674** | 80/141 | — | — |
| 加权采样 | **0.6454**（ep2，ep3 同为 0.6454） | **91/141** | 28 | 23 |

加权模型总错 **51/141**。

**6.3 三问**

> **加权后 best 提高了吗？提高多少？** 提高了，`0.5674 → 0.6454`，**+7.8 点 = +11 张**。

> **"分错方向"变成什么了？和预期一样吗？** 本次 28/23（基本对称），和骨架里预设的"翻面"不一样。历史两次实测是 14/61 与 28/22 → 结论应改为"**加权能提高 best val，但对错误方向的影响不稳定**"，不能说"翻面"。

> **重跑一次这两个数字还一样吗？这说明什么？** 不一样（历史 14/61、28/23、28/22）。说明 **3 轮 + 141 张验证集不足以得出可靠的"方向"结论**：1 张 = 0.71%，几十张的差异全在噪声里。要下结论至少得多跑 3 次取平均，或换更大的验证集。

**另一个必须记住的数**：全猜狗基线 = `90/141 = 0.6383`。不加权 80/141 **低于基线**，加权 91/141 只比基线高 **1 张**。所以"加权有效"和"模型仍然欠训练"同时成立。

---

## 思考题（答案见 `day9.md` 第十四节）

1. 三个方法各被调多少次？为什么这个次数决定"重活该放哪"？

```text
__init__ 1 次；__len__ 多次（算批数、len(ds)）；__getitem__ 每样本每 epoch 一次（613 次/轮）。
读图放 __init__ → 内存 1.1 GB 且 transform 反复重算；放 __getitem__ → 用到哪张开哪张。
__len__ 必须 O(1)，因为被反复调用。
```

2. Windows 上 `num_workers=2` 比 0 慢 7 倍，Linux 常反过来，为什么？

```text
Windows: spawn —— 每个 worker 重新 import 模块（含 torch 1~2 s）+ pickle 数据集，启动费 > 613 张小图的解码时间（2.3 s）。
Linux: fork —— 直接继承父进程内存，几乎无启动费，并行收益能显现。
自测方法：for nw in (0,2,4) 计时小脚本，两分钟出结论。
```

3. 检测为什么必须写 `collate_fn`？硬 `stack` 更隐蔽的坏处是什么？

```text
框数可变（(2,4) vs (1,4)），stack 要求形状一致 → 报错。
更隐蔽的坏处：为 stack 去 padding → "无目标"与"(0,0) 处有目标"数值上分不开，
loss 把空白区域当目标惩罚，模型学出假框。
```

---

## 收工检查

- [x] `CatDogDataset` 跑通，`len` = **613 / 141**
- [x] 与 ImageFolder 逐条比：**613 条 0 不一致、141 条 0 不一致**
- [x] `val_tf` 两次相同 = **True**；`train_tf` max diff = **3.562**
- [x] `len(train_ld)=20`、`len(val_ld)=5`
- [x] `num_workers` 三档 = **2.30 / 12.36 / 22.80 s**，本机 0 最快
- [x] 抄下"不开 `__main__` 保护"的报错原文
- [x] 抄下"不写 collate_fn"的报错原文
- [x] bbox 统计 5 项：**764 图 / 927 框 / 128 多目标 / 20.7% 小框 / 0.4% 最小**
- [x] 3 轮对比表填完，能解释"两次差 1 张"（GPU 非确定性）
- [x] 加权采样表填完，能说出"3 轮 + 141 张不足以下结论"
- [x] `notes/day9.md` 写完，提交并 push
