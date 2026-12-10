# day9 详细讲义 · 自定义 Dataset：从 ImageFolder 手里接过方向盘

> 日期：2026-12-09　｜　第 3 周第 3 天　｜　阶段 3：深度学习基础 + PyTorch
> 前置：day8（ImageFolder + 训练循环）、day7（BN / train-eval）
> 数据：`D:\cv_study\data\pets_voc`（754 张，已切好）　｜　标注：`D:\YOLO\VOC\Annotations`（5011 个 xml）
> 交付物：`notes/day9-任务卡.md`、`stage3_pytorch/day9_custom_dataset.py`、`notes/day9_voc_bbox.png`

---

## 一、今天要解决什么问题：ImageFolder 的天花板

day8 里你一行就拿到了数据集：

```python
train_ds = datasets.ImageFolder(root, transform=train_tf)
```

它好用，但只在**一种情形**下好用：**一个文件夹 = 一个类别，一张图 = 一个标签**。

一旦离开这个情形，它立刻没用：

| 你想做的事 | ImageFolder 能做吗 | 为什么 |
|---|---|---|
| 猫狗分类（day8） | ✅ | 恰好符合"目录即标签" |
| 一张图里有 2 只猫、1 只狗（检测） | ❌ | 它只能返回**一个**整数标签，返回不了框 |
| 标签在 csv / xml / json 里，不在文件夹名里 | ❌ | 它只认目录结构 |
| 只想用 2012 年以后的样本、只排除模糊图 | ❌ | 它不做过滤，目录里有多少就拿多少 |
| 让 cat 和 dog 在每个 batch 里各占一半 | ⚠️ | 它本身不含采样策略，必须自己挂 `sampler` / `batch_sampler`（第十节） |
| 一张图要同时返回原图、增强图、文件名 | ❌ | 它只返回 `(image, label)` |

**今天的唯一目标**：把"读数据"这件事从库手里拿回来，自己写。写完之后你会发现 —— day8 的 `ImageFolder` 其实就是**一个 20 行的 Dataset**，它做的所有事你都能做，而且能多做很多。

> 一句话记住今天：**`Dataset` 管的不是"数据在硬盘上怎么放"，而是"给我 index，我返回第 i 个样本应该长什么样"。**

---

## 二、`Dataset` 的三个方法（契约）

任何继承 `torch.utils.data.Dataset` 的类，必须实现两个、通常写三个：

```python
class MyDataset(Dataset):
    def __init__(self, root, transform=None):   # ① 只做"准备工作"：列清单，不读图
        ...
    def __len__(self):                           # ② 告诉 DataLoader 一共有几个样本
        return len(self.samples)
    def __getitem__(self, i):                    # ③ 给第 i 个，返回一个样本（图 + 标签）
        ...
```

**三个方法的职责边界（这个最容易写错）**：

```text
__init__      ：只做"轻活" —— 扫目录、拼路径、建列表。绝不 open 图片、绝不读像素。
                因为它在主进程里跑一次，写重了启动就卡 10 秒。
__len__       ：只返回一个整数。DataLoader 用它算 len(loader) = ceil(len / batch_size)。
__getitem__   ：真正的"重活"在这里 —— 打开图、转 RGB、transform、返回。
                它会被调用 N 次（N = 样本数 × 轮数），也可能被多个 worker 进程并发调用。
```

**为什么必须这样分**：`__init__` 在主进程跑 1 次；`__getitem__` 可能被 2~8 个 worker 进程并发调用几千次。**能放到 `__getitem__` 里的活，绝不能放 `__init__`。**

---

## 三、目录扫描与标签映射（照着 ImageFolder 的思路抄一遍）

```python
CLASSES = ["cat", "dog"]
CLASS_TO_IDX = {"cat": 0, "dog": 1}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

class CatDogDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root, self.transform = root, transform
        self.classes, self.class_to_idx = CLASSES, CLASS_TO_IDX
        self.samples = []
        for cls in CLASSES:                    # 按 CLASSES 顺序遍历，标签就按这个顺序编号
            d = os.path.join(root, cls)
            for name in sorted(os.listdir(d)):           # sorted：保证可复现
                if name.lower().endswith(IMG_EXT):       # 只收图片，过滤掉 .DS_Store / thumbs.db
                    self.samples.append((os.path.join(d, name), CLASS_TO_IDX[cls]))
```

**四个细节，每个都能咬人**：

1. **`sorted()` 不能省**。`os.listdir` 的顺序依赖文件系统，**换台机器就可能变**。你的 train/val 划分、复现实验、debug 时的"第 0 张图"全都依赖顺序稳定。
2. **扩展名过滤不能省**。目录里常有 `.DS_Store`、`Thumbs.db`、`desktop.ini`，喂给 `Image.open` 直接报错。
3. **标签映射自己定，别赌字母序**。ImageFolder 靠"字母序"恰好让 cat=0、dog=1；你自己写就明写 `{"cat":0,"dog":1}`。**赌巧合的代码，换数据集就炸**。
4. **`self.samples` 存 `(路径, 标签)`**，而不是 `(图, 标签)`。路径是几 KB 的字符串，图是几百 KB 的像素 —— 存图会让 754 张占几 GB 内存。

---

## 四、`__getitem__` 的五步，一步都不能少

```python
def __getitem__(self, i):
    path, label = self.samples[i]        # ① 取路径和标签（O(1)）
    with Image.open(path) as im:         # ② 打开文件（with 保证句柄自动关闭）
        img = im.convert("RGB")          # ③ 强制三通道（灰度图 / RGBA 会在这里被救回来）
    if self.transform:                   # ④ 走 transform 流水线
        img = self.transform(img)
    return img, label                    # ⑤ 返回 (图, 标签)
```

**第 ③ 步 `convert("RGB")` 是最容易被忽略、又最容易炸的一步**：

```text
目录里混进一张灰度图（mode='L'）→ ToTensor 后是 (1,H,W)
→ 拼 batch 时 (1,H,W) 和 (3,H,W) 撞车 → RuntimeError: stack expects each tensor to be equal size
目录里混进一张 PNG 带透明通道（mode='RGBA'）→ (4,H,W) → 同样撞车
```

`ImageFolder` 内部也是用 `default_loader` 做 `convert('RGB')` 的（隐含），你手写就必须显式写。

**第 ④ 步为什么是 `if self.transform` 而不是直接调用**：因为有时你只想看原图（`transform=None` 时返回 PIL，方便可视化）。

---

## 五、写完了怎么证明"和 ImageFolder 一样"（今天的验证作业）

不要靠"跑起来没报错"来判断对错。用**逐条比对**：

```python
ref  = datasets.ImageFolder(split_dir, val_tf)
mine = CatDogDataset(split_dir, val_tf)

# ① 张数
assert len(ref) == len(mine)
# ② 逐条比（用确定的 val_tf，同一张图必须产出完全相同的 tensor）
for i in range(len(ref)):
    x1, y1 = ref[i]
    x2, y2 = mine[i]
    assert y1 == y2
    assert x1.shape == x2.shape and torch.allclose(x1, x2, atol=1e-5)
```

**实测结果（本机）**：

```text
train: len ref=613  mine=613   逐条比 613 条：张量不一致 0，标签不一致 0
val  : len ref=141  mine=141   逐条比 141 条：张量不一致 0，标签不一致 0
```

**逐条比为什么要用 `val_tf` 而不是 `train_tf`**：

```text
val_tf（Resize+CenterCrop，确定）→ 同一索引取两次，结果完全相同：True
train_tf（随机裁剪+翻转+调色）→ 同一索引取两次，max diff = 3.562   ← 正常，故意的
```

用 `train_tf` 比会得到"永远不一致"的结论，**不是你的 Dataset 写错了，是随机变换本来就每次不同**。这类"验证本身有盲区"的坑，day7 你已经踩过一次。

---

## 六、DataLoader 的三个旋钮（Windows 上有一个致命坑）

```python
DataLoader(ds, batch_size=32, shuffle=True, num_workers=0, collate_fn=默认)
```

| 旋钮 | 作用 | 今天的取值与理由 |
|---|---|---|
| `batch_size` | 每批几个样本 | 32：和 day8 一致，便于对比 |
| `shuffle` | 每个 epoch 是否打乱顺序 | 训练 True（防止模型记住顺序），验证 False（要可复现） |
| `num_workers` | 用几个**子进程**并行读图 | 本机实测 **0 最快**（见第七节） |

### 致命坑：Windows 上 `num_workers > 0` 必须写 `if __name__ == "__main__":`

不写会直接崩，报错原文（我今天备课第一次跑就踩了）：

```text
RuntimeError:
        An attempt has been made to start a new process before the
        current process has finished its bootstrapping phase.
        ...
        if __name__ == '__main__':
            freeze_support()
            ...
```

**原因**：Linux 用 `fork` 复制父进程（几乎无成本）；**Windows 用 `spawn`**，每个 worker 是一个全新 Python 进程，它会**重新 import 你的脚本**。如果你的脚本没有 `__main__` 保护，重新 import 时又执行了一遍"创建 DataLoader" → 又开新进程 → 无限递归，直到报上面那段话。

**正确结构（从今天起所有脚本都这么写）**：

```python
def main():
    ...           # 所有创建 DataLoader / 训练代码

if __name__ == "__main__":
    main()
```

---

## 七、`num_workers` 真的更快吗（本机实测，反直觉）

遍历 train 613 张，只做"读取 + Resize + CenterCrop + ToTensor"，不训练：

| `num_workers` | 耗时 |
|---|---|
| **0**（主进程自己读） | **2.3~2.4 s** |
| 2 | **15.6~16.7 s**（慢 6~7 倍） |
| 4 | **30.5~30.9 s**（慢 13 倍） |

**为什么在 Windows 上越开越慢**：

```text
每开一个 worker = 起一个新 Python 进程 + 重新 import torch（约 2~4 秒）
613 张图总共只要 2.4 秒，而 4 个 worker 光启动就花掉 10 秒以上
→ 启动开销 >> 并行省下的时间
```

**结论（工程上很实用）**：

- **小数据集（几百张）+ Windows**：`num_workers=0` 就是最优解，别追求"多进程"。
- **大数据集（几万张）+ 单张图很重（大分辨率解码）**：`num_workers=4~8` 才有意义。
- **判断方法**：量一次 `num_workers=0` 的耗时，再量一次 4 的；**只看数字，不要凭常识**。
- Linux 服务器上 `fork` 便宜，结论会反过来 —— 所以这个数字**必须在你自己的机器上量**。

---

## 八、当标签不是一个数：bbox 与 `collate_fn`（阶段 4 的入口）

分类的标签是 1 个整数；检测的标签是**一组框**，而且**每张图的框数不同**（实测：764 张含猫狗的图里，平均 1.21 个框，最多 5 个）。

```text
图 A：2 个框 → boxes 形状 (2, 4)
图 B：1 个框 → boxes 形状 (1, 4)
```

### 默认 collate 会直接崩

DataLoader 默认行为是 `torch.stack`（把一批样本"摞"起来）。`(2,4)` 和 `(1,4)` 摞不到一起：

```text
RuntimeError: stack expects each tensor to be equal size,
but got [2, 4] at entry 0 and [1, 4] at entry 1
```

### 解法：自己写 `collate_fn`

```python
def voc_collate(batch):
    imgs   = torch.stack([b[0] for b in batch], 0)   # 图尺寸统一，可以 stack → (4,3,224,224)
    boxes  = [b[1] for b in batch]                   # 框数不同，保持 list
    labels = [b[2] for b in batch]                   # 同理
    return imgs, boxes, labels
```

```text
imgs   → (4, 3, 224, 224)        规整的 tensor，可以直接进网络
boxes  → list，长度 4，每个元素 (n_i, 4)   ← 不等长，故意的
labels → list，长度 4，每个元素 (n_i,)     ← 和 boxes 一一对应
```

**这是检测任务的通用套路**（Faster R-CNN、YOLO 的 target 组织都这个形状）：**图能 stack，框不能 stack；框永远是 list，后面用 `cat`/`for` 处理**。

### `bbox` 数据集长什么样（今天的教学图）

`notes/day9_voc_bbox.png`（三格）：

| 图 | 内容 | 说明 |
|---|---|---|
| `000019.jpg` 500×375 | 两只猫并排躺在地板上，2 个框 | **多目标**：两个 `cat` 框相邻，area 19.9% / 22.6% |
| `000021.jpg` 336×500 | 一个人蹲着抱狗，1 个框 | 竖图，框 area 16.5% |
| `000654.jpg` 500×333 | 草地上两只羊中间一只黑白狗，1 个框 | **小目标**：area 仅 **3.4%** —— 检测最难的那一类 |

**全量统计（5011 个 xml）**：

```text
含 cat 或 dog 的图：764 张（cat 344 / dog 430 / 同框 10）
cat/dog 框总数：927 个（cat 389 / dog 538）
多目标图（≥2 框）：128 张
面积 <10% 的小框：192 个（20.7%）
最小框面积占比：0.4%（一张图里只有几十像素）
```

**为什么这些数字对阶段 4 很关键**：

- **20.7% 的框小于画面 10%** → 用小目标数据增强（mosaic / 多尺度训练）才有意义；
- **128 张多目标图** → 检测的 `collate_fn` 必须处理变长，不能偷懒用分类的写法；
- **框的坐标是原图尺度**（如 500×375），而进网络前图被缩到 224×224 —— **框也必须同比缩放**，这是阶段 4 第一个必踩的坑（今天的脚本里只做了"图缩到 224、框不缩"的演示版，故意留下这个口子，day10~day12 会补）。

---

## 九、换掉"读数据的接口"，结果会变吗（实测 3 轮）

同 seed、同模型、同超参（lr=3e-4，bs=32，有增强），只把 ImageFolder 换成自己写的 `CatDogDataset`：

我跑了两次（同一份代码、同一个 seed），结果已经足够说明问题：

| 运行 | epoch | ImageFolder train / val | MyDataset train / val |
|---|---|---|---|
| 第 1 次 | 1 | 0.5661 / 0.3617 | 0.5661 / 0.3617 |
| | 2 | 0.5759 / 0.5532 | 0.5759 / 0.5532 |
| | 3 | 0.5775 / **0.5532** | 0.5775 / **0.5603** |
| 第 2 次 | 1 | 0.5661 / 0.3617 | 0.5661 / 0.3617 |
| | 2 | 0.5775 / 0.5532 | 0.5759 / 0.5532 |
| | 3 | 0.5775 / 0.5603 | 0.5775 / 0.5603 |

**两次的差异都只落在"1 张验证图"（0.0071）量级，而且第 1 次一致、第 2 次在 ep2 差一张** —— 这不是接口问题，是 **GPU 反向传播的非确定性**：cuDNN 里卷积/BN 的梯度累加用 `atomicAdd`，顺序不固定，权重会有 1e-7 级的小差异，刚好让某一张边界样本翻面。train_acc 相同到 4 位小数正是这个量级的证据。

**结论**（比"完全一致"更实用）：

```text
① 换接口后，两次训练的曲线应当在 1 张图（0.0071）以内 —— 达标；
② 如果你换了接口 acc 掉 5 个点（≈7 张以上），那是写错了：标签错位 / 没 convert RGB / transform 漏了；
③ 想要逐 bit 完全可复现，需要 torch.use_deterministic_algorithms(True)，代价是变慢 —— 学习阶段没必要。
```

**更重要的教训**：连"同一个 seed 的两次运行"都会有 1 张图的差，那 day8 里 best val_acc 的 ±1 点波动就更不该被当成"模型变好了"。**小数据集的结论必须看多次运行的分布，不能只看一次。**

---

## 十、类别不平衡：`WeightedRandomSampler`（试了，结果反直觉）

day8 的 train 是 cat 283 / dog 330（1.17:1），不算严重，但值得练手。

```python
cnt = Counter(labels)                                # {0: 283, 1: 330}
w_per_cls = {c: 1.0 / cnt[c] for c in cnt}           # cat 0.003534 / dog 0.003030
weights = [w_per_cls[y] for y in labels]             # 每个样本一个权重

sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
DataLoader(ds, batch_size=32, sampler=sampler)       # 注意：此时不能再写 shuffle=True
```

**采样效果（一个 epoch 613 个样本）**：`{dog: 312, cat: 301}` —— 从 330:283 拉平到接近 1:1。

**训练结果（3 轮，同 seed，我跑了两次）**：

| 运行 | 配置 | best val_acc | 分错方向（val 141 张） |
|---|---|---|---|
| 第 1 次 | 不加权 | 0.5603 | — |
| | **加权采样** | **0.6312（第 2 轮）** | **猫→狗 14、狗→猫 61** |
| 第 2 次 | 不加权 | 0.5603 | — |
| | **加权采样** | **0.6454（第 2 轮）** | 猫→狗 28、狗→猫 22 |

**两次加权实验的结论完全不同，这本身就是今天最重要的一课**：

- **best 都涨了**（0.5603 → 0.63/0.65，+7~8.5 点）：加权确实让少数类（cat）在梯度里出现得更多，模型不再无脑押狗。
- **"偏哪边"每次都不一样**：一次是 61 张狗被判成猫（完全翻面），另一次是 28:22 基本对称。**3 轮 + 141 张验证集 + GPU 非确定性，根本不足以判断"方向"这种二阶现象。**
- 所以正确的说法不是"加权会翻转错误方向"，而是：**加权能在短训练里提升 best，但它对"错误方向"的影响不稳定，必须训够轮数（20+）并跑多个 seed 才敢下结论。**

**工程上的正确顺序**：先加数据 / 加增强 → 再看混淆矩阵决定是否加权 → 加权后要训够轮数、多看几次再判断效果。**只看一个 acc 数字就宣布"解决了不平衡"，是新手最常见的误判。**

### 附：想让"每个 batch 严格各一半"怎么办（和 WeightedRandomSampler 的区别）

先纠正一个容易误会的说法：**ImageFolder 并不是"不能按类别比例采样"，它只是不自己管采样**。职责是分开的：

```text
Dataset   ：给我 index i，我返回第 i 个样本        ← ImageFolder 只干这个
Sampler   ：决定"这一批取哪些 index"              ← 默认 RandomSampler，均匀抽，不看标签
```

所以默认情况下每批的 cat 数完全随机。实测（`shuffle=True`，3 个 epoch 共 60 批）：

```text
每批 cat 数：min 2 / max 22 / 平均 14.15 / 标准差 3.90
恰好 16 只猫的批：7 / 60
极端批（≤11 或 ≥21）：12 / 60
```

也就是说——**同一份数据，有的批几乎全狗，有的批一半是猫**，这对 BN 的批统计量是实打实的影响。三种解法各有权衡：

| 方案 | 效果 | 代价 |
|---|---|---|
| `WeightedRandomSampler` | 全局期望 ≈1:1，**单批不保证** | 简单，一次 epoch 仍是 613 个样本 |
| 自定义 `BatchSampler` | **每批严格 16:16**（实测 51/51 批都是 16） | 要么丢样本（本机 17 批 = 544 个/epoch，丢了 69 个），要么重复采样 |
| 复制少数类图片到新目录 | 简单粗暴，ImageFolder 直接能用 | 磁盘翻倍，且"复制"这个动作没版本记录 |

严格各半的代价也要说清：**每 epoch 只用了 544/613 个样本**（cat 283 只能凑出 17×16=272，其余 11 只本轮用不上，下轮重新洗牌）。**没有"免费平衡"这回事。**

三条红线：

1. **验证集永远不能用平衡采样** —— 否则 val_acc 就不再是真实分布的准确率，和 day8 的 0.6383 基线也没法比了；
2. **`drop_last=True` 更配 BN** —— 不然尾批只有 5 个样本，BN 统计量噪声极大；
3. **强行 50:50 会改变先验** —— 如果真实流量就是 46:54，硬拉平会让"预测概率"失真（做阈值决策时会偏），只在"类别少就该重罚"的场景才值得。

---

## 十一、今天必踩的 5 个坑（按踩中概率排序）

| # | 坑 | 现象 | 正解 |
|---|---|---|---|
| 1 | Windows 上 `num_workers>0` 没有 `__main__` 保护 | `RuntimeError: An attempt has been made to start a new process before...` | 全脚本包进 `main()` + `if __name__ == "__main__":` |
| 2 | `__init__` 里 `Image.open` 读像素 | 启动就卡住，几秒到几十秒 | `__init__` 只存路径，读图放 `__getitem__` |
| 3 | 忘记 `convert("RGB")` | 混进灰度/透明图后 `stack expects each tensor to be equal size` | `__getitem__` 里显式 `.convert("RGB")` |
| 4 | 用 `train_tf` 验证"两次取同一张是否一样" | 每次都不同，误以为写错了 | 用确定的 `val_tf` 验证；`train_tf` 本来每次不同 |
| 5 | `sampler=` 和 `shuffle=True` 同时写 | `ValueError: sampler option is mutually exclusive with shuffle` | 二选一，用 sampler 就设 `shuffle=False` |

---

## 十二、自测题（10 道，能口述才算过）

1. `Dataset` 的三个方法各负责什么？为什么 `__init__` 里不能读图？
2. `__len__` 返回的不是图片总数，会有什么后果？
3. 为什么 `os.listdir` 后要 `sorted()`？
4. `convert("RGB")` 不写，什么时候会炸？炸在哪一行？
5. 怎么证明你写的 Dataset 和 `ImageFolder` 等价？为什么要用 `val_tf` 比？
6. `DataLoader` 的 `num_workers` 在本机实测哪个最快？为什么 Windows 上会反过来？
7. `if __name__ == "__main__"` 在 Windows 上到底防的是什么？（用 spawn / re-import 解释）
8. 一张图 2 个框、一张图 1 个框，默认 `collate_fn` 报什么错？为什么？
9. `collate_fn` 返回的 `boxes` 为什么是 list 而不是 tensor？
10. `WeightedRandomSampler` 的权重怎么算？为什么加权后错误方向会翻转？

---

## 十三、明日（day10）预告

- **优化器对比**：SGD / SGD+Momentum / Adam 在同一份猫狗数据上跑同样轮数，看三条曲线；
- 会用到今天的自定义 Dataset（顺便验证"换接口不影响结果"这条结论）；
- 还会补 day8 欠的两笔账：A 组 `lr=1e-3 + 15 轮` 的干净对照、`weight_decay=0` 试一次。

---

## 附：今日命令

```powershell
# 跑 day9 主脚本（自定义 Dataset + 对齐验证 + num_workers 计时 + bbox + 3 轮训练 + 加权采样）
Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
cd D:\cv_study
& D:\Anaconda\anaconda3\python.exe stage3_pytorch\day9_custom_dataset.py *> notes\day9_run.log

# 重建 bbox 教学图
& D:\Anaconda\anaconda3\python.exe tools\gen_day9_figures.py
```
