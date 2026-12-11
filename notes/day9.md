# day9 · 自定义 Dataset / DataLoader（接过 ImageFolder 的方向盘）

> 日期：2026-12-09 备课 / **12-10 亲手填完并跑通**　｜　第 2 周第 4 天　｜　阶段 3：深度学习基础 + PyTorch
> 代码：`D:\cv_study\stage3_pytorch\day9_custom_dataset.py`（8 个 TODO 的已填版）
> 讲义：`notes/day9-详细讲义.md`　｜　任务卡：`notes/day9-任务卡.md`（已填版：`day9-任务卡-已填.md`）
> 提问全录：`notes/day9-提问全录.md`　｜　教学图：`notes/day9_voc_bbox.png`
> 数据：分类 `D:\cv_study\data\pets_voc`（754 张）｜ 检测 `D:\YOLO\VOC`（5011 张 + 5011 个 xml）
> 前置：day8（ImageFolder、transform 两条链、训练循环）

---

## 一、今天到底做了什么

| 任务 | 内容 | 结果 |
|---|---|---|
| 1 | 写 `CatDogDataset` 三方法 | `len` = **613 / 141**，`tr[0]` = `(3,224,224) float32`，label `0` = cat |
| 2 | 与 `ImageFolder` 逐条对齐 | train 613 条、val 141 条，**张量不一致 0、标签不一致 0**；`val_tf` 两次相同 = True，`train_tf` max diff = **3.562** |
| 3 | DataLoader 三旋钮 + `num_workers` 计时 | `len` = **20 / 5**；nw 0/2/4 = **2.30 / 12.36 / 22.80 s** |
| 4 | VOC bbox + 手写 `collate_fn` | 764 图 / 927 框；默认 collate 报 `got [2, 4] … [1, 4]`；框缩放到 224 后 **0 越界、0 退化** |
| 5 | 换接口训练 3 轮 | 前两轮逐位相同，第 3 轮 val 差 **1/141** → 接口等价 |
| 6 | `WeightedRandomSampler` | best val **0.6454**（91/141）vs 不加权 **0.5674**（80/141），+11 张 |
| 思考题 | 3 道 | 答案在第十四节 |

**今天最重要的三句话**：

```text
① Dataset 只有三个方法：__init__ 列清单、__len__ 报总数、__getitem__ 干重活。
   "重活放哪"不是风格问题，是"这函数会被调多少次"决定的
② DataLoader 的默认 collate 只会 torch.stack；检测任务的框数天然不等长，
   必须自己写 collate_fn —— 这行代码就是"分类"和"检测"在数据侧的分界线
③ 3 轮 lr=3e-4 仍是欠训练：不加权 80/141 甚至低于"全猜狗"基线 90/141，
   加权 91/141 只比基线高 1 张。"提高了"是真的，但"还不够"也是真的
```

---

## 二、今天的两份数据

| | 分类用（pets_voc） | 检测用（VOC 全量） |
|---|---|---|
| 图 | 754 张（train 613 / val 141） | 5011 张 |
| 标注 | 靠**目录名**（`train/cat/`、`train/dog/`） | 靠**xml 文件**（`Annotations/*.xml`） |
| 类别数 | 2（cat 283+51 / dog 330+90） | 20 类原始，只取 cat/dog |
| 可用图 | 754 | **764**（含 cat 344 / dog 430 / 同框 10） |
| 尺寸 | 多数 500×375 | 同源，一致 |

pets_voc 是从 VOC 抽出来的子集（`tools/make_pets_voc.py`，seed=42）：剔除猫狗同框的 10 张后 754 张，按 8:2 切分。**检测那份没抽**，直接拿 5011 个 xml 里"含 cat/dog 框"的 764 张。

---

## 三、Dataset 的三方法契约

```python
class CatDogDataset(Dataset):
    def __init__(self, root, transform=None):   # 列清单：只记路径和标签，不读像素
    def __len__(self):                          # 报总数：return len(self.samples)
    def __getitem__(self, i):                   # 干重活：打开图 → 变换 → 返回 (tensor, label)
```

**为什么分工是这样——看调用次数**：

| 方法 | 一次 epoch 被调几次 | 所以能放什么 |
|---|---|---|
| `__init__` | **1 次**（建对象时） | 只放"扫目录、存清单"这类一次性工作 |
| `__len__` | 每次 `len(ds)`、`len(loader)` 算批数时调用，**很多次** | 必须是 O(1)，不能遍历、不能读盘 |
| `__getitem__` | **每个样本每次取用都调一次**（613 张 → 一个 epoch 613 次） | 重活都在这：开图、解码、变换 |

`__init__` 里如果 `Image.open` 全部 754 张，内存要扛住 754 张 500×375 的位图（约 1.1 GB），且之后每次 transform 都要重来；`__getitem__` 里才开图，就是"用到哪张开哪张"。

**三方法必须自洽**：`__len__` 返回的数，必须等于 `__getitem__` 能接受的索引个数。两处都用 `self.samples` 就天然一致。

**一个容易忽略的细节**：`__getitem__` 里的 `with Image.open(path) as im` 必须配 `convert("RGB")`，而且 `return` 要写在 `with` **外面**（否则 transform 为 None 时函数什么都不返回）。见第十二节坑 1。

---

## 四、扫目录的四个细节

```python
for cls in CLASSES:                                    # ["cat", "dog"]
    d = os.path.join(root, cls)
    for name in sorted(os.listdir(d)):                 # ① 排序
        if name.lower().endswith(IMG_EXT):             # ② 扩展名白名单
            self.samples.append((os.path.join(d, name), CLASS_TO_IDX[cls]))
```

1. **`sorted`**：`os.listdir` 的返回顺序**不保证**（跟文件系统实现有关）。不排序，`samples[0]` 可能是这张也可能是那张，跟 `ImageFolder` 对齐时就永远比不齐。排完序，索引才稳定、跨机器才一致。
2. **扩展名白名单**：`IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")`，`str.endswith` 接受**元组**，一次判四种。`name.lower()` 是因为有的数据集写成 `IMG_001.JPG`。
3. **别赌字母序**：`cat` < `dog` 只是恰好按字母序，所以"猫是 0"。换数据集（`defect` / `ok`）编号会变——这和 day8 里 `ImageFolder` 的坑是同一个，**类别编号永远从 `class_to_idx` 读，不写死**。
4. **存路径不存图**：`samples` 里是 `(路径, 标签)` 的列表，不是 PIL 图。这是内存能撑住的关键。

---

## 五、`__getitem__` 五步

```python
path, label = self.samples[i]                 # ① 取 (路径, 标签)
with Image.open(path) as im:                  # ② 用时才打开，读完释放句柄
    img = im.convert("RGB")                   # ③ 统一成 3 通道
if self.transform:                            # ④ 变换（吃 PIL 图）
    img = self.transform(img)
return img, label                             # ⑤ 返回 (tensor, int)
```

**`convert("RGB")` 为什么不能省**：VOC / 网上抓的图里有灰度（`L` 模式，1 通道）、带透明通道（`RGBA`，4 通道）、调色板（`P` 模式）。不转，`ToTensor` 出来是 `(1,H,W)` 或 `(4,H,W)`，拼 batch 时直接报 `stack expects each tensor to be equal size`；就算侥幸拼上，网络第一层 `Conv2d(3, ...)` 也会因为通道数不对报错。**报错发生在 DataLoader 拼批那一步，不是 `Image.open` 那一步**，所以很容易误判成"collate 写错了"。

---

## 六、与 `ImageFolder` 逐条对齐（验证"我真的写对了"）

关键：**必须用确定的 `val_tf`** 比，不能用 `train_tf`。`RandomResizedCrop` 自带随机，两次取同一索引必然不同，比了也白比。

| split | len(ref) | len(mine) | 张量不一致 | 标签不一致 |
|---|---|---|---|---|
| train | 613 | 613 | **0 / 613** | **0 / 613** |
| val | 141 | 141 | **0 / 141** | **0 / 141** |

随机性验证：

```text
val_tf   同一索引取两次相同 = True        ← 验证链必须确定
train_tf 同一索引取两次 max diff = 3.562  ← 不是 0 才对，说明增强每次不同
```

`torch.allclose(x1, x2, atol=1e-5)` 是"逐元素比、允许 1e-5 误差"。为什么不直接用 `==`：归一化后的浮点乘法在不同实现顺序下会有末位差异，`==` 太严。

---

## 七、DataLoader 三个旋钮 + `ceil` + 尾批

```python
DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
```

| 检查项 | 期望 | 实测 |
|---|---|---|
| `len(train_ld)` | ceil(613/32) = **20**（19 整批 + 尾批 5） | 20 ✅ |
| `len(val_ld)` | ceil(141/32) = **5**（4 整批 + 尾批 13） | 5 ✅ |
| 一个 batch 的 `x` | `(32, 3, 224, 224) torch.float32` | ✅ |
| 一个 batch 的 `y` | `(32,) torch.int64` | ✅ |

**`ceil` = 向上取整**（天花板函数）：`ceil(19.156) = 20`。DataLoader 用它是因为"不满一批的尾巴也要给你"。`floor`（向下取整）会得到 19、直接丢掉尾批 5 张且**不报错**——这种静默丢数据最难查。

唯一的例外是 `drop_last=True`，那时故意用 floor 丢掉尾批：尾批只有 5 个样本，BN 算出的均值和方差噪声极大，宁可丢。

**取一批的快法**：

```python
x, y = next(iter(tl))    # DataLoader 不支持 tl[0]（没有 __getitem__），只能 iter 再 next
```

`iter(tl)` = 开一轮（重新打乱索引），`next` = 取一批。`shuffle=True` 时每次 `iter` 的结果都不同，所以两次 `next(iter(tl))` 拿到的不是同一批。

---

## 八、`num_workers` 实测：Windows 上越开越慢

遍历 train 613 张，只读盘 + 变换，不训练：

| num_workers | 本次实测 | 备课那次实测 | 相对 nw=0 |
|---|---|---|---|
| 0 | **2.30 s** | 2.34 ~ 2.39 s | 基准 |
| 2 | **12.36 s** | 15.6 ~ 16.7 s | 慢 5~7 倍 |
| 4 | **22.80 s** | 30.5 ~ 30.9 s | 慢 10~13 倍 |

**为什么**：Windows 用 `spawn` 起子进程——每个 worker 都要重新 `import` 整个模块（含 torch，1~2 秒），再重建数据集索引。613 张小图解码总共才 2.3 秒，启动费比干活本身贵得多。Linux 用 `fork`，直接继承父进程内存，几乎不要启动费，所以那边通常真的更快。

**开机第一坑**：`num_workers > 0` 必须写 `if __name__ == "__main__":`，否则子进程 import 时又执行一遍主流程，无限递归 spawn：

```text
An attempt has been made to start a new process before the current process
has finished its bootstrapping phase. ...
```

**怎么判断自己该用几**：`min(4, os.cpu_count())` 起手，然后实测；数据小/图小/增强轻 → 0~2 就够；ImageNet 级数据 + 重增强 → 大胆往上加，加到耗时不再下降为止。

---

## 九、VOC bbox：标签长什么样、有多少

**xml 结构**（`Annotations/000019.xml`）：

```xml
<annotation>
  <filename>000019.jpg</filename>
  <size><width>500</width><height>375</height></size>
  <object><name>cat</name>
    <bndbox><xmin>48</xmin><ymin>240</ymin><xmax>195</xmax><ymax>371</ymax></bndbox>
  </object>
  <object>...第二个目标...</object>
</annotation>
```

标注是**人工在 labelImg 之类工具里拉框、点保存**生成的，所以标签在 xml 里而不是文件夹名里——文件夹名只能表达"这张图整体是什么"，表达不了"图里有几个目标、各自在哪"。

**全量统计（5011 个 xml 实跑）**：

| 项 | 数值 |
|---|---|
| 含 cat 或 dog 的图 | **764**（cat 344 / dog 430 / 同框 10，占 15%） |
| 框总数 | **927**（cat 389 / dog 538） |
| 多目标图（≥2 个框） | **128** |
| 每图框数 | min 0（无目标）/ max **6** |
| 面积 <10% 的小框 | **192 个，占 20.7%** |
| 最小的框占画面面积 | **0.4%**（缩到 224 后边长只剩 9.41 px） |
| 前 200 张 | 框数 min 1 / max 5 / 平均 **1.22** / ≥2 框 32 张 |

**bbox 是什么**：bounding box，边界框，用 4 个数 `(x1,y1,x2,y2)` 圈住一个目标（左上角 + 右下角，原点在左上、y 向下）。检测任务必须回答"在哪、多大"，分类任务只回答"有没有"。

**parse 的代价**：`VocBBoxDataset.__init__` 里为筛"有 cat/dog 框的图"，把 5011 个 xml 全解析了一遍 = **3.33 秒**（单次 0.66 ms），而真正有用的只有 764 个（15%）。不算错，但每开一次程序白等 3 秒。要优化就缓存成 json。单张图的重新解析（0.66 ms）相对 JPEG 解码可忽略，不必缓存。

**顺手核对的两件事**（这份数据很干净）：

```text
xml 里的 size ≠ 图片真实尺寸：0 个     → 可以放心用 xml 的 W/H 做缩放
clamp 后仍 x2<=x1 或 y2<=y1：0 个       → 但换成别人的标注就会触发，max(0,...)/min(W,...) 不能删
```

---

## 十、`collate_fn`：分类与检测在数据侧的分界线

```python
def voc_collate(batch):                        # batch = [(img, boxes(N,4), labels(N)), ...]
    imgs = torch.stack([b[0] for b in batch], 0)   # 图都是 224×224 → 能叠成 (B,3,224,224)
    boxes = [b[1] for b in batch]                  # 框数不等长 → 留 list
    labels = [b[2] for b in batch]
    return imgs, boxes, labels
```

**不写会怎样**（实测报错原文）：

```text
RuntimeError: stack expects each tensor to be equal size, but got [2, 4] at entry 0 and [1, 4] at entry 1
```

`default_collate` 对每个字段一律 `torch.stack`。图能 stack（尺寸统一）；框不能——这张 2 个框、下张 1 个框，形状 `(2,4)` 和 `(1,4)` 不同。

**为什么 `stack` 不能换 `cat`**：

```text
stack(32 张 (3,224,224), dim=0) → (32, 3, 224, 224)   ✅ 新建一个批次维
cat  (32 张 (3,224,224), dim=0) → (96, 3, 224, 224)   ❌ 在已有维度上拼，图混成一坨
```

**框的三种表示**：

| 表示 | 形状 | 谁在用 | 代价 |
|---|---|---|---|
| **list of tensors**（今天用的） | `B × (N_i,4)` | 手写训练循环、调试期 | 移到 GPU 要逐张 `.to()` |
| 拼平 + 批索引 | `(M,4)` + `(M,)` | YOLO / torchvision 检测模型 | 要维护 `batch_idx`，易错位 |
| padding 补齐 | `(B,N_max,4)` + 计数 | 上 GPU 批量回归 | 补的 0 框是假的，loss 必须用 mask 排除 |

如果硬用 `stack` 拼框，除了报错，更隐蔽的坏处是：为了能 stack 你会去 padding，然后**"没有目标"和"在 (0,0) 处有目标"分不开**，loss 会把无目标区域当成有目标来惩罚。

**`zip(*batch)` 版**（等价、更短）：

```python
imgs, boxes, labels = zip(*batch)     # 把 B 行 3 列"转置"成 3 行 B 列
imgs = torch.stack(imgs, 0)           # 注意 zip 返回 tuple，需要 list 时再 list()
```

---

## 十一、框随图缩放（今天最容易崩的一行）

图被 `img.resize((224, 224))` 拉成正方形，500×375 → 224×224 **横纵比例不同**（图被非等比拉伸），所以框必须 **x、y 分开缩**：

```python
sx, sy = 224.0 / W, 224.0 / H
boxes = torch.tensor(boxes, dtype=torch.float32)    # ① 必须先转 tensor
boxes *= torch.tensor([sx, sy, sx, sy])             # ② 顺序对应 x1,y1,x2,y2
```

**为什么会崩**：`parse_voc_xml` 返回的 `boxes` 是 **Python list**。`list *= 非整数` 的语义是"重复多少遍"，所以：

```text
TypeError: only integer tensors of a single element can be converted to an index
```

Python 根本没把 4 个数的 tensor 当"乘数"看。**先 `torch.tensor(...)` 换跑道，`*=` 才是逐元素乘**（长度 4 的向量自动广播到每一行）。

**验证**（`000019.jpg`，500×375，框 `48,240,195,371`）：

```text
缩放后 [21.51, 143.36, 87.36, 221.61]
手算 48×0.448 = 21.504 ✅  240×0.597 = 143.36 ✅
```

**全量 764 张验证**：越界（出 0~224）**0 张**、退化框（x2<=x1）**0 个**、最小框边长 **9.41 px**。0 越界是因为 `parse_voc_xml` 里已经 clamp 过。

**一个连带坑**：`transform` 里不能再带 `Resize` / `CenterCrop`。今天传的是 `ToTensor()`，安全；若图省事传 `val_tf`（`Resize(256)` + `CenterCrop(224)`），图会 224 → 256 → 裁掉 16px 边框，而框还按 224 算，整体偏移。**"图怎么变"和"框怎么算"必须由同一个人负责。**

---

## 十二、换接口训练 3 轮：结果该不该变

同 seed、同模型（`SmallCNN` 97,938 参数）、同超参（`lr=3e-4`、`bs=32`、`wd=1e-4`、有增强）：

| epoch | ImageFolder train / val | MyDataset train / val |
|---|---|---|
| 1 | 0.5661 / **0.3617** | 0.5661 / **0.3617** |
| 2 | 0.5759 / 0.5552 | 0.5759 / 0.5552 |
| 3 | 0.5755 / **0.5603** | 0.5755 / **0.5674** |

**判断**：前两轮逐位相同（连小数点后 4 位都一样），第 3 轮 val 差 `0.0071` = **1/141**。这算"正常波动"不是"接口写错了"，依据三条：

1. 前两轮完全重合 → 数据顺序、变换、标签全都一致，接口没问题；
2. 差异只有 1 张，且出现在最后一轮 → 是反向传播累积误差被放大的结果；
3. GPU 的 `cudnn` 在卷积反向里用 `atomicAdd`，多线程累加顺序不确定，**同代码同 seed 重跑也不可能逐位一致**。

所以讲义的口径是"**差 1 张以内算达标**"，而不是"必须完全一致"。要逐位可复现，得关掉 cudnn 的非确定性：

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

（代价是可能更慢，且不是所有算子都支持。）

---

## 十三、`WeightedRandomSampler`：把 283 : 330 拉成 50 : 50

```python
cnt = Counter(labels)                                  # {'cat': 283, 'dog': 330}
w_per_cls = {c: 1.0 / cnt[c] for c in cnt}             # cat 0.003534 / dog 0.003030
weights = [w_per_cls[y] for y in labels]               # 每个样本一个权重
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
```

**为什么是 `1/数量`**：让**每类的总权重相等**。

```text
cat：283 × (1/283) = 1
dog：330 × (1/330) = 1
```

两边加总都是 1 → 抽样时各占 50%。如果写成 `cnt[c]`（越多权重越大），等于把不平衡放大，正好写反。

**三个参数各自的作用**：

| 参数 | 作用 | 不这么写会怎样 |
|---|---|---|
| `weights` | 每个样本被抽中的**相对**概率 | 给类别数而非倒数量 → 越加越歪 |
| `replacement=True` | 带放回：少数类 283 张要被重复抽才能凑满 | 不带放回最多给 283 个猫，补不满 |
| `num_samples=len(weights)` | 一个 epoch 仍取 613 个 | 改成别的数，每轮梯度步数变了，和不加权版不可比 |

**实测结果**：

| 项 | 数值 |
|---|---|
| 训练集计数 | cat 283 / dog 330 |
| 每类权重 | cat 0.003534 / dog 0.003030 |
| 一个 epoch 采样分布 | dog **302** / cat **311**（期望各 306.5，二项 std≈12.4，偏差正常） |
| 加权 3 轮 | ep1 0.5840/0.3617 → ep2 0.5710/**0.6454** → ep3 0.5971/**0.6454** |
| best val_acc | **0.6454 = 91/141**（best 记在 ep2，`max()` 遇相同值取第一个） |
| 不加权 best | **0.5674 = 80/141** |
| 净收益 | **+11 张（+7.8 点）** |
| 加权模型分错 | **51/141**（猫→狗 28 / 狗→猫 23） |

**四个必须说清的细节**：

1. **加权后 `train_acc` 不能和不加权比**。每批是"猫狗各半"抽出来的，`train_acc` 的分母含义变了（不是全集分布）。**只有 val（141 张、固定不放回）才可比。**很多人在这里误判"加权让训练变差了"。
2. **"分错方向翻了个面"这次不成立**。本次 28/23；历史两次 14/61 与 28/22。结论要改成"**加权能提高 best val，但对错误方向的影响不稳定**"。
3. **ep1 两版 val 都是 0.3617（51/141）**：第一轮模型几乎只输出同一个类，加权与否都一样；从 ep2 才分化。
4. **别忘了基线**：全猜狗 = 90/141 = **0.6383**。不加权 80/141 **低于基线**（比摆烂还差），加权 91/141 只比基线高 **1 张**。这说明"加权有效"和"模型还没学够"同时成立——3 轮 lr=3e-4 是欠训练，不是加权的问题。

---

## 十四、思考题答案

**Q1：三个方法各被调多少次？为什么这个次数决定"重活放哪"？**

`__init__` 1 次、`__len__` 多次（算批数、`len(ds)`）、`__getitem__` 每样本每 epoch 一次（613 次/轮）。把读图放 `__init__`，内存扛不住（754 张 500×375 ≈ 1.1 GB）且 transform 每次重算；放 `__getitem__` 才是"用到哪张开哪张"。`__len__` 必须 O(1)，因为它被反复调用。

**Q2：Windows `num_workers=2` 比 0 慢 7 倍，Linux 却常反过来？**

Windows 用 `spawn`：每个 worker 是新进程，要重新 import 模块（含 torch）并 pickle 数据集状态；613 张小图的解码时间（2.3 s）小于启动费（每个 worker 1~2 s）。Linux 用 `fork`，继承父进程内存，几乎没有启动费。快速判断：写个 `for nw in (0,2,4)` 的计时小脚本，20 行以内，两分钟出结论——比查资料靠谱。

**Q3：检测为什么必须写 `collate_fn`？硬 `stack` 还有什么更隐蔽的坏处？**

因为每张图的框数不同，`(2,4)` 和 `(1,4)` 无法 stack。隐蔽坏处是：为了 stack 你会去 padding，然后"无目标"和"(0,0) 处有目标"在数值上分不开，loss 把空白区域当目标惩罚，模型学出一堆假框。

---

## 十五、5 个坑（今天全踩过的）

| # | 坑 | 症状 | 解法 |
|---|---|---|---|
| 1 | `return` 缩进在 `with` / `if` 里面 | `transform=None` 时返回 `None`，或文件句柄未释放 | `return` 写到最外层 |
| 2 | `num_workers>0` 没写 `__main__` 保护 | `An attempt has been made to start a new process…`，递归 spawn | 整脚本包进 `main()` |
| 3 | 用 `train_tf` 做等价性对比 | 两次取同索引永远不同，比不出结果 | 对齐必须用 `val_tf` |
| 4 | `list *= tensor` | `TypeError: only integer tensors of a single element…` | 先 `torch.tensor(boxes)` 再 `*=` |
| 5 | `transform` 里带 `Resize`/`CenterCrop`，但框按 224 算 | 框整体偏移、整体变小，不报错 | 图的几何变换只有一个负责人 |

---

## 十六、收工状态

- [x] `CatDogDataset` 跑通，`len` = 613 / 141
- [x] 与 ImageFolder 逐条比：613 条 0 不一致、141 条 0 不一致
- [x] `val_tf` 两次相同 = True；`train_tf` max diff = 3.562
- [x] `len(train_ld)=20`、`len(val_ld)=5`
- [x] `num_workers` 三档：2.30 / 12.36 / 22.80 s，结论"本机 0 最快"
- [x] 抄下"不开 `__main__` 保护"的报错原文（讲义第六节）
- [x] 抄下"不写 collate_fn"的报错原文
- [x] bbox 统计 5 项：764 图 / 927 框 / 128 多目标 / 20.7% 小框 / 0.4% 最小
- [x] 3 轮对比表填完，能解释"为什么两次差 1 张"（GPU 非确定性）
- [x] 加权采样表填完，能说出"3 轮 + 141 张不足以下结论"
- [x] `notes/day9.md` 写完，提交并 push

**明天（day10）**：优化器对比（SGD / Momentum / Nesterov / Adam / AdamW / RMSprop），见 `notes/day10-详细讲义.md`。

> 更正：本文初稿误写"day10 = 转置卷积与上采样"。按 `notes/13周学习计划.md` 第 75 行，day10 是**优化器对比**（`day10_optimizer_compare.py`），上采样那部分在阶段 4。


---

## 附：文件位置

```text
讲义        D:\cv_study\notes\day9-详细讲义.md
任务卡      D:\cv_study\notes\day9-任务卡.md   （已填版 day9-任务卡-已填.md）
笔记        D:\cv_study\notes\day9.md           ← 本文
提问全录    D:\cv_study\notes\day9-提问全录.md
代码        D:\cv_study\stage3_pytorch\day9_custom_dataset.py
教学图      D:\cv_study\notes\day9_voc_bbox.png（生成脚本 tools/gen_day9_figures.py）
课件副本    D:\清美教育课件\计算机视觉3阶段学习\3阶段\
```
