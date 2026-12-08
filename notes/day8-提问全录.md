# day8 提问全录 · 今天下午问过的所有问题

> 覆盖时间：2026-12-08（day8 下午，从"打开 folder.py 看 ImageFolder"到"跑完三组 + badcase"）
> 用法：**复习时按"我当时问的那句话"检索**。每条 = 你的原话 + 一句话答案 + 展开。
> 详细推导在 `day8.md`，这里只留"问 → 答"的骨架。
> 共 31 条，分 7 组。

---

## A 组 · 数据集与 ImageFolder（5 条）

### A1「`datasets.ImageFolder` 到底返回什么，`ds[0]` 是什么」

**一句话：返回一个"列表式数据集"，`ds[0]` 是第 0 张图经过 transform 后的结果，和它的标签。**

```python
ds[0] → (transformed_image, label)     # 元组，不是单个 tensor
len(ds) = 754（图片数）
ds.samples = [(路径, 标签), ...]
```

- 没传 `transform`：`ds[0]` 是 `(PIL.Image, 0)`，图是原图。
- 传了 `train_tf`：`ds[0]` 是 `(tensor(3,224,224), 0)`。
- **索引是按 `.samples` 的顺序**，而顺序来自 `os.scandir`（近乎字母序但**不保证**），所以别指望 `ds[0]` 固定是哪张图。

---

### A2「如果 val 目录里只有 dog 一个子文件夹，我应该怎么改索引」

**一句话：能强行建（`allow_empty=True`），但真正的问题不是建不建，而是 `class_to_idx` 对不上。**

```python
# 默认：缺 cat 子文件夹会报 Found 0 files in subfolders
datasets.ImageFolder(".../val", val_tf, allow_empty=True)   # 能建，但只有 1 类

# 危险在哪：
#   train: {'cat':0, 'dog':1}      val: {'dog':0}      ← dog 在 val 里变成了 0
```

`class_to_idx` 是**每个 ImageFolder 各自按自己目录名字母序算的**，train 和 val 不会自动对齐。标签错位不报错，只会让 acc 莫名其妙掉到接近 0。

**正解**（二选一）：
1. 保证 val 每类都有图（哪怕放 1 张占位）；
2. 用 `train_ds.class_to_idx` 手动把 val 的标签映射过去，别用 val 自己的编号。

---

### A3「如果 `transform` 里只加 `ToTensor()` 会怎样」

**一句话：能取到 tensor，但 batch 拼不起来 —— 尺寸不统一。**

```text
ds[0] → (3, 375, 500)    （这张图）
ds[3] → (3, 500, 375)    （同一目录里的竖图）

DataLoader 拼 batch 时：
RuntimeError: stack expects each tensor to be equal size,
but got [3, 375, 500] at entry 0 and [3, 500, 375] at entry 3
```

**这就是"为什么必须有 Resize/Crop"的最直接证据**：`ToTensor` 只改类型和数值范围，**一点尺寸都不改**。

---

### A4「`probe` 和 `train_ds` 两个 ImageFolder 输出为什么一样」

**一句话：因为它们指向同一个目录、同一批文件；差别只在 `transform`。**

```python
probe    = ImageFolder(root, transform=None)    # 只看目录结构 → ds[0] 是 PIL
train_ds = ImageFolder(root, transform=train_tf) # → ds[0] 是 tensor
print(probe.classes) == print(train_ds.classes)  # 必然一样
```

你当时看到的"打印出来一样"，是因为打印的是 `classes` / `class_to_idx` / 张数这些**只由目录决定**的属性。要看区别得打印 `type(ds[0][0])`。

---

### A5「train/val 张数、`len(train_ld)=20` 这段怎么理解」

**一句话：`len(loader) = ceil(张数 / batch_size)`，向上取整，因为最后有个不满的尾批。**

```text
train 613 = 19 × 32 + 5   → len = 20（19 整批 + 1 个 5 张的尾批）
val   141 = 4  × 32 + 13  → len = 5 （4 整批 + 1 个 13 张的尾批）
```

> 记住 **5 是 train 的尾批、13 是 val 的尾批**。我讲义里最初把这两个写反过（写成了"train 尾批 13"），已修正。这个数在算 epoch 平均 loss 时要用到（见 E2）。

---

## B 组 · transform 那五个操作（9 条）

### B1「`transform` 是什么」

**一句话：把一张 PIL 图变成网络能吃的 tensor 的那条流水线。**

```text
PIL 图（500×375，uint8，HWC）
  → [随机裁剪 / 翻转 / 调色]  ← 管"数据长什么样"（只在训练时随机）
  → ToTensor                 ← 管"类型和排布"（HWC→CHW，uint8→float32，÷255）
  → Normalize                ← 管"数值尺度"（均值 0、标准差 1 量级）
tensor（3×224×224，float32，约 −2.1~+2.6）
```

它不是"美化图片"，是**把真实世界的杂乱数据改造成网络要求的固定格式**。

---

### B2「`Compose` 的顺序为什么不能乱」

**一句话：每个环节吃的类型不同，顺序错了就是类型错误。**

```text
几何变换（Crop/Flip/Resize） 吃 PIL、吐 PIL     ← 必须在 ToTensor 之前
ToTensor                    吃 PIL、吐 tensor
Normalize                   吃 tensor、吐 tensor ← 必须在 ToTensor 之后
```

把 `Normalize` 放前面直接报错；把 `Crop` 放 `ToTensor` 后面，torchvision 会拒绝（它要 PIL 的 `.size`）。

---

### B3「`RandomResizedCrop(224, scale=(0.6, 1.0))` 这一步有什么用」

**一句话：随机裁一块（面积 60%~100%、长宽比 3/4~4/3）再缩放到 224×224，让模型见过"远景/特写/构图偏移"的同一只猫狗。**

```text
"随机"：每次取图，裁的位置和大小都不同 → 同一张图能变成很多张
"Resized"：裁出来再统一缩到 224，保证 batch 能拼
"224"：输出尺寸（永远 224×224，和 scale 无关）
"scale=(0.6,1.0)"：裁剪面积占原图的比例下限/上限
```

- **它治的病**：模型只会认"整张图、主体居中、固定大小"。
- **`scale=(0.6,1.0)` 的 0.6 是上限还是下限**：是**下限**，即最少保留 60% 面积。默认是 `(0.08, 1.0)`（论文原值），我们因为数据只有 754 张，把下限抬到 0.6，避免裁出"只有一只耳朵"的噪声样本。

---

### B4「`RandomResizedCrop` 是谁的方法」

**一句话：不是 PyTorch 发明的，来自 GoogLeNet/Inception 论文（2014）的训练技巧。**

```text
论文：Going Deeper with Convolutions（Szegedy et al., 2014）第 6 节
原值：随机裁原图面积的 8%~100%，长宽比 3/4~4/3，再 resize 到 224
torchvision docstring 原文："
popularly used to train the Inception networks"
默认参数：scale=(0.08, 1.0), ratio=(3/4, 4/3)  ← 与论文一致
```

**记忆点**：224 这个输入尺寸、这套裁剪参数，都是"ImageNet 时代的遗产"，一路沿用至今。

---

### B5「`RandomHorizontalFlip()` / `ColorJitter(0.2,0.2,0.2)` / `ToTensor()+Normalize` 分别有什么用」

**一句话：分别治"朝向依赖""光照依赖""数值尺度不对"。**

| 操作 | 干什么 | 治什么 | 注意 |
|---|---|---|---|
| `RandomHorizontalFlip()` | 50% 概率左右镜像 | 只会认朝向；猫狗左右对称，等于数据翻倍 | 数字识别/文字识别**不能用**（6 翻过来不是 9） |
| `ColorJitter(0.2,0.2,0.2)` | 亮度、对比度、饱和度各随机 ±20% | 光照/白平衡/设备差异 | 三个 0.2 依次是 brightness/contrast/saturation；**hue 没开**，因为毛色是类别线索 |
| `ToTensor()+Normalize` | 转 tensor 压到 0~1，再标准化 | 数值范围不适合网络 | 两个必须连着用，且训练/验证用**同一组**常数 |

---

### B6「验证链为什么必须确定？`Resize(256)+CenterCrop(224)` 和直接 `Resize((224,224))` 有什么不同」

**一句话：验证要可复现、可比、不掺运气；两种 resize 的差别是"保不保长宽比"。**

三条理由：① 同一份权重两次评估必须同分；② 三组对比要比模型而不是比抽样；③ 随机裁剪会"运气好裁到主体"虚高。

| | 缩放系数 | 结果 |
|---|---|---|
| `Resize(256)+CenterCrop(224)` | 宽 0.512 / 高 0.683（等比） | **保持长宽比**，裁掉边缘，保留约 **57.5%** 面积 |
| `Resize((224,224))` | 宽 **0.448** / 高 **0.597**（差 1.33 倍） | **横向压扁 33%**，比例失真 |

**关键一致性**：训练用的 `RandomResizedCrop` 本身保持长宽比（只裁 3/4~4/3 区域），所以验证也必须保比例。训练不变形、验证压扁 = 分布错位，白丢分。

---

### B7「`Normalize` 是干什么的」

**一句话：把每个通道的数值按 ImageNet 的均值/标准差重新标定，让输入落在"均值 0、标准差 1"的量级。**

```text
x_norm = (x − mean) / std          # 逐通道
R: (x − 0.485)/0.229   G: (x − 0.456)/0.224   B: (x − 0.406)/0.225
```

- 输入是 `ToTensor` 后的 0~1，输出会超出 [0,1]：`x=1` 时 R = **+2.24**，`x=0` 时 R = **−2.118**。
- 理论范围 **−2.118 ~ +2.640**，实测一个 batch 正好就是这个区间。
- **不是"让图更好看"**：它让第一层的权重初始化和学习率有统一的尺度；可视化前必须反归一化 `t*std+mean` 才能看回原色。
- 本数据集实测统计（120 张）：均值 `[0.442,0.387,0.346]`、标准差 `[0.271,0.256,0.257]` —— 比 ImageNet 更暗、对比度更低。

---

### B8「ImageNet 是什么」

**一句话：128 万张训练图、1000 个类别的图像分类数据集，是"预训练权重"和"224 尺寸"的来源。**

```text
规模：约 128 万训练图 + 5 万验证图，1000 类（ILSVRC2012）
遗产 1：224×224 输入尺寸（几乎所有预训练权重都在这分辨率上训的）
遗产 2：那 6 个归一化常数（在 128 万张图上统计出来的）
遗产 3：day13 要用的 ResNet18 预训练权重
```

**为什么用它**：全世界的默认约定，用同一套常数才能直接吃 ImageNet 预训练权重。自己算一套也行（差别极小），但**训练和验证必须用同一套**。

---

### B9「后面的 `tensor shape` / `tensor dtype` / `tensor 取值范围` 应该怎么算」

**一句话：按"经过哪几个 transform"顺推，不同阶段有三个不同答案。**

| 阶段 | shape | dtype | 范围 |
|---|---|---|---|
| 原始 PIL | `size=(500, 375)`（宽,高） | uint8（PIL 内部，`im.mode='RGB'`） | 0~255 |
| 只过 `ToTensor()` | `(3, 375, 500)` | `torch.float32` | **0.0 ~ 1.0** |
| 完整 `train_tf` | `(3, 224, 224)` | `torch.float32` | **−2.118 ~ 2.640** |

**推法**：`ToTensor` 只做 HWC→CHW + uint8→float32 + ÷255（**不改尺寸**）；`RandomResizedCrop(224)` 才把尺寸改成 224；`Normalize` 才把范围变成 ±2.6。

---

## C 组 · 训练前的准备代码（6 条）

### C1「`cnt = Counter([...]); majority = max(cnt, key=cnt.get)` 这是怎么算的」

**一句话：数每个标签出现几次，再挑出现最多的那个类，用它的占比当"摆烂基线"。**

```python
cnt = Counter([label for _, label in val_ds.samples])
# val_ds.samples = [(路径, 标签), ...] 共 141 条
# → Counter 得到 {0: 51, 1: 90}   （key 是数字标签）

majority = max(cnt, key=cnt.get)
# max 遍历 key（0 和 1），key=cnt.get 表示"比大小用 cnt[这个 key]"
# → 比较 cnt[0]=51 和 cnt[1]=90 → 返回 1（dog）

cnt[majority] / len(val_ds) = 90 / 141 = 0.6383
```

那行 `{train_ds.classes[k]: v for k,v in cnt.items()}` 只是把数字标签翻成名字，方便看。

---

### C2「这里面的 `y` 对应什么，为什么打印出来是 0」

**一句话：`y` 是这张图的类别标签（一个整数）；打印出 0 是因为那张图是 cat，而 cat 的编号是 0。**

```python
x, y = train_ds[0]
# y = 0  ← 不是"没有标签"，是"标签 = 0 = cat"
# train_ds.classes = ['cat','dog']  →  cat:0, dog:1（字母序）
```

**验证一下**：`train_ds.classes[y]` 会打印 `'cat'`。`y` 是 `torch.int64` 标量，和 `x` 一起进 `CrossEntropyLoss` 时会被当成类索引。

---

### C3「`unnorm` 这个函数我应该怎么实现」

**一句话：`t * std + mean` 再 `clamp(0,1)`，把 Normalize 的逆运算做回来。**

```python
def unnorm(t):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1)
```

三个要点：

1. **`.view(3,1,1)` 是为了广播**：`t` 是 `(3,H,W)`，`mean` 必须是 `(3,1,1)` 才能按通道对齐，否则形状对不上。
2. **`clamp(0,1)`**：反算回来会有轻微越界（±0.01），不 clamp 时 `imshow` 会警告、颜色失真。
3. **设备要和 `t` 一致**：如果 `t` 在 GPU 上，`mean/std` 也得 `.to(t.device)`，否则报 `Expected all tensors to be on the same device`（你踩过这个坑，见 F4）。

画图前还要 `permute(1,2,0)`（CHW→HWC）再 `.cpu().numpy()`。

---

### C4「`torch.manual_seed(0)` / `dev` / `HERE` / `OUT_DIR` / `makedirs` 这段 setup 是什么」

**一句话：固定随机种子、选设备、定位输出目录并保证它存在。**

```python
torch.manual_seed(0)                 # 固定随机种子：权重初始化、shuffle、增强都靠它复现
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # 有卡用卡
HERE = os.path.dirname(os.path.abspath(__file__))   # 脚本所在目录（不依赖当前工作目录）
OUT_DIR = os.path.join(HERE, "..", "notes")          # 输出到 ../notes
os.makedirs(OUT_DIR, exist_ok=True)                  # 不存在就建；exist_ok 避免重复建时报错
```

**为什么用 `HERE` 而不是相对路径**：双击运行、从别的目录运行时，相对路径会指向错的地方。`__file__` 是脚本自身路径，最稳。

**`exist_ok=True` 的意义**：目录已存在时不报 `FileExistsError`，脚本可以反复跑。

---

### C5「`Image.open(path)` 配 `with` 是什么用法，`size` / `mode` 怎么读」

**一句话：`with` 保证文件句柄用完自动关闭；`size` 是 (宽,高)，`mode` 是像素格式。**

```python
with Image.open(sample_path) as im:
    print(im.size, im.mode)     # (500, 375) RGB
```

- `im.size = (500, 375)` → **宽 500、高 375**（PIL 反过来，和 tensor 的 (H,W) 相反）。
- `im.mode = 'RGB'` → 3 通道 8 位；灰度是 `'L'`，带透明是 `'RGBA'`。
- `with` 的好处：读完自动 `close()`，处理几千张图时不会把文件句柄耗尽。

---

### C6「`print(im.dtype)` 报 `AttributeError: 'JpegImageFile' object has no attribute 'dtype'`」

**一句话：PIL 图像没有 `dtype` 和 `shape`，那是 numpy/tensor 的属性。**

```python
im.dtype   → AttributeError
im.shape   → AttributeError
im.size    → (500, 375)   ✅
im.mode    → 'RGB'        ✅

np.asarray(im).dtype   → dtype('uint8')      ✅
np.asarray(im).shape   → (375, 500, 3)       ✅
```

**记住这个分工**：PIL 只有 `size / mode / format`；要 `shape / dtype` 就先 `np.asarray()` 或 `ToTensor()`。

---

## D 组 · 模型结构（5 条）

### D1「`conv_block` / `SmallCNN` 这段代码的作用，为什么要这样写」

**一句话：4 个"卷积-归一化-激活-降采样"块提特征，再用全局池化压成一维，最后一个线性层出 2 个分数。**

```text
3×224×224 → [conv 3→16 + BN + ReLU + Pool] → 16×112×112
          → [conv 16→32 ...]              → 32×56×56
          → [conv 32→64 ...]              → 64×28×28
          → [conv 64→128 ...]             → 128×14×14
          → AdaptiveAvgPool(1) → 128 维 → Linear(128→2) → 2 个分数
```

**为什么这个顺序**：`padding=1` 让卷积不改尺寸（尺寸只由 pool 决定，好算）；BN 必须在 ReLU 前（要归一化"没被截断"的输出）；pool 放最后（先提特征再降采样）。

---

### D2「参数量 97,938 是怎么算出来的」

**一句话：逐层 `输出通道 × 输入通道 × 3 × 3` 相加，BN 每层 `2×通道`，最后线性层 `128×2+2`。**

```text
conv1 16×3×9=432  + BN1 32   = 464
conv2 32×16×9=4608 + BN2 64  = 4672
conv3 64×32×9=18432 + BN3 128 = 18560
conv4 128×64×9=73728 + BN4 256 = 73984
Linear 128×2+2 = 258
合计 97,938
```

**conv4 一层占 75.3%** —— 通道翻倍时参数是**平方增长**（128×64×9），这是深层网络必须用 bottleneck 的原因。

---

### D3「`AdaptiveAvgPool2d(1)` 为什么比 `Flatten()` 更安全」

**一句话：它把任意 H×W 都压成 1×1，输入尺寸变了网络不用改。**

- `Flatten()` → `128×14×14 = 25,088` 维，`Linear` 必须写死 `Linear(25088,2)`；换成 256 输入 → `128×16×16 = 32,768` → **shape mismatch 报错**。
- `AdaptiveAvgPool2d(1)` → 永远 128 维，输入尺寸随便变。
- 附带好处：省掉 2.5 万个全连接参数，在 754 张图上不容易过拟合。

---

### D4「`bias=False` 是为什么」

**一句话：卷积后面紧跟 BN 时，卷积的 bias 会被 BN 的减均值完全抵消，纯属浪费。**

```python
nn.Conv2d(cin, cout, 3, padding=1, bias=False)   # 不加常数偏移
nn.BatchNorm2d(cout)                            # BN 的 β 承担这个角色
```

**对账用这个检查**：如果忘了关 bias，参数量会变成 **98,178**（多 16+32+64+128 = 240 个），和标准答案对不上。

---

### D5「`ReLU(inplace=True)` 里的 inplace 是什么」

**一句话：原地改，不新开内存，省一份激活显存。**

```python
nn.ReLU(inplace=True)   # 直接把输入张量里的负数写成 0，返回同一个张量
```

**风险**：如果这个输入之后还要用（比如做残差相加 `x + f(x)`），原地改会把 `x` 也改掉。残差块里通常写成 `ReLU(inplace=False)` 或调整顺序。

---

## E 组 · 训练循环与评估（5 条）

### E1「`train_one_epoch` 这十几行逐行讲」

**一句话：外层 `model.train()` 定模式，内层 5 步更新一次权重，最后算平均 loss 和 acc。**

```python
def train_one_epoch(model, loader, crit, opt):
    model.train()              # ① 切训练模式：BN 用当前 batch 统计量，Dropout 生效
    total = correct = 0
    loss_sum = 0.0
    for x, y in loader:        # ② 一个 epoch = 遍历 20 个 batch
        x, y = x.to(dev), y.to(dev)   # ③ 数据搬上 GPU
        opt.zero_grad()        # ④ 清上一步梯度（梯度是累加的）
        out  = model(x)        # ⑤ 前向：出 (32,2)
        loss = crit(out, y)    # ⑥ 损失：softmax + 取正确类别的 −log
        loss.backward()        # ⑦ 反向：填 .grad
        opt.step()             # ⑧ 更新权重
        loss_sum += loss.item() * x.size(0)          # ⑨ 按样本数加权累加
        correct  += (out.argmax(1) == y).sum().item() # ⑩ 取分数大的当预测
        total    += x.size(0)
    return loss_sum / total, correct / total
```

---

### E2「`loss.item() * x.size(0)` 为什么要乘」

**一句话：因为尾批不满 32 张，必须按样本数加权，否则 epoch 平均会偏。**

```text
直接 loss_sum += loss.item()：
  32 张的批和 5 张的尾批被同等对待 → 尾批被放大 6.4 倍 → 平均失真

loss_sum += loss.item() * x.size(0)：
  累加的是"这一批所有样本的 loss 总和"，最后除以 total（= 613）→ 真正的样本平均
```

**同样的道理也适用于 acc**：`correct += 命中数`、`total += 本批张数`。

---

### E3「漏掉 `model.eval()` 会怎样」

**一句话：BN 会用每个验证 batch 的统计量，而且会把验证数据写进 `running_mean/var`。**

```text
训练模式下的 BN：均值/方差 = 当前 batch 现算（32 张，尾批 13 张）
→ 统计量噪声大 → val_acc 忽高忽低
→ 同时 running_mean/var 被验证集数据更新（"考卷内容混进课本"）
```

今天的现象级证据：A 组 ep6 val_acc 从 0.6667 掉到 **0.4397**、B 组 ep10 掉到 **0.4255** —— 这种大幅锯齿就是"统计量在跳"的形状。虽然这次的锯齿主要是验证集太小造成的，但漏 `eval()` 会把它放大成同类现象。

**记住两者不能互相替代**：`model.eval()` 管层行为，`torch.no_grad()` 管计算图。

---

### E4「`@torch.no_grad()` 是什么」

**一句话：装饰器，让函数体里所有运算都不建计算图，省显存省时间。**

```python
@torch.no_grad()
def evaluate(...): ...
# 等价于
def evaluate(...):
    with torch.no_grad():
        ...
```

- 评估/推理不需要梯度（不更新权重），建图纯浪费：省 30%~40% 显存、也快一点。
- **不写它也能跑**（只是慢、占显存），**但漏 `model.eval()` 会算错**。这是两者性质的区别：一个是性能，一个是正确性。

---

### E5「为什么 best 不在最后一轮」

**一句话：141 张验证集里 1 张 = 0.71 个百分点，best 和末轮差 1~2 张图完全在噪声范围内。**

```text
A：best 0.6667 在第 5 轮，末轮 0.6596（差 1 张）
B：best 0.7021 在第 9 轮，末轮 0.6596（差 6 张）
C：best 0.6809 在第 3 轮，末轮 0.4752（差 29 张，这是真的过拟合了）
```

三条对策：① 用 checkpoint 存 best 权重，别拿末轮部署；② 判断趋势看平滑均值，不看单点；③ 想稳就交叉验证或扩大验证集。

---

## F 组 · 运行、报错与产出（6 条）

### F1「我应该怎么运行任务四」

**一句话：删掉 `raise`、`Ctrl+S`、用对的解释器、用 `Tee-Object` 把输出也存成日志。**

```powershell
Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
cd D:\cv_study
& D:\Anaconda\anaconda3\python.exe stage3_pytorch\day8.py *> notes\day8_run.log
```

三个必须注意的点：

1. **解释器必须是 `D:\Anaconda\anaconda3\python.exe`**（torch 2.4.1+cu118 装在这里的 user site），选错会报"找不到 torchvision"；
2. **`Remove-Item Env:PYTHONNOUSERSITE`** 必须先执行，否则可能跳过 user site 找不到包；
3. **改了代码一定要保存**：磁盘上的文件还是旧的，VS Code 里看到的和跑的不是一回事。

---

### F2「可是还有任务六呢（能不能只跑任务四）」

**一句话：不能拆开跑，因为 `model_a/b/c` 是内存里的权重，脚本没存 `.pth`。**

```python
best_model = max([(best_a, model_a), (best_b, model_b), (best_c, model_c)], ...)
save_badcase(best_model, val_ds)      # 直接用内存里的模型
```

一旦把前面的训练注释掉，`best_model` 就没有来源。所以任务 4、5、6 必须在**同一次运行**里完成（约 33 个 epoch、4~5 分钟）。

---

### F3「图在哪？这些图都是怎么生成的」

**一句话：全在 `D:\cv_study\notes\`，两类来源 —— 教学图由脚本生成，`pets_sample.png` / `day8_badcase.png` / `day8_curves.png` 是你代码的产物。**

| 文件 | 谁生成的 | 怎么生成 |
|---|---|---|
| `day8_randomresizedcrop.png` | 教学脚本 | `tools/gen_day8_figures.py`（原图 + 5 次 RRC，标面积%和长宽比） |
| `day8_transforms_demo.png` | 同上 | 一张图 6 格：原图/翻转/亮度低高/对比度/饱和度 |
| `day8_val_pipeline.png` | 同上 | 原图 ratio 1.33 / 压成 1.00 / 保持比例裁边 |
| `day8_train_samples.png` | 同上 | 一个 batch 的 4 张增强图，反归一化后画出来 |
| `pets_sample.png` | **你的代码** | 任务 2.4 的 4 张增强图（dog/cat/dog/cat） |
| `day8_badcase.png` | **你的代码** | `save_badcase` 的 6 宫格分错图 |
| `day8_curves.png` | 你的代码 / 日志 | `plot_curves` 三组 val_acc + 基线虚线 |

重建教学图：`& D:\Anaconda\anaconda3\python.exe tools\gen_day8_figures.py`（png 被 `.gitignore` 忽略，不进仓库）。

---

### F4「`RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!`」

**一句话：`x` 搬到了 GPU，但 `unnorm` 里的 `mean/std` 还在 CPU。**

```python
# 错：函数内新建的 mean/std 默认在 CPU
mean = torch.tensor([...]).view(3,1,1)          # CPU
x    = x.cuda()                                  # GPU
im = x * mean   →  报错

# 对：让 mean/std 跟着 x 走
mean = torch.tensor([...], device=t.device).view(3,1,1)
std  = torch.tensor([...], device=t.device).view(3,1,1)

# 或者：先把 x 搬回 CPU（可视化的图反正要回 CPU）
x = x.cpu()
```

**通用规则**：PyTorch 的算术运算要求所有张量在**同一设备**。凡是"函数里临时造的张量"，都要用 `device=` 或 `.to(dev)` 对齐。

---

### F5「任务卡怎么填 / 帮我把任务卡填写」

**一句话：原卡保持空白（可重做），另存 `day8-任务卡-已填.md`，数字一律来自 `day8_run.log`。**

已填版包含：任务 1 的四张表、2.1 四个操作的"作用一句话"、2.2 的三条理由 + 两种 resize 对比、2.3 六项检查的实测值、3.2 参数表、4.3 八轮表、5 三组表 + 三条结论、6.2 六张图逐张原因、3 道思考题答案。

**两条"不粉饰"的记录**：① B 组 0.7021 比参考值 0.7163 低 1.4 点（GPU 非确定性）；② A 只 8 轮、B 15 轮，**轮数也变了**，那 3.5 点不能全记给 lr，需补一组 `lr=1e-3 + 15 轮` 才算干净对照。

---

## G 组 · 结果判读（3 条，今天最值钱）

### G1「0.6667 到底算不算学到了东西」

**一句话：不算。只比"全猜狗"高 2.84 点，141 张里多对 4 张。**

```text
best val_acc 0.6667 − 基线 0.6383 = +0.0284
141 × 0.0284 ≈ 4 张

再看 train_acc：第 8 轮才 0.6248 → 训练集自己都没拟合
```

**判决方法（以后都这么判）**：先算基线，再看"高几个点"，再看 train_acc 是否也高。**三个都不满足 = 没学到**。

---

### G2「badcase 24:24 对称，和训练集 283:330 不平衡有关系吗」

**一句话：这次没关系 —— 对称说明没被先验拉偏；但换个训练轨迹就可能偏，那才是随机性。**

```text
本次：猫→狗 24、狗→猫 24（对称）
我早前一次实测：猫→狗 10、狗→猫 53（明显偏狗）
训练集比例：330:283 = 1.17:1（差距很小）
```

**结论**：1.17:1 不足以让模型系统性押狗，那个"偏"主要来自训练轨迹（初始化、shuffle、增强顺序）。数据不平衡要到 5:1 这种量级才会稳定显现；真遇到就用重采样/类别加权。

---

### G3「为什么存的 6 张 badcase 全是猫被判成狗」

**一句话：`val_ds` 按字母序排，前 51 个索引全是 cat，`save_badcase` 取"前 6 个错误"，必然全是猫。**

```text
ImageFolder 遍历顺序：先 cat 文件夹（51 张）→ 再 dog 文件夹（90 张）
wrong 列表按索引升序 → 前 6 条必然来自 cat 段
```

要看狗的错误，得改 `save_badcase`：按 `pred != label` 分两组各取 3 张，或者 `random.shuffle(wrong)` 后再取。**这不是"猫全错"，是抽样顺序的必然结果。**

---

## 一句话总账

```text
今天下午 31 个问题，主线只有一条：
"我写下的每一行，它吃的是什么、吐的是什么、为什么必须在这个位置"

ImageFolder → transform（吃 PIL 吐 tensor）→ DataLoader（拼 batch）
→ SmallCNN（吃 (32,3,224,224) 吐 (32,2)）→ 五步循环（吃 (32,2) 吐梯度）
→ evaluate（吃 val loader 吐两个数）→ badcase（吃 val_ds 吐错的那批图）
```
