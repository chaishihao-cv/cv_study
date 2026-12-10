# day9 提问全录 · 今天（12-09 下午 ~ 12-10）问过的所有问题

> 覆盖时间：2026-12-09 下午备课 → 12-10 亲手填完 8 个 TODO 并跑通全流程
> 用法：**复习时按"我当时问的那句话"检索**。每条 = 你的原话 + 一句话答案 + 展开。
> 详细推导在 `day9.md` 与 `day9-详细讲义.md`，这里只留"问 → 答"的骨架。
> 共 18 条，分 6 组。

---

## A 组 · 标注与 bbox（2 条）

### A1「标签在 csv / xml / json 里，不在文件夹名里。标签为什么在那里，这样的标签是怎么做的」

**一句话：因为文件夹名只能表达"这张图整体是什么"，表达不了"图里有几个目标、各自在哪"，所以检测任务的标注必须写成结构化文件。**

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

- **三种常见格式**：VOC（`xml`，一个目标一个 `<object>`）、COCO（一个 `json` 管全数据集，`annotations` 里每条形如 `{"image_id":..,"bbox":[x,y,w,h],"category_id":..}`）、YOLO（`txt`，一行一个框 `cls cx cy w h`，全归一化到 0~1）。
- **标签怎么产生的**：人用标注工具拉框 → 填类别 → 导出文件。工具：`labelImg`（VOC xml）、`Labelme`（json，可画多边形）、`CVAT` / `label-studio`（团队协作）。你之前煤矿项目用的就是 `Labelme`。
- **Dataset 怎么读**：三类文件读法不同，但套路一样——遍历标注 → 过滤类别 → 取 4 个数 + 类别 → 返回 `(img, boxes(N,4), labels(N))`。

---

### A2「bbox 是什么」

**一句话：bounding box，边界框，用 4 个数 `(x1,y1,x2,y2)` 圈住一个目标——左上角 + 右下角。**

```text
(0,0)──────────→ x 增大
  │  ┌────────────┐
  │  │  x1,y1     │
  ↓  │     bbox   │
 y   │       x2,y2│
增大 └────────────┘
```

- **原点在左上、y 向下**，和数学课的直角坐标系相反，画图最容易搞错。
- **两种格式**：两点式（VOC）× 中心宽高式（YOLO）。互转两行：`cx,cy=(x1+x2)/2,(y1+y2)/2`；`w,h=x2-x1,y2-y1`。
- **绝对坐标 vs 归一化**：VOC 存像素（依赖原图尺寸），YOLO 存 0~1（跟尺寸无关）。换分辨率必须换算，否则框全错。
- **在本项目里贯穿的链路**：xml `<bndbox>` → `parse_voc_xml` → `boxes list` → `torch.tensor * [sx,sy,sx,sy]` → `voc_collate` 留 list → 训练。
- **和职业目标的关系**：缺陷检测的输出就是 bbox（划痕在 `(x1,y1,x2,y2)`、面积占比 2%）。这条路就是那个岗位的地基。

---

## B 组 · Dataset 三个方法（4 条）

### B1「`__len__` 里面应该怎么写」

**一句话：`return len(self.samples)`，而且必须和 `__getitem__` 用同一个数据源。**

```python
def __len__(self):
    return len(self.samples)      # 613 / 141
```

- **谁在用它**：`len(ds)`、`len(loader) = ceil(len(ds)/bs)` → 20 / 5。
- **返回多了**（比如写成 700）→ `__getitem__` 取到 613 时 `self.samples[i]` 直接 `IndexError`。
- **返回少了**（比如 600）→ 后面 13 张永远不参与训练，**不报错**，只是数据集悄悄变小。第二种最难查。
- **四种写法对照**：`len(self.samples)` ✅ / `self.n`（`__init__` 里存过）✅ / `len(self.targets)`（另存一份，容易不同步）⚠️ / `len(self.root)`（返回的是路径字符串长度）❌ / `613` 写死 ❌。
- **两个坑**：忘了 `self.` → `NameError`；返回 `np.int64` → 某些版本 `DataLoader` 报 `cannot be interpreted as an integer`。

---

### B2「`IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")` 这个是什么，代表什么」

**一句话：一个"扩展名白名单"元组，配 `str.endswith()` 一次判四种。**

```python
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

if name.lower().endswith(IMG_EXT):    # str.endswith 接受元组，命中任意一个就 True
```

- **为什么用元组**：`endswith` 的签名就是"字符串**或元组**"，写成元组可以一次问四种后缀，不用写四个 `or`。
- **为什么要 `.lower()`**：有的数据集把后缀写成 `.JPG`，不转小写就漏掉。
- **实测**：pets_voc 里 754 个文件全是 `.jpg`，白名单里另外三种一个都没用上，但换成别人的数据集就常见。
- **一个坑**：`endswith` 是**后缀匹配**，不是"取扩展名再判断"。所以 `xxx.jpeg` 也会被 `".jpg"` 骗过吗？不会——`"xxx.jpeg".endswith(".jpg")` 是 `False`（`.jpeg` 结尾不是 `.jpg`）。但 `"archive.jpg.zip"` 这种要小心。

---

### B3「`for split, mine in (("train", tr), ("val", va))` 为什么要这么写」

**一句话：解包循环 = 同样的检查做两遍，只写一遍代码。**

```python
for split, mine in (("train", tr), ("val", va)):
    ref = datasets.ImageFolder(os.path.join(DATA_ROOT, split), val_tf)
```

- 第 1 次：`split="train"`, `mine=tr`；第 2 次：`split="val"`, `mine=va`。
- `split` **同时负责**"拼路径"和"打标签"，所以 `ref` 和 `mine` 天然指向同一份数据。
- 变量名 `mine`（我写的）vs `ref`（官方的 ImageFolder），刻意对仗——这条任务问的就是"我写的和官方的一样吗"。
- **解包规则**：左边名字个数 = 右边每个元素的长度，否则 `ValueError: too many/not enough values to unpack`。
- **坑**：`ref` / `mine` 每轮被重新赋值，出了循环只剩 val 那份，别在循环外拿去打印。

---

### B4「`__getitem__` 里 `return` 的位置」

**一句话：`return` 必须写在 `with` 和 `if` 的最外层，否则 `transform=None` 时函数返回 `None`。**

```python
def __getitem__(self, i):
    path, label = self.samples[i]
    with Image.open(path) as im:
        img = im.convert("RGB")
    if self.transform:                # 出 with，出 if
        img = self.transform(img)
    return img, label                 # 最后统一 return
```

缩进在里面会有的后果：`transform=None` 时函数走不到 `return` → 返回 `None` → 拼批时报 `TypeError`，报的错跟真正原因（缩进）看起来毫无关系。

---

## C 组 · DataLoader 与采样（4 条）

### C1「`ceil` 是什么意思」

**一句话：向上取整（天花板函数），结果是不小于该数的最小整数。**

```text
ceil(19.156) = 20    ceil(613/32) = 20
ceil(4.406)  = 5     ceil(141/32) = 5
ceil(19.000) = 19
```

| 函数 | `613/32` | 尾批 5 张 |
|---|---|---|
| `ceil`（向上取整） | **20** | ✅ 给你 |
| `floor`（向下取整） | 19 | ❌ 静默丢掉 |
| `round`（四舍五入） | 19 | ❌ 丢掉 |

- DataLoader 用 `ceil`，因为"不满一批的尾巴也要让你看到"。
- **唯一例外**：`drop_last=True` 时故意用 `floor`，因为尾批只有 5 个样本，BN 的均值/方差噪声太大。
- 写法：`math.ceil(a/b)`（返回 int）；不引库：`(a+b-1)//b`。

---

### C2「`x, y = next(iter(tl))` 里的 `next` 和 `iter` 有什么用」

**一句话：`iter` 开一轮，`next` 取一批；DataLoader 不能下标访问，这是"只取一批看看"的最省事写法。**

```python
it = iter(tl)        # 开一轮：建 sampler、打乱索引
x, y = next(it)      # 取第 1 批 → (32,3,224,224) float32 + (32,) int64
```

- `tl[0]` 会报 `TypeError: 'DataLoader' object is not subscriptable`（没有 `__getitem__`）。
- **`shuffle=True` 时每次 `iter()` 结果都不同**：两次 `next(iter(tl))` 拿到的不是同一批。要相邻两批得用同一个 `it`。
- **取到底抛 `StopIteration`**，不是返回 `None`。
- 等价写法：`for x, y in tl: break`。

---

### C3「`for nw in (0, 2, 4)` 为什么要这三个数」

**一句话：一个基线 + 两档翻倍，三点才能看出"并行是帮忙还是添乱"，以及拐点在哪。**

- **`0` 不能没有**：它是唯一可信的基准线（无 spawn），也是 Windows 上唯一 100% 安全的档。
- **`2` 和 `4` 是倍数关系**：`0→2` 看第一次加并行赚不赚，`2→4` 看继续加是否递减。
- **不测 `1/3/8/16`**：`1` 是"只有启动费没有并行收益"的纯亏档；`3` 不成倍数、曲线难读；`8+` 超出本机核心数纯排队。
- 你那次的曲线是一路向上（2.30 → 12.36 → 22.80 s），结论"启动费 > 并行收益"。

---

### C4「让 cat 和 dog 在每个 batch 里各占一半，为什么 ImageFolder 不行」

**一句话：不是 ImageFolder 不行，是**职责分错了**——`Dataset` 管"取第 i 个样本"，`Sampler` 管"凑这一批用哪些索引"。**

```python
# 错的想法：在 Dataset 里改顺序/挑样本
# 正的做法：Dataset 不动，换 Sampler
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
DataLoader(ds, batch_size=32, sampler=sampler)     # 不能再给 shuffle=True
```

- `ImageFolder` 本身只提供 `__getitem__`/`__len__`，"怎么凑批"根本不归它管，所以"ImageFolder 做不到"这个说法不准确；**默认 sampler 是随机的，才会出现每批猫数 2~22 的波动**。
- 实测（dummy dataset 60 批）：默认 `shuffle=True` 每批 cat 数 min 2 / max 22 / 均值 14.15 / std 3.90，恰好 16 只的批只有 7/60；换成 `BalancedBatchSampler` 后 51 批全是 16/16。
- **代价**：`BalancedBatchSampler` 让 `len(loader)` 从 20 降到 17，每 epoch 只用 544/613（cat 283 只能凑 17×16=272，余 11 只轮空）。**"均匀"是用"每个 epoch 见的样本变少"换来的。**
- **三条红线**：① `sampler` 与 `shuffle` 互斥；② 采样数变了要重算步数/学习率调度；③ 验证集**不要**用平衡采样，val 必须保持真实分布。

---

## D 组 · 检测数据与 collate（3 条）

### D1「`voc_collate` 为什么要这样写」

**一句话：只打包能打包的——图尺寸统一就 `stack`，框数不等长就留 `list`。**

```python
imgs = torch.stack([b[0] for b in batch], 0)   # (B,3,224,224)
boxes  = [b[1] for b in batch]                 # B × (N_i,4)
labels = [b[2] for b in batch]
```

- 默认 `default_collate` 一律 `torch.stack`，遇到 `(2,4)` 与 `(1,4)` 直接报：
  ```text
  RuntimeError: stack expects each tensor to be equal size, but got [2, 4] at entry 0 and [1, 4] at entry 1
  ```
- **`stack` 不是 `cat`**：`stack` 新建批次维 → `(32,3,224,224)`；`cat` 在已有维拼 → `(96,3,224,224)`（图混成一坨）。
- **为什么留 list**：保住"哪个框属于哪张图"这条边界。拼平成 `(M,4)` 就得另配 `batch_idx`；padding 成 `(B,N_max,4)` 就得配 mask，否则"无目标"和"(0,0) 有目标"分不开。
- 等价短写法：`imgs, boxes, labels = zip(*batch)`（返回 tuple）。

---

### D2「`parse_voc_xml` 这段代码在干什么」

**一句话：把 xml 变成四样东西 `(文件名, (W,H), boxes, labels)`，只保留 cat/dog，并把越界坐标夹回图内。不碰图片。**

| 代码 | 作用 |
|---|---|
| `ET.parse(...).getroot()` | 拿根节点，之后 `find` / `findall` 一层层往下 |
| `root.find("filename").text` | 图片名**读字段**，不从 xml 文件名反推（两者可能不一致） |
| `int(size.find("width").text)` | 原图宽高，后面缩放框要用（若某 xml 写 `500.0`，`int()` 会崩，`int(float())` 才稳） |
| `root.findall("object")` | 多目标：每张图最多 6 个 cat/dog 框 |
| `.text.strip().lower()` + `if name not in ...: continue` | 清洗（去空格、统一小写）+ 过滤掉 VOC 的 person/car 等 18 类 |
| `float(...)` → `int(...)` | VOC 常写 `123.5`，先解析浮点再取整 |
| `max(0,..)` / `min(W,..)` | clamp：把越界框夹回图内，否则缩放后出现负坐标 |
| `boxes.append([x1,y1,x2,y2])` | 存 list 不是 tensor：每张图框数不同 |

**实测代价**：`__init__` 里为筛"有 cat/dog 的图"，把 5011 个 xml 全解析一遍 = **3.33 s**（单次 0.66 ms），真正有用的只有 764 个（15%）。要省就缓存成 json。

**顺手核验**：xml 的 `size` 与真实图片尺寸**0 个不一致**；clamp 后仍 `x2<=x1` 的框 **0 个**（这份数据干净，换别人的数据就会触发，clamp 不能删）。

---

### D3「`boxes *= torch.tensor([224/W, 224/H, 224/W, 224/H])` 这样写对吗」

**一句话：思路对，写法错——`boxes` 此刻还是 Python list，`list *= tensor` 直接 TypeError。**

```text
TypeError: only integer tensors of a single element can be converted to an index
```

正确写法：

```python
sx, sy = 224.0 / W, 224.0 / H
boxes = torch.tensor(boxes, dtype=torch.float32)   # ① 先换跑道
boxes *= torch.tensor([sx, sy, sx, sy])            # ② 现在 *= 才合法
```

- **为什么崩**：`list *= x` 的语义是"重复多少遍"，它只认整数，轮不到 torch 接管。
- **为什么 `sx`、`sy` 分开**：`img.resize((224,224))` 把 500×375 非等比拉成正方形，横纵比例不同，用一个统一比例框会歪。
- **顺序 `[sx,sy,sx,sy]`** 对应 `x1,y1,x2,y2`；写成 `[sx,sx,sy,sy]` 会横向位移。
- **验证**：`000019.jpg` `48,240,195,371` → `21.51,143.36,87.36,221.61`（手算 48×0.448=21.504 ✅）；全量 764 张 0 越界、0 退化框，最小框边长 9.41 px。

---

## E 组 · 运行与填空（3 条）

### E1「怎么运行任务一」

**一句话：先 `Ctrl+S`（VS Code 标签旁白点 = 未保存），再跑整脚本——任务 1 打印完会停在任务 2 的 `NotImplementedError`，这是设计好的。**

```powershell
Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
cd D:\cv_study
& D:\Anaconda\anaconda3\python.exe stage3_pytorch\day9_custom_dataset.py
```

- 只想干净跑任务 1：把 `main()` 里 `task2(tr, va)` 之后几行先注释掉。
- **验收三个数**：`len` = 613/141；`samples[0]` = `train\cat\000019.jpg, 标签 0`；`tr[0]` shape = `(3,224,224)`。
- 常见症状对照：少几张 → 白名单漏扩展名；标签是 1 → `CLASS_TO_IDX` 写反；`(3,375,500)` → `transform` 没传进去。

---

### E2「空 5 应该怎么填」

**一句话：`t0` → `for _ in ld: pass` → 打印差值，body 必须空、必须真遍历。**

```python
for nw in (0, 2, 4):
    ld = DataLoader(light, batch_size=32, shuffle=False, num_workers=nw)
    t0 = time.time()
    for _ in ld:                 # 只取数据，不训练
        pass
    print(f"    num_workers={nw}: {time.time() - t0:.2f} s")
```

- **不遍历就等于没测**：DataLoader 惰性，`t0` 与打印之间不迭代，耗时是 `0.00 s`。
- **body 不能加 `x.to(dev)`、不能 print**：会混进显存拷贝和终端 I/O，三档就没法比。
- **`nw>0` 必须有 `__main__` 保护**（脚本末尾已有），否则递归 spawn。
- 想测"稳态"可以先跑一遍丢弃再计时；想测真实每 epoch 成本就带启动费（我们的结论就是这样得来的）。

---

### E3「空 8（任务 6）怎么写」

**一句话：权重 = 1/该类数量 + 带放回 + 采样数不变。**

```python
w_per_cls = {c: 1.0 / cnt[c] for c in cnt}
weights = [w_per_cls[y] for y in labels]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
```

- **`1/数量`**：让每类总权重都等于 1（`283×1/283 = 330×1/330 = 1`）→ 各占 50%。写 `cnt[c]` 是把不平衡放大。
- **`replacement=True`**：少数类 283 张要重复抽才能凑满 306 个位置。
- **`num_samples=len(weights)`**：一 epoch 仍 613 个，步数不变，才能和不加权版公平比。
- **不能同时 `shuffle=True`**，`train_eval` 里已用 `shuffle=(sampler is None)` 处理。
- 实测：权重 cat 0.003534 / dog 0.003030；分布 cat 311 / dog 302。

---

## F 组 · 判卷与数字解读（2 条）

### F1「`完全一致? False` 是不是我写错了」

**一句话：不是。差的是第 3 轮 1 张（1/141 = 0.0071），前两轮逐位相同——这叫 GPU 非确定性，不叫接口错。**

```text
ImageFolder: 0.5661/0.3617 → 0.5759/0.5552 → 0.5755/0.5603
MyDataset  : 0.5661/0.3617 → 0.5759/0.5552 → 0.5755/0.5674
```

- **依据**：① 前两轮完全重合 → 顺序/变换/标签一致；② 只差 1 张且在最后一轮；③ cudnn 卷积反向用 `atomicAdd`，累加顺序不确定，同 seed 重跑也不逐位一致。
- **口径**：差 1 张以内算达标。要逐位复现需 `cudnn.deterministic=True`（更慢）。

---

### F2「加权 best 高了，但"分错方向"为什么没按预期翻面？`train_acc` 能直接比吗」

**一句话：best 提升是真的（+11 张），"方向翻面"这次不成立（28/23），`train_acc` 也**不能**直接比——加权后它的分母含义变了。**

- **best**：不加权 80/141（0.5674）→ 加权 **91/141（0.6454）**，+7.8 点。
- **`(2, 0.6454)`** 里的 `2` 是 epoch（ep2），ep3 也是 0.6454，`max()` 取第一个。
- **方向**：本次 28/23；历史两次 14/61、28/22 → 结论应为"**对错误方向的影响不稳定**"。1 张 = 0.71%，3 轮 + 141 张不足以下结论。
- **`train_acc` 不可比**：加权后每批是"猫狗各半"抽的，分母不再是全集分布；只有 val（141 张、固定不放回）可比。
- **别忘了基线**：全猜狗 = 90/141 = 0.6383。不加权 80/141 **低于基线**，加权 91/141 只高 1 张 → "加权有效"与"仍然欠训练"同时成立。

---

## 附：还没解决的遗留

| 项 | 状态 |
|---|---|
| 加权后重跑多次取平均（验证"方向稳定不稳定"） | 未做，day10 之后补 |
| boxes 支持 letterbox + 无目标图（N=0） | 留给阶段 4 |
| day8 遗留两笔账（A 组 lr=1e-3 / wd=0 干净对照） | 仍未做 |
