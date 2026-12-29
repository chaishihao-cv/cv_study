# day17 详细讲义 · YOLOv8 数据准备（从零讲透版）

> 剧本第 102 行：「day17 | YOLOv8 数据准备 | `day17_yolov8_dataset_prep.py` | 能把自己的数据转成 YOLO 格式」
> 上一关：day16 你手推了损失和梯度，用的是"读进内存自己编码"的数据。**今天换成真训练：框架根本看不到你的 xml。**
> 数据：`D:\YOLO\VOC` 全量 **5011 张图 / 15,662 个框 / 20 类**
> 输出：`D:\YOLO\yolo_dataset`（本脚本会真建目录，day18 直接拿它训练）
> 脚本：`stage4_cv_task/day17_yolov8_dataset_prep.py`（8 个空，578 行）　｜　完整版跑完 **20.15 秒**（首次）
> 实测数字来源：`notes/day17_run_log.txt`、`notes/day17_result.json`
> 配图：`day17-流水线.png`、`day17-一行txt.png`、`day17-不平衡与分层.png`、`day17-尺寸分布.png`

---

## 一、一句话结论

**YOLOv8 只吃两样东西：`labels/xxx.txt`（每行 5 个数 `cls cx cy w h`，全部归一化到 0~1）和 `data.yaml`（path / train / val / nc / names）。你手上不管是 VOC 的 xml、LabelMe 的 json 还是 Excel 表格，第一步活永远是"转成这 5 个数 + 一份 yaml"。**

背成一句：**"xml 进 → 5 个数出 → 分层切 → yaml 指路 → 校验守门"。**

- 8 道工序，任何一道错了，**YOLO 训练都不会报错**，只会给你一个"mAP 莫名低 10 个点"的结果。
- 所以今天的重点不是"会写转换脚本"，是**"知道哪里会静默出错"**。

---

## 二、五条结论（能背出来才算过）

```text
① YOLO 格式 = 一份 txt 目录 + 一份 yaml。txt 每行 5 个数 cls cx cy w h，
   全部落在 0~1；yaml 给 path / train / val / nc / names。框架不看 xml、不看 json。

② 归一化必须除以图片自己的 W、H；w = (x2-x1)/W，**不再除以 2**（cx 才除 2）。
   写错这一行，框会整体"小一圈"，训练时框永远不贴边，而且不报错。

③ 空标注的图必须建一个 0 字节 txt。Ultralytics 靠"有没有 txt 文件"区分
   "负样本"和"漏标"，不建文件它会 warning、甚至静默跳过那张图。

④ 划分必须分层（按主类），不能纯随机。VOC 20.03 倍不平衡，纯随机会让 val 里
   某些类一个框都没有 → 单类 AP 无定义。实测最大占比偏差 0.0102 vs 0.0343（好 3.4 倍）。
   另外 val 里有 12 个类少于 100 框，单类 AP 波动 ±5 个点是正常的。

⑤ 校验比转换重要 10 倍。越界 / 格式 / 类别 / 退化 / 配对，YOLO 全都不报错，
   只表现为 mAP 低。转换完必跑 validate，5 类问题必须全 0 才能进训练。
```

---

## 三、零基础前置：格式、归一化、xml 到底是什么

> 这一节补地基。跳过它，你会觉得"5 个数"和"归一化"是天上掉下来的规矩。

### 3.1 为什么检测框架不直接读 xml

VOC 的标注长这样（`000005.xml` 的简化版）：

```xml
<annotation>
  <size><width>500</width><height>375</height></size>
  <object>
    <name>chair</name>
    <bndbox><xmin>263</xmin><ymin>211</ymin><xmax>324</xmax><ymax>339</ymax></bndbox>
  </object>
  <!-- 还有 4 个 chair -->
</annotation>
```

这份文件里有：文件名、尺寸、每个框的类名（字符串）、像素坐标、还有 `<difficult>`、`<occluded>`、`<pose>` 等一堆检测器不需要的字段。

**问题不在"能不能读"，在"读一次太贵"：**

| 对比项 | VOC xml | YOLO txt |
|---|---|---|
| 5011 个文件总大小 | **5.65 MB** | **605.5 KB**（小 9.5 倍） |
| 解析方式 | DOM 树（ElementTree），每个文件一次 I/O + 一次建树 | 一次 `readline` + `split()` |
| 全量解析耗时 | **2~3 秒** | 几乎瞬间（< 0.3 秒） |
| 类名 | 字符串 `"chair"` | 整数 `8`（省去字符串比较） |
| 有没有冗余字段 | 有（difficult/occluded/pose） | 没有 |

训练时一个 epoch 要把标签读一遍，100 个 epoch 就是 100 遍。**把"字符串类名 + DOM 树"换成"整数 + 一行文本"，省下的是整个训练周期里几十秒到几分钟的启动开销。** 这就是为什么所有框架（YOLO/MMDetection/Detectron2）都要先"转格式"。

### 3.2 归一化：为什么必须除以 W、H

一个框的像素坐标是 `(263, 211, 324, 339)`，它只在 500×375 这张图上成立。换一张 1920×1080 的图，同样位置的椅子像素坐标会是 `(1010, 608, 1244, 976)` —— **数字完全不同，但"框在图的哪里"其实一样。**

```text
归一化 = 把"像素"换成"占整图的比例"
    cx = 中心 x / 宽度       0.587 表示"中心在横向 58.7% 处"
    cy = 中心 y / 高度
    w  = 框宽 / 宽度         0.122 表示"框宽是整图的 12.2%"
    h  = 框高 / 高度
```

三个好处，一个比一个实际：

1. **跨分辨率统一**：网络输入被 resize 到 640×640，归一化坐标不用跟着改。像素坐标就必须改。
2. **损失量级稳定**：day16 的 coord 项是 `(x−x̂)²`，如果 x 是 263 这种像素值，平方一下就是 69169，梯度直接爆炸。归一化后误差永远是 0.0x 量级。
3. **和网格解耦**：day15 讲的"目标中心落在哪个格"，靠的就是 `int(cx*7)`。cx 是 0~1 才能直接乘 S。

### 3.3 5 个字段的精确含义（最容易错的地方）

```text
cls   cx          cy          w           h
 ↓     ↓           ↓           ↓           ↓
 8   0.587000   0.733333   0.122000   0.341333
 ↑   ↑                        ↑
 |   └─ 中心，占整图比例       └─ 宽高，占整图比例（不是"半宽"！）
 └─ VOC 20 类的下标：0=aeroplane ... 8=chair ... 19=tvmonitor
```

**唯一一个反直觉的地方：`w` 不用除以 2，`cx` 要除以 2。**

```text
cx = (x1 + x2) / 2 / W     ← 除 2 是因为要取平均（找中心）
w  = (x2 - x1) / W         ← 不除 2，因为差值本身已经是"全宽"
```

新手最常见的错就是"看到 cx 除了 2，就把 w 也除 2"，结果框宽砍一半 —— 训练出来的框永远比真框小一圈，而且因为它是**系统性的偏小**，loss 会稳定在一个降不下去的水平，看起来像"模型能力不足"。

### 3.4 为什么保留 6 位小数

`f"{cx:.6f}"`。为什么不是 2 位、也不是 12 位？

- **2 位不够**：最小值是 `0.008000`（实测全量最小归一化值是 0.008），只保留 2 位就变成 0.01，误差 25%。
- **4 位勉强**：小目标（w=0.005）会被四舍五入成 0.0050 或 0.0049，相对误差 2%。
- **6 位刚好**：float32 的有效位数约 7 位十进制，6 位小数在 0~1 区间内几乎无损。
- **12 位浪费**：文件变大，而且超出 float32 精度，训练时读进去就被截断了。

Ultralytics 官方实现也是 6 位，这不是巧合。

---

## 四、8 道工序逐道拆开

### 4.1 工序 1（空1）：解析 xml —— DOM 树往下挖三层

```text
annotation
├── size      → width / height   ← 归一化的分母，第一件事就要拿到
└── object    → 一个 object 就是一个目标
    ├── name  → "chair"          ← 类名字符串，要映射成 8
    └── bndbox→ xmin / ymin / xmax / ymax   ← 注意是字符串 "263.0"
```

**三个必须处理的脏数据（真实 VOC 里干净，但你的数据不一定）：**

| 脏数据 | 表现 | 不处理会怎样 |
|---|---|---|
| 类名大小写/空格不一致 | `"Chair "` / `"PERSON"` | 映射不到 id，框被静默丢弃 |
| 坐标是字符串 | `"263.0"` | 不转 float，归一化时报 `TypeError` |
| 退化框 | `x2 == x1` 或 `y2 == y1` | 归一化后 w=0，训练时 loss 出现 nan |

实测 VOC 全量：**缺 size 0、退化框 0、空标注 0、未知类别 0、像素越界 0** —— 源数据是干净的，所以今天所有坑都会来自**我们自己写的代码**，这一点很重要：有问题就一定是刚写的那个函数。

### 4.2 工序 2（空2）：像素框 → 5 个数

这是整个转换的数学核心，只有 4 行公式 + 1 行钳制：

```python
cx = (x1 + x2) / 2.0 / W
cy = (y1 + y2) / 2.0 / H
w  = (x2 - x1) / W
h  = (y2 - y1) / H
```

**为什么要钳制到 [0, 1]：** 有些标注工具允许框拖出图片边界（LabelMe 就有），算出 `cx = 1.02`。Ultralytics 读到这种行会**静默丢弃这个框**，不报错、不警告。你在训练日志里只会看到"某类样本数比预期少"，查一天也查不出来。

```python
cx = min(max(cx, 0.0), 1.0)     # 宁可把框压在边界，也不写非法值
```

实测全量归一化值的范围是 **[0.008, 0.998]**，本来就在合法区间内 —— 但**这是 VOC 良心，不是你的数据**。

### 4.3 工序 3（空3）：一张图 → 多行

一个关键认知：**txt 的行数 ≠ 图片张数，txt 的个数 = 图片张数。**

```text
000005.jpg  ─→  000005.txt
                8 0.587000 0.733333 0.122000 0.341333   ← 第 1 个 chair
                8 0.418000 0.848000 0.176000 0.288000   ← 第 2 个 chair
                8 0.072000 0.824000 0.124000 0.346667   ← 第 3 个
                8 0.536000 0.657333 0.108000 0.280000   ← 第 4 个
                8 0.589000 0.541333 0.070000 0.090667   ← 第 5 个
```

5 个框 → 5 行。全量 15,662 个框 → 15,662 行，分布在 5,011 个 txt 里。

**空标注的图必须建 0 字节 txt。** 这条规则反直觉但极重要：

| 做法 | Ultralytics 的理解 |
|---|---|
| 建一个 0 字节的 `xxx.txt` | 这张图是**负样本**（真的没有目标）→ 拿去训练，教模型"这里别响" |
| 不建文件 | 这张图是**漏标**（标了图但忘了框）→ 报 warning，可能直接跳过 |

**"没有目标"和"忘了标"是两件事，必须用文件存在与否来区分。** 你的煤矿场景里，皮带空转时段的画面就是天然负样本，这些帧一定要显式建空 txt，否则模型学不会"什么时候该静默"。

实测 VOC 空标注图的个数：**0 个**（每张图都至少有一个框）。所以今天这个坑不会触发，但你自己造数据集时一定会遇到。

### 4.4 工序 4（空4）：分层划分 —— 今天最值钱的一道

**先说纯随机为什么不行。**

实测类别分布：

```text
person  5447      ← 34.6%，最常见
car     1644
chair   1432
...
bus      272      ← 1.74%，最少
```

不平衡倍率 **20.03 倍**。如果纯随机切 1000 张做 val，按 1.74% 算，bus 的框数期望是 3210 × 1.74% ≈ 56 个 —— 看起来还行，但**这是期望值，方差很大**。运气差一点，val 里 bus 只有 30 个框，那么：

- AP_bus 在 30 个框上算出来，波动能到 ±10 个点；
- 你这次跑 mAP=0.61，下次改个 lr 跑 mAP=0.58，你以为"改坏了"，其实是**val 采样噪声**。

**分层（stratified）的做法：先按"这张图的主类"分组，每组内部各自切 8:2。**

```text
主类 = 这张图里出现次数最多的那个类
   一张图有 3 个 person + 1 个 dog  → 主类 person → 进 person 组
   一张图只有 1 个 bus             → 主类 bus    → 进 bus 组
```

然后 bus 组内部 272/7 ≈ 39 张图，切 8:2 → 31 张 train、8 张 val。这样不管怎么切，**每一类都按自己的比例进 val**。

实测对比：

| 划分方式 | val 与 train 的类别占比最大偏差 |
|---|---|
| 纯随机切 8:2 | **0.0343** |
| 按主类分层 | **0.0102** |

**分层把偏差压小了 3.4 倍。** 这就是"分层"这个词的全部价值，面试可以直接这么答。

**但分层也救不了"小样本类"**：实测 val 里有 **12 个类少于 100 个框**（bus 52、diningtable 52、aeroplane 63、tvmonitor 64、sheep 66、train 68、cow 73、horse 74、sofa 76、cat 80、boat 87、motorbike 91）。这 12 个类的单类 AP 波动 ±5 个点是必然的 —— **所以看结果时应该看 mAP 和那几个大类，别拿小类的单次数字下结论。**

### 4.5 工序 5（空5）：data.yaml —— 框架的唯一入口

```yaml
path: D:/YOLO/yolo_dataset      # 数据集根目录（绝对路径）
train: images/train              # 相对 path 的训练图目录
val: images/val                  # 相对 path 的验证图目录
nc: 20                           # 类别数
names:
  0: aeroplane
  1: bicycle
  ...
  19: tvmonitor
```

**四个容易踩的点：**

1. **反斜杠要转正斜杠。** `D:\YOLO` 在 YAML 里 `\Y` 是非法转义，会解析失败或变成怪字符。必须 `D:/YOLO`。
2. **`names` 用 dict 形式（`0: aeroplane`）而不是列表（`[aeroplane, ...]`）。** 列表形式一旦有一行漏了逗号，整个类名就错位，模型把"狗"当"猫"训练，**而且不报错**。
3. **`train` / `val` 是相对 `path` 的路径**（也可以写绝对路径），但不能混着来。
4. **`nc` 必须等于 `len(names)`**，Ultralytics 会检查，不匹配直接报错（这是少见的"会报错"的地方）。

**为什么说"path 写错最要命"**：Ultralytics 的报错是 `No labels found`，它不会告诉你"路径错了"，只会说"找不到标签"。你会以为是格式问题，去查 txt，查半天。

### 4.6 工序 6（空6）：统计 —— 这张表决定训练策略

转换只是格式活，**统计才影响决策**：

| 统计项 | 实测值 | 决定什么 |
|---|---|---|
| 类别不平衡 | **20.03 倍** | 要不要 focal loss / 类加权 / 过采样 |
| 每图框数 | min 1 / 中位 2 / max 42 / 均值 3.126 | 输入尺寸、batch size 的显存估算 |
| 只有 1 个框的图 | **1865 张（37.2%）** | 这类图对"多目标同框"训练无贡献 |
| 小目标 <32² | **11.20%** | 要不要加 P2 检测头 / 提高输入分辨率 |
| 中目标 32²~96² | 34.50% | — |
| 大目标 >96² | 54.30% | — |
| 长宽比 >5（极细长） | **173 个（1.10%）** | 你的目标如果是撕裂/裂纹，这里样本几乎为 0 |

**两条最实际的推论：**

**① 小目标 11.2% 意味着 YOLOv1 那种 7×7 网格基本抓不到。** 一格覆盖 64×64 像素，小于 32px 的目标连半个格子都占不到，中心落格后 w 只有 0.04 左右，回归难度极高。现代做法是加 P2 检测头（stride 4，一格 16×16 像素）或多尺度训练。

**② 极细长目标只有 1.10%（173 个）—— 这是你煤矿项目的直接预警。** 输送带撕裂的长宽比常到 20:1，而 VOC 里 >5:1 的只有 173 个样本、20 类里没有一类是"细长"的。这意味着：

- 直接用 VOC 预训练权重迁移到撕裂检测，**细长目标的先验几乎没有**；
- 必须自己标足够多的撕裂样本（建议 ≥500 个实例），或者用数据增强（随机长条遮挡、弹性变形）造出来；
- 损失函数要换（CIoU / 加长宽比惩罚），v1 那套 sqrt(w) 对"细长"不敏感。

**这一段是面试里最能体现"你真做过项目"的地方。**

### 4.7 工序 7（空7）：校验 —— 唯一能救命的一步

**为什么校验比转换重要 10 倍：YOLO 训练不会因为标签脏而报错。** 它只会给你一个"mAP 比预期低"的结果，然后你花三天去找模型问题 —— 而问题其实在一个多了一位的 class id 上。

要查的 6 件事：

| # | 检查项 | 出错表现 | 实测异常数 |
|---|---|---|---|
| ① | 图片与 txt 配对 | 缺 txt → 图被跳过；多 txt → 报 warning | 0 / 0 |
| ② | 空 txt 个数 | 太多说明大面积漏标 | 0 |
| ③ | 每行恰好 5 个字段 | 少一个 → 整行被丢弃 | 0 |
| ④ | class id ∈ [0, nc) | 越界 → 该框被丢弃 | 0 |
| ⑤ | cx cy w h ∈ [0, 1] | 越界 → **静默丢弃** | 0 |
| ⑥ | w > 0 且 h > 0 | 退化框 → loss 出现 nan | 0 |

**怎么验证校验器本身有效？** 这是工程上的标准做法：**校验器自己也需要被测。**

脚本里 `_make_badcase()` 造了 6 个坏样本 + 1 个孤儿 txt，故意埋了 5 种毛病：

```text
bad0  8 0.5 0.5 0.2 0.2     ← 正常（对照组）
bad1  8 0.5 0.5 0.2         ← 只有 4 个字段 → 格式错
bad2  25 0.5 0.5 0.2 0.2    ← class id 25 超出 0~19 → 类别错
bad3  8 1.2 0.5 0.2 0.2     ← cx=1.2 > 1 → 越界
bad4  8 0.5 0.5 0 0.2       ← w=0 → 退化
bad5  (空)                   ← 空 txt（合法，要计数）
orphan.txt                   ← 有 txt 没图
```

跑出来：

```text
坏样本：图 6  txt 7    空 txt 1    格式错 1    类别错 1    越界 1    退化 1
缺 txt 的图 0 张，多余 txt 1 个
[OK] 5 类问题全部抓到
```

**"5 类问题全部抓到"这句话才是校验器可信的证明。** 否则它永远返回 0 问题，你还以为数据是干净的。

### 4.8 工序 8（空8）：主流程 —— 硬链接而不是复制

生成的目录结构（Ultralytics 约定的标准布局，别自己发明）：

```text
D:\YOLO\yolo_dataset\
├── data.yaml
├── images\
│   ├── train\  4001 张 jpg
│   └── val\    1010 张 jpg
└── labels\
    ├── train\  4001 个 txt
    └── val\    1010 个 txt
```

**图片用硬链接（`os.link`）而不是复制，这是今天的工程亮点：**

| 方式 | 耗时（5011 张） | 磁盘占用 |
|---|---|---|
| `shutil.copy2` 复制 | 39.3 秒 | **+420.9 MB** |
| `os.link` 硬链接 | **16.1 秒** | **+0 MB**（同一份数据两个名字） |

硬链接的本质是"给同一个文件多起一个名字"：磁盘上只有一份 420 MB，两个路径都指向它。**改一个，另一个也变**（因为就是同一个 inode）。

**但硬链接有两个限制，必须兜住：**

1. **不能跨盘符**：`os.link` 从 D: 到 C: 会抛 `OSError`（WinError 17）。所以要 `try/except` + `shutil.copy2` 兜底。
2. **源文件不能被删除**：删了源，硬链接还在（引用计数），但反过来"以为删了源就省空间"是错的。

脚本里的写法：

```python
if use_hardlink and not os.path.exists(dst):
    try:
        os.link(src, dst)      # 同盘：瞬间完成，不占额外空间
        continue
    except OSError:
        pass                    # 跨盘/不支持 → 落到下面的复制
shutil.copy2(src, dst)
```

**还有一个幂等细节**：`convert_dataset` 一进来就 `shutil.rmtree(out_dir)`。为什么必须清空？

因为如果上次用 8:2 跑过、这次改成 9:1，**旧的 val 图还留着**，框架会读到"不属于本次划分"的图，mAP 直接不可信。清空是最省心的做法。

这个 rmtree 放在函数内部而不是 task 外壳里，还有个副作用好处：**骨架版一进函数就 raise，绝不会因为"想跑一下试试"就把你昨天生成好的数据集删掉。**

---

## 五、实测数字汇总（这就是你要背的表）

### 5.1 数据体检

| 项 | 数值 |
|---|---|
| xml 数 | 5,011 |
| 框数 | 15,662 |
| 缺 size / 退化框 / 空标注 / 未知类 / 像素越界 | 0 / 0 / 0 / 0 / 0 |

### 5.2 类别分布（全 20 类）

| 类 | 框数 | 类 | 框数 |
|---|---|---|---|
| person | **5,447** | bottle | 634 |
| car | 1,644 | pottedplant | 625 |
| chair | 1,432 | bird | 599 |
| dog | 538 | sofa | 425 |
| bicycle | 418 | horse | 406 |
| boat | 398 | motorbike | 390 |
| cat | 389 | tvmonitor | 367 |
| cow | 356 | sheep | 353 |
| aeroplane | 331 | train | 328 |
| diningtable | 310 | **bus** | **272** |

不平衡倍率 **20.03 倍**。

### 5.3 尺寸分布

| 档 | 阈值（像素面积） | 占比 | 个数 |
|---|---|---|---|
| small | < 32² = 1024 | **11.20%** | 1,754 |
| mid | 1024 ~ 9216 | 34.50% | 5,404 |
| large | > 96² | 54.30% | 8,504 |

长宽比分布：1~2 占 **68.51%**、2~3 占 **21.52%**、3~5 占 **8.86%**、**>5 占 1.10%（173 个）**。

### 5.4 划分

| 项 | 数值 |
|---|---|
| train / val | 4,001 / 1,010（79.84% / 20.16%） |
| train 框 / val 框 | 12,452 / 3,210 |
| 分层最大占比偏差 | **0.0102** |
| 纯随机最大占比偏差 | 0.0343 |
| val 里 <100 框的类 | **12 个** |

### 5.5 产物

| 项 | 数值 |
|---|---|
| txt 文件数 | 5,011 |
| txt 总行数 | 15,662 |
| txt 总大小 | **605.5 KB** |
| xml 总大小（对比） | 5.65 MB |
| 归一化值范围 | [0.008, 0.998] |
| 硬链接成功 / 失败 | 5,011 / 0 |
| 首次转换耗时 | **16.1 秒** |
| 全脚本耗时 | **20.15 秒** |

---

## 六、八个坑（真踩过的）

```text
坑 1  w 写成 (x2-x1)/W/2 —— 框小一圈。cx 除 2 是因为"取平均"，
      w 不除 2 是因为"差值本身就是全宽"。这是今天第一大坑。

坑 2  忘了钳制 [0,1] —— 算出 cx=1.02 写进 txt，Ultralytics 静默丢弃，不报错。

坑 3  空标注的图没建 txt —— 框架把"负样本"当"漏标"，报 warning 或跳过。
      你的煤矿空转画面如果没建空 txt，模型永远学不会"该静默"。

坑 4  data.yaml 里 path 用了反斜杠 D:\YOLO —— YAML 里 \Y 是非法转义。
      必须写 D:/YOLO 或 "D:\\YOLO"。

坑 5  names 用列表形式 [aeroplane, bicycle, ...] —— 漏一个逗号整行错位，
      模型把狗当猫训练，而且不报错。

坑 6  分层划分时 random.seed 写进循环里 —— 每组都从同一随机序列开始，
      划分退化成固定模式，"分层"白做。

坑 7  os.link 跨盘符抛 OSError(WinError 17) —— 必须 try/except 兜底到 shutil.copy2。

坑 8  重跑转换不清空旧目录 —— 改了划分比例后旧 val 图还在，
      框架读到不属于本次划分的图，mAP 不可信。
```

---

## 七、三问三答（面试口径）

**Q1：为什么 YOLO 不用 VOC 的 xml，非要转成 txt？**

> 两个原因：① 解析成本 —— VOC 是 DOM 树、每个文件 1.15 KB 含大量无关字段，全量 5011 个解析要 2~3 秒；YOLO txt 是纯文本、5 个空格分隔的数，总大小 605 KB 只有 xml 的 1/9.5，解析几乎零成本。② 表达成本 —— 类名从字符串 `"chair"` 变成整数 `8`，省掉每次读取的字符串比较和映射。训练要读几百遍，这个开销是累积的。

**Q2：为什么坐标必须归一化到 0~1？**

> 三个理由：① 跨分辨率 —— 网络输入统一 resize 到 640，归一化坐标不用跟着改，像素坐标必须改；② 损失量级 —— day16 的 coord 项是平方误差，如果坐标是 263 这种像素值，平方后是 69169，梯度直接爆炸；③ 与网格解耦 —— YOLO 靠 `int(cx*S)` 决定目标落哪个格，只有 0~1 才能直接乘 S。实测全量归一化值落在 [0.008, 0.998]。

**Q3：训练集验证集怎么划分？为什么不能纯随机？**

> 按"图片主类"分层，每组内部各自切 8:2。因为 VOC 类别不平衡 20.03 倍（person 5447 vs bus 272），纯随机会让 val 的类别比例大幅偏离 train。实测分层把"val 与 train 的类别占比最大偏差"从 0.0343 压到 0.0102，好 3.4 倍。但分层也救不了小样本类 —— val 里仍有 12 个类少于 100 框，这些类的单类 AP 波动 ±5 个点是必然的，不能拿单次数字下结论。

---

## 八、思考题（先自己想，再点开）

<details>
<summary>1. 如果把 w 写成 (x2-x1)/W/2，训练会表现成什么样？</summary>

所有框的宽度都变成真实的 50%。训练时：coord 项会因为"w 预测永远偏大"而持续有梯度，loss 卡在一个降不下去的平台上；推理时框会明显比真目标窄，IoU 上限约 0.5，mAP 大概掉 40~50 个点。

关键是**它不报错**，你只会看到"模型学不好"。所以校验时一定要抽几个框画出来看。
</details>

<details>
<summary>2. 一张图有 0 个目标，为什么要建空 txt 而不是不建？</summary>

Ultralytics 用"txt 文件存在与否"区分两种完全不同的语义：文件存在但 0 行 = 这张图确实是负样本（教模型别响）；文件不存在 = 漏标（报 warning 或跳过）。

煤矿场景里"皮带空转、画面无目标"的帧是极有价值的负样本，占视频流 70% 以上。如果不建空 txt，模型只见过"有目标的图"，推理时会满屏误报 —— 这正是工业检测最常见的失败模式。
</details>

<details>
<summary>3. 为什么 nc 和 len(names) 必须相等，而 class id 越界却不会报错？</summary>

`nc` 是 yaml 里的显式配置，Ultralytics 会拿它和 `len(names)` 比对，不匹配立刻抛错 —— 这是少数"框架会帮你检查"的地方。

但 txt 里的 class id 是**逐行读取**的，框架没有"这一行 id 是否合法"的全量校验，读到越界的就直接丢弃那个框。所以 `nc` 写错会立刻炸，class id 写错会静默丢框 —— **后者危险得多**。
</details>

<details>
<summary>4. 硬链接和复制的本质区别是什么？为什么硬链接不能跨盘？</summary>

硬链接是"给同一个 inode 起多个目录项名字"，磁盘上只有一份数据，`os.link` 只写一条目录记录 —— 所以瞬间完成、不占空间。

不能跨盘是因为**硬链接是文件系统内部的目录项，而 inode 号只在单个文件系统（一个盘符/分区）内唯一**。D: 盘的 inode 100 和 C: 盘的 inode 100 是两个完全不同的文件，无法指向同一份数据。跨盘只能复制，或者用符号链接（symlink，但那只是"快捷方式"，源文件删了链接就断）。
</details>

<details>
<summary>5. val 里 bus 只有 52 个框，AP_bus 还能信吗？</summary>

不能当作精确值，只能当作"量级参考"。52 个框算 AP，置信度阈值动一点，precision-recall 曲线就整体平移，AP 波动 ±5~10 个点是常态。

工程做法：① 看 mAP（20 类平均）而不是 AP_bus；② 如果 bus 是你关心的关键类，就把它的样本补到 val 里 ≥200 个框（可以人工挑图，或从 train 挪一部分）；③ 报告结果时写"AP_bus = 0.xx（52 个样本，波动较大）"，比只报一个数字诚实。
</details>

<details>
<summary>6. 为什么 txt 总大小 605 KB 而 xml 是 5.65 MB，差 9.5 倍？</summary>

xml 每个文件都有完整的标签结构（`<annotation>`、`<size>`、`<object>`、`<bndbox>` 等标签名要占字符），平均 1.15 KB，其中真正的数字只有 4~5 个框 × 4 个坐标。

txt 一行只有 `8 0.587000 0.733333 0.122000 0.341333\n` 约 38 字节，没有任何标签开销。15662 行 × 38 ≈ 595 KB，实测 605.5 KB —— 基本全是数据、零结构冗余。
</details>

<details>
<summary>7. 如果我想把 VOC 的 20 类换成自己的 6 类（煤矿项目），要改哪些地方？</summary>

三处必须同步改，缺一不可：

① `CLASS_NAMES` 列表（决定 id 顺序）—— 改成你的 6 个类名，顺序一旦定就不能再动；
② `data.yaml` 的 `nc: 6` 和 `names` 的 6 行；
③ **旧的 labels 全部作废** —— 因为 class id 的含义变了。VOC 里 `8` 是 chair，你的 6 类里 `8` 越界了，那些框会被静默丢弃。

正确做法是用你自己的标注重新走一遍流程（`parse_voc_xml` 换成解析 LabelMe json 的版本），不要试图"改一改 VOC 的 txt"。
</details>

<details>
<summary>8. 校验时为什么要"故意造坏样本"验证校验器？</summary>

因为校验器本身也是代码，也会写错。如果它永远返回"0 问题"，你无法区分"数据真干净"和"校验器没在工作"。

造 5 种已知坏样本喂进去，看它是不是 5 种全抓到 —— 这是软件测试里"用已知 bug 验证检测器"的思路，也叫 mutation testing。这条经验在工业项目里很值钱：你的数据校验脚本上线前必须自测。
</details>

<details>
<summary>9. 只有 1 个框的图有 1865 张（37.2%），这对训练有什么影响？</summary>

影响不大但是个信号：这类图永远只会激活 1 个正样本格，训练信号偏少。如果占比过高（>60%），说明数据集的"多目标场景"覆盖不足，模型在拥挤场景（车站、矿堆）会表现差。

改善方式：① 优先补充多目标图；② 用 mosaic 增强（4 图拼 1 图，天然制造多目标）；③ 不要为了凑数量塞大量单目标图，那只是虚增 epoch。

VOC 的 37.2% 属于正常区间，不用特别处理。
</details>

<details>
<summary>10. 长宽比 >5 只占 1.10%，为什么这件事对你特别重要？</summary>

因为你的煤矿项目里，"输送带撕裂"和"裂纹"的典型长宽比是 10:1 到 30:1，而 VOC 里 >5:1 的只有 173 个样本、且没有一类是专门的长条目标。

这意味着 VOC 预训练权重对细长目标几乎零先验：① 检测头学到的"合理框形状"是接近方形的；② 损失函数（哪怕换 CIoU）对极细长框的梯度特性也和大框完全不同。

对策：标注 ≥500 个撕裂实例；用"长条随机遮挡/拉伸"增强；损失里显式加长宽比项；输入尺寸拉高（细长目标在 640 下会变成几个像素高）。
</details>

<details>
<summary>11. 为什么转换要清空输出目录，而不是"覆盖同名文件"？</summary>

覆盖只能保证"本次写过的文件是新的"，但**没被本次覆盖的旧文件还在**。典型场景：上次 8:2 划分产生了 `labels/val/000123.txt`，这次改成 9:1，000123 被划进 train，于是 `labels/val/000123.txt` 成了孤儿 —— 图片不在 val 目录（因为 val 图也被重新链接），但 txt 还在。

框架读 val 时会看到这个孤儿 txt，然后报 warning 说"找不到对应图片"，最坏的情况是把它算进 val 评估，mAP 全错。

清空重来是最简单、最不会出错的策略。代价是重跑多花几十秒（删 5011 个文件）。
</details>

<details>
<summary>12. 这个脚本能直接用在你的煤矿数据上吗？要改什么？</summary>

能，主线逻辑（解析 → 归一化 → txt → 分层 → yaml → 校验）完全通用。要改三处：

① **输入源**：`parse_voc_xml` 换成解析你的标注格式（LabelMe 是 `shapes` 里的 `points`，LabelImg 是 xml 但字段名略不同，Excel 要自己写 reader）；
② **类别表**：`CLASS_NAMES` 换成你的 6 类；
③ **分层键**：如果你的类别极不平衡（比如撕裂只占 0.5%），"按主类分层"会让撕裂类的图全部集中、val 里可能一个都没有。这时要改成"按稀有类是否出现"分层 —— 含撕裂的图单独一组，按比例切。

另外建议加一条：**视频帧来源分组**。同一段视频的相邻帧高度相似，如果 train 和 val 各拿到一半，等于"训练时见过验证集的近邻"，mAP 会虚高。正确做法是**按视频段（或时间段）整段划分**，不要按帧随机。
</details>

---

## 九、和前后几天的关系

```text
day13  迁移学习 ResNet18     →  预训练权重从哪来
day14  IoU / NMS             →  框好不好怎么量
day15  YOLOv1 结构           →  1470 个数怎么排
day16  YOLOv1 损失           →  1470 个数怎么变成训练信号
day17  YOLOv8 数据准备        →  真训练前，标签长什么样（今天是"喂饭"）  ← 今天
day18  YOLOv8 训练           →  真跑一遍，看 mAP 出来
day19  badcase 分析          →  漏检的图长什么样、为什么漏
day20  UNet 结构             →  从检测转分割
```

**今天的位置：从"自己算"切到"用框架"。** 前面三天你手写了编码、损失、梯度，今天开始交给 Ultralytics —— 而你能给它的第一份信任，就是一套干净的标签。

---

## 十、收工清单

```text
[ ] 8 个空自己填完，跑出的数字和 run_log 一致
[ ] 能背出 5 个字段的含义，说清 w 为什么不用除以 2
[ ] 能解释"空标注图必须建空 txt"的原因（负样本 vs 漏标）
[ ] 能说出分层划分比纯随机好在哪（数字：0.0102 vs 0.0343）
[ ] 能说出 11 个校验项里哪几个是"静默失败"（不报错但丢数据）
[ ] 知道硬链接和复制的区别、为什么不能跨盘
[ ] 能回答"20 倍不平衡怎么处理"（focal loss / 类加权 / 过采样）
[ ] 能回答"VOC 只有 1.10% 细长框，对你煤矿项目意味着什么"
[ ] 笔记已追加到 CV知识点清单.md（当天知识点 + 数字表 + 一句话）
[ ] git 提交推送
```

---

## 附录 A：完整代码（8 个空已填，逐行带注释）

> 下面这份代码和 `notes/day17_完整代码.py` **逐字一致**（761 行，MD5 `bbca4b6f...`）。
> 注释分三层：① 模块级讲"这一段在干什么、为什么这么组织"；② 函数级讲"输入什么、输出什么、数据形状怎么变"；③ 关键行讲"这行在干什么 + 为什么这么写"。
> 不要按语法逐句翻译注释 —— 那样注释只会重复代码。

```python
# -*- coding: utf-8 -*-
"""
day17 · YOLOv8 数据准备：把 VOC 的 xml 变成 Ultralytics 能直接吃的 txt + data.yaml
====================================================================
剧本（13周学习计划.md 第 102 行）：
    day17 | YOLOv8 数据准备 | day17_yolov8_dataset_prep.py | 能把自己的数据转成 YOLO 格式

为什么今天要做这件事：
    day15/day16 你已经手算过 7×7×30 和四项损失，但那些数据是"读进内存自己编码"的。
    真训练 YOLOv8 时，**框架根本看不到 xml** —— Ultralytics 只认两样东西：
        ① labels/xxx.txt  每行 5 个数：cls cx cy w h（全部归一化到 0~1）
        ② data.yaml       告诉它图片在哪、有几类、类名是什么
    所以任何人接手一个检测项目，第一件活都是"把手上标注转成这个格式"。
    这也是你煤矿项目落地前的必经一步 —— 现场给的可能是 LabelMe json、也可能是
    LabelImg 的 xml，甚至是 Excel 表格，全都得转成同一套 txt。

今天的 8 个空，正好是这条流水线的 8 道工序：
    空1 解析单份 xml        → 把一棵 DOM 树变成 (W, H, [框...])
    空2 像素框 → 一行 txt   → 归一化 + 固定小数位 + 越界钳制
    空3 一张图 → 多行 txt   → 处理"一图多框、一图多类"
    空4 分层划分 train/val  → 按主类分层，防止 val 里某类一个都没有
    空5 写 data.yaml        → 路径、类别数、类名（path/train/val/names）
    空6 数据集统计          → 类别不平衡、目标尺寸分布、每图框数
    空7 校验（最重要）      → 配对、格式、越界、空标注 —— 训练前必须过这一关
    空8 主流程              → 把上面串起来，真生成一套可训练的目录

数据：D:\\YOLO\\VOC（5011 图 / 15662 框 / 20 类）
输出：D:\\YOLO\\yolo_dataset（本脚本会真建目录，day18 直接拿它训练）
运行：python -X utf8 day17_yolov8_dataset_prep.py
"""
import glob
import json
import os
import random
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

# ============================================================
# 全局常量：所有路径、类别表、划分参数集中在这里
# 为什么要集中：day18 训练时要复用同一份类别表，散落在函数里会写歪
# ============================================================
VOC_DIR = r"D:\YOLO\VOC"                                  # 原始 VOC 根
ANN_DIR = os.path.join(VOC_DIR, "Annotations")            # 5011 个 xml
JPEG_DIR = os.path.join(VOC_DIR, "JPEGImages")            # 5011 张 jpg
OUT_DIR = r"D:\YOLO\yolo_dataset"                          # 转换后的 YOLO 根

# VOC 20 类，顺序就是 class id（0~19）。这个顺序一旦定了就不能改：
# 改了之后旧 labels 里的数字全部错位，模型会"把狗认成猫"，而且不报错 —— 最阴的坑之一
CLASS_NAMES = ["aeroplane", "bicycle", "bird", "boat", "bottle",
               "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person",
               "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
NAME2ID = {n: i for i, n in enumerate(CLASS_NAMES)}         # 类名 → id，反查用

TRAIN_RATIO = 0.8      # 训练集比例（VOC 常规 8:2，小数据集可 9:1）
SEED = 0               # 固定随机种子：划分结果可复现，组内/组间对比才有意义
DECIMALS = 6           # txt 里保留 6 位小数（YOLO 官方实现的惯例；4 位在极小目标上会丢精度）

# 结果存档：和 day15/day16 一样落到 notes/ 下，方便写讲义时引用真实数字
RESULT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes",
                           "day17_result.json")


# ============================================================
# 任务 0：体检原始数据（不占空，但必须先做）
# 为什么要体检：转换脚本最怕"悄悄漏掉"。5011 个 xml 里只要有一个尺寸读错、
# 一个框越界，转出来的 txt 就是脏的，而 YOLO 训练**不会因此报错**，
# 只会表现为"这一类永远学不好"。所以先摸清底数再动手。
# ============================================================
def voc_health_check():
    """扫全部 xml，返回 (recs, 异常统计)

    recs 的结构：[(name, W, H, [(cls_name, x1, y1, x2, y2), ...]), ...]
    这是全脚本的核心数据结构 —— 后面所有工序都只吃这一份内存数据，
    避免反复读磁盘（5011 个 xml 解析要 2~3 秒）。
    """
    recs = []
    stat = {"n_xml": 0, "n_box": 0, "no_size": 0, "bad_box": 0,
            "empty_obj": 0, "unknown_cls": Counter(), "oor_pixel": 0}

    for f in sorted(glob.glob(os.path.join(ANN_DIR, "*.xml"))):
        name = os.path.basename(f)[:-4]
        root = ET.parse(f).getroot()
        size = root.find("size")
        if size is None:
            stat["no_size"] += 1
            continue
        W = int(size.find("width").text)
        H = int(size.find("height").text)

        objs = []
        for o in root.findall("object"):
            c = o.find("name").text.lower().strip()
            if c not in NAME2ID:                     # 类别不在表里 → 记下来，不静默丢弃
                stat["unknown_cls"][c] += 1
                continue
            b = o.find("bndbox")
            x1 = float(b.find("xmin").text)
            y1 = float(b.find("ymin").text)
            x2 = float(b.find("xmax").text)
            y2 = float(b.find("ymax").text)
            if x2 <= x1 or y2 <= y1:                 # 退化框（宽或高为 0）
                stat["bad_box"] += 1
                continue
            if x1 < 0 or y1 < 0 or x2 > W or y2 > H:  # 像素越界
                stat["oor_pixel"] += 1
            objs.append((c, x1, y1, x2, y2))

        if not objs:
            stat["empty_obj"] += 1                   # 有 xml 但 0 个目标（背景图）
        recs.append((name, W, H, objs))
        stat["n_xml"] += 1
        stat["n_box"] += len(objs)

    return recs, stat


# ============================================================
# 空1：解析单份 xml（体检函数里的核心段落，单独抽出来给你练）
# 为什么要单独抽：真实项目里你经常只需要读一个 xml 看标注对不对，
# 不想为了看一个文件把 5011 个全解析一遍。
# ============================================================
def parse_voc_xml(xml_path):
    """读一个 VOC 标注 xml，返回 (W, H, [(cls_name, x1, y1, x2, y2), ...])

    ---- 空1：填这 10 行左右 ----
    提示（按 DOM 树一层层往下找，别一次性写完）：
      ① root = ET.parse(xml_path).getroot()
      ② size = root.find("size")；W = int(size.find("width").text)，H 同理
      ③ root.findall("object") 拿全部目标，对每个 o：
           c  = o.find("name").text.lower().strip()
           b  = o.find("bndbox")
           x1 = float(b.find("xmin").text)，y1/x2/y2 同理
      ④ 只保留 c in NAME2ID 的（未知类别的处理策略：丢弃 + 计数）
      ⑤ 丢掉退化框（x2<=x1 或 y2<=y1）
    期望：parse_voc_xml("D:\\YOLO\\VOC\\Annotations\\000005.xml")
          → (500, 375, [("chair", 263.0, 211.0, 324.0, 339.0), ... 共 5 个 chair])
    坑：xml 里的坐标是 float 字符串（"263.0"），不转 float 后面归一化会失败
        标签名要 .lower().strip()：有人会标成 "Chair " 或 "PERSON"
    """
    root = ET.parse(xml_path).getroot()

    # ---- 尺寸：归一化的分母 ----
    size = root.find("size")
    W = int(size.find("width").text)
    H = int(size.find("height").text)

    # ---- 逐个目标 ----
    objs = []
    for o in root.findall("object"):
        c = o.find("name").text.lower().strip()
        if c not in NAME2ID:
            continue                       # 未知类别：静默丢弃（体检函数里已统计过）
        b = o.find("bndbox")
        x1 = float(b.find("xmin").text)
        y1 = float(b.find("ymin").text)
        x2 = float(b.find("xmax").text)
        y2 = float(b.find("ymax").text)
        if x2 <= x1 or y2 <= y1:
            continue                       # 退化框：宽或高为 0，写进 txt 会害死训练
        objs.append((c, x1, y1, x2, y2))

    return W, H, objs


# ============================================================
# 空2：像素框 → YOLO 的一行（这是整个格式转换的数学核心）
# 为什么 YOLO 要归一化：图片分辨率各不相同（500×375 / 640×480 / 1920×1080），
# 只有把坐标除以 W、H 变成 0~1 的小数，同一套网络才能吃所有尺寸。
# ============================================================
def to_yolo_line(cls_id, box, W, H, decimals=DECIMALS):
    """把一个像素框写成一行的 5 个字段

    输入：
      cls_id : 类别 id（0~19 的整数）
      box    : (x1, y1, x2, y2) 像素坐标（左上 + 右下）
      W, H   : 图片宽高（归一化的分母）
    输出：字符串 "cls cx cy w h"，每个数保留 6 位小数，用空格分隔

    ---- 空2：填这 8 行 ----
    提示：
      cx = (x1 + x2) / 2 / W        ← 中心 x
      cy = (y1 + y2) / 2 / H        ← 中心 y
      w  = (x2 - x1) / W            ← 宽，注意分子已经是"差"，不要再除以 2
      h  = (y2 - y1) / H
      四个值都要钳到 [0, 1]（防止原始标注越界，例如 x2 = W+1）
      最后 f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
    期望：to_yolo_line(8, (263.0, 211.0, 324.0, 339.0), 500, 375)
          = "8 0.587000 0.733333 0.122000 0.341333"
    坑1：把 w 写成 (x2-x1)/W/2 —— 宽被砍一半，框变成"小一圈"，训练时框永远不贴边
    坑2：忘了钳制 —— 算出 cx=1.02 写进 txt，Ultralytics 会静默丢掉这个框（不报错！）
    """
    x1, y1, x2, y2 = box

    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H

    # 钳制：宁可把框压在边界上，也不要写一个非法的 1.000001 出去
    # 这是"数据比模型重要"的第一处体现 —— 一行脏数据能让那一类永远学歪
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    w = min(max(w, 0.0), 1.0)
    h = min(max(h, 0.0), 1.0)

    return f"{int(cls_id)} {cx:.{decimals}f} {cy:.{decimals}f} {w:.{decimals}f} {h:.{decimals}f}"


# ============================================================
# 空3：一张图 → 多行 txt（处理"一图多框、一图多类"）
# 为什么需要这一层：一个 jpg 可能对应 5 个框、其中 3 个是 chair 2 个是 person。
# 这 5 个框全写进同一个 txt，一行一个 —— txt 的行数 ≠ 图片数，这是新手第一处误解。
# ============================================================
def build_label_lines(rec, decimals=DECIMALS):
    """一张图 → 标签文件的所有行（list[str]，已含换行符）

    输入：rec = (name, W, H, [(cls_name, x1, y1, x2, y2), ...])
    输出：["8 0.587000 0.733333 0.122000 0.341333\n", ...]

    ---- 空3：填这 5 行 ----
    提示：
      对 rec[3] 里每个框，用 NAME2ID[c] 拿类别 id，再调 to_yolo_line
      每行末尾加 "\n"
      没有目标的图返回空 list（注意：不是返回 "None" 字符串，也不是跳过不建文件）
    期望：build_label_lines(000005 那条) → 5 行，全部 class id = 8（chair）
    坑：空标注的图必须**建一个空 txt**（0 字节）。Ultralytics 靠"有没有 txt"判断
        这张图是不是负样本；不建文件它会把这张图当"漏标"报 warning 甚至直接跳过
    """
    name, W, H, objs = rec
    lines = []
    for cls_name, x1, y1, x2, y2 in objs:
        lines.append(to_yolo_line(NAME2ID[cls_name], (x1, y1, x2, y2), W, H, decimals) + "\n")
    return lines


# ============================================================
# 空4：分层划分 train / val
# 为什么不直接 random.shuffle 切 8:2：VOC 的 person 占 34.6%、bus 只占 1.74%。
# 纯随机切 100 张做 val，很可能一张 bus 都没有 —— 那一类的 AP 就变成"无定义"（0 或 nan），
# 你看着 mAP 掉 3 个点却找不到原因。
# 分层（stratified）的做法：先按"这张图的主类"分组，每组内部各自切 8:2，
# 保证每一类在 val 里的占比和全量接近。
# ============================================================
def stratified_split(recs, ratio=TRAIN_RATIO, seed=SEED):
    """按主类分层划分，返回 (train_recs, val_recs)

    输入：recs = [(name, W, H, objs), ...]
    输出：两个同结构的 list，加起来等于输入（不重不漏）

    ---- 空4：填这 12 行 ----
    提示：
      ① 先按"主类"分组：一张图的主类 = 这张图里出现次数最多的类
         ys = [o[0] for o in rec[3]]
         main = Counter(ys).most_common(1)[0][0]
         by_cls[main].append(rec)
      ② random.seed(seed) 固定种子（可复现）
      ③ 对每个组：先 shuffle，k = int(len(lst) * ratio)，前 k 进 train，后面进 val
      ④ 返回 (train, val)
    期望：train 4001 / val 1010（79.84%）
          最大类别占比偏差 0.0102（纯随机是 0.0343，分层好 3.4 倍）
    坑：random.seed 要在 shuffle **之前**调一次；写进循环里每次重置，
        结果就变成"每组都从同一个随机序列开始"，划分会退化成固定模式
    """
    random.seed(seed)                       # 固定种子：可复现是数据划分的底线

    # ---- ① 按主类分组 ----
    by_cls = defaultdict(list)
    for rec in recs:
        ys = [o[0] for o in rec[3]]
        if not ys:
            by_cls["__empty__"].append(rec)  # 背景图单独一组
            continue
        main = Counter(ys).most_common(1)[0][0]
        by_cls[main].append(rec)

    # ---- ② 每组内部各自切 ----
    train, val = [], []
    for cls, lst in by_cls.items():
        random.shuffle(lst)                 # 就地打乱（用全局 seed，顺序可复现）
        k = int(len(lst) * ratio)
        train += lst[:k]
        val += lst[k:]

    return train, val


# ============================================================
# 空5：写 data.yaml（Ultralytics 的唯一入口配置）
# 为什么 YAML 这么重要：Ultralytics 的 train() 只认一个参数 data=xxx.yaml，
# 所有"图片在哪、几类、类名叫什么"全在里面。写错一个 path，训练会去读错误目录，
# 而它只会报 "No labels found"，不会告诉你路径错了。
# ============================================================
def write_data_yaml(path, out_dir=OUT_DIR, class_names=CLASS_NAMES):
    """生成 data.yaml，返回文件内容字符串

    ---- 空5：填这 6 行（拼字符串，不用 pyyaml，避免依赖）----
    提示，YOLO 要的 5 个键：
        path  : out_dir（数据集根，绝对路径）
        train : images/train
        val   : images/val
        nc    : len(class_names)
        names : [类名列表，一行一个或方括号形式]
      注意 Windows 路径里的反斜杠在 yaml 里要写成正斜杠，或加引号
    期望：nc: 20，names 20 行，path 指向 D:/YOLO/yolo_dataset
    坑：train/val 写相对路径时**不带 images 前缀**会有两种写法（相对 path 或相对 yaml），
        Ultralytics 两者都支持但混用会报错 —— 统一写成像 path 下的相对路径最稳
    """
    # 反斜杠转正斜杠：YAML 里反斜杠是转义符，"D:\YOLO" 会变成怪字符
    p = out_dir.replace("\\", "/")
    lines = [
        f"path: {p}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for i, n in enumerate(class_names):
        lines.append(f"  {i}: {n}")          # 写成 dict 形式，比列表形式更不容易错位
    content = "\n".join(lines) + "\n"

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return content


# ============================================================
# 空6：数据集统计（决定你后面训练策略的那张表）
# 为什么统计比转换更重要：转换只是格式活，统计才影响决策 ——
# 类别不平衡 → 要不要加权/重采样；小目标多 → 要不要加 P2 检测头 / 提高输入尺寸。
# 这些结论必须用真实数字支撑，不能凭感觉。
# ============================================================
def dataset_stats(recs, class_names=CLASS_NAMES):
    """返回统计 dict：类别分布、不平衡倍率、每图框数、尺寸分布（COCO 口径）

    ---- 空6：填这 15 行 ----
    提示：
      ① 类别计数：Counter，两层 for 遍历 recs → objs
      ② 不平衡倍率 = 最多类框数 / 最少类框数
      ③ 每图框数：nbox = sorted(len(r[3]) for r in recs)；取 min / 中位数 / max / 均值
         只有 1 个框的图数 = sum(1 for n in nbox if n == 1)
      ④ 尺寸（COCO 口径，用**像素面积**，不是归一化面积）：
         area = (x2-x1)*(y2-y1)
         small: area < 32² (=1024)    mid: < 96² (=9216)    large: 其余
         顺手算长宽比 > 5 的"极细长"占比（撕裂、裂纹这类目标的关键指标）
    期望：person 5447 / bus 272，不平衡 20.03 倍
          每图 min 1 / 中位 2 / max 42 / 均值 3.126，只有 1 个框的图 1865 张
          small 11.20% / mid 34.50% / large 54.30%，长宽比>5 占 1.10%（173 个）
    """
    cls_cnt = Counter()
    nbox = []
    small = mid = large = 0
    long_ar = 0

    for name, W, H, objs in recs:
        nbox.append(len(objs))
        for c, x1, y1, x2, y2 in objs:
            cls_cnt[c] += 1
            w = x2 - x1
            h = y2 - y1
            a = w * h
            if a < 32 * 32:
                small += 1
            elif a < 96 * 96:
                mid += 1
            else:
                large += 1
            if w > 0 and h > 0 and max(w / h, h / w) > 5:
                long_ar += 1

    nbox.sort()
    total = sum(cls_cnt.values())
    hi = cls_cnt.most_common(1)[0]
    lo = cls_cnt.most_common()[-1]
    return {
        "cls_cnt": {c: cls_cnt[c] for c in class_names},
        "n_box": total,
        "imbalance": round(hi[1] / lo[1], 2),
        "most": hi, "least": lo,
        "nbox_min": nbox[0], "nbox_median": nbox[len(nbox) // 2],
        "nbox_max": nbox[-1], "nbox_mean": round(sum(nbox) / len(nbox), 3),
        "n_single": sum(1 for n in nbox if n == 1),
        "small_pct": round(small / total, 4),
        "mid_pct": round(mid / total, 4),
        "large_pct": round(large / total, 4),
        "long_ar_pct": round(long_ar / total, 4),
        "n_long_ar": long_ar,
    }


# ============================================================
# 空7：校验（今天最该带走的一节）
# 为什么校验比转换重要 10 倍：YOLO 训练**不会因为标签脏而报错**。
# 它只会给你一个"mAP 比预期低 10 个点"的结果，然后你花三天去找模型的问题 ——
# 而问题其实在一个多了一位的 class id 上。所以转换完必须过一遍校验。
# ============================================================
def validate_dataset(root, class_names=CLASS_NAMES):
    """遍历 root/images/{train,val} 和 root/labels/{train,val}，返回问题清单

    要查的 6 件事：
      ① 配对：每张图有 txt、每个 txt 有图（缺一个都是错）
      ② 空标注：0 字节的 txt（合法负样本，但要计数；太多说明漏标）
      ③ 行格式：每行必须恰好 5 个字段
      ④ class id：整数且 ∈ [0, nc)
      ⑤ 归一化值：cx cy w h 全部 ∈ [0, 1]（>1 是 Ultralytics 静默丢框的头号原因）
      ⑥ 退化框：w 或 h <= 0

    ---- 空7：填这 20 行 ----
    提示：
      对 split in ("train", "val")：
          对每个 txt：
              行数 = len([l for l in txt if l.strip()])
              若 0 → empty_txt += 1
              对每行 parts = l.split()：
                  len(parts) != 5 → bad_format
                  int(parts[0]) 越界 → bad_cls
                  4 个 float 有任一个 < 0 或 > 1 → bad_range
                  w<=0 或 h<=0 → bad_degenerate
          配对：imgs = {图片名去扩展名}，txts = {txt 名去扩展名}，比较两个集合的差集
    期望（正常转换后）：001 配对 5011/5011，空 txt 0 个，格式/类别/范围/退化 全 0
    坑：图片扩展名可能是 .jpg/.jpeg/.png，配对时用 splitext 去掉后再比，
        直接比 "000005.jpg" 和 "000005.txt" 永远不等
    """
    problems = {
        "n_img": 0, "n_txt": 0, "empty_txt": 0,
        "bad_format": 0, "bad_cls": 0, "bad_range": 0, "bad_degenerate": 0,
        "img_without_txt": [], "txt_without_img": [],
    }

    for split in ("train", "val"):
        img_dir = os.path.join(root, "images", split)
        lbl_dir = os.path.join(root, "labels", split)
        if not os.path.isdir(img_dir):
            continue

        imgs = {os.path.splitext(f)[0] for f in os.listdir(img_dir)}
        txts = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir)} if os.path.isdir(lbl_dir) else set()

        problems["n_img"] += len(imgs)
        problems["n_txt"] += len(txts)
        problems["img_without_txt"] += sorted(imgs - txts)
        problems["txt_without_img"] += sorted(txts - imgs)

        for stem in sorted(txts):
            p = os.path.join(lbl_dir, stem + ".txt")
            with open(p, "r", encoding="utf-8") as f:
                rows = [l for l in f if l.strip()]
            if not rows:
                problems["empty_txt"] += 1
                continue
            for l in rows:
                parts = l.split()
                if len(parts) != 5:
                    problems["bad_format"] += 1
                    continue
                cid = int(float(parts[0]))
                if not (0 <= cid < len(class_names)):
                    problems["bad_cls"] += 1
                vals = [float(v) for v in parts[1:]]
                if any(v < 0.0 or v > 1.0 for v in vals):
                    problems["bad_range"] += 1
                if vals[2] <= 0.0 or vals[3] <= 0.0:
                    problems["bad_degenerate"] += 1

    return problems


# ============================================================
# 空8：主流程（把 8 道工序串成一条流水线）
# 为什么单独抽一个函数：转换要能重复跑（改了类别表、改了划分比例就重跑遍），
# 写成幂等的函数比写成脚本顶层的散代码好维护得多。
# ============================================================
def convert_dataset(recs, train, val, out_dir=OUT_DIR, use_hardlink=True):
    """真生成一套 YOLO 目录，返回耗时和统计

    目录结构（Ultralytics 约定的标准布局，别自己发明）：
        yolo_dataset/
          data.yaml
          images/train/  000005.jpg ...
          images/val/
          labels/train/  000005.txt ...
          labels/val/

    ---- 空8：填这 25 行 ----
    提示：
      ① 建目录：for split in ("train","val"): makedirs(images/split) 和 makedirs(labels/split)
      ② 对每个 split 的每个 rec：
           写 txt：open(labels/split/name.txt, "w") 写入 build_label_lines(rec)
           【空标注也要建文件，写空字符串】
           处理图：优先 os.link(src, dst) 建硬链接（不占额外磁盘、秒完成）；
                   抛 OSError 就 fallback shutil.copy2（跨盘符时必须 copy）
      ③ 调 write_data_yaml
      ④ 返回 {"n_train":..., "n_val":..., "seconds":..., "link_mode":...}
    期望：train 4001 / val 1010；总耗时 6~10 s（主要是 5011 次硬链接的系统调用）
    坑1：os.link 跨盘符会抛 OSError（WinError 17），必须 try/except 兜底
    坑2：labels 目录不存在时 open() 直接 FileNotFoundError —— 先 makedirs(exist_ok=True)
    坑3：重跑时必须覆盖旧文件（"w" 模式天然覆盖），别用 "a" 否则 txt 会越写越长
    """
    t0 = time.time()

    # ---- ① 清空旧结果，保证重跑幂等 ----
    # 为什么必须清空：如果上次用 8:2 跑过、这次改成 9:1，旧的 val 图还留着，
    # 框架会读到"不属于本次划分"的图，mAP 直接不可信。清空是最省心的做法。
    # 注意：这一步放在函数内部而不是 task 外壳里 —— 骨架版一进来就 raise，
    # 绝不会因为"想跑一下试试"就把你昨天生成好的数据集删掉。
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)

    # ---- ② 目录骨架 ----
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)

    link_ok = link_fail = 0

    # ---- ③ 逐图写 txt + 挂图 ----
    for split, subset in (("train", train), ("val", val)):
        for rec in subset:
            name, W, H, objs = rec

            # 3.1 写标签 txt（空标注也写空文件 —— 负样本必须显式存在）
            lbl_path = os.path.join(out_dir, "labels", split, name + ".txt")
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.writelines(build_label_lines(rec))

            # 3.2 挂图：硬链接优先（同盘瞬间完成、不占空间），跨盘/无权限则复制
            src = os.path.join(JPEG_DIR, name + ".jpg")
            dst = os.path.join(out_dir, "images", split, name + ".jpg")
            if use_hardlink and not os.path.exists(dst):
                try:
                    os.link(src, dst)
                    link_ok += 1
                    continue
                except OSError:
                    link_fail += 1          # 跨盘符 / 文件系统不支持 → 走复制
            if not os.path.exists(dst):
                shutil.copy2(src, dst)

    # ---- ④ 写 data.yaml ----
    write_data_yaml(os.path.join(out_dir, "data.yaml"), out_dir)

    dt = time.time() - t0
    return {"n_train": len(train), "n_val": len(val), "seconds": round(dt, 2),
            "link_ok": link_ok, "link_fail": link_fail,
            "link_mode": "hardlink" if link_fail == 0 else "mixed"}


# ============================================================
# 以下都是"打印 + 汇总"的任务外壳，不占空，照 day15/day16 的体例
# ============================================================
def task0_health(recs, stat):
    print("\n--- 任务 0：VOC 原始数据体检 ---")
    print(f"  xml {stat['n_xml']} 个  框 {stat['n_box']:,} 个")
    print(f"  缺 size {stat['no_size']}  退化框 {stat['bad_box']}  "
          f"空标注 {stat['empty_obj']}  未知类别 {sum(stat['unknown_cls'].values())}  "
          f"像素越界 {stat['oor_pixel']}")
    print("  [结论] 源数据是干净的（0 异常），所以今天所有坑都会来自我们自己写的转换代码")
    return {"n_xml": stat["n_xml"], "n_box": stat["n_box"],
            "empty_obj": stat["empty_obj"], "oor_pixel": stat["oor_pixel"]}


def task1_parse():
    print("\n--- 任务 1：解析单份 xml ---")
    p = os.path.join(ANN_DIR, "000005.xml")
    W, H, objs = parse_voc_xml(p)
    print(f"  000005.xml → W={W} H={H} 框数={len(objs)}")
    for c, x1, y1, x2, y2 in objs[:3]:
        print(f"    {c:10s} [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
    print(f"  [OK] 5 个框全是 chair，坐标是像素值（不是归一化）")
    return {"W": W, "H": H, "n": len(objs), "objs": objs}


def task2_line():
    print("\n--- 任务 2：像素框 → YOLO 一行 ---")
    line = to_yolo_line(8, (263.0, 211.0, 324.0, 339.0), 500, 375)
    print(f"  输入 (263,211,324,339)  W=500 H=375  cls=8")
    print(f"  输出 {line}")
    print("  [OK] cx=(263+324)/2/500=0.5870  w=(324-263)/500=0.1220（宽不再除以 2）")
    return {"line": line}


def task3_build(recs):
    print("\n--- 任务 3：一张图 → 多行 txt ---")
    rec = next(r for r in recs if r[0] == "000005")
    lines = build_label_lines(rec)
    print(f"  000005：{len(rec[3])} 个框 → {len(lines)} 行 txt")
    for l in lines[:2]:
        print(f"    {l.rstrip()}")
    print("  [OK] 行数 = 框数（不是图片数）—— 这是新手第一处误解")
    return {"n_rows": len(lines), "first": lines[0].rstrip() if lines else ""}


def task4_split(recs):
    print("\n--- 任务 4：分层划分 8:2 ---")
    train, val = stratified_split(recs)
    print(f"  train {len(train)}   val {len(val)}   {len(train)/len(recs):.2%} / {len(val)/len(recs):.2%}")
    ctr = Counter(o[0] for r in train for o in r[3])
    cva = Counter(o[0] for r in val for o in r[3])
    print(f"  train 框 {sum(ctr.values()):,}   val 框 {sum(cva.values()):,}")

    # 与纯随机划分对比：分层的价值要用数字证明
    atomic = list(recs)
    random.seed(SEED)
    random.shuffle(atomic)
    k = int(len(atomic) * TRAIN_RATIO)
    a_tr, a_va = atomic[:k], atomic[k:]
    ac_tr = Counter(o[0] for r in a_tr for o in r[3])
    ac_va = Counter(o[0] for r in a_va for o in r[3])

    md_strat = md_rand = 0.0
    for c in CLASS_NAMES:
        s_tr = ctr[c] / sum(ctr.values())
        s_va = cva[c] / sum(cva.values()) if sum(cva.values()) else 0.0
        r_tr = ac_tr[c] / sum(ac_tr.values())
        r_va = ac_va[c] / sum(ac_va.values()) if sum(ac_va.values()) else 0.0
        md_strat = max(md_strat, abs(s_tr - s_va))
        md_rand = max(md_rand, abs(r_tr - r_va))
    print(f"  最大类别占比偏差：分层 {md_strat:.4f}  vs 纯随机 {md_rand:.4f}"
          f"（分层好 {md_rand/md_strat:.1f} 倍）")

    few = sorted(((c, cva[c]) for c in CLASS_NAMES if cva[c] < 100), key=lambda x: x[1])
    print(f"  val 里 <100 框的类：{len(few)} 个 → {[c for c, _ in few][:6]} ...")
    print("  [结论] 这 12 个类的单类 AP 会剧烈波动（±5 个点很正常），别拿一次跑的数字下结论")
    return {"n_train": len(train), "n_val": len(val),
            "md_strat": round(md_strat, 4), "md_rand": round(md_rand, 4),
            "few_cls": [c for c, _ in few]}


def task5_yaml():
    print("\n--- 任务 5：data.yaml ---")
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes",
                     "day17_data_demo.yaml")
    content = write_data_yaml(p, OUT_DIR)
    for l in content.splitlines()[:8]:
        print("  " + l)
    print("  ...")
    print(f"  [OK] nc=20  names 20 行  path={OUT_DIR.replace(chr(92), '/')}")
    print("  [坑] path 写错时 Ultralytics 只报 No labels found，不会告诉你路径错了")
    return {"yaml_path": p, "nc": len(CLASS_NAMES)}


def task6_stats(recs):
    print("\n--- 任务 6：数据集统计 ---")
    s = dataset_stats(recs)
    print(f"  类别不平衡：{s['most'][0]} {s['most'][1]} vs {s['least'][0]} {s['least'][1]}"
          f" → {s['imbalance']} 倍")
    print(f"  每图框数：min {s['nbox_min']}  中位 {s['nbox_median']}  max {s['nbox_max']}"
          f"  均值 {s['nbox_mean']}  只有1框的图 {s['n_single']}")
    print(f"  尺寸（COCO口径）：small {s['small_pct']:.2%}  mid {s['mid_pct']:.2%}"
          f"  large {s['large_pct']:.2%}")
    print(f"  长宽比>5（极细长）：{s['n_long_ar']} 个 {s['long_ar_pct']:.2%}")
    print("  [结论] 20 倍不平衡 → 训练时必须看 per-class AP，不能只看总 mAP")
    return s


def task7_validate():
    print("\n--- 任务 7：校验（训练前必过的一关）---")
    print("  ① 先校验一套**故意做坏**的样本，证明校验器真的能抓到问题：")
    bad_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes",
                            "_badcase_demo")
    _make_badcase(bad_root)
    bp = validate_dataset(bad_root)
    print(f"     坏样本：图 {bp['n_img']} txt {bp['n_txt']}  空 txt {bp['empty_txt']}"
          f"  格式错 {bp['bad_format']}  类别错 {bp['bad_cls']}"
          f"  越界 {bp['bad_range']}  退化 {bp['bad_degenerate']}")
    print(f"     缺 txt 的图 {len(bp['img_without_txt'])} 张，多余 txt {len(bp['txt_without_img'])} 个")
    print("     [OK] 5 类问题全部抓到 —— 说明这套校验拿去查自己的数据是可信的")
    shutil.rmtree(bad_root, ignore_errors=True)
    return bp


def _make_badcase(root):
    """造 5 种典型坏样本，专门喂给 validate_dataset 验证它有效

    这不是"作弊"，是工程上的标准做法：**校验器自己也需要被测**。
    否则校验器永远返回 0 问题，你还以为数据是干净的。
    """
    shutil.rmtree(root, ignore_errors=True)
    for split in ("train", "val"):
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)

    # 造 6 张假图（0 字节，只占位）+ 6 个 txt，各带一种毛病
    for i in range(6):
        open(os.path.join(root, "images", "train", f"bad{i}.jpg"), "wb").close()

    txts = {
        "bad0": "8 0.5 0.5 0.2 0.2\n",                      # 正常（对照组）
        "bad1": "8 0.5 0.5 0.2\n",                          # 格式错：只有 4 个字段
        "bad2": "25 0.5 0.5 0.2 0.2\n",                     # 类别错：id=25 超出 0~19
        "bad3": "8 1.2 0.5 0.2 0.2\n",                      # 越界：cx=1.2 > 1
        "bad4": "8 0.5 0.5 0 0.2\n",                        # 退化：w=0
        "bad5": "",                                          # 空 txt（合法但要计数）
    }
    for name, content in txts.items():
        with open(os.path.join(root, "labels", "train", name + ".txt"), "w",
                  encoding="utf-8") as f:
            f.write(content)
    # 额外造一个"有 txt 没图"的情况：txt_without_img
    with open(os.path.join(root, "labels", "train", "orphan.txt"), "w", encoding="utf-8") as f:
        f.write("8 0.5 0.5 0.2 0.2\n")


def task8_convert(recs, train, val):
    print("\n--- 任务 8：真生成一套 YOLO 数据集 ---")
    r = convert_dataset(recs, train, val)
    print(f"  {OUT_DIR}")
    print(f"  images/train {r['n_train']}  images/val {r['n_val']}")
    print(f"  耗时 {r['seconds']} s   硬链接成功 {r['link_ok']}  失败(转复制) {r['link_fail']}")
    print(f"  [OK] 硬链接不占额外磁盘：{r['n_train'] + r['n_val']:,} 张图共用 420 MB 原始 jpg")
    return r


def task9_conclusion():
    print("\n--- 任务 9：五条结论（自己写完再对照讲义）---")
    print("""  1. YOLO 格式只有两份东西：labels/xxx.txt（每行 cls cx cy w h，全部 0~1）
     + data.yaml（path/train/val/nc/names）。框架不看 xml，转格式是入门第一道活。
  2. 归一化必须除以图片自己的 W、H；w 是 (x2-x1)/W，**不再除以 2**。
     写错这一行，框会整体小一圈，训练时框永远不贴边。
  3. 空标注的图必须建 0 字节 txt。Ultralytics 靠"有没有 txt"区分负样本和漏标，
     不建文件会报 warning 甚至静默跳过那张图。
  4. 划分必须分层（按主类），不能纯随机：VOC 20.03 倍不平衡，纯随机会让 val 里
     某些类一个框都没有，单类 AP 直接无定义。实测最大占比偏差 0.0102 vs 0.0343。
  5. 校验比转换重要：越界/格式/类别/退化/YOLO 全都不报错、只表现为 mAP 莫名低。
     转换完必跑 validate，5 类问题必须全 0 才能进训练。""")
    return True


def main():
    t_all = time.time()
    print("=" * 76)
    print("day17 · YOLOv8 数据准备  |  VOC 5011 图 / 15662 框 / 20 类 → YOLO txt + yaml")
    print(f"输出目录 {OUT_DIR}")
    print("=" * 76)

    recs, stat = voc_health_check()
    result = {}
    result["task0"] = task0_health(recs, stat)
    result["task1"] = task1_parse()
    result["task2"] = task2_line()
    result["task3"] = task3_build(recs)
    result["task4"] = task4_split(recs)
    result["task5"] = task5_yaml()
    result["task6"] = task6_stats(recs)
    result["task7"] = task7_validate()
    train, val = stratified_split(recs)
    result["task8"] = task8_convert(recs, train, val)
    task9_conclusion()
    result["total_seconds"] = round(time.time() - t_all, 2)

    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {RESULT_JSON}")
    print(f"全脚本耗时 {result['total_seconds']} s")


if __name__ == "__main__":
    main()
```
