# day14 详细讲义 · IoU / NMS

> 剧本第 91 行：「day14 | IoU / NMS | `day14_iou_nms.py` | 手算 IoU，手写 NMS」
> 剧本第 95 行（第 4 周的坎）：「day14 的 IoU / NMS 是检测岗面试必问，**要能手写，不能只理解**。」
> 数据：`D:\YOLO\VOC`（含 cat/dog 框的 764 张图 / 927 个框）　｜　纯 Python，不用 torch　｜　全脚本 4.4 秒
> 备课实测：`notes/day14_prep_result.json`、`notes/day14_iou_curves.png`、`notes/day14_nms_ap.png`

---

## 一、一句话结论

**IoU 是检测器打分用的"裁判尺"（交集 ÷ 并集），NMS 是把同一个目标的一堆重复框按分数砍到只剩一个的"去重员"——两个都是十行以内的纯逻辑，面试要你能在纸上默写。**

---

## 二、五条结论（能背出来才算过）

```text
① IoU = 交集面积 / (A面积 + B面积 − 交集面积) ∈ [0,1]。
   交集左上=(max x1, max y1)、右下=(min x2, min y2)，宽高要用 max(0, ·) 截断；
   手算基准：完全重合 1.0｜对角错开一半 25/175=0.1429｜小框(2×2)在大框(10×10)里 0.04｜不相交 0.0。

② NMS 六行骨架：按分降序 → 取最高分收进 keep → 与它 IoU > 阈值的全砍 → 循环到空。
   合成样例（0-1=0.81，0-2=0.64，1-2=0.79）：阈值 0.9→[0,1,2,3]｜0.7→[0,2,3]｜0.5→[0,3]｜0.3→[0,3]。

③ 必须按类别分开做 NMS：001825.xml 里 cat 框 [1,39,403,300] 整个被 dog 框 [1,3,500,372] 包住，
   IoU = 0.5698；类无关 NMS @0.5 会把低分的 cat 当重复框砍掉（只剩 [1]），按类 NMS 两个都留 [0,1]。

④ NMS 阈值默认 0.5；压到 0.3 会误杀同图的多实例：927 个 GT 上 AP 0.9978→0.9838，TP 925→912。
   放高到 0.7 则几乎不砍（AP 1.0000），但真检测器这时会漏出一堆重复框。

⑤ TP 判定靠 IoU 阈值（≥ 阈值才算检对），AP 是 PR 曲线包络的面积；
   匹配 IoU 从 0.5 抬到 0.7，同一批预测的 AP 从 0.9978 掉到 0.8716 —— 要求变严，得分塌方。
```

---

## 三、IoU：一条公式，两个必踩的坑

### 3.1 公式长什么样

两个框都是 xyxy 格式：`[x1, y1, x2, y2]`（左上角 x/y，右下角 x/y）。两个框的**交集仍然是一个矩形**，它的边界由两个框"各取一半"决定：

```text
交集左上 x = max(A.x1, B.x1)      交集左上 y = max(A.y1, B.y1)
交集右下 x = min(A.x2, B.x2)      交集右下 y = min(A.y2, B.y2)

iw = max(0, 交集右下 x − 交集左上 x)
ih = max(0, 交集右下 y − 交集左上 y)
交集面积 inter = iw × ih

IoU = inter / (A面积 + B面积 − inter)
```

**为什么分母要减 inter**：并集 = A 盖住的面积 + B 盖住的面积，中间那块重叠区被数了两次，所以要减掉一次。

**一句话记**：`IoU = 两个框"重合的部分"占"合起来盖住的部分"的比例`。0 = 完全不挨着，1 = 一模一样。

![两个框与交集：max 定左上、min 定右下](../notes/day14_iou_two_box.png)

### 3.2 手算校准表（代码要跑出来的 6 个数）

| 样例 | 框 A | 框 B | 交集 | 并集 | IoU |
|---|---|---|---|---|---|
| 完全重合 | [0,0,10,10] | [0,0,10,10] | 100 | 100 | **1.0000** |
| 对角错开一半 | [0,0,10,10] | [5,5,15,15] | 5×5=25 | 100+100−25=175 | **0.1429** |
| 不相交 | [0,0,10,10] | [20,20,30,30] | 0 | 200 | **0.0000** |
| 小框在大框里 | [1,1,3,3] | [0,0,10,10] | 2×2=4 | 100 | **0.0400** |
| 只贴一条边 | [0,0,10,10] | [10,0,20,10] | 0（宽为 0 的线） | 200 | **0.0000** |
| 同心缩到 60% | [0,0,10,10] | [2,2,8,8] | 6×6=36 | 100 | **0.3600** |

> 小框完全在大框里，IoU 也只有 0.04 —— 因为 IoU 的分母是"并集"而不是"小框"。这点要记牢：IoU 惩罚"面积差"非常狠（下面 3.4 有曲线）。

### 3.3 两个必踩的坑

**坑 1：忘了 `max(0, ·)` 截断，不相交的框会被算成 IoU = 1.0。**
拿"不相交"那组试：`ix2 − ix1 = 10 − 20 = −10`，`iy2 − iy1` 也是 −10，不截断的话 `inter = (−10) × (−10) = 100`，然后 `IoU = 100 / (100 + 100 − 100) = 1.0` —— 两个离了 10 像素的框，被判成"完全重合"。这是手写 IoU 最常见的一行 bug。

**坑 2：忘了防除零。** `union = A + B − inter`，如果两个框都是零面积（或完全退化的 `[10,10,10,10]`），`union = 0`，`inter / union` 直接 `ZeroDivisionError`。所以写法是 `if union <= 0: return 0.0`。

**还有个口径问题（不算坑，但要知道）**：VOC 的原始坐标是 1 起始、**含端点**的像素下标，严格算面积应该是 `(x2−x1+1)(y2−y1+1)`；工程界（包括 torchvision）普遍按连续坐标 `(x2−x1)(y2−y1)` 算，差 1 像素量级。**只要全脚本口径一致就行**，这里统一用连续坐标。

### 3.4 矩阵版：为什么要多写一个 `iou_matrix`

NMS 里"当前最高分框"要**一次性**跟剩下的 K 个框比。单个 `box_iou` 是 O(1) 一次调用，矩阵版 `iou_matrix(boxes_a[N,4], boxes_b[M,4]) → [N, M]` 能把 N×M 对一次算完。本脚本先用双层循环把语义写清楚：

```text
iou_matrix([[0,0,10,10]], [[0,0,10,10], [5,5,15,15], [20,20,30,30]])
→ 形状 [1][3] = [[1.0, 0.1429, 0.0]]
```

PyTorch 里就是几行广播：`inter = (tl.minimum).clamp(0) * ...`，N×1×4 和 1×M×4 一减就出 `[N, M]`。**知道输出形状是 `[N, M]` 比写得快重要**。

### 3.5 IoU 对"位置差"和"面积差"谁更敏感

取一个 200×200 的方框 `[100,100,300,300]`：

| 平移 dx（整体右移） | 0 | 10 | 20 | 40 | 60 | 100 |
|---|---|---|---|---|---|---|
| IoU | 1.0000 | 0.9048 | 0.8182 | 0.6667 | 0.5385 | 0.3333 |

| 缩放 s（同心缩到 s 倍） | 1.0 | 0.9 | 0.8 | 0.5 |
|---|---|---|---|---|
| IoU | 1.0000 | 0.8100 | 0.6400 | 0.2500 |

- **平移**是线性掉：`dx/200 = 20%` 边长时 IoU 还有 0.667；`dx = 100`（移了半个框）才掉到 0.333。
- **缩放**是平方掉：边长缩到 0.8 倍 → `0.8² = 0.64`；缩到一半 → `0.25`。
- 所以同一个"20% 的偏差"，缩放比平移掉得多（0.64 vs 0.667）——**面积是平方关系**。缩放 s 的 IoU 其实等于 `s²`（因为同心小框整个在大框里，交集=小框，并集=大框）。

### 3.6 真实 VOC 框长什么样

| 项目 | 数值 |
|---|---|
| 含 cat/dog 框的图 | **764** 张 |
| 框总数 | **927**（cat 389 / dog 538） |
| 同图多目标 | 128 张 |
| 猫狗同图 | **10** 张 |
| 同图不同 GT 框的 IoU（前 30 张多目标图，54 对） | min 0.0000 / median **0.0351** / max 0.5698 |
| 猫狗同图 IoU**前 3** | 0.5698（001825） / 0.0744（006026） / 0.0702（009763） |

**解读**：
- 正常两个不同实例之间 IoU 中位只有 0.035 —— 几乎不重叠。这就是 NMS 能成立的前提：**同类的两个真目标 IoU 通常很低，高 IoU 的多半是重复检测**。
- 但那 10 张猫狗同图里，**001825.xml 的猫被狗整个包住（IoU 0.5698）** —— 这就是任务 4 的反例，下面第五节细讲。

![IoU 手算样例 / 敏感性 / 真实 VOC 框分布](../notes/day14_iou_curves.png)

---

## 四、NMS：六行骨架

### 4.1 它在解决什么问题

检测器对每个"疑似目标"都会输出一个框 + 一个分数，而且**同一个目标旁边常常挤着一堆高分框**（比如一只猫出 5 个框：0.93、0.91、0.88、0.71……）。如果全留着，一只猫被数成 5 只 → 精度崩。

NMS（Non-Maximum Suppression，非极大值抑制）的思路：**只信分数最高的那个，把跟它重叠太狠的邻居全砍掉**。

### 4.2 算法（背这段）

```text
输入：N 个框 boxes、N 个分数 scores、阈值 iou_thresh
1. idx = 按分数从高到低排好的下标列表
2. keep = []
3. while idx 非空:
       i = idx[0]                  # 当前剩下的分数最高者
       keep.append(i)
       if len(idx) == 1: break
       算 boxes[i] 与 idx[1:] 里每个框的 IoU
       idx = 只留下 IoU <= iou_thresh 的那些下标（> 阈值的全扔掉）
4. return keep
```

**两个不变量**（面试问"为什么这样是对的"就答这个）：
- `keep` 里任意两个框的 IoU 都 ≤ 阈值（后收进来的框，跟前面每个保留框比过，都过了阈值检查）；
- 每个被砍掉的框，都跟某个保留框的 IoU > 阈值（它是某个保留框的"重复"）。

**复杂度 O(N²)**：最坏每个框都要跟剩下的所有框比一遍。

### 4.3 合成样例（看清阈值怎么改变结果）

```text
boxes  = [[0,0,10,10], [1,1,10,10], [2,2,10,10], [50,50,60,60]]
scores = [0.9, 0.8, 0.7, 0.6]
两两 IoU：0-1 = 0.81（[1,1,10,10] 在 [0,0,10,10] 里，并集=100）
         0-2 = 0.64（[2,2,10,10] 面积 64，整个在小框里 → 64/100）
         1-2 = 0.79（小框 64 在大框 81 里 → 64/81）
         跟 3 全是 0
```

| 阈值 | 过程 | 保留 |
|---|---|---|
| 0.9 | 0-1=0.81 < 0.9 不砍；1-2=0.79 < 0.9 不砍 | **[0, 1, 2, 3]** |
| 0.7 | 0 砍掉 1（0.81 > 0.7）；0-2=0.64 ≤ 0.7 留 | **[0, 2, 3]** |
| 0.5 | 0 砍掉 1（0.81）和 2（0.64） | **[0, 3]** |
| 0.3 | 同 0.5（没得更砍了） | **[0, 3]** |

**结论**：阈值越低砍得越狠（留得越少），阈值越高越容易留下一堆重复框。**注意比较时是"≤ 阈值留下"**，正好等于阈值不算重复。

---

## 五、为什么必须"按类别"做 NMS

### 5.1 一个真实的反例：001825.xml

```text
dog 框 = [1, 3, 500, 372]      # 大框，几乎盖满整张 500×375 的图
cat 框 = [1, 39, 403, 300]     # 猫整个蹲在狗的框里
IoU(cat, dog) = 104922 / 184131 = 0.5698
```

假设检测器给出 `cat 0.80 / dog 0.90`（大框置信度更高）：

| 做法 | 结果 |
|---|---|
| 类无关 NMS @0.5（混在一个队列里） | 先留 dog（0.90），cat 的 IoU 0.5698 > 0.5 → **把 cat 当重复框砍掉** → 只剩 `[1]` |
| 按类 NMS @0.5（cat 一队、dog 一队） | cat 队只有自己、dog 队只有自己 → **`[0, 1]` 两个都留** |

**错在"把不同类别的框放在一起比 IoU"**：IoU 只能说明"两个框长得像"，不能说明"它们是同一个物体"。猫蹲在狗前面、人抱着猫、人骑着自行车 —— 现实里到处都是这种"不同类别的框高度重叠"。

![001825.jpg：猫整个蹲在狗框里，IoU 0.5698](../notes/day14_001825_catdog.png)

### 5.2 按类 NMS 怎么写

```text
keep = []
for c in set(labels):                                   # 逐个类别（set 去重；遍历顺序不定，末尾 sorted 兜住）
    idx_c = [i for i, l in enumerate(labels) if l == c]  # 该类的"全局下标"，如 [0, 2, 3]
    sub_keep = nms([boxes[i] for i in idx_c],            # 把该类那几个框"拎出来"组子列表
                   [scores[i] for i in idx_c], thresh)   # 对子列表做单类 NMS
    keep += [idx_c[k] for k in sub_keep]                 # 子集下标 → 全局下标（这步不能省）
return sorted(keep)                                     # 排序后与 boxes 顺序对齐
```

**关键就是"两次下标映射"**：全局下标 → 该类下标 → 做 NMS → 映射回全局下标。漏了映射回来，返回的就成了"该类的第几个框"，不是原 boxes 的下标——不报错，但结果全错。

> **坑（Windows 上必踩）**：不能写 `boxes[idx_c]`。`boxes` 是 Python list，用 list 当下标会直接
> `TypeError: list indices must be integers or slices, not list`。`boxes[idx_c]` 那种花式索引只有
> NumPy / PyTorch 的 ndarray / tensor 支持，纯 list 必须用列表推导 `[boxes[i] for i in idx_c]`。

实测在模拟预测上：类无关 NMS @0.5 的 TP 是 924，按类是 925 —— 只差 1 个（就是 001825 那对）。模拟里 GT 抖得小、只有 10 张同框图，所以差异被压小；真实检测器的框更松、猫狗同框更常见，差异会放大。

---

## 六、从 NMS 到 AP：检测器好不好怎么量

### 6.1 贪心匹配（决定每个框算 TP 还是 FP）

NMS 之后的预测框，按分数从高到低逐个去认领 GT（PASCAL VOC 口径）：

```text
matched = set()                      # 已经认领过的 GT，记 (图号, 第几个GT)
for p in 预测框(按分数降序):
    在 p 所在图、同类别、还没被认领的 GT 里，找 IoU 最大的那个（best_i, best_v）
    if best_v >= iou_thr:  → TP，matched.add((p.图, best_i))
    else:                   → FP（没框住任何 GT，或者那个 GT 已被别人认领 = 重复检测）
```

**两条容易忽略的规则**：
- **一个 GT 只能被认领一次**：第二个来抢同一 GT 的框算 FP（这就是 NMS 之后还可能有 FP 的原因）。
- **不同类别互不认领**：cat 的框只能匹配 cat 的 GT。

### 6.2 PR 曲线和 AP（全点插值，VOC 2010 以后）

```text
逐点：precision = TP/(TP+FP)，recall = TP/GT总数
包络：mpre 从右往左取后缀最大值（保证单调不增：recall 高的地方 precision 只算最大能达到的）
AP  = Σ (recall[i+1] − recall[i]) × precision[i+1]   # 首尾补 (0,0) 和 (1,0)
```

**一句话**：AP 就是"PR 曲线下的面积"，面积越大说明"在保持高精度的同时能召回更多 GT"。

### 6.3 实测：NMS 阈值怎么影响 AP

模拟方式：每个 GT 造一个"抖动预测"（边缘随机偏 6%，分数 0.90~0.99），再撒 300 个随机位置的假框（分数 0.25~0.70）→ 共 **1227 个预测**，对应 **927 个 GT**。

| NMS 阈值（类内） | 保留 | TP | FP | AP@0.5 |
|---|---|---|---|---|
| 0.3 | 1209 | 912 | 297 | **0.9838** |
| 0.4 | 1216 | 919 | 297 | 0.9914 |
| 0.5 | 1224 | 925 | 299 | **0.9978** |
| 0.6 | 1225 | 926 | 299 | 0.9989 |
| 0.7 | 1226 | 927 | 299 | 1.0000 |

**0.3 那一行掉在哪**：阈值太狠，同一张图里**两只猫（或两只狗）各自的抖动预测框**互相 IoU 也 > 0.3，被当成重复框砍掉了一个 → TP 925→912，recall 0.9978→0.9838。
**0.7 那行为什么满分**：模拟预测只跟自己那个 GT 抖 6%，同实例的重复预测之间根本凑不出 IoU > 0.7 的；真检测器不一样，同实例的候选框 IoU 常到 0.8~0.9，阈值 0.7 就会漏出成堆重复框。

| 对照 | 保留 | TP | AP |
|---|---|---|---|
| 类无关 NMS @0.5 | 1223 | 924 | 0.9968（少 1 个 TP = 001825 的 cat） |
| 按类 NMS @0.5 | 1224 | 925 | **0.9978** |

| 匹配 IoU 阈值（NMS=0.5） | 0.3 | 0.5 | 0.7 |
|---|---|---|---|
| AP | 0.9978 | 0.9978 | **0.8716** |

**0.7 掉到 0.8716**：抖 6% 的预测框，跟 GT 的 IoU 大多在 0.6~0.9 之间；要求 IoU ≥ 0.7 才认 TP，一批"框得不够紧"的预测全被判成 FP → 精度召回双降。

> 提醒：这是**模拟数据**，AP 0.99 只说明"流程写对了"，不代表真检测器有 0.99。真检测器的 AP 是练出来的，不是算出来的。

![NMS 合成样例 / NMS 阈值-AP / IoU 阈值-AP](../notes/day14_nms_ap.png)

---

## 七、三个坑

| # | 坑 | 现象 | 正确做法 |
|---|---|---|---|
| 1 | 交集宽高不 `max(0, ·)` 截断 | 两个不相交的框算出 IoU 1.0 | `iw = max(0, ix2 - ix1)`，并防 `union <= 0` |
| 2 | 把不同类别混进同一次 NMS | 猫蹲在狗框里被当重复框砍掉（001825，IoU 0.5698） | 按 `labels` 分组做 NMS，再把下标映射回全局 |
| 3 | 把"NMS 阈值"和"匹配 IoU 阈值"当成一回事 | 以为 NMS 用 0.5 所以匹配也是 0.5 | 两者是**两个独立参数**：NMS 阈值管"砍重复框"，匹配 IoU 阈值管"算不算检对"；都取 0.5 只是行业默认巧合 |

---

## 八、面试话术（三问三答）

**Q1：IoU 怎么算？手写一下。**
A：交集左上取 `max(x1)`、右下取 `min(x2)`，宽高 `max(0, ·)` 截断，`inter = iw*ih`；`IoU = inter / (areaA + areaB − inter)`，union ≤ 0 返回 0。要注意两个坑：不截断会把不相交算成 1.0；不防零除会报错。

**Q2：NMS 怎么实现？有什么问题、怎么改进？**
A：按分数降序排，取最高分收进 keep，与它 IoU > 阈值的其它框全删，循环到空，O(N²)。
问题与改进：① 同一目标的两个真实例重叠时会被误删（如人群、羊群）/ 被遮挡的小目标被大框吃掉 —— Soft-NMS（不直接删，按 IoU 降分 `s *= e^(−IoU²/σ)`）、IoU-aware 等；② 类别混在一个队列会误杀 —— 必须按类 NMS；③ 阈值固定不灵活（0.3 太狠、0.7 留重复）；④ 速度：Fast/Matrix NMS 用矩阵并行算 IoU；⑤ 端到端替代：YOLOv8 的 NMS-free 分支 / DETR 的二分图匹配预测。

**Q3：AP / mAP 怎么算？IoU 阈值 0.5 和 0.5:0.95 什么意思？**
A：预测按分数降序贪心匹配 GT（同图同类、IoU ≥ 阈值、一个 GT 只能配一次）→ TP/FP 序列 → PR 曲线 → 全点插值包络面积 = AP；各类 AP 求平均 = mAP。
AP@0.5 是匹配阈值取 0.5；COCO 的 AP@[0.5:0.95] 是把阈值 0.5、0.55、…、0.95 各算一遍再平均，更严格。

---

## 九、思考题（先自己答，再展开看参考答案）

**Q1：两个框 `[0,0,10,10]` 和 `[5,5,15,15]` 的 IoU 是多少？说出分子分母。**
<details>
<summary>参考答案</summary>

交集 = [5,5,10,10] → 5×5 = 25；A、B 面积都是 100；并集 = 100+100−25 = 175；IoU = 25/175 = **0.1429**。
</details>

**Q2：小框 [1,1,3,3] 完全在大框 [0,0,10,10] 里面，IoU 为什么不是 1？**
<details>
<summary>参考答案</summary>

IoU 的分母是并集（= 大框 100），不是小框；交集 4 → 4/100 = 0.04。IoU 同时惩罚位置差和面积差，框太小会被大框"稀释"。
</details>

**Q3：不写 `max(0, ix2 - ix1)` 会发生什么？举个例子。**
<details>
<summary>参考答案</summary>

不相交时 `ix2 - ix1` 为负，负负得正算出假的交集面积。`[0,0,10,10]` 对 `[20,20,30,30]`：`iw = −10, ih = −10 → inter = 100 → IoU = 100/(100+100−100) = 1.0`，完全不相交被判成完全重合。
</details>

**Q4：NMS 的输入是 (boxes, scores)，输出是什么？keep 里的框有什么性质？**
<details>
<summary>参考答案</summary>

输出是保留框的下标列表。性质：keep 中任意两个框 IoU ≤ 阈值；每个被砍掉的框与某个保留框 IoU > 阈值；保留框按分数降序（因为是按分数顺序遍历的）。
</details>

**Q5：合成样例里为什么阈值 0.5 和 0.3 的结果一样（都是 [0,3]）？**
<details>
<summary>参考答案</summary>

因为 0 号框跟 1 号、2 号框的 IoU 分别是 0.81 和 0.64，都大于 0.5，已经全砍了；后面只剩 2 跟 3 之间 IoU=0，再降阈值也没有可砍的了。
</details>

**Q6：为什么 NMS 要按类别做？用今天的真实数据举例子。**
<details>
<summary>参考答案</summary>

因为不同类别的框可以天然高度重叠。001825.xml 里 cat 框 [1,39,403,300] 被 dog 框 [1,3,500,372] 包住，IoU = 0.5698；若 dog 分更高（0.90）、cat（0.80），类无关 NMS @0.5 会把 cat 当重复框砍掉（只剩 dog），按类 NMS 保留两个。
</details>

**Q7：IoU 对平移和缩放哪个更敏感？为什么？**
<details>
<summary>参考答案</summary>

缩放。同是 20% 的偏离：平移 dx=40（200 的 20%）IoU=0.6667；同心缩到 0.8 倍 IoU=0.64（即 0.8²）。因为同心缩放时 IoU = s²，面积是平方关系；平移则是线性下降。
</details>

**Q8：NMS 阈值 0.3 的时候 AP 为什么从 0.9978 掉到 0.9838？**
<details>
<summary>参考答案</summary>

阈值太狠，同一张图里两只同类的 GT 各有自己的预测框，它们互相 IoU > 0.3 被当成重复框删掉了一个 → TP 925→912，recall 跟着掉 → AP 掉。
</details>

**Q9：匹配 IoU 阈值从 0.5 抬到 0.7，AP 为什么从 0.9978 掉到 0.8716？**
<details>
<summary>参考答案</summary>

匹配阈值是"算不算检对"的门槛。模拟预测框有约 6% 的抖动，很多跟 GT 的 IoU 在 0.6~0.7 之间；门槛抬到 0.7，这批框全被判成 FP → 精度、召回一起掉 → AP 大幅下滑。IoU 阈值越严格，能拿到的 AP 越低。
</details>

**Q10：NMS 阈值和匹配 IoU 阈值是同一个参数吗？**
<details>
<summary>参考答案</summary>

不是。NMS 阈值控制"预测框之间"的删留（去重），匹配 IoU 阈值控制"预测框与 GT"的判定（算 TP 还是 FP）。两者都常用 0.5，但互相独立，可以分别调。
</details>

**Q11：Soft-NMS 和 NMS 差在哪？为什么它能救"两只羊挤在一起"？**
<details>
<summary>参考答案</summary>

NMS 是" IoU 超阈值就删"，Soft-NMS 是" IoU 超阈值就降分"，按 `s *= exp(−IoU²/σ)` 衰减，最后再用一个更低的分数阈值收尾。两只羊的框 IoU 高时，NMS 直接删掉低的那个（漏检）；Soft-NMS 只是把它的分数压低，若它确实是另一只羊、没有更高的框顶替，降分后仍能留下。
</details>

---

## 附录：完整代码（逐段注释，可直接跑）

> 下面是 `stage3_pytorch/day14_iou_nms.py` 的完整填好版（9 个空全部补全），原样可跑，4.4 秒跑完。
> 每个任务对应上文的一节；空 N 的注释保留了「提示 + 期望」，方便对照着改成你自己的写法。

```python
# -*- coding: utf-8 -*-
"""
day14 · IoU / NMS：检测器的「裁判」和「去重员」

剧本原话：「IoU / NMS | day14_iou_nms.py | 手算 IoU，手写 NMS」
第 4 周的坎：「day14 的 IoU / NMS 是检测岗面试必问，要能手写，不能只理解。」

任务顺序：
  任务 1  手算 IoU（4 组校准样例）+ 单个版 / 矩阵版两套实现
  任务 2  real VOC 框上的 IoU：同图多框、猫狗同框、平移/缩放敏感性
  任务 3  手写 NMS（单类，合成样例验证 4 个阈值）
  任务 4  按类 NMS vs 类无关 NMS（用 001825.xml 这对猫狗框做反例）
  任务 5  模拟检测结果 → 贪心匹配 → PR / AP，扫 NMS 阈值与 IoU 阈值
  任务 6  写五条结论

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     本脚本纯 Python（不用 torch），因为面试要你手写的就是这段纯逻辑。
     全脚本约 5 秒（大头是解析 5011 个 VOC xml，约 3.3 秒，day9 量过）。
"""
import glob
import json
import os
import random
import xml.etree.ElementTree as ET

VOC_ROOT = r"D:\YOLO\VOC"
HERE = os.path.dirname(os.path.abspath(__file__))      # stage3_pytorch
OUT_DIR = os.path.join(HERE, "..", "notes")

CLASS_TO_IDX = {"cat": 0, "dog": 1}
IDX_TO_CLASS = {0: "cat", 1: "dog"}


# ============================================================
# 数据：读 VOC 里的 cat / dog 框（直接沿用 day9 的 parse_voc_xml）
# ============================================================
def parse_voc_xml(xml_path):
    """解析一个 VOC xml → (文件名, (W, H), boxes, labels)。

    boxes: list of [x1, y1, x2, y2]（整数，VOC 原生的 xyxy 左上-右下，已钳到图像内）
    labels: list of int（cat→0, dog→1），只保留这两个类；其它类（person 等）直接丢掉
    """
    root = ET.parse(xml_path).getroot()
    fname = root.find("filename").text
    size = root.find("size")
    W = int(size.find("width").text)
    H = int(size.find("height").text)

    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name not in CLASS_TO_IDX:        # 5011 个 xml 里大部分不是猫狗，跳过
            continue
        b = obj.find("bndbox")
        x1 = max(0, int(float(b.find("xmin").text)))
        y1 = max(0, int(float(b.find("ymin").text)))
        x2 = min(W, int(float(b.find("xmax").text)))
        y2 = min(H, int(float(b.find("ymax").text)))
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASS_TO_IDX[name])
    return fname, (W, H), boxes, labels


def load_boxes():
    """遍历全部 xml，只留下至少有一个 cat/dog 框的图。

    返回 list[dict]，每项：
      {"xml": "000019.xml", "W": 500, "H": 375,
       "boxes": [[x1,y1,x2,y2], ...], "labels": [0, 1, ...]}
    """
    ann = []
    for p in sorted(glob.glob(os.path.join(VOC_ROOT, "Annotations", "*.xml"))):
        fname, (W, H), boxes, labels = parse_voc_xml(p)
        if boxes:                            # 没猫狗框的图不要
            ann.append({"xml": os.path.basename(p), "W": W, "H": H,
                        "boxes": boxes, "labels": labels})
    return ann


# ============================================================
# 任务 1：手算 IoU + 两套实现
# ============================================================
def box_iou(b1, b2):
    """两个框的 IoU。b1 / b2 都是 [x1, y1, x2, y2] → 返回一个 float ∈ [0, 1]。

    公式：IoU = 交集面积 / (A面积 + B面积 − 交集面积)
    为什么减交集：并集 = 两个矩形盖住的总面积，交叠那块被数了两次，要减掉一次。

    注意：这里按"连续坐标"算面积 = (x2−x1)·(y2−y1)。
         VOC 的原始坐标是 1 起始的"像素下标"（含端点，实际面积要 +1），
         两种口径差 1 px 量级，工程上大家默认都按连续坐标算 —— 只要前后一致即可。
    """
    # 空1：填 box_iou 的函数体
    #   提示：① 交集矩形的左上 = (max(x1), max(y1))，右下 = (min(x2), min(y2))
    #        ② iw = max(0, ix2 − ix1)，ih = max(0, iy2 − iy1) —— 不相交时 iw/ih 会被截成 0
    #        ③ inter = iw * ih
    #        ④ area_a = (b1[2]−b1[0]) * (b1[3]−b1[1])，area_b 同理
    #        ⑤ union = area_a + area_b − inter；union ≤ 0 就别除，直接 return 0.0
    #   期望：box_iou([0,0,10,10], [0,0,10,10]) = 1.0
    #        box_iou([0,0,10,10], [5,5,15,15]) = 0.1429（交集 5×5=25，并集 100+100−25=175）
    #        box_iou([0,0,10,10], [20,20,30,30]) = 0.0
    # ---- 空1：算出两个框的公共矩形（交集） ----
    # 交集左边界：两个框各有一个左边界，要同时"在 A 里"和"在 B 里"，
    #             只能从更靠右的那个开始 → max
    ix1 = max(b1[0], b2[0])
    # 交集上边界：y 轴向下，取更靠下（数值更大）的那个 → max
    iy1 = max(b1[1], b2[1])
    # 交集右边界：不能超出任何一方，只能到更靠左（数值更小）的那个 → min
    ix2 = min(b1[2], b2[2])
    # 交集下边界：同理，取更靠上（数值更小）的那个 → min
    iy2 = min(b1[3], b2[3])

    # 宽/高：右下 − 左上。不相交时这个差是负数（表示"中间有缝"），
    # 面积不能为负，所以用 max(0, ·) 截断 —— 不做这步会让负×负变正，
    # 把"完全不相交"算成 IoU=1.0（本任务最经典的 bug）
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih                       # 交集面积

    # 两个框各自的面积（同样是"右下 − 左上"）
    area_a = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area_b = (b2[2] - b2[0]) * (b2[3] - b2[1])

    # 并集 = A + B − 交集（重叠部分被数了两次，减掉一次）
    union = area_a + area_b - inter
    if union <= 0:                        # 防零除：两个退化框（零面积）时并集可能为 0
        return 0.0
    return inter / union


def iou_matrix(boxes_a, boxes_b):
    """矩阵版 IoU：boxes_a 是 list[N][4]，boxes_b 是 list[M][4] → 返回 list[N][M]。

    为什么要有矩阵版：NMS 里"当前分数最高的框"要一次性跟剩下 K 个框比，
    循环调 box_iou 是 O(K) 次纯 Python 函数调用；矩阵版（numpy/torch）一次广播就算完。
    这里先用双层循环写清楚语义，知道"输出形状是 [N, M]"比写得快重要。
    """
    # 空2：填 iou_matrix：双层循环 + 复用 box_iou
    #   提示：out = [[0.0] * len(boxes_b) for _ in range(len(boxes_a))]
    #        然后 for i, a in enumerate(boxes_a): for j, b in enumerate(boxes_b): out[i][j] = box_iou(a, b)
    #   期望：iou_matrix([[0,0,10,10]], [[0,0,10,10], [5,5,15,15]]) 形状 [1][2] = [[1.0, 0.1429]]
    # ---- 空2：把 N×M 对全部比一遍 ----
    # 外层 list 的长度 = A 的个数（= 行数），内层长度 = B 的个数（= 列数）
    # 所以返回的东西形状是 [N][M]：out[i][j] 就是 a[i] 对 b[j] 的 IoU
    out = [[0.0] * len(boxes_b) for _ in range(len(boxes_a))]
    for i, a in enumerate(boxes_a):        # i 走行
        for j, b in enumerate(boxes_b):    # j 走列
            out[i][j] = box_iou(a, b)      # 复用单框版，别重复写公式
    return out


def task1():
    print("\n--- 任务 1: 手算 IoU + 两套实现 ---")
    # 6 组"手算校准"样例：答案心里有数，代码只是核对你有没有理解交集/并集
    cases = [
        ("完全重合",     [0, 0, 10, 10], [0, 0, 10, 10], 1.0),
        ("对角错开一半", [0, 0, 10, 10], [5, 5, 15, 15], 0.1429),   # 25 / 175
        ("不相交",       [0, 0, 10, 10], [20, 20, 30, 30], 0.0),
        ("小框在大框里", [1, 1, 3, 3],   [0, 0, 10, 10], 0.04),     # 4 / 100
        ("只贴一条边",   [0, 0, 10, 10], [10, 0, 20, 10], 0.0),     # 交集是宽 0 的线 → 面积 0
        ("同心缩到 60%", [0, 0, 10, 10], [2, 2, 8, 8],   0.36),     # 36 / 100
    ]
    for name, b1, b2, want in cases:
        got = box_iou(b1, b2)
        flag = "OK " if abs(got - want) < 1e-3 else "BAD"
        print(f"  [{flag}] {name:<12} IoU = {got:.4f}   期望 {want}")
    # 期望：6 个 OK

    M = iou_matrix([[0, 0, 10, 10]],
                   [[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]])
    print(f"  iou_matrix 1×3 -> {len(M)}×{len(M[0])}: {[round(v, 4) for v in M[0]]}")
    # 期望：iou_matrix 1×3 -> 1×3: [1.0, 0.1429, 0.0]


# ============================================================
# 任务 2：真实 VOC 框上的 IoU
# ============================================================
def task2(ann):
    print("\n--- 任务 2: 真实 VOC 框上的 IoU ---")
    n_box = sum(len(a["boxes"]) for a in ann)
    n_cat = sum(l == 0 for a in ann for l in a["labels"])
    n_dog = sum(l == 1 for a in ann for l in a["labels"])
    multi = [a for a in ann if len(a["boxes"]) > 1]
    both = [a for a in ann if len(set(a["labels"])) > 1]
    print(f"  图 {len(ann)} | 框 {n_box}（cat {n_cat} / dog {n_dog}）| "
          f"多目标图 {len(multi)} | 猫狗同图 {len(both)}")

    # 同一张图里两个 GT 框的 IoU：正常实例之间基本不重叠
    same = []
    for a in multi[:30]:
        bs = a["boxes"]
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                same.append(box_iou(bs[i], bs[j]))
    print(f"  同图不同 GT 框 IoU（前 30 张多目标图，{len(same)} 对）："
          f"min {min(same):.4f} / median {sorted(same)[len(same)//2]:.4f} / max {max(same):.4f}")

    # 猫狗同图：一只猫整个蹲在狗的框里 → IoU 能到 0.57，这就是任务 4 的伏笔
    cd = []
    for a in both:
        for i in range(len(a["boxes"])):
            for j in range(i + 1, len(a["boxes"])):
                if a["labels"][i] != a["labels"][j]:
                    cd.append((box_iou(a["boxes"][i], a["boxes"][j]), a["xml"]))
    cd.sort(reverse=True)
    print("  猫狗同图 IoU 前 3：",
          [(round(v, 4), x) for v, x in cd[:3]])

    # 空3：IoU 对"平移"和"缩放"的敏感性 —— 用 200×200 的方框 base = [100,100,300,300]
    #   提示：平移 dx：框整体右移 dx → box_iou(base, [100+dx, 100, 300+dx, 300])，dx 取 0,10,20,40,60,100
    #        缩放 s ：框以中心 (200,200) 为中心缩到 s 倍 →
    #                 [200−100s, 200−100s, 200+100s, 200+100s]，s 取 1.0,0.9,0.8,0.5
    #        结果各存成 dict（键 dx / s，值 round(..., 4)）再 print
    #   期望：dx → 1.0 / 0.9048 / 0.8182 / 0.6667 / 0.5385 / 0.3333
    #        s  → 1.0 / 0.81 / 0.64 / 0.25
    #   记结论：dx=40（平移 20% 边长）IoU 还有 0.667；边长缩到 0.8 倍 IoU 就只剩 0.64。
    #            —— IoU 对"面积差"比对"位置差"更敏感，因为面积是平方关系。
    # ---- 空3：让框"挪一挪"和"缩一缩"，看 IoU 怎么掉 ----
    base = [100, 100, 300, 300]  # 200×200 的参照框
    # 平移：x 方向整体右移 dx，宽高不变（y 不动）→ 只有位置偏，面积一样
    shift = {dx: round(box_iou(base, [100 + dx, 100, 300 + dx, 300]), 4)
             for dx in (0, 10, 20, 40, 60, 100)}
    # 缩放：以中心 (200,200) 为心，边长变成原来的 s 倍
    # 左上 = 中心 − 半边长 = 200 − 100s；右下 = 中心 + 半边长 = 200 + 100s
    # 因为同心小框整个落在大框里，交集 = 小框、并集 = 大框 → IoU 恒等于 s²
    scale = {s: round(box_iou(base, [200 - 100 * s, 200 - 100 * s,
                                     200 + 100 * s, 200 + 100 * s]), 4)
             for s in (1.0, 0.9, 0.8, 0.5)}
    print("  平移 dx:", shift)
    print("  缩放 s :", scale)


# ============================================================
# 任务 3：手写 NMS（单类）
# ============================================================
def nms(boxes, scores, iou_thresh):
    """单类 NMS：输入 N 个框和 N 个分数 → 返回保留下来的下标 list（按分数从高到低）。

    算法（就这 6 行，面试要能默写）：
      1. 按分数从高到低排 idx
      2. 取当前最高分的 i，收进 keep
      3. 剩下的框里，和 i 的 IoU > 阈值的全扔掉（它们被认为是 i 的重复检测）
      4. 重复 2~3 直到没有框
    """
    # 空4：实现 nms
    #   提示：idx = sorted(range(len(scores)), key=lambda i: -scores[i])
    #        keep = []
    #        while idx:
    #            i = idx[0]; keep.append(i)
    #            if len(idx) == 1: break
    #            ious = iou_matrix([boxes[i]], [boxes[j] for j in idx[1:]])[0]
    #            idx = [j for j, v in zip(idx[1:], ious) if v <= iou_thresh]
    #        return keep
    #   注意：是 "v <= thresh 留下"（阈值上取 ≤），不是 < 也不是 >
    #   期望：见 task3 的合成样例（0.9 → [0,1,2,3]；0.7 → [0,2,3]；0.5 → [0,3]；0.3 → [0,3]）
    # ---- 空4：NMS 六行骨架 ----
    # 第 1 步：把"下标"按分数从高到低排好（排下标而不是排分数，
    #           是因为后面要用 boxes[i] 取框，必须保住"顺序 + 身份"的对应）
    idx = sorted(range(len(scores)), key=lambda i: -scores[i])

    keep = []
    while idx:                              # 只要还有候选框就继续
        i = idx[0]                          # 当前队列里分数最高的那个 → 本轮"擂主"
        keep.append(i)                      # 擂主直接保留，不参加检查
        if len(idx) == 1:                   # 只剩它自己了，没得砍
            break
        # 第 3 步：擂主 vs 剩下的每一个，形状 [1][K]，取 [0] 拉平成长度 K 的列表
        # 注意 boxes[j] 必须按 idx[1:] 的原顺序取，才能和下面的 zip 对齐
        ious = iou_matrix([boxes[i]], [boxes[j] for j in idx[1:]])[0]
        # 只留下"IoU ≤ 阈值"的（> 阈值的都是擂主的重复框，扔掉）
        idx = [j for j, v in zip(idx[1:], ious) if v <= iou_thresh]
    return keep


def task3():
    print("\n--- 任务 3: 手写 NMS（合成样例）---")
    # 三个套在一起的框 + 一个远处的框；分数 0.9 / 0.8 / 0.7 / 0.6
    # 两两 IoU：0-1 = 0.81，0-2 = 0.64，1-2 = 0.79，跟 3 都是 0
    boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [2, 2, 10, 10], [50, 50, 60, 60]]
    scores = [0.9, 0.8, 0.7, 0.6]
    print("  两两 IoU：0-1 0.81 | 0-2 0.64 | 1-2 0.79 | 与 3 全 0")
    # 空5：对 4 个阈值各跑一次 nms，打印保留的下标
    #   提示：for t in (0.9, 0.7, 0.5, 0.3): print(t, nms(boxes, scores, t))
    #   期望：0.9 → [0, 1, 2, 3]（0.81 < 0.9，谁都不砍）
    #        0.7 → [0, 2, 3]   （0 砍掉 1；0-2 的 0.64 ≤ 0.7 留下）
    #        0.5 → [0, 3]      （0 砍掉 1、2；两个都 > 0.5）
    #        0.3 → [0, 3]      （跟 0.5 一样 —— 阈值再低也没得砍了）
    #   一句话：阈值越低，砍得越狠；阈值越高，越容易留下一堆重复框。
    # 空5：对 4 个阈值各跑一次（这四行已给好，看清"阈值越低砍得越狠"）
    for t in (0.9, 0.7, 0.5, 0.3):
        print(f"  thresh={t}: keep={nms(boxes, scores, t)}")


# ============================================================
# 任务 4：按类 NMS vs 类无关 NMS
# ============================================================
def nms_per_class(boxes, scores, labels, iou_thresh):
    """按类别分开做 NMS：返回保留下来的下标 list（升序，方便对照 boxes）。

    为什么：一只猫蹲在狗前面，两个框 IoU 有 0.57；如果混在一起排队，
    低分的那个物种会被高分的那个直接当"重复框"砍掉 —— 这是真实的误杀。
    检测器的约定是：每个类别各自 NMS（同类的重复框才砍）。
    """
    # 空6：实现 nms_per_class
    #   提示：keep = []
    #        对每个出现的类别 c：把"该类的下标"聚成 idx_c
    #            sub_keep = nms([boxes[i] for i in idx_c], [scores[i] for i in idx_c], iou_thresh)
    #            keep += [idx_c[k] for k in sub_keep]
    #        return sorted(keep)
    #   期望：对 001825 那对框（cat 0.80 / dog 0.90），thresh=0.5 时
    #        类无关 NMS 只剩 [1]（dog）；按类 NMS 两个都留 [0, 1]
    # ---- 空6：按类别分堆，每堆各跑一次 NMS ----
    keep = []
    for c in set(labels):                  # set 去重 → 只遍历"出现过的类别"
        # 第一次映射：全局下标 → 该类下标。例：labels=[0,1,0,0] 时 c=0 → [0,2,3]
        idx_c = [i for i, l in enumerate(labels) if l == c]
        # 把该类那几个框"拎出来"组成子列表，对子列表做单类 NMS
        # 注意：不能写 boxes[idx_c]（纯 list 不支持花式索引，会 TypeError）
        sub_keep = nms([boxes[i] for i in idx_c],
                       [scores[i] for i in idx_c], iou_thresh)
        # 第二次映射：子列表里的第 k 个 → 全局 idx_c[k]。这步省了就会把别的类的框留下
        keep += [idx_c[k] for k in sub_keep]
    return sorted(keep)                    # 排序后与 boxes 顺序对齐，方便对照


def task4(ann):
    print("\n--- 任务 4: 按类 NMS vs 类无关 NMS ---")
    # 拿 really 的 001825.xml：dog 框 [1,3,500,372] 把 cat 框 [1,39,403,300] 整个包住
    rec = next(a for a in ann if a["xml"] == "001825.xml")
    boxes = rec["boxes"]                       # [[1,39,403,300], [1,3,500,372]]
    labels = rec["labels"]                     # [0, 1]
    scores = [0.80, 0.90]                      # 假设 dog 分更高（大框、置信度高）
    print(f"  001825.xml 框: {boxes} labels: {[IDX_TO_CLASS[l] for l in labels]} "
          f"IoU = {box_iou(boxes[0], boxes[1]):.4f}")
    print("  类无关 NMS @0.5:", nms(boxes, scores, 0.5))
    print("  按类 NMS   @0.5:", nms_per_class(boxes, scores, labels, 0.5))
    # 期望：类无关 [1]（cat 被当重复框砍了）| 按类 [0, 1]（两个都留）
    # 记结论：NMS 永远按类别分组做，不能把不同类混在一个队列里。


# ============================================================
# 任务 5：模拟检测结果 → 贪心匹配 → PR / AP
# ============================================================
def simulate_predictions(ann, seed=42):
    """造一批"假检测结果"（因为没有真检测器）。

    每个 GT 框造一个"抖动预测"：框的边缘随机偏 6% 左右，分数 0.90~0.99（当 TP 候选）；
    再随机撒 300 个位置随机的假框，分数 0.25~0.70（当 FP 候选）。
    返回 list[dict]: {"img": 图片下标, "box": [x1,y1,x2,y2], "label": 0/1, "score": float, "gt": bool}
    """
    rng = random.Random(seed)
    preds = []
    for ai, a in enumerate(ann):
        for b, l in zip(a["boxes"], a["labels"]):
            w, h = b[2] - b[0], b[3] - b[1]
            jx, jy = rng.gauss(0, 0.06 * w), rng.gauss(0, 0.06 * h)   # 中心抖动
            jw, jh = rng.gauss(0, 0.06 * w), rng.gauss(0, 0.06 * h)   # 宽高抖动
            pb = [b[0] - jw / 2 + jx, b[1] - jh / 2 + jy,
                  b[2] + jw / 2 + jx, b[3] + jh / 2 + jy]
            preds.append({"img": ai, "box": pb, "label": l,
                          "score": rng.uniform(0.90, 0.99), "gt": True})
    for _ in range(300):
        ai = rng.randrange(len(ann))
        a = ann[ai]
        bw, bh = rng.randint(30, 120), rng.randint(30, 120)
        x1 = rng.randint(0, a["W"] - bw)
        y1 = rng.randint(0, a["H"] - bh)
        preds.append({"img": ai, "box": [x1, y1, x1 + bw, y1 + bh],
                      "label": rng.choice([0, 1]),
                      "score": rng.uniform(0.25, 0.70), "gt": False})
    return preds


def match_predictions(preds, ann, nms_thresh, class_aware=True, iou_thr=0.5):
    """先按图（+类别）做 NMS，再按分数从高到低贪心匹配 GT → 返回 tp_flags（1=TP, 0=FP）。

    匹配规则（PASCAL VOC 口径）：
      · 预测按分数从高到低走
      · 去该图同类别、IoU ≥ iou_thr 的 GT 里找 IoU 最大的那个
      · 该 GT 没被别人匹配过 → TP，打上"已匹配"标记；否则 → FP（重复检测）
      · 找不到 IoU 达标的 GT → FP
    """
    # ---- 第一步：NMS 去重（这段已写好，看清"按类/类无关"只是分组键不同）----
    groups = {}
    for p in preds:
        key = (p["img"], p["label"]) if class_aware else (p["img"],)
        groups.setdefault(key, []).append(p)
    kept = []
    for g in groups.values():                      # 每组内部做 NMS
        g.sort(key=lambda x: -x["score"])          # 分数高的排前面
        keep = nms([x["box"] for x in g], [x["score"] for x in g], nms_thresh)
        kept += [g[i] for i in keep]
    kept.sort(key=lambda x: -x["score"])           # 全部保留框再按分数排一次

    # 空7：贪心匹配，生成 tp_flags
    #   提示：matched = set()   # 存 (img_idx, gt_idx) 已匹配的 GT
    #        tp_flags = []
    #        for p in kept:
    #            a = ann[p["img"]]
    #            遍历 a["boxes"] 里跟 p["label"] 同类、且 (p["img"], gi) 还没匹配的 GT，
    #            找 IoU 最大的那个（best_i, best_v）
    #            best_v >= iou_thr → TP=1，matched.add((p["img"], best_i))；否则 FP=0
    #            tp_flags.append(...)
    #        return tp_flags
    #   期望（nms_thresh=0.5, class_aware=True）：len(tp_flags) = 1224，TP 和 = 925
    # ---- 空7：按分数从高到低，逐个预测框去"认领"GT ----
    matched = set()                        # 记 (图号, 该图第几个GT)，一个 GT 只能被认领一次
    tp_flags = []
    for p in kept:                         # kept 已按分数降序排好
        a = ann[p["img"]]                  # 这个预测框所属图片的真值信息
        best_i, best_v = -1, 0.0           # 在所有候选 GT 里找 IoU 最大的那个
        for gi, (gb, gl) in enumerate(zip(a["boxes"], a["labels"])):
            # 两条过滤：类别必须一致；这个 GT 不能已经被更高分的框认领过
            if gl != p["label"] or (p["img"], gi) in matched:
                continue
            v = box_iou(p["box"], gb)
            if v > best_v:
                best_v, best_i = v, gi
        if best_v >= iou_thr:              # IoU 达标 → 真的框住了这个 GT
            tp_flags.append(1)
            matched.add((p["img"], best_i))  # 标记已认领，后来的框不许再抢
        else:
            tp_flags.append(0)             # 没框住任何 GT（或都被抢光了）→ FP
    return tp_flags


def compute_ap(tp_flags, n_gt):
    """全点插值 AP（PASCAL VOC 2010 以后的口径）：tp_flags 是按分数降序的 0/1 列表。

    步骤：
      1. 逐点算 precision = TP/(TP+FP)，recall = TP/n_gt
      2. 从右往左把 precision 取成"后缀最大值" → 单调不增的包络
      3. 首尾补 (0,0) 和 (1,0)，对每个 recall 增量 × 那个点的 precision 求和
    """
    # 空8：实现 compute_ap，返回一个 float
    #   提示：prec, rec = [], []；c_tp = c_fp = 0；for f in tp_flags: c_tp += f; c_fp += 1 - f
    #             prec.append(c_tp/(c_tp+c_fp)); rec.append(c_tp/n_gt)
    #        mrec = [0.0] + rec + [1.0]；mpre = [0.0] + prec + [0.0]
    #        for i in range(len(mpre)-2, -1, -1): mpre[i] = max(mpre[i], mpre[i+1])
    #        return sum((mrec[i+1]-mrec[i]) * mpre[i+1] for i in range(len(mrec)-1))
    #   期望：nms=0.5、类内 NMS 时 AP = 0.9978（模拟数据很干净，别指望它像真检测器）
    #        换个 nms=0.3 会掉到 0.9838 —— 为什么掉，看 task5 的 tp/recall 列
    # ---- 空8：PR 曲线 + 全点插值面积 ----
    prec, rec = [], []
    c_tp = c_fp = 0
    for f in tp_flags:                     # 按分数从高到低，一个个"报出去"
        c_tp += f                          # f=1 是 TP，f=0 是 FP
        c_fp += 1 - f
        prec.append(c_tp / (c_tp + c_fp))  # 精确率：报出的框里对的比例
        rec.append(c_tp / n_gt)            # 召回率：GT 里被找回来的比例
    # 首尾补点：起点 (recall=0, prec=0)，终点 (recall=1, prec=0)
    mrec = [0.0] + rec + [1.0]
    mpre = [0.0] + prec + [0.0]
    # 包络：从右往左取后缀最大值 → precision 随 recall 单调不增（VOC 2010 后的口径）
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    # 面积：每段 recall 增量 × 该段的 precision 高度
    return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1] for i in range(len(mrec) - 1))


def task5(ann, preds):
    print("\n--- 任务 5: 模拟检测 → NMS → 匹配 → AP ---")
    n_gt = sum(len(a["boxes"]) for a in ann)
    print(f"  GT {n_gt} 个, 预测 {len(preds)} 个")
    rows = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        flags = match_predictions(preds, ann, nms_thresh=t, class_aware=True)
        ap = compute_ap(flags, n_gt)
        tp = sum(flags)
        rows.append((t, len(flags), tp, len(flags) - tp, ap))
        print(f"  类内NMS thresh={t} | 保留 {len(flags):4d} | TP {tp:3d} | FP {len(flags)-tp:3d} | AP {ap:.4f}")
    # 期望：0.3 → 1209 / 912 / 297 / 0.9838
    #        0.4 → 1216 / 919 / 297 / 0.9914
    #        0.5 → 1224 / 925 / 299 / 0.9978
    #        0.6 → 1225 / 926 / 299 / 0.9989
    #        0.7 → 1226 / 927 / 299 / 1.0000
    # 看 0.3 那一行：阈值太狠，同一张图里两只猫的抖动框互相 IoU>0.3 被砍掉 13 个 TP → recall 掉。

    # 对照：类无关 NMS（把猫狗混一个队列）在 0.5 下的 AP
    flags_g = match_predictions(preds, ann, nms_thresh=0.5, class_aware=False)
    print(f"  类无关NMS thresh=0.5 | 保留 {len(flags_g)} | TP {sum(flags_g)} | AP {compute_ap(flags_g, n_gt):.4f}")
    # 期望：1223 / 924 / 0.9968 —— 只差 1 个 TP，就是 001825 那对猫狗框的误杀

    # 换个维度：匹配时 IoU 阈值（0.3 / 0.5 / 0.7）对 AP 的影响
    for it in (0.3, 0.5, 0.7):
        f = match_predictions(preds, ann, nms_thresh=0.5, class_aware=True, iou_thr=it)
        print(f"  IoU 阈值 {it} → AP {compute_ap(f, n_gt):.4f}")
    # 期望：0.9978 / 0.9978 / 0.8716 —— IoU 0.7 要求"框贴得很紧"，6% 抖动的预测就挂了一批

    # 把本次实测数字落盘，方便写讲义/复习时对照
    out = {
        "n_gt": n_gt, "n_pred": len(preds),
        "sweep_aware": {str(r[0]): {"kept": r[1], "tp": r[2], "fp": r[3], "ap": round(r[4], 4)} for r in rows},
        "agnostic_0.5": {"kept": len(flags_g), "tp": sum(flags_g),
                         "ap": round(compute_ap(flags_g, n_gt), 4)},
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "day14_result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def task6():
    print("\n--- 任务 6: 五条结论 ---")
    # 空9 结论：在下面按五条写（写成注释即可），每条一行，要能在面试里直接背出来：
    #   ① IoU 是什么（公式 + 它衡量的东西 + 为什么检测里到处是它）
    #   ② 手写 NMS 的六行骨架（排序 → 取最高分 → 算 IoU → 砍 > 阈值的 → 循环）
    #   ③ 为什么必须按类做 NMS（用 001825 的猫狗框 IoU 0.5698 做例子）
    #   ④ NMS 阈值怎么选（0.3 → 0.9978 掉在哪；0.5 是业界默认；配合 IoU 阈值 0.5）
    #   ⑤ IoU 与 AP 的关系（TP 判定靠 IoU；AP 是 PR 曲线面积；IoU 阈值 0.7 时 AP 掉到 0.8716）
    #
    # ---- 空9：五条结论（能背出来才算过） ----
    # ① IoU 是什么：IoU = 交集 ÷ 并集，衡量"两个框重合多少"。
    #    交集左上取 max、右下取 min，宽高必须 max(0, ·) 截断（否则负×负=正，
    #    不相交会被算成 1.0）；并集 = A + B − 交集，为 0 要防零除。
    #    它是检测里唯一通用的尺子：NMS 去重、判 TP、算 AP、训练时分配正样本，全用它。
    #
    # ② 手写 NMS 的六行骨架：按分数降序排下标 → 取 idx[0] 当擂主收进 keep →
    #    算擂主与剩下的 IoU → 把 > 阈值的全删 → 循环到空。O(N²)。
    #    合成样例：阈值 0.9→[0,1,2,3]｜0.7→[0,2,3]｜0.5→[0,3]｜0.3→[0,3]。
    #
    # ③ 为什么必须按类 NMS：001825 里 cat[1,39,403,300] 被 dog[1,3,500,372] 整个包住，
    #    IoU = 104922/184131 = 0.5698 > 0.5；类无关 NMS 会把低分的 cat 当重复框砍掉
    #    （只剩 [1]），按类 NMS 两个都留 [0,1]。IoU 只量几何重叠，分不清"重复检测"
    #    和"两个实例一前一后"。
    #
    # ④ 阈值怎么选：NMS 阈值 0.5 是默认；压到 0.3 会误杀同图多实例
    #    （927 GT 上 AP 0.9978→0.9838，TP 925→912）；放到 0.7 几乎不砍，
    #    真检测器会漏出成堆重复框。
    #
    # ⑤ IoU 与 AP 的关系：匹配 IoU 阈值决定"算不算检对"，AP 是 PR 曲线包络面积；
    #    阈值 0.5→0.7 时，同一批 6% 抖动的预测 AP 从 0.9978 掉到 0.8716。
    #    注意 NMS 阈值和匹配 IoU 阈值是两个独立参数，别混。
    print("  五条结论已写在源码注释里（①②③④⑤），能不看讲义复述一遍才算过")


def main():
    ann = load_boxes()
    task1()
    task2(ann)
    task3()
    task4(ann)
    preds = simulate_predictions(ann)
    task5(ann, preds)
    task6()


if __name__ == "__main__":
    main()
```
