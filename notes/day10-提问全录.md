# day10 提问全录 · 优化器对比（12-14 下午）

> 场景：一边在 VS Code 里逐任务填空 `stage3_pytorch/day10_optimizer_compare.py`，一边追问每个 API、每个数字的来历。
> 全文分 A~E 五组：指标与概念 / 优化器原理 / 代码与 API / 填空与报错 / 判卷与数字解读。
> 每条都保留了当时的原话（引号内），后面是当时的回答整理。

---

## A 组 · 指标与概念（3 条）

### A1「ep1 / ep3 / ep6 train_loss 这是轮次损失吗」

是。`hist` 里每一轮存一个 dict，`tr_loss` 是**该轮整个训练集交叉熵的样本数加权平均**：

```python
ls += loss.item() * x.size(0)     # 每个 batch 的 loss 乘上这一批的样本数
...
tr_loss = ls / total              # 再除以总样本数
```

为什么不直接 `np.mean(losses)`：最后一个 batch 可能不满 32 张（613 / 32 = 19.16，最后一批 5 张），不加权就会让这一批的权重被高估。

三个指标的分工：

| 指标 | 来自 | 含义 |
|---|---|---|
| `tr_loss` | 训练集 613 张 | 模型在**见过的数据**上拟合到什么程度 |
| `va_loss` | 验证集 141 张 | 模型在**没见过的数据**上的交叉熵 |
| `va_acc` | 验证集 141 张 | 判对张数 / 141 |

两个参照值：

```text
随机猜（二分类）交叉熵 = -ln(0.5) = 0.693
全猜狗基线准确率      = 90/141 = 0.6383
```

所以「tr_loss 从 0.703 降到 0.668」的意思是：从「几乎等于随机猜」变成「比随机猜好一点点」——这 6 轮学得很浅，不是模型不行，是轮数太少 + 数据太少 + 有小网络瓶颈。

### A2「wd 是什么」

`wd` = `weight_decay` = **权重衰减**。中文叫法两种都用：权重衰减（描述动作）、L2 正则（描述数学等价形式）。

代码里就是 `torch.optim.SGD(params, lr=1e-3, weight_decay=1e-4)` 的那个参数。你 day8 早就用过，只是写在超参行里没单独拎出来讲。

**公式**

```text
正常更新：  w ← w - η · ∂L/∂w
加 wd 后：  w ← w - η · ∂L/∂w  -  η · λ · w        （λ 就是 wd）
```

因为 `w - ηλw = w(1 - ηλ)`，每一步权重都被乘一个略小于 1 的数——**"decay（衰减）"这个名字就是这么来的**。

**它等价于在损失里加 L2 惩罚**

```text
L' = L + λ/2 · ‖w‖²   →   梯度多一项 λw   →   更新式与上面一模一样
```

所以在 SGD 里，**weight_decay 和 L2 正则化是同一件事**。

**为什么要让权重变小**：权重太大会让函数太"陡"，训练集上一点扰动就导致输出剧变 → 过拟合。压小权重 = 把函数变平滑 → 泛化更好。太大则欠拟合（权重被压到接近 0，学不动）。

**在 Adam 里它出问题**（今天第十一节）：`λw` 进了梯度后被 `1/√v` 再除一次，小梯度参数的衰减被放大几百倍，强度完全失控。AdamW 把 `λw` 从梯度里拿出来、直接乘在权重上，与 `√v` 无关。

**常用值**

| 优化器 | 常见 wd | 说明 |
|---|---|---|
| SGD + momentum | 1e-4 ~ 5e-4 | 检测/分类论文常写 5e-4 |
| AdamW | 1e-2 ~ 5e-2 | 天生比 SGD 大 100 倍，数值不可比 |
| Adam + wd | 能不用就不用 | 效果不可预测 |

三个容易混的点：

```text
① 有效衰减强度 ≈ lr × wd，所以 lr 砍一半等于 wd 砍一半，两者不能分开调
② BatchNorm 的 γ/β 和所有 bias 应该排除在 wd 之外（p.ndim == 1 的一律不衰减）
③ AdamW 看到 wd=1e-2 别觉得"太大"，它的量纲和 SGD 的 wd 不同
```

### A3「我想知道各个优化器的作用、构成、对比」

**一句话：优化器只做一件事——决定"每步走多远"，方向永远是负梯度方向。** 所有优化器的差别都在"步长怎么算"上。

三种规则的构成（今天上午已经手推过）：

```text
SGD       : w ← w - lr · g
Momentum  : v ← β·v + g            （累积历史梯度）
            w ← w - lr · v
Nesterov  : 先按 v 预判一步，在"预判点"算梯度再修
Adam      : m ← β₁m + (1-β₁)g      （一阶矩，梯度的滑动平均）
            s ← β₂s + (1-β₂)g²     （二阶矩，梯度平方的滑动平均）
            m̂ = m/(1-β₁ᵗ), ŝ = s/(1-β₂ᵗ)   （偏差修正）
            w ← w - lr · m̂/(√ŝ + ε)
AdamW     : 与 Adam 同，但 wd 不进梯度，直接 w ← w·(1 - lr·wd)
RMSprop   : 只有二阶矩，w ← w - lr·g/(√s + ε)
```

**七个优化器的逐个对照**（这台机器上的实测数字见第七节）：

| 优化器 | 状态量 | 每步位移的直觉 | 代价 |
|---|---|---|---|
| SGD | 无 | `lr·g`，与梯度成正比 | 病态方向上陡的冲过头、缓的走不动 |
| Momentum | v（2 个超参 lr、β） | 有效步长 ≈ `lr/(1-β)` = 10 倍 | 同 lr 下容易过冲 |
| Nesterov | v | 比 Momentum 更"提前刹车" | 略快，但同样怕大 lr |
| Adam | m、s（4 个超参） | ≈ `lr`，与梯度大小无关 | lr 定小了走不动，定大了炸 |
| AdamW | m、s | 同 Adam，权重衰减可控 | 多一个 wd 要调 |
| RMSprop | s | `lr·g/√s`，只归一化不清偏差 | 前期步长偏大 |

**本机实测（六组 6 轮，同 seed 同数据）**：全部挤在 `tr_loss 0.653~0.691` 之间，极差 0.037。原因见第八节（BN 抹平差异）。

**选择经验**

| 场景 | 选择 |
|---|---|
| 从零训练 CNN、数据量大 | SGD + momentum(0.9) + wd 5e-4，lr 0.1 起步、cos 衰减 |
| 微调预训练模型 | AdamW，head 1e-3 / backbone 1e-4，wd 1e-2 |
| 快速试错、不确定 lr | AdamW，比 SGD 对 lr 宽容 |
| 检测/分割这类密集任务 | SGD 系仍常见（泛化更好），但要长训练 |

**三句面试话术**

```text
① "SGD 每步按梯度的绝对大小走，Adam 把每个参数的步长归一到约等于 lr，
   所以 Adam 对尺度不敏感、前期快，但泛化上大模型微调时常不如调好的 SGD。"
② "weight decay 在 Adam 里是耦合的：λw 进梯度后又被 1/√v 除一次，
   小梯度参数被过度衰减，所以我要真做正则就用 AdamW。"
③ "我判断 lr 是否过大不看 loss，看权重模——loss 只反映训练集拟合，
   权重模跑到初始量级的 1.4 倍以上就是发散信号。"
```

---

## B 组 · 代码与 API（4 条）

### B1「为什么前面要加 torch」

`torch` 是**包名**，`linspace` 是包里的**函数**，点是"从里面取"。

`import torch` 只把「torch 这个包」这个名字搬进当前文件的命名空间，**包里的函数一个都没搬**。所以必须写全路径：

```python
import torch
torch.linspace(...)      # ✅ 从 torch 里取
linspace(...)            # ❌ NameError: name 'linspace' is not defined
```

想不写前缀只有两条路（都不推荐）：

```python
from torch import linspace, meshgrid     # 只搬这几个
import torch as t                        # 起个短别名
```

**PyTorch 的分层命名空间**——这也是为什么你代码里三种前缀混着出现：

| 写法 | 来自 | 放什么 | 例子 |
|---|---|---|---|
| `torch.xxx` | 顶层 | 张量创建/运算 | `tensor` `linspace` `stack` `allclose` |
| `nn.xxx` | `torch.nn` | 层、损失、参数 | `nn.Parameter` `nn.Conv2d` |
| `torch.optim.xxx` | `torch.optim` | 优化器 | `SGD` `AdamW` |
| `tv.xxx` | `torchvision`（独立包） | 数据集、变换 | `tv.datasets.ImageFolder` |
| `datasets.xxx` | `torch.utils.data` | DataLoader、Dataset | `datasets.DataLoader` |

**为什么坚持保留前缀**：

```text
① 不撞名：torch.max / 内置 max / numpy.max，星号导入会让 max(0, x1) 悄悄变味
   —— day9 的 parse_voc_xml 里 max(0, ...) / min(W, ...) 就靠内置版
② 一眼看出返回类型：torch.linspace 是 tensor，np.linspace 是 ndarray
③ 和官方文档对得上，照抄就能用
④ from x import * 会让 IDE 补全和跳转失效
```

顺带：`torch.Tensor`（大写）是**类型**，`torch.tensor()`（小写）是**工厂函数**，不是笔误。

### B2「`xs = torch.linspace(-1.2, 1.2, 120)` 这是什么」

**画等高线用的坐标网格：在 -1.2 到 1.2 之间均匀取 120 个刻度。**

```text
linspace(start, end, steps)：把 [start, end] 等分成 steps 个点，包含两端
```

实跑：

```text
shape: (120,)   dtype: float32
前3个: [-1.2, -1.17983, -1.15966]
后3个: [1.15966, 1.17983, 1.2]
步长: 0.020168        ← 119 个间隔，不是 120
```

| 参数 | 值 | 含义 |
|---|---|---|
| start | -1.2 | 起点，含 |
| end | 1.2 | 终点，含 |
| steps | 120 | 点的个数（含两端） |

**为什么不用 `arange`**

```python
torch.arange(-1.2, 1.2, 0.02)   # ❌ 数量不可控，浮点误差可能多点少点、末端到不了 1.2
torch.linspace(-1.2, 1.2, 120)  # ✅ 指定"点数"，两端必到，长度永远 120
```

**它后面怎么用**：一维的 `xs` 画不了二维函数的等高线，必须 `meshgrid` 铺成网格：

```python
X, Y = torch.meshgrid(xs, xs, indexing="xy")   # X.shape = Y.shape = (120,120)，共 14400 点
Z = f2d(X, Y)                                  # 14400 个点各算一次 f，得到高度矩阵
ax.contour(X.numpy(), Y.numpy(), Z.numpy(), levels=12)   # 画 12 条等高线
```

`meshgrid` 干的事：

```text
X[i,j] = 第 j 个 x 坐标（横向变化）
Y[i,j] = 第 i 个 y 坐标（纵向变化）
```

**为什么是 120、为什么两个轴都传 `xs`**：

```text
① 120 是"够平滑又很轻"的折中：60 有折角，300 没必要（14400 次浮点运算不到 1ms）
② 函数定义域是正方形（x、y 都 [-1.2, 1.2]），两个方向尺度一样，所以共用同一个向量
③ indexing="xy" 让 X 沿列变化、Y 沿行变化，和 matplotlib 的直觉一致；新版不写会告警
```

### B3「画图的时候不加 torch 不可以吗」

分两种理解，结论不同。

**理解一：不写 `torch.` 前缀行不行 → 语法上不行。** 见 B1。

**理解二：画图这段能不能完全不用 torch、改用 numpy → 完全可以。** matplotlib 底层只认 numpy 数组，它根本不需要 torch。实测：

```python
xs = np.linspace(-1.2, 1.2, 120)
X, Y = np.meshgrid(xs, xs)      # numpy 默认就是 "xy"，不用写 indexing
Z = X**2 + 50*Y**2
ax.contour(X, Y, Z, levels=12, cmap="Greys", linewidths=0.6)
```

```text
numpy 版形状 (120,120) —— 与 torch 版完全相同
```

**但脚本为什么还是用 torch**：这段不是纯画图，是"**在同一套坐标里对比三种优化器的轨迹**"——网格、`f2d`、`grad2d`、轨迹点 `p` 全是 tensor。改成 numpy 就要么写第二份 `f2d`（两份容易走偏，等高线和轨迹就对不上了），要么加 `torch.from_numpy`。

**顺带：matplotlib 其实能直接吃 tensor**（内部走 `__array__`，实测 `ax.plot(tensor)`、`ax.contour(tensor,tensor,tensor)` 都能跑）。那为什么到处 `.numpy()`：

| 情况 | 直接传 tensor | 后果 |
|---|---|---|
| 普通 CPU 张量 | 可以 | 隐式转换 |
| `requires_grad=True` | **不行** | `Can't call numpy() on Tensor that requires grad` |
| 在 GPU 上 | **不行** | 要先 `.cpu()` |
| 显式 `.numpy()` | 都行 | 出错时一眼看到是哪行 |

### B4「stack 是什么」

**把 N 个形状完全相同的张量摞成一个，多出一个维度。**

```text
stack：新增一维
cat  ：不新增维度，在已有维上接长
```

实测：

```python
a, b = torch.tensor([1,2]), torch.tensor([3,4])        # 各 (2,)

torch.stack([a,b], dim=0) → [[1,2],[3,4]]   shape (2,2)
torch.stack([a,b], dim=1) → [[1,3],[2,4]]   shape (2,2)
torch.cat  ([a,b], dim=0) → [1,2,3,4]       shape (4,)   ← 维度没增加
```

**用法一（任务 3）：把轨迹点攒成矩阵**

```python
path.append(p.clone())     # 每次 p 是 (2,)
P = torch.stack(path)      # → (40, 2)
ax.plot(P[:,0].numpy(), P[:,1].numpy())    # 第0列=所有 x，第1列=所有 y
```

`path` 是 Python list，matplotlib 画不了；`P[:,0]` 这种整列切片也只有二维张量才能做。`.clone()` 不能省：不克隆只存引用，40 步后全是同一个末点。

**用法二（任务 4 / day9 collate）：把样本拼成 batch**

```python
imgs = torch.stack([b[0] for b in batch], 0)    # 4 个 (3,224,224) → (4,3,224,224)
```

`dim=0` 就是"新增的那一维放最前面，当 batch 轴"，正是模型要的 `(N,C,H,W)`。

**同一件事用 cat 会错得很难查**：

```text
4 个 (3,224,224) --cat(dim=0)--> (12, 224, 224)
不报错，但 3 个通道被接成了 12 个 —— 只剩 1 张"224×224 的 12 通道图"
```

**stack 的硬要求：形状必须完全相同**（day9 任务 4 见过这条报错）：

```text
RuntimeError: stack expects each tensor to be equal size,
              but got [2, 4] at entry 0 and [1, 4] at entry 1
```

原因就是同一个 batch 里图 A 有 2 个框、图 B 有 1 个框。所以 collate 里：

```python
imgs   = torch.stack([b[0] for b in batch], 0)   # 能 stack 的堆起来
boxes  = [b[1] for b in batch]                   # 每张框数不同，只能 list
labels = [b[2] for b in batch]                   # 同上
```

**与相近函数分清**

| 函数 | 作用 | 例：3 个 `(2,4)` |
|---|---|---|
| `stack(xs, dim)` | 新增一维 | `(3,2,4)` |
| `cat(xs, dim)` | 已有维接长 | `(6,4)` 或 `(2,12)` |
| `torch.tensor(list)` | 复制新建，会**切断梯度** | `(3,2,4)` 但会拷贝 |

---

## C 组 · 填空与报错（4 条）

### C1「任务一应该怎么写」

目标：手写 `w ← w - lr·g`，再让 `optim.SGD` 走同样一步，比对是否逐位相同。

```python
def task1(dev):
    print("\n--- 任务 1: 手写一步 SGD vs torch.optim.SGD ---")

    # ① 手写版
    w = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    loss = (w ** 2).sum()          # 梯度 = 2w
    loss.backward()
    with torch.no_grad():          # 关键
        w -= 0.1 * w.grad

    # ② 库版（同起点，必须是新张量）
    w2 = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    opt = torch.optim.SGD([w2], lr=0.1)
    opt.zero_grad()
    loss2 = (w2 ** 2).sum()
    loss2.backward()
    opt.step()

    print("  梯度 g    :", w.grad.tolist())
    print("  手写一步:", [round(v, 6) for v in w.detach().tolist()])
    print("  库  一步:", [round(v, 6) for v in w2.detach().tolist()])
    print("  逐位相同:", torch.allclose(w.detach(), w2.detach()))
```

实跑：

```text
梯度 g    : [2.0, -4.0, 6.0]
手写一步: [0.8, -1.6, 2.4]
库  一步: [0.8, -1.6, 2.4]
逐位相同: True
```

手算：`L = 1+4+9 = 14`，`∂L/∂w = 2w = [2,-4,6]`，`w - 0.1×[2,-4,6] = [0.8,-1.6,2.4]`。

四个坑：

```text
① 更新必须在 torch.no_grad() 里，否则 RuntimeError: a leaf Variable that requires grad
   is being used in an in-place operation（库里 opt.step() 内部就包了 no_grad）
② w2 必须是新张量，不能 w2 = w（那只是同一个对象换名，比较毫无意义）
③ opt.zero_grad() 别省（.grad 默认累加）
④ 用 allclose 不用 ==：float32 存不下 0.8，实测是 0.800000011920929
```

结论：`optim.SGD` 的全部内容 = `p -= lr * p.grad`，外带 `no_grad` 和参数组管理。

### C2「[任务 3] RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn」

报错位置在 `loss.backward()`，原因只有一处：**`w2` 是普通张量，没有梯度**。

```python
w2 = torch.tensor([1.0, -2.0, 3.0])                  # ❌ requires_grad=False
w2 = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))    # ✅
```

- 没有 `requires_grad` → `(w2**2).sum()` 不会建计算图 → `w2` 没有 `grad_fn` → `backward()` 找不到可求导的叶子节点。
- `optim.SGD([w2])` 这行**照样能跑**，它只是拿到一个没梯度的张量，`step()` 里读 `w2.grad` 是 `None`，静默什么都不做。所以真正的错发生在更早的 `backward()`。

`nn.Parameter` 与 `torch.tensor(..., requires_grad=True)` 都能修，但推荐前者：`Parameter` 就是"自动带 `requires_grad=True` 的张量"，也是 `model.parameters()` 认的那种，与后面 `SmallCNN` 里所有参数形态一致。**凡是"要被优化器更新的量"，都用 `Parameter`。**

### C3「任务四怎么写」

`空4` 只需要一行循环，`train_one` 已经把 5 件事封好了（同 seed、建模型、建优化器、训练+验证、算权重模）：

```python
    for name, lr in runs:
        hist, wnorm, _ = train_one(name, lr, 6, dev, tl, vl, crit)
        res[name] = hist
```

签名对照：

```python
train_one(name, lr, epochs, dev, tl, vl, crit, wd=0.0, mom=0.9, tag="")
          ↑     ↑     ↑                              ↑
       优化器名 lr   6 轮                       本轮用默认（任务5才动）
```

返回值三个：`hist`（每轮 dict 列表）、`wnorm`（权重模）、`model`（第三个用 `_` 丢掉）。

为什么这么写：

```text
① train_one 第一行就是 torch.manual_seed(0)，保证六组从完全相同的初始权重出发
   —— 这是"只换优化器"唯一成立的前提，自己建模型很容易漏
② runs 已经把 lr 分好了（SGD 系 1e-2、自适应系 1e-3），循环里不要再写 lr 字面量
③ wd、mom 用默认值，任务 4 要的就是"纯优化器对比"（wd=0）
```

### C4「空5、空6 应该怎么填」

**空5（lr 扫描，各 2 轮）** —— 这段当时写对了：

```python
    for name, lrs in (("SGD", [1e-1, 1e-2, 1e-3]), ("Adam", [1e-2, 1e-3, 1e-4])):
        for lr in lrs:
            hist, wnorm, _ = train_one(name, lr, 2, dev, tl, vl, crit)
            print(f"  {name:<9} lr={lr:.3f} 第 2 轮 val_acc {hist[-1]['va_acc']:.4f}，权重模 {wnorm:.4f}")
```

**空6（wd 耦合，各 3 轮）** —— 这里连踩两个坑：

```python
# 第一次：❌ lr 用了 1e-2，而且 wd 根本没传
hist, wnorm, _ = train_one(name, 1e-2, 3, dev, tl, vl, crit)

# 第二次：只修了 wd，lr 还是 1e-2
hist, wnorm, _ = train_one(name, 1e-2, 3, dev, tl, vl, crit, wd=1e-2)

# 正确：✅ 与前面 Adam 一致用 1e-3
hist, wnorm, _ = train_one(name, 1e-3, 3, dev, tl, vl, crit, wd=1e-2)
```

**坑一：`wd` 有默认值，漏传不报错。**

```python
def train_one(..., crit, wd=0.0, mom=0.9, tag=""):
                        ↑ 默认 0，静默按 0 跑
```

证据就在终端里——`train_one` 自己打印的 `wd=0.0`，而且两组权重模 `25.656 / 25.657` 几乎相同，说明"两个都没衰减"，实验什么都没测到。
**记住：有默认值的参数漏传，程序不会报错，只是结果悄悄变了。**

**坑二：lr 必须是 1e-3。** lr 扫描已经证明 Adam 在 1e-2 时权重模从 18 涨到 25.34（发散），在发散的 lr 下讨论 wd 强弱没有意义。

改对后：`Adam 16.272 / AdamW 17.974`，与讲义逐位吻合。

---

## D 组 · 判卷与数字解读（4 条）

### D1「任务 3 图出来不对：Momentum 竖直尖刺、Adam 只挪一点点」

三组数字一贴就能定位：`Momentum (0.9390, -0.1373)`、`Adam (0.9602, 0.9602)`，与讲义期望 `(0.0497,0.1258)`、`(0.6198,0.6198)` 不同。原样复现后确认两个错：

**错一：Momentum 把 lr 乘了两次**

```python
v = 0.9 * v + 1e-2 * g     # ❌
p -= 1e-2 * v
```

`v` 应该是**纯梯度累积**，lr 只在"用 v 移动位置"时乘一次。这里乘了两次 → 有效步长变成 `lr² = 1e-4`，小了 100 倍 → x 几乎不动（1.0 → 0.9390），y 被"惯性+双重 lr"搞成 ±1.2 来回弹，就是图上那根竖直尖刺。

```python
v = 0.9 * v + g            # ✅
p -= 1e-2 * v
```

**错二：Adam 的 lr 写成 1e-3**

```python
p -= 1e-3 * (...)          # ❌ 应该是 1e-2（循环外注释写的就是"lr 都取 1e-2"）
```

Adam 的特性是**每步位移 ≈ lr，与梯度大小无关**，lr 小 10 倍 → 40 步只走 0.04 → 停在 (0.9602, 0.9602)，f 只从 51 掉到 47。

改完：`Momentum (0.0497, 0.1258) f=0.00100`、`Adam (0.6198, 0.6198) f=19.58883`，与讲义一致。

**同一个 bug 后来又出现在任务 2**（第 171 行同样 `v = 0.9*v + 1e-2*g_const`），只是任务 2 的位移全是负数、看不出量级，数字小了 100 倍也没察觉：

```text
错的: [-0.0005, -0.00145, -0.0028, -0.00452, -0.00657]
对的: [-0.05,   -0.145,   -0.2805, -0.45245, -0.6572]
```

教训：**"v 里不要掺 lr"这条要当成纪律记，不是一次性 bug。**

### D2「任务 4 里 Adam 和 AdamW 的 best val 不一样（0.6596 vs 0.6667），正常吗」

正常，不是 bug。

`wd=0` 时两者公式完全等价，但它们是**两次独立训练**。这台机器的 GPU 上 conv 反向用了 `atomicAdd`，同一段代码跑两遍结果就有微小浮点差异（day9 任务 5 已验证 `完全一致? False`，差 1/141）。141 张里 1 张 = 0.71%，1~2 张判反，这个数字就变。

**同一份代码再跑一遍**，RMSprop 的 best val 从 0.6667（94）变成 0.6312（89），差 5 张；而 `tr_loss` 从 0.672 变 0.674。这就是"acc 抖、loss 不抖"的直接证据。

### D3「右图 val_acc 上下乱跳，ep6 全部掉到 0.36~0.43，是我写错了吗」

没写错。两个原因叠加：

```text
① 量化：141 张，每张权重 0.71%，改判 1 张读数就跳 0.7%
② 模型在退化区：0.3617 = 51/141 = "全猜猫"，0.6383 = 90/141 = "全猜狗"
   曲线在 0.36 和 0.65 之间跳，本质是"全判一类"与"稍微学会区分"之间摆动
```

而且 `best val` 是 6 轮里挑最大值，**天然偏向运气好的那一轮**。所以：

```text
tr_loss = 613 张的交叉熵均值 → 连续、平滑、能反映"学得动学不动"
va_acc  = 141 张的判对张数   → 量化严重 + 单轮抖动，噪声大于信号
```

### D4「wd 耦合第一次跑出 25.6 / 25.6，是不是 AdamW 没用」

不是 AdamW 的问题，是 **wd 完全没生效**。两条证据：

```text
① train_one 打印的是 wd=0.0（没传进去）
② 两组权重模 25.656 / 25.657 几乎相同 —— 如果衰减生效，Adam 应该明显更小
```

第一次修完之后变成 `Adam 9.150 / AdamW 25.518`——**方向对了，但数值比讲义狠得多**，因为 lr 还留在 1e-2。这反而多挖出一条结论：

```text
Adam 每步的衰减量 ∝ lr × wd × w / √v
lr 放大 10 倍 → 衰减强度也放大 10 倍 → 权重被压到 9.15（-64%）
```

也就是说 **Adam 的 wd 不只是和 `1/√v` 耦合，还和 lr 耦合**；AdamW 的解耦式衰减虽然也含 lr，但不受 `√v` 干扰，所以缩得均匀温和（25.66 → 25.52）。

把 lr 改回 1e-3 后才是讲义那组数字：`18.013（wd=0）→ 16.272（Adam wd=1e-2）`，`AdamW 17.974`。

---

## E 组 · 遗留

```text
① 任务 4 六组的 best val 都在 0.63~0.67，只比"全猜狗"高 3~5 张 —— 这份数据在这个网络/轮数下
   还处在"刚脱离退化"的状态，day11 加长训练或换更大模型时要再看一次
② 六组 tr_loss 极差只有 0.037（BN 抹平差异），想真正看出优化器差别，得在无 BN 的小网络上重做
   一次对照 —— 这个是可选加练，不影响 13 周主线
③ Adam vs AdamW 在 wd=0 时的差异来自 GPU 非确定性，不是代码问题；但也意味着
   "差 1~2 张"的结论都不能当结论用
```
