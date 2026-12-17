# day12 · 残差块：为什么"多加一条直连"就能把网络做深

> 剧本目标（第 88 行）：**残差块**。
> 昨天在存权重，今天造一个值得存的权重结构。ResNet 是 CV 岗位面试出现率最高的网络之一，而它全部的魔法就是一个 `+ x`。
> 本文数字在本机 RTX 3050 / torch 2.4.1 实测，模型是自写的 `BasicBlock` + `Stack`，以及 `torchvision` 的 ResNet18。

---

## 一、一句话结论

残差块让网络学**残差** F(x) 而不是**完整映射** H(x)：

```
H(x) = F(x) + x
```

这条加法让梯度有一条"不经过任何卷积的直连通道"回流 —— 实测 40 个块堆起来，第 1 层的梯度从 plain 的 1.6e4 压回 1.0（差 1.6 万倍），而且**参数一个没多花**（73,984 vs 73,984，差 0）。

---

## 二、要解决的问题：深了为什么训不动

2015 年之前的共识是"越深越强"，但实验发现：把 20 层加朴素地堆到 56 层，**训练误差反而更高**。注意不是过拟合（验证误差也高），是连训练集都拟合不了 —— 这叫**退化问题（degradation）**。

两种解释都成立，并且在你的实验里都能看到：

1. **优化难**：梯度要穿过 2N 层卷积才能回到第 1 层，链式相乘要么衰减到 0（消失），要么放大到爆炸。本机 40 块 plain 栈的第 1 层梯度已经到 1.6e4，你那点 `lr` 根本压不住；
2. **恒等映射难学**：如果这一层"什么都不做"最好，plain 块得让两个卷积层精确学出 F(x)=x —— 用一堆 3×3 卷积去逼近恒等，比让它输出 0 难得多。

残差块的回答很干脆：**既然"什么都不做"最好，那就把 x 直接加过去，让网络只需要学"改动量" F(x)**。学 0 比学恒等容易——把卷积权重置 0 就是 0（任务 3 实测：置零后输出逐位等于 `relu(x)`）。

---

## 三、一个块的解剖

```python
class BasicBlock(nn.Module):
    """残差基本块：两层 3×3 卷积 + 一条把输入直接送回来的捷径。

    形状：输入 [N, cin, H, W] → 输出 [N, cout, H/stride, W/stride]
    参数：2 个 3×3 卷积 + 2 个 BN；通道不变时捷径零参数，共 73,984（64→64）
    """

    def __init__(self, cin, cout, stride=1):
        super().__init__()

        # ---- 主干第一层：唯一会改变形状的地方 ----
        # stride 控制下采样（=2 时 H/W 减半），cout 决定通道数
        # bias=False：后面紧跟 BN，偏置会被 BN 的 beta 吸收，带 bias 纯浪费参数
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(cout)     # 每通道一组 (gamma, beta) + 3 个 buffer 统计量

        # ---- 主干第二层：stride 固定为 1 ----
        # 下采样已经在 conv1 做完，这里再传 stride 会让分辨率掉 4 倍
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(cout)

        # inplace=True 就地覆盖输入，省一份显存；前提是那个张量之后不再需要原值
        self.relu  = nn.ReLU(inplace=True)

        # ---- 捷径：唯一目的是让 shortcut(x) 的形状 == 主干输出 f 的形状 ----
        # 通道/尺寸变了（stride=2 或 cin != cout）→ 1×1 卷积对齐通道和分辨率，再跟 BN 对齐量级
        #   64→128, stride=2 时：1*1*64*128 = 8,192 + BN 256 = 8,448 个参数
        # 形状本来就一致 → Identity 原样返回 x，零参数（残差在参数上"白送"的根源）
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
        else:
            self.short = nn.Identity()

    def forward(self, x):
        # 形状变化（以 64→128, stride=2 为例）：
        #   x        [N, 64, 56, 56]
        #   conv1    [N,128, 28, 28]   ← 通道翻倍 + 分辨率减半
        #   bn1/relu 形状不变
        #   conv2    [N,128, 28, 28]   ← stride=1，只提特征
        #   bn2      [N,128, 28, 28]   ← 注意此处不加 relu，留到相加之后再激活
        f = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))

        # 相加：f 与 short(x) 必须同形状（不同会报 size mismatch）
        # 相加放在 relu 之前：先 relu 会削掉 x 的负值，恒等通路就残了
        return self.relu(f + self.short(x))
```

三个必须记对的细节：

| 细节 | 为什么 |
|---|---|
| **相加发生在最后一个 BN 之后、ReLU 之前** | 原版 ResNet 的顺序。若先 ReLU 再相加，x 经过 ReLU 会丢负值，恒等通路被破坏 |
| **`shortcut` 用 `nn.Identity()` 而不是空** | Identity 让 `state_dict` / 结构打印里能看出"这里有一条路"，也方便统一调用 |
| **`bias=False`** | 后面紧跟 BN，BN 的 beta 会吸收偏置，卷积带 bias 纯属浪费参数（每个 BN 前都省一份） |

---

## 四、参数账：残差是白送的（任务 2 实测）

```
一个 3×3 卷积的参数 = 9 * Cin * Cout   （无 bias）
```

| 模块 | 参数 | 说明 |
|---|---|---|
| `BasicBlock(64→64)` | **73,984** | 2×36,864（卷积）+ 2×128（BN） |
| `PlainBlock(64→64)` | **73,984** | **完全相同，差值 0** |
| `BasicBlock(64→128, s=2)` | 230,144 | 卷积 73,728×2 + BN 256×2 + 捷径 8,448 |
| └ 其中 shortcut | 8,448 | 128×64×1×1=8{,}192 + BN 256 |

**同通道时捷径零参数**（`Identity`）；只有翻通道/下采样那几次才需要 1×1 卷积，而 1×1 的计算量也是同层 3×3 的 1/9。所以"加深不加参数"这句话对残差是字面成立的。

---

## 五、初始化时，块已经≈恒等（任务 3 实测）

`BasicBlock(64)` 用默认初始化（Kaiming），输入随机张量：

| 指标 | 实测 | 含义 |
|---|---|---|
| |F(x)|/|x| | **0.2254** | 主干输出只有输入的 1/4，块输出主要由 x 决定 |
| cos(out, x) | **0.6906** | 两者高度同向 |
| 把 conv 权重全置 0 | `allclose(out, relu(x)) == True` | 恒等通路**真的能走通**，逐位相等 |

这解释了 ResNet 论文那句"identity mappings are easier to optimize"：**初始化时网络就是一堆近似恒等的块串联**，等于一开始就有个"什么都不做"的好起点，训练只需微调。而 plain 网络初始化时每层都在随机变换，20 层下去输入已经被搅烂。

---

## 六、梯度怎么流（本日核心）

设损失 L，块输入 x，输出 H = F(x) + x。反向传播时：

```
dL/dx = dL/dH * (1 + dF/dx)
```

那个 **1** 就是捷径。它意味着：无论 dF/dx 多小（衰减到 0），梯度至少有 1 倍能原封不动回到浅层。堆 N 个块时：

```
dL/dx_0 = dL/dx_N * (1 + dF_1/dx_0) * (1 + dF_2/dx_1) * ... * (1 + dF_N/dx_{N-1})
```

连乘里每项都 ≥ 1 附近，不会指数衰减 —— 这正是"能训很深"的机制。

**实测（任务 4，`loss = out.mean()`，看 `stem[0].weight.grad.norm()`）**：

| 块数 | plain | residual | plain/res |
|---|---|---|---|
| 2 | 2.9e-2 | 1.0e-1 | 0.3（浅层 res 反而大） |
| 5 | 7.7e-2 | 1.2e-1 | 0.6 |
| 10 | 4.6e-1 | 1.6e-1 | 2.9 |
| 20 | 1.9e1 | 3.5e-1 | 54 |
| 40 | 1.6e4 | 1.0 | **16,011** |

读法三句话：

1. **plain 随深度指数发散**（每加 5 块涨一个数量级）——本机是"爆炸"这一侧，换成不带 BN 的网络就变成"消失"，本质同一个连乘；
2. **residual 基本不随深度变**（0.1 → 1.0，跨 20 倍深度只涨一个数量级）；
3. **浅层 res 的梯度反而更大**：捷径多了一条通路，梯度分流，不是"白得"。这也是为什么残差网络在 2~5 块时不一定赢。

![深度扫描的梯度范数与训练曲线](../notes/day12_residual_compare.png)

---

## 七、真实数据上的 plain vs res（任务 5 实测，诚实版）

6 块 / 16 通道 / 96×96 输入 / AdamW lr=1e-3 / 3 轮：

| 组 | ep1 | ep2 | ep3 | 末权重模 |
|---|---|---|---|---|
| plain | 0.6837 / 0.3617 | 0.6832 / 0.5674 | **0.6765 / 0.6099** | 16.703 |
| res | 0.8265 / 0.5319 | 0.6893 / 0.6312 | **0.6805 / 0.6312** | 16.673 |

（`tr_loss / val_acc`；消融过两次，plain 的 ep3 在 0.6765~0.6777 之间抖）

**别过度解读**：loss 差 0.003、val_acc 差 0.03，在 141 张验证集上就是噪声（day10 的老结论：val_acc 一格抖 0.05 很正常）。这里老老实实说：**6 块太浅，看不出残差的好处**。

能看出的两点：
- res 的 ep1 loss 明显更高（0.83 vs 0.68）—— 初始化时块≈恒等，输出分布与 plain 不同，第一轮"看起来更差"；
- 但 res 在 ep2 就把 val_acc 拉到 0.6312（plain 才 0.5674），**收敛更快**，这跟"近似恒等的起点"是一致的。

想真看到差距，得把块数堆到 20 以上，同时给 plain 配更强的初始化/更小的 lr —— 那已经超出一天的量，知道结论和判据就够了。

---

## 八、形状对不上时的三个坑

**坑 1：通道翻倍/下采样却忘了给捷径做变换**

```
RuntimeError: The size of tensor a (28) must match the size of tensor b (56)
at non-singleton dimension 3
```

报的是**空间维**（28 vs 56），不是通道维 —— 加法要求 shape **完全一致**，先撞上的是被 `stride=2` 缩掉的 H/W。所以任务 1 里那个 `if stride != 1 or cin != cout` 分支不能省。

| 变换 | 捷径要做什么 |
|---|---|
| `stride=1`，通道不变 | `nn.Identity()`（零参数） |
| `stride=2`，通道翻倍 | `Conv2d(cin,cout,1,stride=2) + BN` |
| `stride=1`，通道变化 | `Conv2d(cin,cout,1) + BN`（不降采样） |

**坑 2：ReLU 位置放错** —— 先 ReLU 再相加，x 的负值被削掉，恒等通路退化。正确：`relu(BN(conv) + short(x))`。

**坑 3：`inplace=True` + 相加** —— `self.relu(f + x)` 里 `f+x` 是新张量，安全；但如果你写 `self.relu(f)` 再 `f + x`，`inplace` 会就地改掉 `f`，某些需要中间值的场景（如 Grad-CAM）会拿到被覆盖的激活。

---

## 九、ResNet18 解剖（任务 6 实测）

总参数 **11,689,512**（ImageNet 1000 类）：

| 部分 | 参数 | 占比 |
|---|---|---|
| conv1 (7×7, s=2) | 9,408 | 0.1% |
| layer1（2×BasicBlock, 64ch） | 147,968 | 1.3% |
| layer2（2×BasicBlock, 128ch） | 525,568 | 4.5% |
| layer3（2×BasicBlock, 256ch） | 2,099,712 | 18.0% |
| layer4（2×BasicBlock, 512ch） | **8,393,728** | **71.8%** |
| fc | 513,000 | 4.4% |

三件事顺手记住：

- 每个 stage 的**第一个块** stride=2 + `downsample`（1×1 conv + BN），第二个块 stride=1 + Identity；
- 一路下来总下采样 2(conv1)×2^4=32 倍：224 → 7×7；
- **参数几乎全在 stage4**（通道 256→512 那次翻倍最贵），所以部署时"砍 stage4"能省内存但掉点最快；相反 stage1/2 才是缺陷检测里小目标最依赖的部分。

---

## 十、残差的现代变体（面试常问"还知道哪些改进"）

| 变体 | 改了什么 | 一句话 |
|---|---|---|
| **Pre-activation**（ResNet v2） | `BN→ReLU→Conv` 前置，加法出口纯净 | 恒等通路真正无阻，千层可训 |
| **Bottleneck** | 1×1 降维 → 3×3 → 1×1 升维 | ResNet50+ 的块，省算力 |
| **ResNeXt** | 3×3 换成分组卷积（cardinality） | 同参数下更宽，精度更高 |
| **DenseNet** | 相加 → 拼接 | 特征复用，参数更省但显存更贵 |
| **ConvNeXt** | 大 kernel + LayerNorm + 残差 | 把 Transformer 的设计搬回 CNN |
| **EfficientNet / 现代 ViT** | 仍保留残差 + LayerNorm | 残差是标配，不是 ResNet 专属 |

一句话：**残差连接是深度学习里少数"没有争议、只要加深就得用"的结构**，跟 BN、attention 一个级别。

---

## 十一、缺陷检测里怎么用（你的方向）

- **backbone 首选 ResNet18/34**（不是 50）：缺陷常是小目标、样本少，深网络在 224 输入下 stage4 的 7×7 特征图已经太粗，小缺陷直接消失；
- **冻结策略**：`requires_grad=False` 冻 stage1~2（通用纹理/边缘），只训 stage3~4 + 检测头，小样本下收敛快、过拟合轻；
- **下采样别太早**：缺陷检测里 1 个像素的划痕经过 32 倍下采样就没了，可用 `dilated conv` 或把 stage4 的 stride 去掉（DeepLab 的做法）；
- **`state_dict` 的 key 前缀**：`resnet18.features.0.0.weight` 这种，做迁移时按前缀筛（day11 任务 4 的 `strict=False` 就为这个）；
- **注意 `downsample` 的 BN**：它也在 `state_dict` 里，改通道数时别忘了它。

---

## 十二、面试话术

> "ResNet 解决的是深度网络的退化问题。它的块学的是残差 F(x)，输出 F(x)+x；反向时 d L/d x=d L/d H*(1+d F/d x)，那个 1 保证了梯度有一条不衰减的直连通道。
> 我们自己搭过对照实验：40 个 plain 块堆起来，第一层梯度到 1.6e4，同样深度的残差栈稳定在 O(1)，差一万六千倍。
> 工程上几个细节我会特别注意：相加放在最后一个 BN 之后 ReLU 之前；通道或分辨率变化时捷径要配 1×1 conv + BN，否则报 size mismatch；同通道时捷径是 Identity，参数零成本。
> 做缺陷检测我一般用 ResNet18/34 当 backbone，冻结前两个 stage，因为再深下去小目标在 stage4 的特征图上就没了。"

---

## 十三、思考题

1. 残差块为什么不直接学 H(x)，而要学 F(x)=H(x)-x？
2. 为什么 40 块 plain 栈的梯度是"爆炸"而不是"消失"？换成什么条件会变成消失？
3. 如果我想让一个残差块的输出分辨率减半、通道翻倍，`stride` 和 `shortcut` 分别怎么设？漏了会报什么错？

<details>
<summary>参考答案</summary>

1. 学 F 相当于给了网络一个"恒等"的初始参考点：卷积权重趋 0 时 F→0、输出 → x。学恒等映射需要卷积层精确拟合 x，很难；学 0 只需权重归零，很容易（实测置零后逐位等于 `relu(x)`）。初始化时 |F|/|x| 只有 0.22，网络天然接近恒等。
2. 因为每个块的 Jacobian 都略大于 1（BN 会把方差拉回 1，逐层放大），连乘 40 次就指数放大到 1.6e4。如果去掉 BN、或用很小的初始化（如 Xavier 偏小），每层 Jacobian < 1，就会反过来指数衰减到 0 —— 消失和爆炸是同一件事的两侧。
3. `conv1` 用 `stride=2`（分辨率减半、通道翻倍）；`shortcut` 必须用 `Conv2d(cin, cout, 1, stride=2, bias=False) + BN(cout)`。漏了会报 `The size of tensor a (28) must match the size of tensor b (56) at non-singleton dimension 3`（先撞空间维）。

</details>

---

## 附录：完整代码（逐段注释，可直接跑）

> 这一份就是 `stage3_pytorch/day12_residual_block.py` 的全量内容。空位保留 `# 空N`，并写明"提示"和"期望"。
> 直接 `python` 跑约 1 分钟（任务 5 训 2×3 轮，输入压到 96×96）。

```python
# -*- coding: utf-8 -*-
"""
day12 · 残差块：为什么"多加一条直连"就能把网络做深

任务顺序：1 手写 BasicBlock 的捷径与 forward → 2 参数账（捷径到底花不花钱）
        → 3 初始化时块 ≈ 恒等映射 → 4 梯度随深度怎么变（本日核心）
        → 5 真实数据上 plain vs res 训练对比 → 6 形状不匹配报错 + ResNet18 解剖 + 结论

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     Windows 上整脚本包在 main() 里（day9 的 spawn 坑，别删）。
"""
import os, time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision                      # 只为了拿官方的 resnet18 做解剖

DATA_ROOT = r"D:\cv_study\data\pets_voc"
HERE = os.path.dirname(os.path.abspath(__file__))   # 脚本所在目录
OUT_DIR = os.path.join(HERE, "..", "notes")         # 产物目录（本脚本其实没写文件）


def n_param(m):
    """数一个模块（或子模块）的可训练标量总数。

    p.numel() 是该张量的元素个数；对 nn.Sequential 递归汇总所有子模块的参数。
    """
    return sum(p.numel() for p in m.parameters())


# ============================================================
# 抄读材料 1：PlainBlock —— 没有捷径的对照组
# ============================================================
class PlainBlock(nn.Module):
    """conv-bn-relu-conv-bn-relu，就两层，通道和尺寸随 stride 变。

    形状：输入 [N, cin, H, W] → 输出 [N, cout, H/stride, W/stride]
    """

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)  # 3×3 保持 H/W（padding=1 补偿）
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)     # 第二层不再下采样
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        f = self.relu(self.bn1(self.conv1(x)))   # 第一层后立刻激活
        f = self.bn2(self.conv2(f))              # 第二层只 BN
        return self.relu(f)                      # 最后再激活 —— 也就是"每层都是 relu(bn(conv))"


# ============================================================
# 任务 1：把 BasicBlock 写出来
# ============================================================
class BasicBlock(nn.Module):
    """和 PlainBlock 一样的两层卷积，只多一条把输入搬回来的捷径。

    forward 的顺序很关键：BN 之后、ReLU 之前相加（原版 ResNet 就这么写）。
    """

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

        # 空1：捷径分支，存成 self.short。分两种情况：
        #   (a) stride == 1 且 cin == cout → nn.Identity()（输入能直接加）
        #   (b) 否则（通道翻倍或下采样）→ 捷径也得做同样的变换：
        #       nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
        #                     nn.BatchNorm2d(cout))
        #   提示：判断条件写 if stride != 1 or cin != cout:
        #        为什么用 1×1 卷积：它不混合邻域信息，只做通道线性组合，成本最低
        #        为什么后面还要跟 BN：让捷径输出和主干输出的数值量级接近，相加才不会一边压倒另一边
        #   期望：BasicBlock(64,64) 参数 73,984（与 PlainBlock 完全相同）
        #        BasicBlock(64,128,stride=2) 参数 230,144，其中 short 8,448

    def forward(self, x):
        # 空2：三步
        #   ① 主干：f = bn2(conv2(relu(bn1(conv1(x)))))   ← 最后一次不要 relu
        #   ② 相加：f + self.short(x)
        #   ③ 相加后再 relu，作为整个块的输出
        #   提示：写成一行 self.relu(f + self.short(x)) 就行
        #        为什么 ① 里最后一次不加 relu：先 relu 会削掉 f 的负值，再和 x 相加就"半残"，
        #        等于恒等通路被污染；原版 ResNet 把最后一个 relu 放到相加之后
        #   形状（以 64→128, stride=2 为例）：
        #        x [N,64,56,56] → conv1 [N,128,28,28] → conv2 [N,128,28,28]
        #        short(x) [N,128,28,28] → 相加 [N,128,28,28] → 输出 [N,128,28,28]
        raise NotImplementedError("空2：写 BasicBlock.forward")


# ============================================================
# 抄读材料 2：把块摞深 + 训练/评估
# ============================================================
class Stack(nn.Module):
    """stem → N 个块 → 全局池化 → 全连接。通道不变，所以块内捷径走 Identity。

    形状：输入 [N,3,96,96] → stem [N,ch,96,96] → blocks 形状不变 → head → [N,n_cls]
    这就是 ResNet 的"骨架"简化版：只保留堆块这件事，去掉 stage 之间的下采样。
    """

    def __init__(self, block, n_blocks, ch=32, n_cls=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1, bias=False),  # 3 通道 → ch
                                  nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        # *[...] 把列表展开成位置参数；每个块都是 block(ch, ch)，所以永远走 Identity 捷径
        self.blocks = nn.Sequential(*[block(ch, ch) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1),   # [N,ch,H,W] → [N,ch,1,1]
                                  nn.Flatten(),              # → [N,ch]
                                  nn.Linear(ch, n_cls))      # → [N,2]

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def make_loaders(size=96, seed=1234):
    """建数据集和两个 loader。size=96 是为了让 40 块深网络在 4GB 显存上跑得动。

    train 有随机翻转，val 必须确定性 —— 否则 acc 每次都在抖。
    loader 用自带 generator 固定洗牌顺序，两组对比才公平。
    """
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),                       # 直接缩到 96×96，省算力
        transforms.RandomHorizontalFlip(),                     # 唯一的数据增强
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_tf)
    va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)
    g = torch.Generator(); g.manual_seed(seed)      # 固定洗牌 → plain/res 看到同样的批次顺序
    return (tr, va,
            DataLoader(tr, 32, shuffle=True, num_workers=0, generator=g),
            DataLoader(va, 32, shuffle=False, num_workers=0))


def train_eval(net, tl, vl, crit, dev, epochs=3, tag=""):
    """训 epochs 轮，返回 (每轮指标 hist, 末轮权重模)。

    权重模用来发现训练崩没崩：本机这个网络健康区约 16.6~16.8。
    """
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)   # 两组用同一个优化器和 lr，排除调参因素
    hist = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train(); ls = tot = 0.0
        for xb, yb in tl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = crit(net(xb), yb)
            loss.backward()
            opt.step()
            ls += loss.item() * xb.size(0); tot += xb.size(0)   # 按样本数加权，最后一个不满 batch 也能正确平均
        net.eval(); vc = vt = 0
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(dev), yb.to(dev)
                vc += (net(xb).argmax(1) == yb).sum().item(); vt += yb.numel()
        hist.append(dict(ep=ep, tr_loss=ls / tot, va_acc=vc / vt))
        print(f"  {tag:<6} ep{ep}: tr_loss {ls/tot:.4f} / val_acc {vc/vt:.4f}")
    wn = sum(p.detach().pow(2).sum().item() for p in net.parameters()) ** 0.5
    print(f"  {tag:<6} 权重模 {wn:.3f} | 参数 {n_param(net)} | {time.time()-t0:.1f}s")
    return hist, wn


# ============================================================
# 任务 2：参数账 —— 捷径到底花不花钱
# ============================================================
def task2(dev):
    print("\n--- 任务 2: 参数账 ---")
    b_id = BasicBlock(64, 64).to(dev)            # 通道不变 → 捷径走 Identity
    p_id = PlainBlock(64, 64).to(dev)            # 对照组
    b_down = BasicBlock(64, 128, stride=2).to(dev)   # 通道翻倍 + 下采样 → 捷径要带 1×1 卷积

    # 空3：用 n_param 拿到四个数，下面三行 print 直接用
    #   ① BasicBlock(64->64) 总参数  ② PlainBlock(64->64) 总参数（下面算差）
    #   ③ BasicBlock(64->128, stride=2) 总参数  ④ 它的 shortcut 分支参数（b_down.short）
    #   提示：直接用上面已经建好的 b_id / p_id / b_down，别重复 new
    #   期望：73,984 / 73,984 / 差 0；230,144 / shortcut 8,448
    #   为什么差 0：同通道时捷径是 nn.Identity()，**零参数** —— 残差在参数上是"白送"的
    #   翻通道时：1×1 卷积 128×64×1×1 = 8,192 + BN 的 gamma/beta 2×128 = 256 → 8,448

    print(f"  BasicBlock(64) {n_param(b_id)} | PlainBlock(64) {n_param(p_id)} | "
          f"差 {n_param(p_id) - n_param(b_id)}")
    print(f"  BasicBlock(64->128,s2) {n_param(b_down)} | 其中 shortcut {n_param(b_down.short)}")
    # 顺手做个 shape 检查（不用打印，自己在下面对一下）：
    #   输入 (2,64,56,56) → b_id 出 (2,64,56,56)，b_down 出 (2,128,28,28)


# ============================================================
# 任务 3：初始化时，块是不是已经接近恒等映射
# ============================================================
def task3(dev):
    print("\n--- 任务 3: 初始化时的恒等性 ---")
    torch.manual_seed(0)                 # 固定初始化，数字才能和讲义对上
    b = BasicBlock(64, 64).to(dev)
    b.eval()                             # eval：BN 用 running stats（此时是 mean=0/var=1），结果确定
    x = torch.randn(8, 64, 32, 32, device=dev)   # 假装有 8 张 64 通道 32×32 的特征图

    # 空4：只算主干 F(x)（两次 conv+bn，不含最后的 relu 和相加），打印两个数
    #   ① ||F(x)|| / ||x||     ② cos(块输出, x)
    #   提示：F = b.bn2(b.conv2(b.relu(b.bn1(b.conv1(x)))))
    #        cos 用 torch.nn.functional.cosine_similarity 对 flatten 后的两个向量算
    #        （需要 import torch.nn.functional as F，或者 torch.nn.functional.cosine_similarity 全写）
    #   期望：||F||/||x|| ≈ 0.2254，cos ≈ 0.6906
    #   → 初始化时 F 只有输入的 1/4 大小，块输出主要由 x 决定：网络一开始就"近似恒等"

    # 空5：把块里所有 Conv2d 的 weight 置 0，再跑一遍，把 allclose(out, relu(x)) 存进 ok
    #   提示：for m in b.modules(): if isinstance(m, nn.Conv2d): m.weight.zero_()
    #        注意置零后要 b.eval() 再跑，比较的是 torch.relu(x)
    #        allclose 要传容差的话用 torch.allclose(out, torch.relu(x), atol=1e-6)
    #   期望：True —— 主干输出 0，块输出 = relu(0 + x) = relu(x)：
    #        捷径是一条"真的能走通"的通路，不是装饰
    ok = None

    print("  置零后 allclose(out, relu(x)):", ok)


# ============================================================
# 任务 4：梯度随深度怎么变（本日核心）
# ============================================================
def task4(dev):
    print("\n--- 任务 4: 第一层梯度 vs 块数 ---")
    depths = (2, 5, 10, 20, 40)          # 一路堆到 40 块，看第 1 层还收不收得到梯度
    curve = {"plain": [], "res": []}

    # 空6：两层循环
    #   for depth in depths:
    #     for kind, blk in (("plain", PlainBlock), ("res", BasicBlock)):
    #         torch.manual_seed(0)                      ← 每次重建前都固定种子
    #         net = Stack(blk, depth, ch=32).to(dev)
    #         xb = torch.randn(8, 3, 32, 32, device=dev)
    #         net(xb).mean().backward()
    #         g = net.stem[0].weight.grad.norm().item()
    #         curve[kind].append(g)
    #   提示：loss 用 out.mean() 就行，这里只关心梯度量级，不关心任务对不对
    #        量的是 stem[0].weight.grad —— stem 是紧挨输入的第一层，梯度最容易消失
    #        每个 depth 都重新建网 + 固定种子，保证 plain/res 起点完全相同
    #   期望（本机实测）：
    #     depth  2: plain 2.9e-02 | res 1.0e-01     ← 浅层 res 反而大（捷径多一条通路）
    #     depth  5: plain 7.7e-02 | res 1.2e-01
    #     depth 10: plain 4.6e-01 | res 1.6e-01     ← 从这附近开始反过来
    #     depth 20: plain 1.9e+01 | res 3.5e-01
    #     depth 40: plain 1.6e+04 | res 1.0e+00     ← 差 1.6 万倍

    for i, depth in enumerate(depths):
        print(f"  depth {depth:>2}: plain {curve['plain'][i]:.3e} | res {curve['res'][i]:.3e}")
    # 机制：没有捷径时，梯度必须穿过全部 2N 层卷积才能回到第 1 层，每层乘一个权重矩阵 → 指数放大/衰减；
    #      有捷径时，梯度可以直接从加法口回流（加法节点的反向是 1:1 分配，不衰减），
    #      相当于给梯度开了一条"高速直达"的路，所以第 1 层梯度量级基本不随深度变。


# ============================================================
# 任务 5：真数据上 plain vs res
# ============================================================
def task5(dev, tl, vl):
    print("\n--- 任务 5: plain vs res 训练对比（6 块 / 16 通道 / 3 轮）---")
    crit = nn.CrossEntropyLoss()
    res = {}

    # 空7：两组各搭一个 Stack（6 块、ch=16），固定种子后训 3 轮
    #   for kind, blk in (("plain", PlainBlock), ("res", BasicBlock)):
    #       torch.manual_seed(0)
    #       net = Stack(blk, 6, ch=16).to(dev)
    #       hist, wn = train_eval(net, tl, vl, crit, dev, 3, tag=kind)
    #       res[kind] = (hist, wn)
    #   提示：两个组共用同一个 tl（同一个 generator）→ 批次顺序一致，对比才干净
    #   期望：plain ep3 约 0.677 / 0.60（两次跑出来 0.6777/0.5957、0.6765/0.6099），权重模 16.70
    #        res  ep3 0.6805 / 0.6312，权重模 16.67

    for kind in ("plain", "res"):
        print(f"  {kind} 末轮 tr_loss {res[kind][0][-1]['tr_loss']:.4f} / "
              f"val_acc {res[kind][0][-1]['va_acc']:.4f}")
    # 坦白讲：6 块太浅，两组 loss 差 0.003、val_acc 差 0.03，都落在噪声里（141 张验证集），
    # 不足以下结论。残差的价值不体现在"浅网络多涨两个点"，而在第 4 节的梯度稳定性 —— 深了才显形。
    # 另外注意 res 的 ep1 loss 更高（0.83 vs 0.68）：初始化时块≈恒等，输出分布跟 plain 不同；
    # 但它在 ep2 就把 val_acc 拉到 0.63，收敛更快。


# ============================================================
# 任务 6：形状不匹配 + ResNet18 解剖 + 结论
# ============================================================
def task6(dev):
    print("\n--- 任务 6: 不加捷径变换会怎样 / ResNet18 ---")

    class NoShort(nn.Module):
        """故意的错误示范：通道翻倍 + 下采样，却直接 f + x。"""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(128)
            self.conv2 = nn.Conv2d(128, 128, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(128)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            f = self.relu(self.bn1(self.conv1(x)))   # [N,64,56,56] → [N,128,28,28]
            f = self.bn2(self.conv2(f))              # [N,128,28,28]
            return self.relu(f + x)                  # ← x 还是 [N,64,56,56]，这里注定炸

    # 空8：用 NoShort 处理 torch.randn(2,64,56,56)，捕获 RuntimeError 并打印原文
    #   提示：try / except RuntimeError as e: print(...) ，打印 str(e) 全文
    #   期望：The size of tensor a (28) must match the size of tensor b (56)
    #         at non-singleton dimension 3
    #   注意报的是**空间维**（28 vs 56），不是通道维 —— 加法要求 shape 完全一致，
    #   先撞上的是被 stride=2 缩掉的 H/W（dim 3 是 W）。所以空1 的 (b) 分支不能省

    r18 = torchvision.models.resnet18(weights=None)   # 不要预训练权重，只要结构
    print(f"  ResNet18 总参数 {n_param(r18):,} | layer1[0] 是 {type(r18.layer1[0]).__name__}")
    for name, mod in [("conv1", r18.conv1), ("layer1", r18.layer1), ("layer2", r18.layer2),
                      ("layer3", r18.layer3), ("layer4", r18.layer4), ("fc", r18.fc)]:
        print(f"    {name:<7} {n_param(mod):>9,}")
    # 期望：总 11,689,512；conv1 9,408 / layer1 147,968 / layer2 525,568 /
    #      layer3 2,099,712 / layer4 8,393,728 / fc 513,000
    #   → layer4 一个 stage 吃掉 71.8% 的参数（通道 256→512 翻倍最狠）
    #   → layer2[0].downsample 就是 Conv2d(64,128,1,stride=2,bias=False) + BN(128)

    # 空9 结论：按「块怎么写 → 参数代价 → 为什么能深 → 实测看到什么 → 工程注意」写五条
    #   提示：每条一句话，其中"为什么能深"必须提到"加法节点反向是 1:1 分配"


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    tr, va, tl, vl = make_loaders()      # size=96，两类
    print("数据:", len(tr), len(va))       # 期望 613 141
    task2(dev)                           # 参数账
    task3(dev)                           # 初始化恒等性
    task4(dev)                           # 梯度 vs 深度（最慢，40 块要建 5 次网）
    task5(dev, tl, vl)                   # 真数据对比
    task6(dev)                           # 形状报错 + ResNet18 解剖


if __name__ == "__main__":
    main()
```
