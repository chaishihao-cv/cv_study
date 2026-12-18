# day13 详细讲义 · ResNet18 微调

> 剧本第 89 行：「day13 | ResNet 微调 | `day13_resnet_finetune.py` | 能加载预训练权重做迁移学习」
> 数据：`D:\cv_study\data\pets_voc`（train 613 / val 141，缩到 160×160）　｜　环境：RTX 3050 4GB / torch 2.4.1
> 备课实测：`notes/day13_prep_result.json`、`notes/day13_finetune_compare.png`

---

## 一、一句话结论

**微调不是"再训一遍"，而是"在别人已经站好的位置上，用很小的步长挪几步"——冻结什么、lr 给多大，这两件事决定它是白捡 0.85 还是直接崩回 0.6383。**

---

## 二、五条结论（能背出来才算过）

```text
① 迁的是什么：ImageNet 学到的通用视觉特征（浅层边缘/颜色 → 中层纹理 → 深层部件）。
   猫狗和 ImageNet 类别不同，但边缘纹理共用，所以换头 + 保留 backbone 就够。

② 三档冻结的代价（本机 2 类模型总参数 11,177,538）：
   scratch  全参训   11,177,538（100%）   —— 3 轮只能到 0.6383，即全猜狗基线
   head     只训 fc        1,026（0.009%）—— 3 轮 12 秒到 0.8511
   finetune layer3/4+fc 10,494,466（93.9%）—— lr=1e-4 到 0.8723，全场最好

③ 判定冻结是否生效只看一个数：sum(p.numel() for p in net.parameters() if p.requires_grad)。

④ 微调的 lr 必须比从零训小一个数量级：同结构同数据，lr=1e-4 得 0.8723，
   lr=1e-3 直接崩回 0.6383 —— 预训练权重被一步推平。

⑤ 冻结的 BN 必须手动 eval()：model.train() 会把整网切回 train，
   冻结层的 running stats 照样被改写，冻结等于白冻。
```

---

## 三、迁移学习到底在迁什么

把 ResNet18 拆开看，各 stage 学到的东西不一样：

```
conv1 + layer1  → 边缘、颜色块、简单纹理        （和任务几乎无关，谁都能用）
layer2          → 局部形状、角点
layer3          → 物体部件（耳朵、轮子、眼睛）
layer4          → 整体语义（"这是一只动物"）
fc              → 1000 个具体类别的打分
```

猫狗分类需要前四层，不需要 ImageNet 那 1000 个类别的打分。所以标准动作是：

```python
net = torchvision.models.resnet18(weights="IMAGENET1K_V1")   # 1. 拿预训练
net.fc = nn.Linear(512, 2)                                    # 2. 换头（2 类）
# 3. 选择性冻结 → 训练 → 存 best
```

换头之后 `fc` 是**随机初始化**的，前几轮它输出的梯度会很大；如果这时 backbone 也在大 lr 下更新，好权重会被这几轮大梯度冲掉——这就是第四节的 D 组。

---

## 四、换头与参数账

```python
net.fc = nn.Linear(512, 2)
```

`512` 是 `layer4` 输出的通道数（也是 `AdaptiveAvgPool2d(1)` 之后的特征维度），`2` 是猫狗。

| 版本 | 总参数 | fc 参数 |
|---|---|---|
| 1000 类（原生） | 11,689,512 | 513,000 = `512×1000 + 1000` |
| 2 类（换头后） | **11,177,538** | **1,026** = `512×2 + 2` |

- 少了 512,000 个参数，总参数只掉 4.4%，**因为参数几乎全在 backbone**；
- `layer4` 的占比从 71.8% 涨到 **75.1%**（分母变小了，分子还是 8,393,728）。

**这个账的意义**：换头几乎没有减少模型体积，但把"可学的东西"从 11.7M 参数缩到了 1,026（只训头时），这才是迁移学习的真正杠杆——**不是模型变小，而是搜索空间变小**。

---

## 五、三个开关，缺一个都不对

### 开关 1：`requires_grad`（决定谁参与更新）

```python
for p in net.parameters():
    p.requires_grad = False
for p in net.fc.parameters():
    p.requires_grad = True
```

优化器也要跟着只收可训参数：

```python
opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3)
```

`requires_grad=False` 的参数 `backward` 不会写 `.grad`，优化器即便拿到也不会更新（`grad is None` 时直接跳过），但**交进去更干净**，也避免 weight decay 把它们悄悄衰减掉。

### 开关 2：`BatchNorm.eval()`（决定统计量更不更新）

```python
def freeze_bn_eval(net):
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
```

每个 epoch 的顺序必须是：

```python
net.train()          # 整网切 train
freeze_bn_eval(net)  # ← 立刻把 BN 拉回 eval，否则冻结是假的
```

为什么：BN 在 `train()` 下会用**当前 batch** 的均值方差归一化，并把 `running_mean/var` 往这批数据上滑动。你冻结了权重，但 BN 的统计量还在被 613 张图反复改写——**权重没变，模型行为却变了**。

### 开关 3：分组 lr（新头可以大，backbone 必须小）

```python
opt = torch.optim.AdamW([
    {"params": backbone_params, "lr": 1e-4},   # 预训练部分：小步
    {"params": net.fc.parameters(), "lr": 1e-3},  # 新头：正常步长
], weight_decay=1e-2)
```

本日为了把变量压到一个（只比 lr），C/D 两组用单一 lr；真实项目里推荐分组。

---

## 六、四组实测（160×160 / batch 24 / 3 轮 / AdamW wd=1e-2）

| 组 | 可训参数 | lr | ep1 | ep2 | ep3 | 耗时 |
|---|---|---|---|---|---|---|
| A 从零训 | 11,177,538 | 3e-4 | 0.3617 | 0.6383 | 0.6383 | 12.6 s |
| B 只训头 | **1,026** | 1e-3 | 0.8156 | 0.8511 | 0.8369 | 11.7 s |
| C 微调 layer3/4 | 10,494,466 | **1e-4** | 0.7943 | 0.8511 | **0.8723** | 12.2 s |
| D 微调 layer3/4 | 10,494,466 | **1e-3** | 0.3617 | 0.6383 | 0.6383 | 12.1 s |

![四组 val_acc 与 train_loss 曲线](../notes/day13_finetune_compare.png)

读图要点：

1. **B 组开局就 0.8156** —— 一个没训过的头接在预训练 backbone 上，第一轮就远超"从零训 3 轮"的 A 组。这就是预训练送的。
2. **C 组的 loss 一路降到 0.1282**，acc 到 0.8723，是全场最好；但 train/val 差距在拉大（0.1282 vs 0.8369 的 B 更平衡），**已经在过拟合边缘**——数据只有 613 张。
3. **D 组和 A 组曲线几乎重合** —— 这不是巧合：`lr=1e-3` 的第一轮就把预训练权重推平了，之后等价于从零训。
4. 三条曲线都在 **0.6383** 这条虚线上方才有意义；A/D 的 ep2、ep3 正好压线，说明模型退化成了"全猜狗"。

---

## 七、lr 是迁移学习的命门

D 组为什么会崩？把 AdamW 的首步行为写出来：

```text
冷启动的 Adam：m̂ ≈ g，√v̂ ≈ |g| → 步长 ≈ lr · sign(g)
整条权重向量的位移 ≈ lr · √N = 1e-3 × √10,494,466 ≈ 3.24
```

而预训练权重的模大概在 **10~15** 这个量级。**一步就移动了 3 以上的距离，相当于把权重整体推走 20%~30%**，ImageNet 学到的精细特征直接没了。`lr=1e-4` 时位移约 0.32，才是"微调"。

这和 day11 那个"只恢复权重、优化器冷启动"的现象是同一个机制：**`lr·√N` 是 Adam 的冷启动步长下限**。所以：

| 场景 | 建议 lr |
|---|---|
| 新头（随机初始化） | 1e-3 |
| backbone 微调（已预训练） | 1e-4 ~ 1e-5 |
| BN 的 gamma/beta | 通常和 backbone 同档，或干脆也冻住 |

---

## 八、存 best 与推理三件套

day11 的 ckpt 结构这里直接复用，只是这次存的是"指标最好的那一版"：

```python
torch.save({"model": best_state, "arch": "resnet18", "num_classes": 2, "size": SIZE}, ck)
```

- 训练中每轮 `if va > best` 就 `{k: v.detach().clone() for k, v in net.state_dict().items()}` 留一份 —— **必须 clone**，否则存的是同一个张量的引用，会被后续训练改掉；
- 推理时三件套：

```python
net = build(False, "scratch").to(dev)
net.load_state_dict(torch.load(ck, map_location=dev)["model"], strict=True)
net.eval()
with torch.no_grad():
    ...
```

加载完**必须在验证集跑一遍**，acc 与日志里的 best 不一致就说明 buffer 或 `eval()` 有问题（day11 的教训）。

---

## 九、三个坑

| 坑 | 现象 | 正确做法 |
|---|---|---|
| 冻结了权重但没冻 BN | 训练中 val_acc 抖动、和"不冻"几乎没差 | 每个 epoch `train()` 之后立刻 `freeze_bn_eval(net)` |
| 微调用了 1e-3 | 第一轮 loss 就飙、acc 掉回基线 | backbone 用 1e-4，新头单独 1e-3 |
| 存 best 没 clone | 存下来的"best"其实是最后一轮的权重 | `{k: v.detach().clone() ...}` |
| 推理忘了 eval | 同一张图每次预测都不同（掐掉 90% 信息） | 三件套：`eval()` + `no_grad()` + `strict=True` |

---

## 十、面试话术

**Q：小数据集上怎么做迁移学习？**
A：三档按数据量选。数据很少（几百张）先只训头（本机 1,026 个参数，12 秒到 0.85）；数据中等解冻最后 1~2 个 stage，lr 降到 1e-4（本机到 0.8723）；数据量大或域差得远才全量微调甚至从零训。同时冻结时要把 BN 切 eval，否则 running stats 还是被改写。

**Q：微调时 lr 为什么要降一个数量级？**
A：预训练权重已经在好的极小值附近。Adam 冷启动步长约 `lr·√N`，`lr=1e-3`、N≈10.5M 时首步位移约 3.2，而权重的模只有 10~15 —— 一步推走两三成，预训练等于白搭。实测同结构 lr=1e-3 崩回 0.6383，lr=1e-4 到 0.8723。

**Q：怎么确认冻结生效了？**
A：数可训参数：`sum(p.numel() for p in net.parameters() if p.requires_grad)`。只训头是 1,026，解冻 layer3/4 是 10,494,466。另外看每个 epoch 后 BN 的 `running_mean` 有没有变。

---

## 十一、思考题

1. 为什么 `net.fc = nn.Linear(512, 2)` 之后，优化器要重新创建？
2. 只训头时，如果把 backbone 的 BN 留在 train 模式，val_acc 会怎么变？为什么？
3. 如果数据只有 50 张（每类 25 张），你会怎么改？冻结策略、lr、数据增强各调什么？

<details>
<summary>参考答案</summary>

1. PyTorch 的优化器在构造时就把参数对象的引用存进了 `param_groups`。换头之后原来的 `fc.weight` 对象已经被替换，旧优化器还在更新那个"已经不参与前向"的张量；而且冻结后要重新筛 `requires_grad` 的参数列表。
2. 会抖、且大概率变差：running stats 被小 batch 反复改写，eval 时用的统计量和训练时不一致；冻结的初衷（固定特征分布）被破坏。这也解释了为什么 `freeze_bn_eval` 必须在 `train()` 之后调用。
3. 冻结策略更保守（只训头，甚至把 fc 换成更强的 pooling + 线性）；lr 保持 1e-3（只有头在学）；数据增强加强（裁剪切得更狠、色彩抖动、随机擦除），并考虑 k 折交叉验证，因为 141 张验证集一张就是 0.7 个点。
</details>

---

## 附录：完整代码（逐段注释，可直接跑）

> 这一份就是 `stage3_pytorch/day13_resnet_finetune.py` 的全量内容。空位保留 `# 空N`，并写明"提示"和"期望"。
> 首次运行会下载 resnet18 预训练权重（44.7 MB），之后走本地缓存 `C:\Users\<你>\.cache\torch\hub\checkpoints`。

```python
# -*- coding: utf-8 -*-
"""
day13 · ResNet18 微调：把别人在 ImageNet 上学的东西搬到猫狗上

任务顺序：1 换头 + 参数账 → 2 三种冻结策略（各有多少可训参数）
        → 3 只训头（B 组，12 秒到 0.85） → 4 微调 layer3/4，对比 lr=1e-4 与 1e-3（D 组会毁权重）
        → 5 BN 的 train/eval 差异（单张图的两次预测） → 6 存 best + 推理三件套校验 + 结论
"""
import os, time

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---- 路径：全部从"脚本所在目录"反推，避免依赖当前工作目录 ----
DATA_ROOT = r"D:\cv_study\data\pets_voc"
HERE = os.path.dirname(os.path.abspath(__file__))      # stage3_pytorch
OUT_DIR = os.path.join(HERE, "..", "notes")
CKPT_DIR = os.path.join(OUT_DIR, "day13_ckpt")
os.makedirs(CKPT_DIR, exist_ok=True)

# 160 而不是 224：4GB 显存能跑 batch 24；3 轮是为了四组对比能在 1 分钟内跑完
SIZE, BS, EPOCHS = 160, 24, 3


def make_loaders():
    """train 用随机裁 + 翻转，val 必须确定性；loader 固定 generator 保证四组看到同样的批次。

    形状：一张图 → [3, 160, 160]；一个 batch → [24, 3, 160, 160]
    """
    tr_tf = transforms.Compose([
        transforms.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),   # 随机裁 70%~100% 再缩到 160
        transforms.RandomHorizontalFlip(),                      # 猫狗左右对称，翻转不改变类别
        transforms.ToTensor(),
        # 归一化必须和 ImageNet 预训练时一致，否则预训练权重看到的是"另一种分布"
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    va_tf = transforms.Compose([
        transforms.Resize(SIZE), transforms.CenterCrop(SIZE), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), tr_tf)   # 子目录名 → 类别
    va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), va_tf)
    g = torch.Generator(); g.manual_seed(1234)     # 固定洗牌：四组对比才干净
    return tr, va, DataLoader(tr, BS, shuffle=True, num_workers=0, generator=g), \
           DataLoader(va, BS, shuffle=False, num_workers=0)


def build(pretrained, mode):
    """搭一个 resnet18 并换头。

    pretrained=True  → 加载 ImageNet 权重（第一次会自动下载 44.7 MB）
    mode="scratch"   → 全部参数可训
    mode="head"      → 只训新的 fc
    mode="finetune"  → 训 layer3 + layer4 + fc，其余冻结
    """
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)

    # 空1：把 1000 类的头换成 2 类
    #   提示：net.fc = nn.Linear(512, 2)   ← 512 是 layer4 输出的通道数
    #   期望：换头后总参数 11,177,538（原 11,689,512 − 513,000 + 1,026）

    if mode == "head":
        # 空2：先把 backbone 全部冻结，再单独放开 fc
        #   提示：for p in net.parameters(): p.requires_grad = False
        #        再 for p in net.fc.parameters(): p.requires_grad = True
        #   期望：可训 1,026（fc.weight 512×2 + fc.bias 2）
        pass
    elif mode == "finetune":
        # 空3：全局冻结后，放开 layer3 / layer4 / fc
        #   提示：for m in (net.layer3, net.layer4, net.fc):
        #            for p in m.parameters(): p.requires_grad = True
        #   期望：可训 10,494,466（= 11,177,538 − 冻结的 conv1/bn1/layer1/layer2 共 683,072）
        pass
    return net


def freeze_bn_eval(net):
    """把每个 BatchNorm2d 强制切到 eval 模式。

    为什么：冻结的层不该更新 running stats，但 model.train() 会把整网切回 train，
    BN 就又开始用当前 batch 的均值方差改写 running_mean/var —— 冻结等于白冻。
    """
    # 空4：遍历 net.modules()，遇到 nn.BatchNorm2d 就 .eval()
    #   提示：isinstance(m, nn.BatchNorm2d) → m.eval()
    pass


def n_trainable(net):
    """数"可训练"的标量个数 —— 判断冻结是否生效的唯一可靠方式。"""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def run(tag, net, tl, vl, lr):
    """训 EPOCHS 轮，返回 (hist, 耗时, best_acc, best_state)。

    best_state 里存的是"每个参数张量的副本"，用于 cell 8 的存盘。
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(dev)                                   # 模型和数据必须在同一设备上
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=lr, weight_decay=1e-2)   # 只把可训参数交给优化器
    crit = nn.CrossEntropyLoss()
    hist, best, best_state, t0 = [], 0.0, None, time.time()

    for ep in range(1, EPOCHS + 1):
        net.train()                 # 切 train：让 dropout / BN 进入训练行为
        freeze_bn_eval(net)         # 关键：紧接着把 BN 拉回 eval，冻结才真的冻住
        ls = tot = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)     # [24,3,160,160] / [24]
            opt.zero_grad()
            loss = crit(net(x), y)          # net(x) → [24,2] logits
            loss.backward()                 # 只给 requires_grad=True 的参数写 .grad
            opt.step()
            ls += loss.item() * x.size(0); tot += x.size(0)   # 按样本数加权，末批不满也正确
        net.eval()                  # 评估：BN 用 running stats
        vc = vt = 0
        with torch.no_grad():       # 不建计算图，省显存也快
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                vc += (net(x).argmax(1) == y).sum().item(); vt += y.size(0)
        va = vc / vt
        hist.append(dict(ep=ep, tr_loss=round(ls / tot, 4), va_acc=round(va, 4)))
        if va > best:               # 只留指标最好的那一版
            best = va
            # clone 必须加：否则存的是同一块内存的引用，会被后续 epoch 改掉
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        print(f"  {tag:<16} ep{ep} tr_loss {ls/tot:.4f} val_acc {va:.4f}  {time.time()-t0:.1f}s")
    return hist, round(time.time() - t0, 1), best, best_state


# ============================================================
# 任务 1：换头 + 参数账
# ============================================================
def task1():
    print("\n--- 任务 1: 换头与参数账 ---")
    m1000 = torchvision.models.resnet18(weights=None)      # 只要结构，不下载
    total_1000 = sum(p.numel() for p in m1000.parameters())
    fc_1000 = m1000.fc.weight.numel() + m1000.fc.bias.numel()   # 512×1000 + 1000

    m2 = build(False, "scratch")                           # 换头后的结构
    total_2 = sum(p.numel() for p in m2.parameters())
    fc_2 = m2.fc.weight.numel() + m2.fc.bias.numel()       # 512×2 + 2

    print(f"  1000 类：总 {total_1000:,} | fc {fc_1000:,}")
    print(f"     2 类：总 {total_2:,} | fc {fc_2:,} | backbone {total_2 - fc_2:,}")
    print(f"  layer4 占比 {8393728 / total_2:.1%}")         # 分母变小，占比反而升高
    # 期望：11,689,512 / 513,000；11,177,538 / 1,026 / 11,176,512；layer4 占 75.1%


# ============================================================
# 任务 2：三种冻结策略各有多少可训参数
# ============================================================
def task2():
    print("\n--- 任务 2: 三种策略的可训参数 ---")
    for mode in ("scratch", "head", "finetune"):
        net = build(True, mode)                            # 这里要 pretrained=True 才符合真实场景
        total = sum(p.numel() for p in net.parameters())
        print(f"  {mode:<9} 可训 {n_trainable(net):>10,} / 总 {total:>10,}  "
              f"({n_trainable(net)/total:.3%})")
    # 期望：scratch 11,177,538 / head 1,026（0.009%）/ finetune 10,494,466（93.9%）


# ============================================================
# 任务 3~4：B 只训头 / C、D 微调（lr 对照）
# ============================================================
def task3_4(tl, vl):
    print("\n--- 任务 3: 只训头（B 组）---")
    torch.manual_seed(0)          # 四组用同一个种子，初始 fc 相同
    # 空5：搭 B 组并训练（lr=1e-3 足够，因为只有 fc 在学）
    #   提示：histB, secB, bestB, stateB = run("B_head_only", build(True, "head"), tl, vl, lr=1e-3)
    #   期望：0.8156 / 0.8511 / 0.8369，best 0.8511，约 12 s

    print("\n--- 任务 4: 微调 layer3/4，lr 对照 ---")
    # 空6：C 组 lr=1e-4、D 组 lr=1e-3，各 3 轮
    #   提示：两组都用 build(True, "finetune")，只是 lr 不同；各自 torch.manual_seed(0)
    #   期望：C 0.7943 / 0.8511 / 0.8723（best 0.8723，约 12 s）
    #        D 0.3617 / 0.6383 / 0.6383（best 0.6383 —— 预训练权重被 1e-3 毁掉，退回全猜狗基线）


# ============================================================
# 任务 5：BN 的 train / eval 差异
# ============================================================
def task5(vl):
    print("\n--- 任务 5: 同一张图，train() 与 eval() 的预测 ---")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xb, yb = next(iter(vl))
    one = xb[:1].to(dev)                      # 只取一张 → BN 的 batch 统计量就是"这张图自己"
    net = build(True, "scratch").to(dev)

    net.train()
    with torch.no_grad():
        p_train = net(one).softmax(1)[0]      # [2] 两类概率
    net.eval()
    with torch.no_grad():
        p_eval = net(one).softmax(1)[0]

    # 空7：把两种模式下的概率打印出来，并说明为什么不一样
    #   提示：p_train.tolist() / p_eval.tolist()
    #   期望（未训练的随机头，数值每次不同，但差距形态固定）：
    #     train() 约 [0.23, 0.77]，eval() 约 [0.07, 0.93]
    #   原因：batch=1 时 BN 用这一张自己的均值方差归一化，等于把激活压成标准正态，信息被抹掉；
    #        eval() 用训练期攒下的 running stats，才是真实推理口径。

    print("  train():", [round(v, 4) for v in p_train.tolist()])
    print("  eval() :", [round(v, 4) for v in p_eval.tolist()])


# ============================================================
# 任务 6：存 best + 推理三件套校验 + 结论
# ============================================================
def task6(vl, state):
    print("\n--- 任务 6: 存 best 并用推理三件套复现 ---")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = os.path.join(CKPT_DIR, "best_head.pt")

    # 空8：按 day11 的结构存 best，再新起一个模型加载回来，验证 acc 一致
    #   提示：torch.save({"model": state, "arch": "resnet18", "num_classes": 2, "size": SIZE}, ck)
    #        net = build(False, "scratch").to(dev)
    #        net.load_state_dict(torch.load(ck, map_location=dev)["model"], strict=True)
    #        net.eval() + with torch.no_grad() 跑 val
    #   期望：复现出来的 acc 与训练日志里的 best 完全一致

    # 空9 结论：按「迁移学什么 → 三档冻结各自代价 → lr 为什么必须降 → BN 为什么必须 eval → 工程落地」写五条


def main():
    print("device:", "cuda" if torch.cuda.is_available() else "cpu")
    tr, va, tl, vl = make_loaders()
    print("数据:", len(tr), len(va))          # 期望 613 141

    t0 = time.time()
    task1()                                   # 换头 + 参数账（不训练）
    task2()                                   # 三种策略的可训参数（不训练）
    task3_4(tl, vl)                           # B / C / D 三组训练（最慢，约 36 s）
    task5(vl)                                 # BN 模式对比（不训练）
    task6(vl, None)                           # 存盘 + 复现（需要把空5 的 stateB 传进来）
    print(f"\n总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
```
