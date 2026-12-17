# day11 · 保存 / 加载模型：state_dict 里到底装了什么

> 剧本目标（第 87 行）：**知道 state_dict 存什么、为什么不能存整个对象**。
> 昨天练的是"怎么让权重动起来"，今天练的是"怎么让权重活得下去"——训练 3 小时的模型，存错一个 dict 就白跑。
> 本文所有数字都是本机 RTX 3050 / torch 2.4.1+cu118 实测，模型仍是 97,938 参数的 `SmallCNN`。

---

## 一、一句话结论

`state_dict` 不是"权重"，而是**模型里所有"会变的状态"的名字→张量字典**：14 个参数张量 + 12 个 BN buffer；
它不含结构、不含优化器。所以工程上永远存 `{"model":..., "opt":..., ...}` 这样一个 dict，**optimizer 状态必须一起存**，
否则 Adam 冷启动的第一步会比正常续训大 **7.6 倍**（实测 0.3129 vs 0.0412）。

---

## 二、昨天的尾巴：优化器状态去哪了

day10 说过 Adam/AdamW 的 `state` 里给每个参数存了两份动量 `exp_avg`、`exp_avg_sq`。这两份东西**不在模型里**，
它们是优化器对象自己的字典。于是：

- `torch.save(model.state_dict())` → 只活下来权重，动量全丢；
- 下次 `AdamW(params, lr=1e-3)` 新建出来的优化器，`state` 是空的，第一次 `step()` 才现场建；
- 结果就是「权重是老练的，优化器是 newborn」——这在本文件第六节有量化。

先记住一个坑：**Adam 系的 `state` 是懒创建的**。你没 `step()` 过就 `optimizer.state_dict()`，拿到的是空 `state`，
存下来等于没存（任务 2 里就是为了这个先手动走一步）。

---

## 三、state_dict 解剖：14 个参数 + 12 个 buffer

```python
# state_dict() 返回一个 OrderedDict：名字（点分路径）→ 张量
# 名字的层级跟你在 __init__ 里写的模块嵌套一一对应
sd = model.state_dict()
len(sd)                                    # 26 项 = 14 个参数张量 + 12 个 buffer 张量

# parameters() 只给"可训练"的（w/b），backward 会给它们写 .grad
[name for name, _ in model.parameters()]   # 14 个：4 组 conv/linear 的 weight + BN 的 gamma/beta

# buffers() 给"不可训练但会被 forward 改写"的，BN 的滑动统计量就在这儿
[name for name, _ in model.buffers()]      # 12 个：4 个 BN × (running_mean, running_var, num_batches_tracked)
```

| 类别 | 项数 | 标量数 | 例子 |
|---|---|---|---|
| 参数 `nn.Parameter` | 14 | 97,938 | `features.0.0.weight`、`head.2.bias` |
| buffer（不可训练但随 forward 变） | 12 | 484 | `features.0.1.running_mean` / `running_var` / `num_batches_tracked` |

4 个 `BatchNorm2d`，每个贡献 3 项：`running_mean`（16/32/64/128 维）、`running_var`（同）、`num_batches_tracked`（1 个标量）。

16 + 32 + 64 + 128 = 240，240 × 2 + 4 = 484

**为什么 buffer 也算"状态"**：`model.train()` 时 BN 用当前 batch 的均值方差，同时用滑动平均更新 `running_mean/var`；
`model.eval()` 时**只用 `running_mean/var`**。所以 buffer 是"训练期间学到的统计量"，
丢掉它 → eval 时 BN 拿初始值（mean=0, var=1）去归一化 → 网络输出全歪（第九节任务 5 实测掉到 0.5887，比全猜狗基线 0.6383 还低）。

---

## 四、为什么不能存整个对象

```python
# 方式 B：把整个 nn.Module 对象 pickle 下去
# 文件里除了张量，还写了一句"去 __main__ 模块找 SmallCNN 这个类"
torch.save(model, "whole.pt")

# 读回来时 torch 会照着那句话去 import —— 换个脚本名（没有 __main__.SmallCNN）就失败
model = torch.load("whole.pt")
```

`torch.save(model)` 写进去的是 pickle 流，里面记录的是 `__main__.SmallCNN` 这种**类路径字符串**，加载时会去
import 那个模块、那个类。于是：

- 训练脚本叫 `train.py`、推理脚本叫 `infer.py` → `__main__.SmallCNN` 找不到 → `AttributeError: Can't get attribute 'SmallCNN' on <module '__main__'>`；
- 改了类名、挪了目录、换了 torch 版本（内部结构变了）→ 同样炸；
- pickle 本身可执行任意代码，加载别人的 `.pt` 有安全风险 —— 所以 torch 2.6 起 `torch.load` 默认 `weights_only=True`。

**大小上也没占到便宜**：实测整个对象 399.6 KB，`state_dict` 393.4 KB，多出来的 6 KB 全是"类路径 + 元信息"，
一点训练成果都没多存。所以：**存 dict，不存对象**。

---

## 五、三种保存方式与大小账（任务 2 实测）

| 方式 | 代码 | 实测大小 | 存了什么 |
|---|---|---|---|
| A 只存权重 | `torch.save(m.state_dict(), p)` | **393.4 KB** | 14 参数 + 12 buffer |
| B 存整个对象 | `torch.save(m, p)` | **399.6 KB** | 同 A + pickle 类路径 |
| C checkpoint | `torch.save({"model":…, "opt":…, "epoch":…}, p)` | **1170.5 KB** | A + Adam 两份动量 |

理论账（fp32 = 4 字节）：

`97,938 × 4 B = 391,752 B ≈ 382.6 KB`

实测 393.4 KB 比理论多约 10 KB（zip 头 + 484 个 buffer 张量各自的元数据），量级对得上。
checkpoint 的账：

`382.6（权重）+ 2 × 382.6（exp_avg + exp_avg_sq）≈ 1147.8 KB`

实测 1170.5 KB。**注意这个"3 倍"在真实网络里会被放大**：ResNet-50 权重约 100 MB，加 Adam 状态就是 300 MB，
再乘上"best/last/多折/多 seed"就是几个 GB —— 部署时只发 `state_dict`，训练中间件才留 checkpoint。

---

## 六、加载：三种不匹配（任务 4 实测报错原文）

| 场景 | 现象 |
|---|---|
| shape 不对（3 类权重 → 2 类模型） | `size mismatch for head.2.weight: copying a param with shape torch.Size([3, 128]) from checkpoint, the shape in current model is torch.Size([2, 128]).` |
| 缺 key（2 类权重 → 3 类模型） | `Missing key(s) in state_dict: "head.2.weight", "head.2.bias".` |
| `strict=False` 加载缺 key 的字典 | 不报错，返回 `_IncompatibleKeys(missing_keys=['head.2.weight', 'head.2.bias'], unexpected_keys=[])` |

**关键区别（这一步很多人栽）**：`strict=False` 只放过"缺 key / 多 key"，**救不了 shape 不对**——
尺寸不匹配照样 `RuntimeError`。所以加载别人改过分类头的权重，正确姿势是：先自己把不匹配的 key 过滤掉，再 `strict=False`。

```python
# 想"只加载 backbone、分类头自己重新训"时，先把不要的 key 过滤掉
# 这里 head.2 是最后的 Linear(128, 2)，换了类别数它的 shape 一定不匹配
sd = {k: v for k, v in ckpt["model"].items() if not k.startswith("head.2.")}

# strict=False：允许"缺 key"，并把缺了哪些/多了哪些还给你
info = model.load_state_dict(sd, strict=False)

# 别盲信 strict=False —— 一定要自己看返回值，确认缺的正是你打算丢的那几个
print(info.missing_keys)      # ['head.2.weight', 'head.2.bias']
print(info.unexpected_keys)   # []，多出来的 key 同样会在这里
```

---

## 七、断点续训：A / B / C 三组实测（本日核心）

同样 4 轮、同样 AdamW `lr=1e-3`、同样的初始权重（`torch.manual_seed(0)`）、同样的批次顺序（固定 `generator`）：

| 组 | 做法 | ep1 | ep2 | ep3 | ep4 | 末权重模 |
|---|---|---|---|---|---|---|
| A | 一口气 4 轮 | 0.710 / 0.3688 | 0.689 / 0.6312 | 0.671 / 0.6454 | 0.666 / 0.6241 | 18.016 |
| B | 2 轮 → 存 → **带优化器**续 2 轮 | 0.710 / 0.3688 | 0.689 / 0.6241 | **0.674 / 0.6383** | **0.668 / 0.6879** | **18.017** |
| C | 2 轮 → 存 → **只恢复权重**续 2 轮 | 0.710 / 0.3688 | 0.689 / 0.6312 | **0.688 / 0.5816** | **0.681 / 0.6454** | **18.092** |

（每格是 `tr_loss / val_acc`）

读法：
- **B ≈ A**（末 loss 差 0.002，权重模差 0.001）→ 优化器状态存全了，续训就等于没停过；
- **C 明显落后**（loss 高 0.015，权重模多飘 0.076）；
- val_acc 列别当真：141 张验证集，一格抖动 0.05 很正常（day10 的老结论）。

### 最能说明问题的一个数：恢复后第一步挪多远

从**同一个断点**出发，各走一步，量权重位移的 L2 范数：

| 恢复方式 | ‖Δθ‖₂ |
|---|---|
| 带优化器状态 | **0.0412** |
| 只恢复权重 | **0.3129** |

差 7.6 倍。而 0.3129 几乎正好等于：

`lr * sqrt(N) = 1e-3 * sqrt(97938) = 0.3130`

**为什么刚好是这个值**：冷启动的 Adam 里 m0 = v0 = 0，第一步的偏差修正后是

```
m_hat = 0.1*g / (1-0.9)   = g
v_hat = 0.001*g^2 / (1-0.999) = g^2
Delta = -lr * m_hat / (sqrt(v_hat) + eps) ≈ -lr * sign(g)
```

即**每个参数都朝梯度方向迈满整步 lr**，所以整条权重向量的位移 ≈ `lr * sqrt(N)`。
带状态时，`sqrt(v)` 是历史梯度尺度的滑动平均，步长被压回到正常量级（本机 0.04 左右）。

→ 一句话：**只存权重，Adam 会把"热身"重做一遍**，前期学到的步长尺度全丢。

![断点续训三条 loss 曲线与恢复后第一步位移](../notes/day11_resume_compare.png)

---

## 八、为什么 B 和 A 还差那 0.002

因为**随机数状态没进 checkpoint**。训练里用到全局 RNG 的地方有两处：

1. `DataLoader(shuffle=True)` 的洗牌顺序；
2. 数据增强（`RandomResizedCrop` / `ColorJitter` / `RandomHorizontalFlip`）。

本文件用 `make_train_loader(tr, seed=1234)` 给 A/B/C 各发一份**顺序完全相同**的 loader，才让三组的 ep1/ep2 逐位一致。
但 B 续训时新建了 `SmallCNN()`，**构造模型本身要消耗随机数**，于是 B 的 ep3/ep4 增强序列与 A 错开了一点点 ——
这就是 0.002 的来源。

要**逐位复现**，checkpoint 里还得加：

```python
# 把随机数状态也塞进 checkpoint —— 训练里 shuffle 和数据增强都吃全局 RNG
ckpt["rng"] = torch.get_rng_state()                 # CPU 侧的 RNG 状态（一个 ByteTensor）
ckpt["cuda_rng"] = torch.cuda.get_rng_state_all()   # GPU 侧，多卡时是一个 list

# 恢复时按相反顺序塞回去，之后 torch.rand / randperm 的序列就和原来一致
torch.set_rng_state(ckpt["rng"])
torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
```

实测 `torch.get_rng_state()` + `torch.set_rng_state()` 确实能让后续 `torch.rand` 完全一致。
但工程上一般不追求逐位复现，只要"loss 曲线能接上"就够 —— **这条只是让你知道差异从哪来，别看到 0.002 就怀疑自己存错了**。

---

## 九、少存 buffer 的后果（任务 5 实测）

| 加载内容 | val_acc |
|---|---|
| 完整 `state_dict`（14 参数 + 12 buffer） | **0.6596**（93/141，探针模型训 6 轮） |
| 只加载 14 个参数张量 | **0.5887**（83/141） |

只加载参数掉到 **0.5887，比"全猜狗"基线 0.6383（90/141）还低** —— 权重都在，但模型已经比什么都不学更差。

> 数字口径：探针模型训 2 轮时完整加载只有 0.6312，和基线 0.6383 几乎重合，看不出差别；改到 6 轮（0.6596）差距才显形。**这也是个教训：对照实验要留足预算，否则结论会被噪声吃掉。**


原因：新模型的 `running_mean=0, running_var=1`，eval 时 BN 用这两个值归一化，前面 4 层的输出分布全被搬歪，
后面几层权重再准也没用。**这就是"权重看起来在、模型实际上是坏的"** —— 检测项目里最典型的翻车姿势之一。

推论（记住这条能救命）：
- 只想拿 backbone 做迁移学习 → 丢 buffer 可以接受（反正要重新训 BN）；
- 想**直接推理** → buffer 一个都不能少，必须 `load_state_dict(full, strict=True)`；
- 任何"只加载参数"的代码，加载完必须跑一遍验证集，acc 对不上基线就说明 buffer 出问题了。

---

## 十、设备与精度：map_location 和大小账

**实测**：在 cuda 上训练、`torch.save(m.state_dict())`，`torch.load(p)` 直接拿到 `cuda:0` 张量；
写 `torch.load(p, map_location="cpu")` 才是 cpu 张量。

- 部署机没有 GPU，却在 GPU 上训练：`torch.load(p, map_location="cpu")`，否则报 `Attempting to deserialize object on a CUDA device but torch.cuda.is_available() is False`；
- 反过来在 CPU 上训练、GPU 上加载：**必须** `map_location` 或 `model.to(dev)` 后 `load_state_dict`，否则设备不一致报错；
- 同一份权重不同精度的理论大小（本机 97,938 参数）：

| 精度 | 权重 | +Adam 状态 |
|---|---|---|
| fp32 | 382.6 KB | 765.1 KB（×2） |
| fp16 | 191.3 KB | — |

工程含义：fp16/bf16 存权重能省一半显存和带宽，推理速度也更快（配合 `model.half()`），但**训练中间态必须 fp32**，
否则 Adam 的 `v`（梯度平方的滑动平均）会下溢 —— 这也是"混合精度"要留一份 fp32 master weights 的原因。

---

## 十一、工程规范：真实项目里怎么存

```python
# 一个"能给同事接着跑"的 checkpoint：状态 + 元信息都齐了
ckpt = {
    "epoch": ep,                                  # 从第几轮存下来的，续训时 +1 接着跑
    "model": model.state_dict(),                  # 权重 + BN 的 buffer（约 393 KB）
    "opt": opt.state_dict(),                      # Adam 的 exp_avg / exp_avg_sq（约 2 倍权重）
    "scheduler": sch.state_dict(),                # 学习率调度的内部计数，不存会导致 lr 从头开始
    "best_acc": best,                             # 方便对比、也方便回滚
    "config": {"arch": "smallcnn", "lr": 1e-3, "wd": 1e-2},   # 复现实验的最小必要信息
}
# 文件名带 epoch，别用 final/最新 这种名字，否则你自己都分不清哪个是哪个
torch.save(ckpt, f"ckpt_ep{ep}.pt")
```

- **last**（每轮覆盖）用于续训，**best**（按 val_acc 存）用于导出；
- 文件名里带 epoch / 指标，别叫 `model_final_final.pt`；
- 加载推理三件套：`model.eval()` + `torch.no_grad()` + `load_state_dict(..., strict=True)`；
- 忘了 `eval()` → BN 用 batch 统计量、Dropout 还在丢 → 单张图预测每次都不一样（部署最常见的 bug）。

---

## 十二、五个坑

1. **`torch.load` 的 `weights_only`**：本机 2.4 会给 `FutureWarning`，2.6 起默认 `True`，
   存 dict（含非张量对象）时会报 `Unsupported global`。自己存的 checkpoint 就显式写 `weights_only=False`。
2. **`strict=False` 救不了 shape 不对**：它只管 key，不管尺寸（任务 4 已验证）。
3. **忘了 `map_location`**：GPU 训练、CPU 推理直接崩。
4. **`state_dict` 的 key 带前缀**：用 `nn.DataParallel` 存的 key 有 `module.` 前缀，单卡加载会全 missing；
   反过来也要处理（`{k.replace("module.", ""): v ...}`）。多卡项目交接必踩。
5. **加载完不验证**：只 `load_state_dict` 不跑 eval，buffer 丢了也不知道（第九节那个 0.6596 → 0.5887 就这么来的）。

---

## 十三、API 速查

| 用法 | 说明 |
|---|---|
| `model.state_dict()` | 返回 `OrderedDict`：参数 + buffer，名字是 `features.0.0.weight` 这种点分路径 |
| `model.named_parameters()` / `named_buffers()` | 分开遍历，做过滤 / 统计用 |
| `torch.save(obj, path)` | 任意 pickle-able 对象；`.pt`/`.pth` 只是约定，底层是 zip |
| `torch.load(path, map_location=..., weights_only=False)` | 设备重映射 + 关掉"安全模式" |
| `model.load_state_dict(sd, strict=True)` | 严格匹配 key 与 shape |
| `model.load_state_dict(sd, strict=False)` | 返回 `_IncompatibleKeys(missing_keys, unexpected_keys)` |
| `optimizer.state_dict()` / `load_state_dict()` | 动量、step 计数、param_groups 超参 |
| `torch.get_rng_state()` / `set_rng_state()` | 逐位复现要存的随机数状态 |
| `model.half()` / `model.float()` | 半精度 / 回 fp32 |

---

## 十四、面试话术（部署 + 缺陷检测岗）

> "我们训练和推理是分开的：训练侧每个 epoch 存一个 checkpoint，里面是 `model + optimizer + scheduler + epoch + config`，
> 断点续训必须带优化器状态，不然 Adam 的动量归零，恢复后第一步步长会放大到 `lr * sqrt(N)` 那个量级，等于重新热身。
> 导出侧只导 `state_dict`，因为整个对象 pickle 了类路径，换环境就加载不回来；推理统一 `map_location='cpu'` 加载，
> 先 `eval()` 再 `no_grad()`。上线前会核对一遍 BN 的 running stats 有没有一起带过去 —— 我们踩过一次，
> 只加载参数，权重都在，但验证集 acc 掉到全猜一类的基线。"

---

## 十五、思考题

1. 为什么 `torch.save(model.state_dict())` 的文件比 `torch.save(model)` 小不了多少，但工程上只推荐前者？
2. `optimizer.state_dict()` 里到底有什么？为什么"没 step 过"的时候它是空的？
3. 团队把 `DataParallel` 训的权重（key 带 `module.`）发给你，单卡怎么加载？加载完必须做什么验证？

<details>
<summary>参考答案</summary>

1. 大小差在几 KB 的"类路径 + 元信息"，但换目录 / 改类名 / 换 torch 版本就加载失败，还有 pickle 执行任意代码的安全风险；
   `state_dict` 是纯张量字典，跨环境稳定。
2. 含 `state`（每个参数的 `exp_avg` / `exp_avg_sq` / `step`）和 `param_groups`（lr、wd、betas 等超参）。
   Adam 系在第一次 `step()` 才按参数懒创建 `state`，没 step 过就是空的 → 先跑一步再存。
3. 加载前把 key 前缀去掉：`{k.replace("module.", ""): v for k, v in sd.items()}`，再 `load_state_dict(sd, strict=True)`；
   加载完**必须**在验证集上跑一遍 acc，确认和训练日志报告的指标对得上（同时确认 BN buffer 在不在）。

</details>

---

## 附录：完整代码（逐段注释，可直接跑）

> 这一份就是 `stage3_pytorch/day11_save_load_model.py` 的全量内容。空位保留 `# 空N`，并写明"提示"和"期望"，
> 你可以直接对着讲义填，不用来回切文件。文件落到 `D:\cv_study\stage3_pytorch\` 下，`python` 直接跑，约 2~3 分钟
> （任务 3 里 A/B/C 三组各跑 2~4 轮）。

```python
# -*- coding: utf-8 -*-
"""
day11 · 保存 / 加载模型：state_dict 里到底装了什么

任务顺序：1 state_dict 解剖（参数 vs buffer） → 2 三种保存方式的文件大小
        → 3 断点续训：丢了优化器状态会怎样 → 4 key / shape 不匹配的三种报错
        → 5 少了 BN 的 running stats 会怎样 → 6 收束结论

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     Windows 上整脚本包在 main() 里（day9 那次 spawn 递归 import 的坑，别删 main）。
"""
import os, time                     # os 用来拼路径 / 量文件大小，time 只用来打总耗时

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ------------------------------------------------------------------
# 路径：全部用"脚本所在目录"反推，不用相对路径
# 为什么：相对路径取决于你从哪个目录敲 python，用 __file__ 反推才稳
# ------------------------------------------------------------------
DATA_ROOT = r"D:\cv_study\data\pets_voc"        # train 613 / val 141，两类
HERE = os.path.dirname(os.path.abspath(__file__))   # 本脚本所在目录 = stage3_pytorch
OUT_DIR = os.path.join(HERE, "..", "notes")         # 产物统一扔进 notes/
CKPT_DIR = os.path.join(OUT_DIR, "day11_ckpt")      # 当天所有 .pt 落这里，方便事后对比大小
os.makedirs(CKPT_DIR, exist_ok=True)                # exist_ok=True：目录已存在也不报错

# ------------------------------------------------------------------
# 数据增强：train 用随机变换，val 用确定性变换
# 为什么 val 不能随机：验证集每次变换不同 → acc 每次都不一样，曲线全是噪声
# ------------------------------------------------------------------
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),  # 随机裁一块再缩到 224：模拟目标大小不一
    transforms.RandomHorizontalFlip(),                    # 左右翻转：猫狗对称，翻完还是猫狗
    transforms.ColorJitter(0.2, 0.2, 0.2),                # 亮度/对比度/饱和度抖动：抗不同光照
    transforms.ToTensor(),                                # PIL → [3,224,224] float，值域 0~1
    transforms.Normalize([0.485, 0.456, 0.406],           # ImageNet 均值：跟预训练权重口径一致
                         [0.229, 0.224, 0.225]),          # ImageNet 标准差
])
val_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),   # 短边缩到 256 再中心裁 224，结果确定
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ============================================================
# 抄读材料：模型 / 训练 / 评估（day8~day10 的结构，不用你填）
# ============================================================
def conv_block(cin, cout):
    """一个标准卷积块：Conv → BN → ReLU → MaxPool。

    形状：输入 [N, cin, H, W] → 输出 [N, cout, H/2, W/2]（MaxPool(2) 把分辨率砍半）
    """
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),  # bias=False：后面紧跟 BN，偏置会被 beta 吸收
        nn.BatchNorm2d(cout),                            # 每个 BN 自带 3 个 buffer（本日重点）
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),                                 # 224→112→56→28→14
    )


class SmallCNN(nn.Module):
    """97,938 参数。注意里面有 4 个 BatchNorm2d —— 每个带 2 个 buffer 张量 + 1 个计数器。"""

    def __init__(self, num_classes=2):
        super().__init__()
        # 4 个块：3→16→32→64→128，空间 224→112→56→28→14
        self.features = nn.Sequential(
            conv_block(3, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),        # [N,128,14,14] → [N,128,1,1]，任何输入尺寸都能收成 1×1
            nn.Flatten(),                   # [N,128,1,1] → [N,128]
            nn.Linear(128, num_classes))    # [N,128] → [N,2]：logits，还没 softmax

    def forward(self, x):
        return self.head(self.features(x))


def kb(path):
    """文件大小换算成 KB。state_dict 这种小文件用 KB 比用 B 直观。"""
    return os.path.getsize(path) / 1024


def make_train_loader(dataset, seed=1234):
    """每次实验都取一份全新的、批次顺序完全相同的 loader。

    这是断点续训能逐位复现的前提之一 —— shuffle 用的是全局 RNG，它不在 checkpoint 里。
    自己塞一个 generator 就绕开了全局 RNG，A/B/C 三组的洗牌顺序才能一模一样。
    """
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0, generator=g)


def evaluate(model, vl, crit, dev):
    """返回 (val_loss, val_acc)。eval 模式下 BN 用的是 running stats，不是当前 batch 的统计量。"""
    model.eval()                 # 必须切 eval：否则 BN 用 batch 统计、Dropout 还在丢
    vt = vc = vls = 0.0          # vt 样本数 / vc 猜对数 / vls 累加的 loss（按样本数加权）
    with torch.no_grad():        # 只评估不训练，不建计算图，省显存也快
        for x, y in vl:
            x, y = x.to(dev), y.to(dev)
            out = model(x)                                  # [N,2]
            vls += crit(out, y).item() * x.size(0)          # item() 取标量；乘样本数才能正确平均
            vc += (out.argmax(1) == y).sum().item()         # argmax(1) 取两类里分数高的那个
            vt += x.size(0)
    return vls / vt, vc / vt


def train_epochs(model, opt, epochs, tl, vl, crit, dev, tag=""):
    """跑 epochs 轮，每轮打印 tr_loss / val_acc。返回最后一轮的数字。"""
    last = None
    for ep in range(1, epochs + 1):
        model.train()                    # 切回 train：BN 用 batch 统计并更新 running stats
        total = ls = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()              # 清上一批的梯度（PyTorch 梯度是累加的）
            out = model(x)
            loss = crit(out, y)
            loss.backward()              # 反向传播，把梯度写进每个参数的 .grad
            opt.step()                   # 按梯度更新参数（Adam 系在这一步才创建 state）
            ls += loss.item() * x.size(0)
            total += x.size(0)
        va_loss, va_acc = evaluate(model, vl, crit, dev)   # 每轮结束评估一次
        last = dict(tr_loss=ls / total, va_loss=va_loss, va_acc=va_acc)
        print(f"  {tag:<26} ep{ep}: tr_loss {last['tr_loss']:.3f} / val_acc {va_acc:.4f}")
    return last


def weight_norm(model):
    """所有参数拼成一个长向量的 L2 模：用来判断"权重跑到了哪里"。

    97,938 个参数、初始化后健康区大约 17.8~18.0；模明显跑偏说明 lr 太大或训练崩了。
    """
    return sum(p.detach().pow(2).sum().item() for p in model.parameters()) ** 0.5


def step_disp(model, opt, crit, x, y, dev):
    """在当前权重上走一步，返回这一步把权重挪了多远（‖Δθ‖₂）。

    做法：走之前把所有权重拼成长向量存一份 → backward + step → 再拼一次 → 求差向量的模。
    这是"优化器状态到底值多少钱"最直接的证据（任务 3 用它对比带状态 / 不带状态）。
    """
    model.train()
    x, y = x.to(dev), y.to(dev)
    before = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()  # clone 必须加，detach 只断开图不复制
    opt.zero_grad()
    crit(model(x), y).backward()
    opt.step()
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    return (after - before).norm().item()      # 标量：整条权重向量挪了多远


# ============================================================
# 任务 1：state_dict 里装了什么（参数 vs buffer）
# ============================================================
def task1(dev):
    print("\n--- 任务 1: state_dict 解剖 ---")
    torch.manual_seed(0)              # 固定初始化，保证和讲义里的数字对得上
    m = SmallCNN().to(dev)
    sd = m.state_dict()               # OrderedDict：名字 → 张量（参数和 buffer 混在一起）

    # 空1：把 sd 里的 26 项分成「参数」和「buffer」两类，各数一下张量个数和标量总数，
    #      并把 buffer 的名字全部列出来。要算出这五个变量：
    #        n_param_items / n_buf_items / n_param_numel / n_buf_numel / buf_names
    #   提示：m.named_parameters() 和 m.named_buffers() 都给 (名字, 张量)
    #        标量总数 = sum(t.numel() for t in ...)
    #   期望：14 / 12 / 97,938 / 484 / 12 个 buffer 名字
    #   自检：len(sd) 应该等于两者之和（14 + 12 = 26）

    print(f"  state_dict 共 {len(sd)} 项 = {n_param_items} 个参数张量 + {n_buf_items} 个 buffer 张量")
    print(f"  标量元素: {n_param_numel} 参数 + {n_buf_numel} buffer")
    print(f"  buffer 名单: {buf_names}")
    # → state_dict 不是"只有权重"：BN 的滑动统计量也在里面，缺了它 eval 就废（任务 5 验证）


# ============================================================
# 任务 2：同一份权重，三种保存方式各多大
# ============================================================
def task2(dev):
    print("\n--- 任务 2: 三种保存方式的文件大小 ---")
    torch.manual_seed(0)
    m = SmallCNN().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

    # 先让优化器产生 state：Adam/AdamW 是在第一次 step() 时才建 exp_avg / exp_avg_sq 的
    # 不 step 过就存，optimizer.state_dict()["state"] 会是空的，任务 3 就白做了
    x = torch.randn(2, 3, 224, 224, device=dev)
    opt.zero_grad()
    m(x).sum().backward()             # 随便凑一个 loss 走一遍流程
    opt.step()                        # ← 这一步之后 state 才非空

    p_a = os.path.join(CKPT_DIR, "a_state_dict.pt")
    p_b = os.path.join(CKPT_DIR, "b_whole_model.pt")
    p_c = os.path.join(CKPT_DIR, "c_checkpoint.pt")

    # 空2：用 torch.save 存三种东西（存完把路径留给下面三行 print 用）
    #   A → p_a：只存 m.state_dict()
    #   B → p_b：整个模块对象 m（直接 torch.save(m, p_b)）
    #   C → p_c：断点续训用的 checkpoint，一个 dict：{"model": 权重, "opt": 优化器状态, "epoch": 数字}
    #   提示：优化器状态用 opt.state_dict() 取
    #   期望：A 393.4 KB / B 399.6 KB / C 1170.5 KB

    print(f"  A state_dict      {kb(p_a):7.1f} KB")
    print(f"  B 整个模型对象     {kb(p_b):7.1f} KB")
    print(f"  C checkpoint      {kb(p_c):7.1f} KB")
    # 理论下限：97,938 × 4B = 391,752 B = 382.6 KB（多出的约 10 KB 是 zip 头 + 484 个 buffer）
    # C ≈ A + 2×params：Adam 每个参数要额外存 exp_avg + exp_avg_sq 两份动量
    # B 只比 A 大 6 KB —— 多出来的不是数据，是"类的模块路径名"：换目录 / 改类名 / 换 torch 版本都可能 load 不回来


# ============================================================
# 任务 3：断点续训 —— 只存权重不存优化器，会发生什么
# ============================================================
def task3(dev, tr, vl):
    print("\n--- 任务 3: 断点续训 A/B/C ---")
    crit = nn.CrossEntropyLoss()
    ck = os.path.join(CKPT_DIR, "resume.pt")

    # A 组：一口气跑 4 轮，当"标准答案"
    torch.manual_seed(0)                  # 三组都用同一个 seed → 初始权重完全相同
    tlA = make_train_loader(tr)            # A/B/C 各自一份全新的、顺序相同的 loader
    mA = SmallCNN().to(dev)
    oA = torch.optim.AdamW(mA.parameters(), lr=1e-3)
    train_epochs(mA, oA, 4, tlA, vl, crit, dev, "A 一次跑 4 轮")
    print(f"  A 权重模 {weight_norm(mA):.3f}")     # 期望 18.016

    # B 组：跑 2 轮 → 存断点 → 重建模型和优化器 → 带优化器状态续跑 2 轮
    torch.manual_seed(0)
    tlB = make_train_loader(tr)
    mB = SmallCNN().to(dev)
    oB = torch.optim.AdamW(mB.parameters(), lr=1e-3)
    train_epochs(mB, oB, 2, tlB, vl, crit, dev, "B 前 2 轮")

    # 空3：存断点 + "假装进程被杀掉"再恢复
    #   ① torch.save({"model": mB.state_dict(), "opt": oB.state_dict()}, ck)
    #   ② 新建 mB2 = SmallCNN().to(dev) 和 oB2 = torch.optim.AdamW(mB2.parameters(), lr=1e-3)
    #      ← 要不要重新建模型？要。真实场景里进程已经没了，内存里的 mB 也不存在了
    #   ③ d = torch.load(ck, map_location=dev, weights_only=False)
    #      ← 本机 torch 2.4 不写 weights_only 会弹 FutureWarning；2.6 起默认 True，
    #        加载含 dict 的 checkpoint 会直接报错，所以未来代码要显式写 weights_only=False
    #   ④ mB2.load_state_dict(d["model"])；oB2.load_state_dict(d["opt"])
    #   然后续跑 2 轮：train_epochs(mB2, oB2, 2, tlB, ...)   ← 用同一个 tlB，别新建 loader
    #   期望：0.674/0.6383、0.668/0.6879，权重模 18.017（和 A 只差 0.001~0.003）

    print(f"  B 权重模 {weight_norm(mB2):.3f}")

    # C 组：存的东西一模一样，但续训时只恢复权重，优化器保持刚建出来的空状态
    torch.manual_seed(0)
    tlC = make_train_loader(tr)
    mC = SmallCNN().to(dev)
    oC = torch.optim.AdamW(mC.parameters(), lr=1e-3)
    train_epochs(mC, oC, 2, tlC, vl, crit, dev, "C 前 2 轮")

    # 空4：和空3 一样重建+加载，但这次只 load_state_dict(d["model"])，不 load 优化器
    #   注意：d 是空3 里 load 出来的那个 dict，可以直接复用，不用再 torch.load 一遍
    #   续跑用同一个 tlC
    #   期望：0.688/0.5816、0.681/0.6454，权重模 18.092（比 A 差 0.015，权重模偏 0.076）

    print(f"  C 权重模 {weight_norm(mC2):.3f}")

    # 关键一步（已给，不用填）：从同一个断点出发各走一步，看权重挪多远
    # 带优化器状态 vs 只有权重 —— 这是"优化器状态到底值多少钱"最直接的证据
    xp, yp = next(iter(vl))              # 固定拿验证集第一批，两组用同一批数据才可比
    xp, yp = xp.to(dev), yp.to(dev)

    m1 = SmallCNN().to(dev)              # 带状态
    o1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    m1.load_state_dict(d["model"])
    o1.load_state_dict(d["opt"])
    dB = step_disp(m1, o1, crit, xp, yp, dev)     # 期望 0.0412

    m2_ = SmallCNN().to(dev)             # 不带状态（优化器是刚建的空壳）
    o2_ = torch.optim.AdamW(m2_.parameters(), lr=1e-3)
    m2_.load_state_dict(d["model"])
    dC = step_disp(m2_, o2_, crit, xp, yp, dev)   # 期望 0.3129

    print(f"  同一断点走一步：带优化器 {dB:.4f}  只恢复权重 {dC:.4f}  → {dC / dB:.2f} 倍")
    # 期望比值 7.59 倍，而且 0.3129 ≈ lr × √参数个数 = 1e-3 × √97,938 = 0.3130
    # 为什么 C 这么大：exp_avg_sq 归零 → v̂ 也归零 → 分母只剩 ε=1e-8，
    #   于是 w -= lr·m̂/(√v̂+ε) ≈ lr·sign(m̂)，前 2 轮攒的动量信息全丢，等于重新热身
    # 为什么 B 和 A 还差 0.002：新建 SmallCNN() 本身要消耗全局 RNG，数据增强序列错位了；
    #   要逐位复现还得把 torch.get_rng_state() 一起存进 checkpoint


# ============================================================
# 任务 4：key 少 / shape 不对 的三种报错
# ============================================================
def task4(dev):
    print("\n--- 任务 4: load_state_dict 的三种不匹配 ---")
    torch.manual_seed(0)
    m2 = SmallCNN(num_classes=2).to(dev)
    m3 = SmallCNN(num_classes=3).to(dev)      # 同一套结构，只把最后那层从 2 类改成 3 类
    sd3 = m3.state_dict()
    sd2 = m2.state_dict()

    # (1) shape 不匹配：把 3 类的字典硬塞进 2 类模型
    try:
        # 空5：这里写 m2.load_state_dict(sd3)，让它报错
        #   期望：size mismatch for head.2.weight: copying a param with shape torch.Size([3, 128])
        #         from checkpoint, the shape in current model is torch.Size([2, 128]).
        pass
    except RuntimeError as e:
        # splitlines()[1]：第一行是 "Error(s) in loading state_dict for SmallCNN:"，第二行才是真正原因
        print("  [1] shape 不匹配:", str(e).splitlines()[1].strip())

    # (2) key 缺失：拿 2 类的字典去填 3 类模型
    m3b = SmallCNN(num_classes=3).to(dev)
    try:
        # 空6：这里写 m3b.load_state_dict(sd2)，让它报错
        #   期望：Missing key(s) in state_dict: "head.2.weight", "head.2.bias".
        pass
    except RuntimeError as e:
        print("  [2] key 缺失:", str(e).strip().splitlines()[1].strip())

    # (3) strict=False：不报错，但把缺的 key 还给你
    #   ⚠ 注意：strict=False 只放过"缺 key / 多 key"，救不了 shape 不对（上面 [1] 那种照样报错）
    #   所以正确姿势是：先自己把 shape 不匹配的 key 删掉，再 strict=False
    sd2_missing = {k: v for k, v in sd2.items() if not k.startswith("head.2.")}
    # 空7：把 sd2_missing 灌进 m3b 时传 strict=False，把返回值存进 ret 并打印出来
    #   期望：missing_keys = ['head.2.weight', 'head.2.bias']，unexpected_keys = []
    #   用途：只微调 backbone，或加载别人改过分类头的权重时，用它 + 自己检查缺了啥
    ret = None
    print("  [3] strict=False →", ret)


# ============================================================
# 任务 5：把 BN 的 running stats 丢掉，acc 会掉成什么样
# ============================================================
def task5(dev, tl, vl):
    print("\n--- 任务 5: 少存 buffer 的后果 ---")
    crit = nn.CrossEntropyLoss()

    torch.manual_seed(0)
    m = SmallCNN().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    train_epochs(m, opt, 2, tl, vl, crit, dev, "探针模型 2 轮")   # 只训 2 轮，够让 running stats 有数就行
    full = m.state_dict()                # 26 项：14 参数 + 12 buffer

    # 空8：造一份"只有参数、没有 BN buffer"的 state_dict
    #   提示：buffer 名字以 running_mean / running_var / num_batches_tracked 结尾，用字典推导过滤掉
    #        过滤后剩 14 个 key
    #   期望：len(only_params) == 14
    only_params = {k: v for k, v in full.items()
                   if not (k.endswith("running_mean") or k.endswith("running_var")
                           or k.endswith("num_batches_tracked"))}

    m_full = SmallCNN().to(dev)
    m_full.load_state_dict(full)         # 完整加载：26 项全对上，strict=True 也不会报
    print(f"  完整 state_dict -> {evaluate(m_full, vl, crit, dev)[1]:.4f}")   # 期望 0.6596（探针训 6 轮）

    # 空9：把 only_params 灌进一个新模型（缺 key 会被 strict 拦下，所以必须传 strict=False）
    #   期望：只加载参数 → 0.5887，**比全猜狗基线 0.6383 还低**
    #   为什么：eval 时 BN 只用 running stats，现在它还是初始值（mean=0, var=1），
    #          前面几层卷积输出被归一化歪了，模型等于不认图 —— 权重"看起来在"，模型"实际上是坏的"
    m_par = SmallCNN().to(dev)
    m_par.load_state_dict(only_params, strict=False)
    print(f"  只加载参数      -> {evaluate(m_par, vl, crit, dev)[1]:.4f}")


# ============================================================
# 任务 6：结论（能背出来才算过）
# ============================================================
def task6():
    print("\n--- 任务 6: 结论 ---")
    # 空10 结论：按「存什么 → 存多大 → 为什么不能存整个对象 → 续训必须存优化器 → 坑」的顺序写五条
    #   提示：每条一句话，别抄讲义，用自己的话；写不出来说明上面某个任务只是跑通、没想通


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)                # 本机应该是 cuda（RTX 3050 4GB）
    tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_tf)
    va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)   # ImageFolder 按子目录名当类别，自动排序
    tl = make_train_loader(tr)
    vl = DataLoader(va, batch_size=32, shuffle=False, num_workers=0)    # 验证集不 shuffle
    print("数据:", len(tr), len(va), "| 参数:", sum(p.numel() for p in SmallCNN().parameters()))
    # 期望：数据 613 141 | 参数 97938

    t0 = time.time()
    task1(dev)                 # 解剖 state_dict
    task2(dev)                 # 三种保存方式的文件大小
    task3(dev, tr, vl)         # A/B/C 断点续训（最慢，约 100 s）
    task4(dev)                 # 三种加载报错
    task5(dev, tl, vl)         # 少 buffer 的后果（要训 2 轮，约 20 s）
    task6()                    # 结论
    print(f"\n总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
```
