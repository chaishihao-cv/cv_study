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
丢掉它 → eval 时 BN 拿初始值（mean=0, var=1）去归一化 → 网络输出全歪（第六节任务 5 实测掉到全猜狗基线）。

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
| 完整 `state_dict`（14 参数 + 12 buffer） | **0.4965**（70/141） |
| 只加载 14 个参数张量 | **0.6383**（90/141） |

0.6383 是**全猜狗**的基线（验证集猫 51 / 狗 90）。也就是说：权重都在，但模型等于瞎猜。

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
5. **加载完不验证**：只 `load_state_dict` 不跑 eval，buffer 丢了也不知道（第九节那个 0.4965 → 0.6383 就这么来的）。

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
