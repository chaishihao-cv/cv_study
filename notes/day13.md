# day13 · ResNet18 微调（在别人站好的位置上，用很小的步长挪几步）

> 日期：2026-12-21　｜　脚本：`stage3_pytorch/day13_resnet_finetune.py`（9 个空，全部填完）
> 数据：`D:\cv_study\data\pets_voc`（train 613 / val 141，160×160）
> 环境：RTX 3050 Laptop 4GB / torch 2.4.1+cu118 / torchvision 0.19.1 / Python 3.12.4
> 本次运行日志：`notes/day13_run_log.txt`（全脚本 38.9 s；四组各 3 轮，单组约 12 s）
> 预训练权重：`resnet18(weights="IMAGENET1K_V1")`，44.7 MB，已缓存在 `C:\Users\28191\.cache\torch\hub\checkpoints`

---

## 一、今天到底做了什么

六个任务、九个空，从"换头"到"用 12 秒证明预训练是白捡的"，再到"lr 太大能把预训练权重一步推平"。

| 任务 | 做的事 | 本次实测 |
|---|---|---|
| 1 | 换头 `nn.Linear(512, 2)` + 参数账 | 总 11,689,512 → **11,177,538**；fc 513,000 → **1,026**；layer4 占 **75.1%** |
| 2 | 三种冻结策略的可训参数 | 11,177,538 / **1,026**（0.009%） / **10,494,466**（93.9%） |
| 3 | B 组：只训头（lr=1e-3） | 0.7801 / 0.8369 / **0.8440**，best 0.8440，11.3 s |
| 4 | C/D 组：微调 layer3+4，lr 1e-4 vs 1e-3 | C 最高 **0.8865**（ep1）；D 全轮 **0.6383**（= 全猜狗基线） |
| 5 | 同一张图，BN train() vs eval() | train `[0.5272, 0.4728]`；eval `[0.4955, 0.5045]` |
| 6 | 存 best + 推理三件套复现 + 五条结论 | `acc: 0.8440` = B 组 best，完全一致 |

跑一遍：

```powershell
Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
cd D:\cv_study
& D:\Anaconda\anaconda3\python.exe stage3_pytorch\day13_resnet_finetune.py
```

---

## 二、结论（五条，能背出来才算过）

```text
① 迁移学什么：迁的是 ImageNet 上学到的通用视觉特征（边缘→纹理→部件→语义），
   不是那 1000 个类别的打分表。换头（fc 512→2）只动 1,026 个参数，占 0.009%
   —— 省的不是体积，是搜索空间。

② 三档冻结的代价（可训参数 11,177,538 / 1,026 / 10,494,466）：
   scratch 3 轮停在 0.6383（=全猜狗基线）；只训头 12 秒到 0.8440；
   解冻 layer3/4 到 0.8865。数据越少越该冻，冻结与否只看 n_trainable()。

③ lr 为什么必须降：预训练权重已在好的极小值附近，Adam 冷启动步长 ≈ lr·√N，
   lr=1e-3 时首步位移 ≈ 1e-3×√10,494,466 ≈ 3.2，而权重模才 10~15 ——
   一步推走两三成，预训练直接没了，退回 0.6383；降到 1e-4 才是"微调"。

④ BN 为什么必须 eval：model.train() 会把整网切回 train，冻结层的 running_mean/var
   仍被每个 batch 改写 —— 权重没变但模型行为变了，冻结等于白冻；
   所以每个 epoch 要 net.train() 之后立刻 freeze_bn_eval(net)。

⑤ 工程落地：① 优化器只收 requires_grad=True 的参数；
   ② 存 best 要 {k: v.detach().clone()}，否则存的是引用会被后续 epoch 盖掉；
   ③ 推理三件套 eval() + no_grad() + load_state_dict(strict=True)，
   加载完在 val 上复现的 acc 必须与日志里的 best 完全一致。
```

---

## 三、换头与参数账

```python
net = torchvision.models.resnet18(weights="IMAGENET1K_V1")   # 1. 拿预训练（44.7 MB）
net.fc = nn.Linear(512, 2)                                    # 2. 换头（512 = layer4 输出通道）
# 3. 选择性冻结 → 训练 → 存 best
```

| 版本 | 总参数 | fc 参数 | 备注 |
|---|---|---|---|
| 1000 类（原生） | 11,689,512 | 513,000 = 512×1000 + 1000 | layer4 占 71.8% |
| 2 类（换头后） | **11,177,538** | **1,026** = 512×2 + 2 | layer4 占 **75.1%**（分母变小） |

`backbone = 11,176,512`。换头只删掉 51.2 万个参数（4.4%），**模型体积几乎没变，但"可学的东西"从 11.7M 缩到 1,026（只训头时）**——这才是迁移学习的杠杆。

### layer4 的 8,393,728 怎么来的

layer4 由 2 个 Block 组成，每个 3×3 卷积是 `512×512×9 = 2,359,296`：

```text
layer4[0] BasicBlock(256→512, s=2)                               3,673,088
  conv1 512×256×9 = 1,179,648     bn1 1,024
  conv2 512×512×9 = 2,359,296     bn2 1,024
  shortcut 1×1: 512×256 = 131,072 + BN 1,024 = 132,096   ← 翻通道 + 下采样要付门票
layer4[1] BasicBlock(512→512, s=1)                               4,720,640
  conv1 512×512×9 = 2,359,296     bn1 1,024
  conv2 512×512×9 = 2,359,296     bn2 1,024
  shortcut = Identity → 0                                ← 通道/尺寸都没变，零参数
合计 3,673,088 + 4,720,640 = 8,393,728   （3 个 512×512×9 的卷积占 84.3%）
```

参数量与通道数的平方成正比：`64²×9=36,864` → `512²×9=2,359,296`（×64）。所以最后一个 stage 吃掉 75%。

---

## 四、三个开关

### 开关 1：`requires_grad`（谁参与更新）

```python
for p in net.parameters(): p.requires_grad = False          # 先全局冻结
for p in net.fc.parameters(): p.requires_grad = True        # 模式 "head"
# 或
for m in (net.layer3, net.layer4, net.fc):
    for p in m.parameters(): p.requires_grad = True         # 模式 "finetune"
```

判定冻结是否生效，**只看一个数**：

```python
sum(p.numel() for p in net.parameters() if p.requires_grad)
```

优化器也只收可训参数：`AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)`。

### 开关 2：`freeze_bn_eval`（BN 的统计量不许动）

```python
def freeze_bn_eval(net):
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
```

每个 epoch 的顺序必须是 **先 `net.train()`，再 `freeze_bn_eval(net)`**（反了等于白做）。

- `train()` 模式：BN 用当前 batch 的均值方差归一化，并滑动更新 `running_mean/var`；
- `eval()` 模式：用训练期攒下的 running stats，不更新。

`model.train()` 是整网一刀切：冻结的 backbone 权重虽然不动了，BN 的 running stats 却还在被猫狗数据（160×160、613 张）改写 → **权重没变，模型行为变了，冻结等于白冻**。

### 开关 3：lr（新头可以大，backbone 必须小）

| 组 | 可训参数 | lr（单一 lr） | 本日结果 |
|---|---|---|---|
| A 从零训 | 11,177,538 | 3e-4 | 停在 0.6383（=全猜狗） |
| B 只训头 | 1,026 | 1e-3 | best **0.8440** |
| C 微调 layer3/4 | 10,494,466 | **1e-4** | best **0.8865** |
| D 微调 layer3/4 | 10,494,466 | **1e-3** | 全轮 **0.6383** |

---

## 五、四组实测（本次运行，`day13_run_log.txt`）

| 组 | ep1 tr_loss / val_acc | ep2 | ep3 | best | 耗时 |
|---|---|---|---|---|---|
| B 只训头 | 0.4463 / 0.7801 | 0.2711 / 0.8369 | 0.2432 / **0.8440** | 0.8440 | 11.3 s |
| C 微调 1e-4 | 0.4214 / **0.8865** | 0.1863 / 0.8156 | 0.1173 / 0.8085 | 0.8865 | 12.4 s |
| D 微调 1e-3 | 0.7964 / 0.6383 | 0.6964 / 0.6383 | 0.6927 / 0.6383 | 0.6383 | 12.5 s |

![四组 loss/acc 对比（备课图，本次数值略有抖动）](../notes/day13_finetune_compare.png)

读法：

1. **B 组开局 0.78，3 轮 11 秒到 0.844**：一个**随机初始化的头**接在预训练 backbone 上，立刻远超从零训 3 轮的 0.6383 —— 这就是预训练白送的。
2. **C 组 best 出现在 ep1（0.8865），之后 acc 回落、train loss 一路降到 0.1173** —— 已经在过拟合：613 张图、千万级可训参数，3 轮就记住训练集了。**"best 不在最后一轮"正是要存 best 的原因。**
3. **D 组 3 轮全部 0.6383、loss 卡在 0.69**：不是没学，是 `lr=1e-3` 的第一步就把预训练权重推平了，之后等价于从零训（3 轮从零训只能到全猜狗基线）。
4. 备课实测（`day13_prep_result.json`）里 C 是 0.8723；本次是 0.8865。差别来自 GPU 上浮点运算顺序不固定 + 种子只在 B 组前设了 `manual_seed(0)` —— 差 1~2 个点属于正常抖动，**结论方向一致**（1e-4 好、1e-3 毁权重）。

---

## 六、BN 的 train / eval（任务 5）

同一张图 `xb[:1]`（batch=1）、未训练的随机头：

```text
train(): [0.5272, 0.4728]
eval() : [0.4955, 0.5045]
```

- `train()`：BN 用**这张图自己**的均值方差归一化 → 每个通道被压成均值 0、方差 1，信息被抹掉一截；
- `eval()`：用 ImageNet 训练期攒下的 running stats → 才是真实推理时看到的尺度。

数值与讲义里的 `[0.23, 0.77]` 不同是正常的：fc 是随机初始化的，种子一变数值就变；要看的只是**两种模式给出的概率不一样**。

---

## 七、存 best 与推理三件套（任务 6）

```python
torch.save({"model": state, "arch": "resnet18", "num_classes": 2, "size": SIZE}, ck)
net = build(False, "scratch").to(dev)
net.load_state_dict(torch.load(ck, map_location=dev)["model"], strict=True)
net.eval()
with torch.no_grad():
    ...  # 统计 correct / total
print(f"  acc: {correct / total:.4f}")     # → 0.8440
```

`acc: 0.8440` 与 B 组日志里的 best 完全一致 → 存盘、加载、推理三件套都对了。

> 注：`best_state` 必须 `v.detach().clone()`；`torch.load` 的 `weights_only=False` FutureWarning 无害，可改 `weights_only=True` 消掉。

---

## 八、今天踩的坑（4 个）

| 坑 | 症状 | 正确做法 |
|---|---|---|
| 空3 漏了"先全局冻结" | 任务2 `finetune 可训 11,177,538 (100%)`，不是 10,494,466 | `mode=="finetune"` 里先 `for p in net.parameters(): p.requires_grad=False`，再放开 layer3/4/fc |
| 空8 没把 state 传进去 | `TypeError: expected state_dict to be dict-like, got <class 'NoneType'>` | `task3_4` 末尾 `return stateB`；`main()` 里 `stateB = task3_4(tl, vl)`，`task6(vl, stateB)` |
| acc 累加了 6 个"每批准确率" | 打印 `acc: 5.0655` | 累加"答对的张数"再除以总张数：`correct += (net(xb).argmax(1)==yb).sum().item(); total += yb.size(0)` |
| `print(net.fc)` 留在 `build()` 里 | 每个任务都多打一行 Linear(...) | 删掉调试打印 |

---

## 九、面试话术（三问三答）

**Q1：小数据集上怎么做迁移学习？**
A：三档按数据量选。数据很少（几百张）先只训头（本机 1,026 个参数、11 秒到 0.844）；数据中等解冻最后 1~2 个 stage、lr 降到 1e-4（本机 0.8865）；数据量大或域差得远才全量微调甚至从零训。冻结时要把 BN 切 eval，否则 running stats 照样被改写。

**Q2：微调时 lr 为什么要降一个数量级？**
A：预训练权重已经在好的极小值附近。Adam 冷启动步长约 `lr·√N`，`lr=1e-3`、N≈10.5M 时首步位移约 3.2，权重模只有 10~15 —— 一步推走两三成，预训练等于白搭。实测同结构 lr=1e-3 崩回 0.6383，lr=1e-4 到 0.8865。

**Q3：怎么确认冻结生效了？**
A：数可训参数 `sum(p.numel() for p in net.parameters() if p.requires_grad)`：只训头 1,026，解冻 layer3/4 10,494,466，没冻 11,177,538。再看每个 epoch 后 BN 的 `running_mean` 有没有变。

---

## 十、待办

- [x] 9 个空全填，脚本从头跑到尾（38.9 s）
- [x] 任务 1：11,177,538 / 1,026 / layer4 75.1%
- [x] 任务 2：三档可训数 11,177,538 / 1,026 / 10,494,466
- [x] 任务 3：B 组 3 轮 best 0.8440
- [x] 任务 4：C（1e-4）0.8865 vs D（1e-3）0.6383
- [x] 任务 5：BN 两种模式概率不同
- [x] 任务 6：复现 acc 0.8440 = best
- [x] 空9 五条结论能背
- [ ] 复跑一次 C/D 前各加 `torch.manual_seed(0)`，验证 0.8865 / 0.6383 是否稳定
- [ ] 想消掉 FutureWarning：`torch.load(..., weights_only=True)`