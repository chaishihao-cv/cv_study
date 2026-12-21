# day13 提问全录 · ResNet18 微调

> 日期：2026-12-21　｜　记录：这一天从"空9 结论怎么写"一路问到"layer4 参数怎么算""freeze_bn_eval 是什么"的全部问答
> 用法：只当速查表看，不要背；能用自己的话复述加粗那一句，就算过。

---

## 一、概念层

**Q1：ImageNet 是什么？**
一个超大规模图像数据集（原始 2 万+ 类、1400 多万张；竞赛用的子集 ImageNet-1k 是 1000 类、128 万训练 + 5 万验证）。2012 年 AlexNet 在这上面夺冠，确立了 CNN 路线；ResNet 2015 年 top-5 错误率做到 3.57%。对你这天只有一句话的意义：**`weights="IMAGENET1K_V1"` 就是"在 ImageNet-1k 上训好的第一版权重"**；`fc: Linear(512,1000)` 的 1000 就是它的类别数；那 6 个归一化常数（均值 0.485/0.456/0.406、标准差 0.229/0.224/0.225）是 ImageNet 全集的统计量，**归一化必须和预训练一致**。它提供的是"怎么看图"的能力，不是"看什么"的答案。

**Q2：backbone 是什么？**
**主干网络 = 从原图提取特征的那一长串卷积层**，搭档是 head（头），负责把特征变成任务输出。ResNet18 里 `fc` 是 head，其余（conv1→layer4→avgpool）是 backbone：11,176,512 个参数（99.99%），head 只有 1,026（0.009%）。数据流：`[24,3,160,160]` → conv1/maxpool `[24,64,40,40]` → layer2 `[24,128,20,20]` → layer3 `[24,256,10,10]` → layer4 `[24,512,5,5]` → avgpool `[24,512,1,1]` → flatten `[24,512]` → fc `[24,2]`。backbone 决定"看得懂多少"，head 决定"答哪道题"；它也是成本大头（layer4 占 75.1%）和可替换件（resnet50 / mobilenet）。

**Q3：ResNet 是在干嘛？**
一套"把网络做深但训得动"的卷积架构。要解决的是**退化问题**（深了训练误差反而涨）。解法是残差块 `H(x) = F(x) + x`：只学差值，不需要时把 F 权重压到 0 就退化成恒等映射。ResNet18 = 1 个 conv1 + 8 个 BasicBlock×2 层 + 1 个 fc = 18 个带权层。day12 讲它"怎么造"，day13 讲它"怎么用"（当 backbone 做迁移）。

**Q4：layer4 的 8,393,728 个参数怎么算出来的？**
两个 BasicBlock，`Conv2d` 参数 = `cout×cin×k×k`，`BN` = `2×c`（γ、β）；卷积全 `bias=False`（偏置交给 BN 的 β）。

```text
layer4[0] BasicBlock(256→512, s=2)  = 3,673,088
  conv1 512×256×9 = 1,179,648 | bn1 1,024
  conv2 512×512×9 = 2,359,296 | bn2 1,024
  shortcut 1×1: 512×256 = 131,072 + BN 1,024 = 132,096
layer4[1] BasicBlock(512→512, s=1)  = 4,720,640
  conv1 2,359,296 + bn1 1,024 + conv2 2,359,296 + bn2 1,024 + Identity 0
合计 8,393,728
```

3 个 `512×512×9` 卷积就占 7,077,888（84.3%）。参数量与通道数平方成正比。

**Q5：`freeze_bn_eval(net)` 是什么，有什么用？**

```python
def freeze_bn_eval(net):
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
```

**冻结"的另一半"：`requires_grad=False` 管权重，它管 BN 的统计量。** BN 在 train 模式用当前 batch 均值方差归一化并更新 `running_mean/var`；`net.train()` 是整网一刀切，会把冻结层的 BN 也切回 train，running stats 继续被猫狗数据改写 → 权重没变但模型行为变了，冻结等于白冻。调用顺序必须是 `net.train()` 之后立刻 `freeze_bn_eval(net)`。

---

## 二、任务与代码层

**Q6：空9 结论怎么写？**
五条按「迁移学什么 → 三档冻结代价 → lr 为什么降 → BN 为什么 eval → 工程落地」写，每条挂数字：

| 条 | 要点 | 数字 |
|---|---|---|
| ① | 迁的是通用视觉特征，不是 1000 类的打分表 | 换头只动 1,026 个参数 / 0.009% |
| ② | 三档冻结的代价 | 11,177,538 / 1,026 / 10,494,466；0.6383 → 0.8440 → 0.8865 |
| ③ | 微调 lr 必须降一个数量级 | `lr·√N`：1e-3×√10.5M ≈ 3.2，权重模 10~15；1e-3 崩回 0.6383 |
| ④ | `train()` 后立刻 `freeze_bn_eval()` | running_mean/var 被改写 = 冻结失效 |
| ⑤ | 工程落地 | 优化器只收可训参数；存 best 要 `clone()`；三件套 `eval()`+`no_grad()`+`strict=True`，复现 acc = best |

**Q7：任务 6 报 `TypeError: expected state_dict to be dict-like, got <class 'NoneType'>` 怎么办？**
不是存/加载写错了，是 `main()` 里 `task6(vl, None)` —— 传进去的 `state` 是 None，`torch.save({"model": None, ...})` 存的就是 None。两处改：`task3_4` 末尾 `return stateB`；`main()` 里 `stateB = task3_4(tl, vl)`、`task6(vl, stateB)`。改完应打印 `acc: 0.8440`（= B 组 best）。

**Q8：空8 里 `softmax`、嵌套 `no_grad`、`acc += .../len(xb)` 有问题吗？**
有。外层已 `with torch.no_grad():` 就不必内层再套；`argmax` 前不需要 softmax；`acc += 每批准确率` 会把 6 个批次的准确率相加（打出 5.0655）。正确写法是累加答对张数、最后除以总张数：

```python
correct = total = 0
with torch.no_grad():
    for xb, yb in vl:
        xb, yb = xb.to(dev), yb.to(dev)
        correct += (net(xb).argmax(1) == yb).sum().item()
        total += yb.size(0)
print(f"  acc: {correct / total:.4f}")
```

**Q9：任务 2 打出 `finetune 可训 11,177,538 (100%)`，为什么？**
`mode == "finetune"` 分支里漏了"先全局冻结"，只把 layer3/4/fc 设成 True（它们本来就是 True）。补上 `for p in net.parameters(): p.requires_grad = False` 再放开，得到 10,494,466（93.889%）。**`n_trainable()` 是唯一判据。**

**Q10：day13 在让我学会什么？**
一句话：**用别人的权重做迁移学习，并亲手确认"冻结什么、lr 多大、BN 怎么处理"这三个开关决定结果是 0.84 还是 0.6383。** 四项能力：加载预训练权重+换头；参数账（换头/三档冻结/layer4 75.1%）；三个开关与 `lr·√N` 机制；存 best → 加载 → 推理三件套闭环。

---

## 三、这一天最该记住的一句

> **微调不是"再训一遍"，而是"在别人站好的位置上用很小的步长挪几步"——冻结要冻到 BN，lr 要比从零训小一个数量级，存 best 要 clone。**