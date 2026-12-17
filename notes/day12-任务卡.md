# day12 任务卡 · 残差块

脚本：`D:\cv_study\stage3_pytorch\day12_residual_block.py`
数据：`D:\cv_study\data\pets_voc`（613 / 141，缩到 96×96 省时间）
全脚本约 **1 分钟**（任务 4 的 10 次 backward + 任务 5 的 2×3 轮训练）

> 规矩：填一个 → 跑一次 → 看到对应 print → 再填下一个。
> 跑之前 **Ctrl+S**，然后：
> ```powershell
> Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
> & D:\Anaconda\anaconda3\python.exe stage3_pytorch\day12_residual_block.py
> ```

---

## 一、六个任务

| # | 任务 | 空 | 关键动作 | 期望结果 |
|---|---|---|---|---|
| 1 | 写 BasicBlock | 空1、空2 | 捷径分支（Identity / 1×1+BN）+ forward 三步 | 能跑通、shape 不变 |
| 2 | 参数账 | 空3 | 打 BasicBlock / PlainBlock / 翻通道块 + shortcut 的参数 | 73,984 = 73,984（差 **0**）；230,144，其中 shortcut 8,448 |
| 3 | 初始化的恒等性 | 空4、空5 | 算 ‖F‖/‖x‖、cos；再把 conv 权重置零验 allclose | 0.2254 / 0.6906；置零后 **True** |
| 4 | 梯度 vs 深度（核心） | 空6 | plain/res 两栈，2/5/10/20/40 块，取 stem 梯度范数 | 40 块：plain 1.6e4 vs res 1.0（差 1.6 万倍） |
| 5 | plain vs res 训练 | 空7 | 6 块 / 16 通道 / 3 轮 | plain 0.6765/0.6099；res 0.6805/0.6312 |
| 6 | 报错 + ResNet18 + 结论 | 空8、空9 | 抓 shape 报错，解剖 resnet18 | `size of tensor a (28)…(56)`；总参数 11,689,512 |

合计 **9 个空**。

---

## 二、逐任务要点

### 任务 1：BasicBlock
- 空1：`stride != 1 or cin != cout` → `Sequential(Conv2d(cin,cout,1,stride,bias=False), BN(cout))`，否则 `nn.Identity()`
- 空2：主干两次 conv+bn（最后一次**不加** relu）→ `f + self.short(x)` → 最后统一 relu
- 记住相加位置：**BN 之后、ReLU 之前**。先 relu 再相加会削掉 x 的负值，恒等通路就废了

### 任务 2：参数账
- 四个数：73,984 / 73,984 / 差 0 / 230,144 / 8,448
- 结论：**同通道时捷径零参数**，残差在参数上是白送的；只有翻通道那几次才花 1×1 卷积的 8,192 + BN 256

### 任务 3：初始化≈恒等
- 空4：`F = bn2(conv2(relu(bn1(conv1(x)))))`，比 `‖F‖/‖x‖` 和 `cos(块输出, x)`
- 空5：把所有 `Conv2d.weight` 置 0，比 `allclose(out, relu(x))` → True
- 一句话：**初始化时 F 只有输入的 1/4，网络天然接近"什么都不做"**

### 任务 4：梯度 vs 深度（今天最值钱的一节）
- 空6：两层循环，`torch.manual_seed(0)` → `Stack(blk, depth, ch=32)` → `out.mean().backward()` → `stem[0].weight.grad.norm()`
- 看三件事：
  1. plain 每加 5 块涨约一个数量级（2.9e-2 → 1.6e4）
  2. residual 从 0.10 到 1.03，20 倍深度只涨一个数量级
  3. **浅层（2~5 块）res 的梯度反而更大** —— 捷径多一条路
- 数学：\(\partial L/\partial x=\partial L/\partial H\,(1+\partial F/\partial x)\)，那个 1 就是捷径

### 任务 5：训练对比
- 空7：`Stack(blk, 6, ch=16)`，`train_eval(..., 3, tag=kind)`，结果存 `res[kind]`
- 数字：plain 0.6765/0.6099、res 0.6805/0.6312，权重模 16.70 / 16.67
- **诚实读法**：6 块太浅，loss 差 0.003 是噪声。res 的真实好处看 ep1→ep2 的收敛速度（0.5319→0.6312）和第 4 节的梯度稳定性

### 任务 6：报错 + ResNet18
- 空8：`NoShort()(torch.randn(2,64,56,56))` → 报 **空间维** 28 vs 56，不是通道维
- 解剖结果：总 11,689,512；layer4 一个人吃掉 71.8%；layer2[0].downsample = 1×1 conv(s=2) + BN
- 空9：五条结论照讲义第一节、第四节、第六节写

---

## 三、三问三答（填完自测）

**Q1：残差块为什么不直接学 \(H(x)\)？**
A：学 \(F\) 等于给了"恒等"这个参照点：权重趋 0 → \(F\to0\) → 输出 \(\to x\)。学 0 只要权重归零，学恒等要靠卷积精确拟合，难得多。实测初始化时 \(\|F\|/\|x\|=0.2254\)、置零后输出逐位等于 `relu(x)`。

**Q2：为什么残差能让 40 层可训？给出机制和数字。**
A：反向时 \(\partial L/\partial x=\partial L/\partial H(1+\partial F/\partial x)\)，那个 1 提供不衰减的直连通道，连乘不会指数变化。实测 40 块：plain 第 1 层梯度 \(1.6\times10^4\)，res 只有 \(1.0\)，差 16,011 倍。

**Q3：`stride=2` 且通道翻倍时，捷径该怎么写？漏了报什么？**
A：`Conv2d(cin,cout,1,stride=2,bias=False)+BN(cout)`（8,448 参数）。漏了直接 `f+x` 会报 `The size of tensor a (28) must match the size of tensor b (56) at non-singleton dimension 3`。

---

## 四、收工清单

- [ ] 9 个空全填，脚本从 `device:` 跑到任务 6 的参数表
- [ ] 任务 2 看到 73,984 = 73,984、差 0
- [ ] 任务 3 看到 0.2254 / 0.6906、置零后 True
- [ ] 任务 4 的 5 行表打印出来，能说出"plain 为什么指数发散、res 为什么不"
- [ ] 任务 5 两组 3 轮跑完，能解释 res 的 ep1 loss 为什么更高
- [ ] 任务 6 亲眼看到 shape 报错原文 + resnet18 各 stage 参数
- [ ] 空9 五条结论能不看讲义背出来
- [ ] 跑完把脚本发我，我整理 day12 三件套 + 推 git
