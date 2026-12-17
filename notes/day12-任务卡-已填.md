# day12 任务卡（已填）· 残差块

脚本：`D:\cv_study\stage3_pytorch\day12_residual_block.py`（9 个空，已全部填完）
运行日志：`notes/day12_run_log.txt`
数据：`D:\cv_study\data\pets_voc`（613 / 141，缩到 96×96）
状态：**6 个任务全跑通**，本次耗时约 30 s

---

## 一、完成情况

| # | 任务 | 空 | 填法（自己写的） | 期望 | 实测 | 判定 |
|---|---|---|---|---|---|---|
| 1 | 写 BasicBlock | 空1 | `if stride != 1 or cin != cout:` → `Sequential(Conv2d(cin,cout,1,stride,bias=False), BN(cout))`，`else: nn.Identity()` | 能跑、shape 不变 | shape 正确 | ✅ |
| 1 | | 空2 | `f = bn2(conv2(relu(bn1(conv1(x)))))`；`return relu(f + short(x))` | 同上 | 同上 | ✅ |
| 2 | 参数账 | 空3 | `n_param(b_id) / n_param(p_id) / n_param(b_down) / n_param(b_down.short)` | 73,984 / 73,984 / 230,144 / 8,448 | 完全一致 | ✅ |
| 3 | 恒等性 | 空4 | `F = bn2(conv2(relu(bn1(conv1(x)))))`；`cos = cosine_similarity(F.flatten(1), x.flatten(1), dim=1).mean()` | 0.2254 / 0.6906 | **0.2254 / 0.0005** | ⚠ cos 算错对象 |
| 3 | | 空5 | `with torch.no_grad(): m.weight.zero_()`；`allclose(out, relu(x), atol=1e-6)` | True | **True** | ✅ |
| 4 | 梯度 vs 深度 | 空6 | 双层循环 + 每次 `manual_seed(0)`，量 `stem[0].weight.grad.norm()` | 40 块 1.6e4 vs 1.0 | **1.645e4 vs 1.027** | ✅ |
| 5 | 训练对比 | 空7 | `for kind, blk in (("plain", PlainBlock), ("res", BasicBlock))` + `Stack(blk, 6, ch=16)` + 3 轮 | plain 0.6765/0.6099；res 0.6805/0.6312 | **0.6810/0.6028；0.6805/0.6312** | ✅ |
| 6 | 报错 + 解剖 | 空8 | `try: NoShort().to(dev)(xbad) except RuntimeError as e: print(str(e))` | `(28) vs (56) dimension 3` | 完全一致 | ✅ |
| 6 | | 空9 | 五条结论（块写法 / 参数代价 / 为什么能深 / 实测 / 工程注意） | 五条齐 | 五条齐 | ✅ |

**9 个空，8 个数字对得上，1 处语义偏差（空4 的 cos）。**

---

## 二、空4 的那处偏差（唯一需要改的）

```python
# 自己写的：算的是主干 F 与 x 的夹角
cos = Fn.cosine_similarity(F.flatten(1), x.flatten(1), dim=1).mean().item()
# → 0.0005

# 任务卡要的：块输出与 x 的夹角
out = b(x)
cos = Fn.cosine_similarity(out.flatten(1), x.flatten(1), dim=1).mean().item()
# → 0.6906
```

两个数都对，但说的是两件事：

- `cos(F, x) = 0.0005` —— **残差分支的输出和输入几乎正交**：残差不是"缩小的 x"，而是另一个方向上的小扰动；
- `cos(out, x) = 0.6906` —— **块输出和输入大体同向**：0.69 已经很接近"什么都不做"的上限，因为哪怕只做 `relu(x)`，cos 也只有 0.7079（ReLU 削负值带来的固有偏移）。

---

## 三、实测数字存档

```text
device: cuda | 数据: 613 141

任务 2：BasicBlock(64) 73984 | PlainBlock(64) 73984 | 差 0
        BasicBlock(64->128,s2) 230144 | 其中 shortcut 8448

任务 3：||F||/||x|| 0.2254 | cos(F,x) 0.0005（应改为 cos(out,x) 0.6906）
        置零后 allclose(out, relu(x)): True

任务 4：depth  2: plain 2.947e-02 | res 1.014e-01
        depth  5: plain 7.697e-02 | res 1.210e-01
        depth 10: plain 4.615e-01 | res 1.592e-01
        depth 20: plain 1.908e+01 | res 3.524e-01
        depth 40: plain 1.645e+04 | res 1.027e+00        ← 16,011 倍

任务 5：plain ep1 0.6849/0.3617  ep2 0.6809/0.5461  ep3 0.6810/0.6028  | 权重模 16.703 | 28530 参数 | 10.8s
        res   ep1 0.8265/0.5319  ep2 0.6893/0.6312  ep3 0.6805/0.6312  | 权重模 16.673 | 28530 参数 | 10.9s

任务 6：The size of tensor a (28) must match the size of tensor b (56) at non-singleton dimension 3
        ResNet18 总 11,689,512 | conv1 9,408 / layer1 147,968 / layer2 525,568
        layer3 2,099,712 / layer4 8,393,728 / fc 513,000
```

---

## 四、三问三答（自测，已能背）

**Q1：残差块为什么不直接学 H(x)？**
A：学 F 等于给了"恒等"这个参照点：F→0 则输出→x。而 `conv-bn-relu` 结构上表达不出恒等（ReLU 削负值），只能靠捷径白送；"输出 0"却能精确做到 —— 权重清零后输出逐位等于 `relu(x)`（实测 True）。初始化 `‖F‖/‖x‖` 仅 0.2254，出生就近似恒等。

**Q2：为什么残差能让 40 层可训？**
A：`dL/dx = dL/dH·(1 + dF/dx)`，那个 1 是不衰减的直连通道。实测 40 块：plain 1.645e4、res 1.027，差 16,011 倍；plain 每 5 块涨一个数量级，res 20 倍深度只涨一个数量级。

**Q3：`stride=2` 且翻通道时捷径怎么写？漏了报什么？**
A：`Conv2d(cin,cout,1,stride=2,bias=False) + BN(cout)`（8,448 参数）。漏了报 `The size of tensor a (28) must match the size of tensor b (56) at non-singleton dimension 3`，报的是空间维，因为 torch 从最后一维开始比。

---

## 五、收工清单

- [x] 9 个空全填，脚本从 `device:` 跑到任务 6 参数表
- [x] 任务 2 看到 73,984 = 73,984、差 0
- [x] 任务 3 看到 0.2254、置零后 True
- [ ] 任务 3 的 cos 改成 `cos(out, x)` 后重跑，确认 0.6906
- [x] 任务 4 五行表打印出来，能说清"plain 为什么指数发散、res 为什么不"
- [x] 任务 5 两组 3 轮跑完，能解释 res 的 ep1 loss 为什么更高
- [x] 任务 6 亲眼看到 shape 报错原文 + resnet18 各 stage 参数
- [x] 空9 五条结论能不看讲义背出来
