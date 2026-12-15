# day11 任务卡 · 保存 / 加载模型

脚本：`D:\cv_study\stage3_pytorch\day11_save_load_model.py`
数据：`D:\cv_study\data\pets_voc`（613 / 141）
模型：`SmallCNN`，97,938 参数，4 个 BN
全脚本约 **80 秒**（任务 3 占大头，要跑 12 轮训练）

> 规矩：填一个 → 跑一次 → 看到对应 print → 再填下一个。
> 跑之前 **Ctrl+S**，然后在 `D:\cv_study` 下：
> ```powershell
> Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
> & D:\Anaconda\anaconda3\python.exe stage3_pytorch\day11_save_load_model.py
> ```

---

## 一、六个任务

| # | 任务 | 要填的空 | 关键动作 | 期望结果 |
|---|---|---|---|---|
| 1 | state_dict 解剖 | 空1 | 把 26 项分成 14 参数 + 12 buffer，数标量、列 buffer 名 | 26 = 14 + 12；97,938 + 484；buffer 是 4 组 BN 的 `running_mean/var/num_batches_tracked` |
| 2 | 三种保存方式 | 空2 | 存 `state_dict` / 整个 `model` / checkpoint dict，比文件大小 | 393.4 / 399.6 / 1170.5 KB |
| 3 | 断点续训 A/B/C | 空3、空4 | B 带优化器续训，C 只恢复权重续训 | A 0.666/18.016；B 0.668/18.017；C 0.681/18.092 |
| 4 | 三种加载不匹配 | 空5、空6、空7 | shape 不匹配 / 缺 key / `strict=False` | `size mismatch…`；`Missing key(s)…`；`missing_keys=['head.2.weight','head.2.bias']` |
| 5 | 少存 buffer 的后果 | 空8、空9 | 过滤掉 BN buffer，`strict=False` 灌进新模型 | 完整 0.4965 → 只有参数 0.6383（= 全猜狗基线 90/141） |
| 6 | 结论 | 空10 | 五条结论按顺序写 | 见讲义第一节 + 第十二节 |

合计 **10 个空**。

---

## 二、逐任务要点

### 任务 1：state_dict 解剖
- 要算出五个变量：`n_param_items / n_buf_items / n_param_numel / n_buf_numel / buf_names`
- 提示：`m.named_parameters()`、`m.named_buffers()`，`sum(t.numel() for t in ...)`
- 自检：`len(sd) == 14 + 12 == 26`
- 想明白：为什么 buffer 也算"状态"？→ 因为 eval 时 BN 只用 `running_mean/var`

### 任务 2：三种保存方式
- 空2 只要三行 `torch.save`
- 先看代码里那一步 `opt.step()`：**不 step，Adam 的 state 是空的**，checkpoint 就不含动量，任务 2 会白测
- 对照理论：\(97{,}938\times4\ \text{B}=382.6\ \text{KB}\)，实测算上 zip 头与 buffer 元数据 = 393.4 KB

### 任务 3：断点续训（本日核心）
- 空3：`torch.save({"model":…,"opt":…}, ck)` → 新建模型和优化器 → `torch.load(ck, map_location=dev, weights_only=False)` → 两个 `load_state_dict` → 用**同一个 `tlB`** 续跑 2 轮
- 空4：同样的流程，但**不 load 优化器**，用同一个 `tlC` 续跑 2 轮
- 记两条读法：
  - **B ≈ A**（权重模 18.017 vs 18.016）→ 优化器状态存全了，续训等于没停过
  - **C 落后**（0.681 vs 0.666，权重模 18.092）→ 动量归零，Adam 重新热身
- 脚本最后已给一段对照：**同一断点走一步**，带优化器 0.0412 / 只恢复权重 0.3129 → **7.6 倍**
  - 0.3129 就是 \(lr\sqrt{N}=10^{-3}\times\sqrt{97{,}938}=0.3130\)：冷启动 Adam 每步迈满 `lr`
- A 和 B 差 0.002 不是 bug：新建 `SmallCNN()` 消耗了全局 RNG，数据增强序列错位了（讲义第八节）

### 任务 4：三种不匹配
- 空5：`m2.load_state_dict(sd3)`（3 类权重塞进 2 类模型）
- 空6：`m3b.load_state_dict(sd2)`（2 类权重塞进 3 类模型）
- 空7：把 `sd2` 里 `head.2.` 开头的 key 删掉，`load_state_dict(sd2_missing, strict=False)`，打印返回值
- 必须记住：**`strict=False` 只管 key，不管 shape**（shape 不对照样报错）

### 任务 5：少存 buffer
- 空8：字典推导过滤掉 `running_mean / running_var / num_batches_tracked` → 剩 14 个 key
- 空9：`m_par.load_state_dict(only_params, strict=False)`，再 `evaluate`
- 0.6383 正好是全猜狗的基线（val 里狗 90 张）→ 权重都在，模型等于瞎猜
- 一句话：**只存参数不存 buffer，权重"看起来在"，模型"实际上是坏的"**

### 任务 6：结论
按这五条写（能背出来才算过）：
1. 存什么：参数 + buffer，本机 26 项 / 97,938 + 484
2. 存多大：393.4 KB（理论 382.6），加 Adam 1170.5 KB ≈ 3 倍
3. 为什么不能存整个对象：pickle 类路径，换目录/类名/版本就加载不回来
4. 续训必须存优化器：只恢复权重，第一步 ‖Δθ‖ 大 7.6 倍（0.3129 ≈ \(lr\sqrt{N}\)）
5. 坑：`weights_only`、`strict=False` 不救 shape、`map_location`、多卡 `module.` 前缀、加载完必须跑 eval 验证

---

## 三、三问三答（填完自测）

**Q1：`state_dict` 里到底装了什么？为什么 buffer 也算？**
A：14 个参数张量 + 12 个 BN buffer。buffer 不可训练，但 train 时被滑动平均更新、eval 时被直接使用，
属于"训练学到的状态"，不存就等于把 BN 的统计量重置成初始值（任务 5 实测掉到 0.6383）。

**Q2：为什么工程上只存 `state_dict`，不 `torch.save(model)`？**
A：大小几乎一样（399.6 vs 393.4 KB），但整个对象 pickle 了类的模块路径，换脚本名/目录/类名/版本都可能加载失败，
还有 pickle 执行代码的安全风险。`state_dict` 是纯张量字典，跨环境稳定。

**Q3：断点续训为什么必须存 `optimizer.state_dict()`？不存会怎样？**
A：不存就只有"老权重 + 新优化器"。Adam 的 `exp_avg_sq` 归零 → \(\sqrt{\hat v}\to 0\) →
\(\Delta\theta\approx lr\cdot\text{sign}(m)\)，每步都迈满 `lr`，恢复后第一步 ‖Δθ‖ 从 0.0412 跳到 0.3129（7.6 倍），
等于把前 2 轮的热身重做一遍。

---

## 四、收工清单

- [ ] 10 个空全填，脚本从 `device:` 一路跑到 `总耗时`
- [ ] 任务 1 打印 26 = 14 + 12，buffer 名单 12 个
- [ ] 任务 2 三个大小量级对得上（约 393 / 400 / 1170 KB）
- [ ] 任务 3 看到 A/B/C 三组 4 轮，且 B 末 loss 与 A 差 < 0.01、C 差 > 0.01
- [ ] 任务 3 看到"同一断点走一步"比值为 7~9 倍
- [ ] 任务 4 三种报错/返回值都亲眼见过（尤其 `strict=False` 救不了 shape）
- [ ] 任务 5 看到 0.4965 → 0.6383，并说出 0.6383 为什么等于全猜狗
- [ ] 任务 6 五条结论能不看讲义背出来
- [ ] 跑完把脚本发我，我整理 day11 三件套 + 推 git
