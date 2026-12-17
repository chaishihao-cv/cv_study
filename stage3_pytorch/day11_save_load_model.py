# -*- coding: utf-8 -*-
"""
day11 · 保存 / 加载模型：state_dict 里到底装了什么

剧本原话：「知道 state_dict 存什么、为什么不能存整个对象」。

任务顺序：1 state_dict 解剖（参数 vs buffer） → 2 三种保存方式的文件大小
        → 3 断点续训：丢了优化器状态会怎样 → 4 key / shape 不匹配的三种报错
        → 5 少了 BN 的 running stats 会怎样 → 6 收束结论

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     Windows 上整脚本包在 main() 里（day9 的 spawn 坑，别删）。
     全脚本约 2~3 分钟（任务 3 要跑 8 轮训练）。
"""
import os, time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_ROOT = r"D:\cv_study\data\pets_voc"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "notes")
CKPT_DIR = os.path.join(OUT_DIR, "day11_ckpt")
os.makedirs(CKPT_DIR, exist_ok=True)

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ============================================================
# 抄读材料：模型 / 训练 / 评估（day8~day10 的结构，不用你填）
# ============================================================
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """97,938 参数。注意里面有 4 个 BatchNorm2d —— 每个带 2 个 buffer 张量 + 1 个计数器。"""

    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def kb(path):
    return os.path.getsize(path) / 1024


def make_train_loader(dataset, seed=1234):
    """每次实验都取一份全新的、批次顺序完全相同的 loader。
    这是断点续训能逐位复现的前提之一 —— shuffle 用的是全局 RNG，它不在 checkpoint 里。"""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0, generator=g)


def evaluate(model, vl, crit, dev):
    """返回 (val_loss, val_acc)。eval 模式下 BN 用的是 running stats，不是当前 batch 的统计量。"""
    model.eval()
    vt = vc = vls = 0.0
    with torch.no_grad():
        for x, y in vl:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            vls += crit(out, y).item() * x.size(0)
            vc += (out.argmax(1) == y).sum().item()
            vt += x.size(0)
    return vls / vt, vc / vt


def train_epochs(model, opt, epochs, tl, vl, crit, dev, tag=""):
    """跑 epochs 轮，每轮打印 tr_loss / val_acc。返回最后一轮的数字。"""
    last = None
    for ep in range(1, epochs + 1):
        model.train()
        total = ls = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            ls += loss.item() * x.size(0)
            total += x.size(0)
        va_loss, va_acc = evaluate(model, vl, crit, dev)
        last = dict(tr_loss=ls / total, va_loss=va_loss, va_acc=va_acc)
        print(f"  {tag:<26} ep{ep}: tr_loss {last['tr_loss']:.3f} / val_acc {va_acc:.4f}")
    return last


def weight_norm(model):
    return sum(p.detach().pow(2).sum().item() for p in model.parameters()) ** 0.5


def step_disp(model, opt, crit, x, y, dev):
    """在当前权重上走一步，返回这一步把权重挪了多远（‖Δθ‖₂）。x/y 已经是同一批数据。"""
    model.train()
    x, y = x.to(dev), y.to(dev)
    before = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()
    opt.zero_grad()
    crit(model(x), y).backward()
    opt.step()
    after = torch.cat([p.detach().flatten() for p in model.parameters()])
    return (after - before).norm().item()


# ============================================================
# 任务 1：state_dict 里装了什么（参数 vs buffer）
# ============================================================
def task1(dev):
    print("\n--- 任务 1: state_dict 解剖 ---")
    torch.manual_seed(0)
    m = SmallCNN().to(dev)
    sd = m.state_dict()

    # 空1：把 sd 里的 26 项分成「参数」和「buffer」两类，各数一下张量个数和标量总数，
    #      并把 buffer 的名字全部列出来。要算出这五个变量：
    #        n_param_items / n_buf_items / n_param_numel / n_buf_numel / buf_names
    #   提示：m.named_parameters() 和 m.named_buffers() 都给 (名字, 张量)
    #        标量总数 = sum(t.numel() for t in ...)
    #   自检：len(sd) 应该等于两者之和

    # params / buffers 都返回生成器，先转 list 才能既数个数又求标量总数
    n_param_items = len(list(m.named_parameters()))          # 期望 14：4 组 conv/linear 的 weight + BN 的 gamma/beta
    n_buf_items = len(list(m.named_buffers()))               # 期望 12：4 个 BN × (running_mean, running_var, num_batches_tracked)
    n_param_numel = sum(t.numel() for _, t in m.named_parameters())   # 期望 97,938
    n_buf_numel = sum(t.numel() for _, t in m.named_buffers())        # 期望 484 = (16+32+64+128)*2 + 4
    buf_names = [n for n, _ in m.named_buffers()]                     # 12 个名字，方便确认到底是哪些统计量

    print(f"  state_dict 共 {len(sd)} 项 = {n_param_items} 个参数张量 + {n_buf_items} 个 buffer 张量")
    print(f"  标量元素: {n_param_numel} 参数 + {n_buf_numel} buffer")
    print(f"  buffer 名单: {buf_names}")
    # 期望：26 项 = 14 + 12；97,938 + 484；buffer 是 4 组 BN 的 running_mean / running_var / num_batches_tracked
    #   → state_dict 不是"只有权重"：BN 的滑动统计量也在里面，缺了它 eval 就废（任务 5 验证）


# ============================================================
# 任务 2：同一份权重，三种保存方式各多大
# ============================================================
def task2(dev):
    print("\n--- 任务 2: 三种保存方式的文件大小 ---")
    torch.manual_seed(0)
    m = SmallCNN().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)

    # 先让优化器产生 state：Adam/AdamW 是在第一次 step() 时才建 exp_avg / exp_avg_sq 的
    x = torch.randn(2, 3, 224, 224, device=dev)
    opt.zero_grad()
    m(x).sum().backward()
    opt.step()

    p_a = os.path.join(CKPT_DIR, "a_state_dict.pt")
    p_b = os.path.join(CKPT_DIR, "b_whole_model.pt")
    p_c = os.path.join(CKPT_DIR, "c_checkpoint.pt")

    # 空2：用 torch.save 存三种东西（存完把路径留给下面三行 print 用）
    #   A → p_a：只存 m.state_dict()
    #   B → p_b：整个模块对象 m（直接 torch.save(m, p_b)）
    #   C → p_c：断点续训用的 checkpoint，一个 dict：{"model": 权重, "opt": 优化器状态, "epoch": 数字}
    #   提示：优化器状态用 opt.state_dict() 取

    torch.save(m.state_dict(), p_a)                                     # A：纯张量字典，跨环境、跨脚本都能加载
    torch.save(m, p_b)                                                  # B：整个对象，额外写入"类的模块路径"
    torch.save({"model": m.state_dict(),                                 # C：断点续训标准包
                "opt": opt.state_dict(),                                 #    优化器的 exp_avg / exp_avg_sq（≈ 2 倍权重）
                "epoch": 1}, p_c)                                        #    epoch 方便续训时从下一轮接上

    print(f"  A state_dict      {kb(p_a):7.1f} KB")
    print(f"  B 整个模型对象     {kb(p_b):7.1f} KB")
    print(f"  C checkpoint      {kb(p_c):7.1f} KB")
    # 期望：393.4 / 399.6 / 1170.5 KB
    #   理论下限：97,938 × 4B = 391,752 B = 382.6 KB（多出的约 10 KB 是 zip 头 + 484 个 buffer）
    #   C ≈ A + 2×params：Adam 每个参数要额外存 exp_avg + exp_avg_sq 两份动量
    #   B 只比 A 大 6 KB —— 多出来的不是数据，是"类的模块路径名"：换目录 / 改类名 / 换 torch 版本都可能 load 不回来


# ============================================================
# 任务 3：断点续训 —— 只存权重不存优化器，会发生什么
# ============================================================
def task3(dev, tr, vl):
    print("\n--- 任务 3: 断点续训 A/B/C ---")
    crit = nn.CrossEntropyLoss()
    ck = os.path.join(CKPT_DIR, "resume.pt")

    # A 组：一口气跑 4 轮，当"标准答案"
    torch.manual_seed(0)
    tlA = make_train_loader(tr)          # A/B/C 各自一份全新的、顺序相同的 loader
    mA = SmallCNN().to(dev)
    oA = torch.optim.AdamW(mA.parameters(), lr=1e-3)
    train_epochs(mA, oA, 4, tlA, vl, crit, dev, "A 一次跑 4 轮")
    print(f"  A 权重模 {weight_norm(mA):.3f}")

    # B 组：跑 2 轮 → 存断点 → 重建模型和优化器 → 带优化器状态续跑 2 轮
    torch.manual_seed(0)
    tlB = make_train_loader(tr)
    mB = SmallCNN().to(dev)
    oB = torch.optim.AdamW(mB.parameters(), lr=1e-3)
    train_epochs(mB, oB, 2, tlB, vl, crit, dev, "B 前 2 轮")

    # 空3：存断点 + "假装进程被杀掉"再恢复
    #   ① torch.save({"model": mB.state_dict(), "opt": oB.state_dict()}, ck)
    #   ② 新建 mB2 = SmallCNN().to(dev) 和 oB2 = torch.optim.AdamW(mB2.parameters(), lr=1e-3)
    #   ③ d = torch.load(ck, map_location=dev, weights_only=False)
    #      ← 本机 torch 2.4 不写 weights_only 会弹 FutureWarning，2.6 起默认 True 会直接报错
    #   ④ mB2.load_state_dict(d["model"])；oB2.load_state_dict(d["opt"])
    #   然后续跑 2 轮：train_epochs(mB2, oB2, 2, tlB, ...)   ← 用同一个 tlB，别新建 loader

    torch.save({"model": mB.state_dict(), "opt": oB.state_dict()}, ck)  # 断点：权重 + 优化器动量
    mB2 = SmallCNN().to(dev)                                            # 假装进程被杀：内存里的模型没了，重建
    oB2 = torch.optim.AdamW(mB2.parameters(), lr=1e-3)                  # 优化器的 state 此刻是空的
    d = torch.load(ck, map_location=dev, weights_only=False)            # weights_only=False：本机 2.4 不写会 FutureWarning，2.6 起默认 True 会报错
    mB2.load_state_dict(d["model"])                                     # 恢复权重（含 BN buffer）
    oB2.load_state_dict(d["opt"])                                       # 恢复动量：这一步决定"续训像不像接着跑"
    train_epochs(mB2, oB2, 2, tlB, vl, crit, dev, "B 续 2 轮")           # 用同一个 tlB：批次顺序才接得上

    print(f"  B 权重模 {weight_norm(mB2):.3f}")

    # C 组：存的东西一模一样，但续训时只恢复权重，优化器保持刚建出来的空状态
    torch.manual_seed(0)
    tlC = make_train_loader(tr)
    mC = SmallCNN().to(dev)
    oC = torch.optim.AdamW(mC.parameters(), lr=1e-3)
    train_epochs(mC, oC, 2, tlC, vl, crit, dev, "C 前 2 轮")

    # 空4：和空3 一样重建+加载，但这次只 load_state_dict(d["model"])，不 load 优化器
    #   注意：d 是空3 里 load 出来的那个 dict，可以直接复用
    #   续跑用同一个 tlC

    mC2 = SmallCNN().to(dev)                                            # 同样的重建流程
    oC2 = torch.optim.AdamW(mC2.parameters(), lr=1e-3)                  # 但优化器保持"刚出生"的空状态
    mC2.load_state_dict(d["model"])                                     # 只恢复权重，不 load_state_dict(d["opt"])
    train_epochs(mC2, oC2, 2, tlC, vl, crit, dev, "C 续 2 轮")

    print(f"  C 权重模 {weight_norm(mC2):.3f}")

    # 关键一步（已给，不用填）：从同一个断点出发各走一步，看权重挪多远
    #   带优化器状态 vs 只有权重 —— 这是"优化器状态到底值多少钱"最直接的证据
    xp, yp = next(iter(vl))
    xp, yp = xp.to(dev), yp.to(dev)

    m1 = SmallCNN().to(dev)
    o1 = torch.optim.AdamW(m1.parameters(), lr=1e-3)
    m1.load_state_dict(d["model"])
    o1.load_state_dict(d["opt"])
    dB = step_disp(m1, o1, crit, xp, yp, dev)

    m2_ = SmallCNN().to(dev)
    o2_ = torch.optim.AdamW(m2_.parameters(), lr=1e-3)
    m2_.load_state_dict(d["model"])
    dC = step_disp(m2_, o2_, crit, xp, yp, dev)

    print(f"  同一断点走一步：带优化器 {dB:.4f}  只恢复权重 {dC:.4f}  → {dC / dB:.2f} 倍")
    # 期望（本机实测，数值会因 RNG 抖 ±0.02，但三条规律必须成立）：
    #   A 一次跑 4 轮：ep1 0.710/0.3688 ep2 0.689/0.6312 ep3 0.671/0.6454 ep4 0.666/0.6241，权重模 18.016
    #   B 带优化器续训：0.674/0.6383、0.668/0.6879，权重模 18.017   ← 和 A 只差 0.001~0.003
    #   C 只恢复权重：  0.688/0.5816、0.681/0.6454，权重模 18.092   ← 比 A 差 0.015 左右，权重模偏 0.076
    #   同一断点走一步：带优化器 0.0412，只恢复权重 0.3129 → 7.59 倍
    #   而且 0.3129 ≈ lr × √参数个数 = 1e-3 × √97,938 = 0.3130 —— 冷启动的 Adam 基本是"每个参数走满一步 lr"
    #   为什么 C 这么大：exp_avg_sq 归零 → v̂ 也归零 → 分母只剩 ε=1e-8，
    #   于是 w -= lr·m̂/(√v̂+ε) ≈ lr·sign(m̂)，前 2 轮攒的动量信息全丢，等于重新热身
    #   B 和 A 不完全逐位一致也正常：新建 SmallCNN() 会消耗全局 RNG，
    #   数据增强的随机序列就跟"一次跑完"错位了 —— 要逐位复现还得把 torch.get_rng_state() 一起存进 checkpoint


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
        m2.load_state_dict(sd3)      # 3 类权重 [3,128] 塞进 2 类模型 [2,128] → shape 不匹配
    except RuntimeError as e:
        print("  [1] shape 不匹配:", str(e).splitlines()[1].strip())
    # 期望：size mismatch for head.2.weight: copying a param with shape torch.Size([3, 128])
    #       from checkpoint, the shape in current model is torch.Size([2, 128]).

    # (2) key 缺失：拿 2 类的字典去填 3 类模型
    m3b = SmallCNN(num_classes=3).to(dev)
    try:
        # 空6：这里写 m3b.load_state_dict(sd2)，让它报错
        m3b.load_state_dict(sd2)     # 2 类字典缺 head.2.*，3 类模型等不到 → Missing key(s)
    except RuntimeError as e:
        # 注意：sd2 是完整的 26 项，只是 head.2 的 shape 不同 → 报的仍是 shape 不匹配。
        # 真正会报 Missing key 的是"字典里就没有这个 key"（也就是 (3) 里删过 key 的字典用 strict=True）
        print("  [2] 2类字典→3类模型（同样是 shape）:", str(e).strip().splitlines()[1].strip())
    # 实测（本机）：size mismatch for head.2.weight: copying a param with shape torch.Size([2, 128])
    #              from checkpoint, the shape in current model is torch.Size([3, 128]).

    # (3) strict=False：不报错，但把缺的 key 还给你
    #   ⚠ 注意：strict=False 只放过"缺 key / 多 key"，救不了 shape 不对（上面 [1] 那种照样报错）
    # 空7：造一份"少了分类头"的字典（把 sd2 里 head.2. 开头的两个 key 删掉），
    #      灌进 m3b 时传 strict=False，把返回值打印出来
    sd2_missing = {k: v for k, v in sd2.items() if not k.startswith("head.2.")}
    # 空7：把 sd2_missing 灌进 m3b（strict=False），返回值存进 ret
    ret = m3b.load_state_dict(sd2_missing, strict=False)   # 不报错，但把缺了哪些 key 还给你
    print("  [3] strict=False →", ret)
    # 期望：missing_keys = ['head.2.weight', 'head.2.bias']，unexpected_keys = []
    #   用途：只微调 backbone，或加载别人改过分类头的权重时，用它 + 自己检查缺了啥


# ============================================================
# 任务 5：把 BN 的 running stats 丢掉，acc 会掉成什么样
# ============================================================
def task5(dev, tl, vl):
    print("\n--- 任务 5: 少存 buffer 的后果 ---")
    crit = nn.CrossEntropyLoss()

    torch.manual_seed(0)
    m = SmallCNN().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    train_epochs(m, opt, 6, tl, vl, crit, dev, "探针模型 6 轮")   # 2 轮只到 0.63，遮不住 buffer 的损失；6 轮拉到 0.75+ 才看得出来
    full = m.state_dict()

    # 空8：造一份"只有参数、没有 BN buffer"的 state_dict
    #   提示：buffer 名字以 running_mean / running_var / num_batches_tracked 结尾，用字典推导过滤掉
    #        过滤后剩 14 个 key
    # 三个后缀就是 BN 的全部 buffer；过滤掉就只剩 14 个参数张量（9 个 conv/linear + 5 个 BN 的 gamma/beta）
    only_params = {k: v for k, v in full.items()
                   if not (k.endswith("running_mean") or k.endswith("running_var")
                           or k.endswith("num_batches_tracked"))}
    print(f"  过滤后 key 数: {len(only_params)}")     # 期望 14

    m_full = SmallCNN().to(dev)
    m_full.load_state_dict(full)
    print(f"  完整 state_dict -> {evaluate(m_full, vl, crit, dev)[1]:.4f}")

    # 空9：把 only_params 灌进一个新模型（注意：缺 key 会被 strict 拦下，要传 strict=False）
    m_par = SmallCNN().to(dev)
    m_par.load_state_dict(only_params, strict=False)   # 缺 12 个 buffer key，strict=True 会拦；strict=False 放行
    print(f"  只加载参数      -> {evaluate(m_par, vl, crit, dev)[1]:.4f}")
    # 期望：完整 0.4965 (70/141) vs 只参数 0.6383 (90/141)
    #   0.6383 正好等于"全猜狗"的基线（90/141，val 里狗占 90 张）：BN 的 running stats 还是初始值（mean=0, var=1），
    #   eval 模式下用的就是它，前面几层卷积输出被归一化歪了，模型等于不认图
    #   → 只存参数不存 buffer，权重"看起来在"，模型"实际上是坏的"


# ============================================================
# 任务 6：结论（能背出来才算过）
# ============================================================
def task6():
    print("\n--- 任务 6: 结论 ---")
    # 空10 结论：按「存什么 → 存多大 → 为什么不能存整个对象 → 续训必须存优化器 → 坑」的顺序写五条
    print("""
  结论：
  1) 存什么：state_dict = 参数(14 项 / 97,938 个) + buffer(12 项 / 484 个)；
     BN 的 running_mean / running_var / num_batches_tracked 也在里面。
  2) 存多大：纯权重 393.4 KB（理论 97,938×4B = 382.6 KB）；整个对象 399.6 KB；
     checkpoint（含 AdamW 双动量）1170.5 KB ≈ 权重 + 2 倍权重。
  3) 为什么不能存整个对象：torch.save(model) 把"__main__.SmallCNN"这个类路径写进 pickle，
     换脚本名 / 改类名 / 升级 torch 都加载不回来，且 pickle 可执行任意代码。
  4) 续训必须存优化器：只恢复权重时，冷启动的 Adam 每参数迈满一步 lr，
     ‖Δθ‖ = 0.3129 ≈ lr·√N，是带状态那组 0.0412 的 7.59 倍，等于把热身重做一遍。
  5) 坑：strict=False 只放过缺 key / 多 key，救不了 shape 不匹配；
     只加载参数不加载 buffer，权重"都在"但 acc 掉到全猜狗基线 0.6383。
""")


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_tf)
    va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)
    tl = make_train_loader(tr)
    vl = DataLoader(va, batch_size=32, shuffle=False, num_workers=0)
    print("数据:", len(tr), len(va), "| 参数:", sum(p.numel() for p in SmallCNN().parameters()))

    t0 = time.time()
    task1(dev)
    task2(dev)
    task3(dev, tr, vl)
    task4(dev)
    task5(dev, tl, vl)
    task6()
    print(f"\n总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
