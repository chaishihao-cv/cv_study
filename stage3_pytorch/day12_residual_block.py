# -*- coding: utf-8 -*-
"""
day12 · 残差块：为什么"多加一条直连"就能把网络做深

剧本原话：「残差块」。

任务顺序：1 手写 BasicBlock 的捷径与 forward → 2 参数账（捷径到底花不花钱）
        → 3 初始化时块 ≈ 恒等映射 → 4 梯度随深度怎么变（本日核心）
        → 5 真实数据上 plain vs res 训练对比 → 6 形状不匹配报错 + ResNet18 解剖 + 结论

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     Windows 上整脚本包在 main() 里（day9 的 spawn 坑，别删）。
     全脚本约 1 分钟（任务 5 训 2×3 轮，输入只有 96×96）。
"""
import os, time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torchvision
import torch.nn.functional as Fn

DATA_ROOT = r"D:\cv_study\data\pets_voc"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "notes")


def n_param(m):
    return sum(p.numel() for p in m.parameters())


# ============================================================
# 抄读材料 1：PlainBlock —— 没有捷径的对照组
# ============================================================
class PlainBlock(nn.Module):
    """conv-bn-relu-conv-bn-relu，就两层，通道和尺寸随 stride 变。"""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        f = self.relu(self.bn1(self.conv1(x)))
        f = self.bn2(self.conv2(f))
        return self.relu(f)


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
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride = stride, bias=False),
                                      nn.BatchNorm2d(cout))
        else:
            self.short = nn.Identity()

    def forward(self, x):
        # 空2：三步
        #   ① 主干：f = bn2(conv2(relu(bn1(conv1(x)))))   ← 最后一次不要 relu
        #   ② 相加：f + self.short(x)
        #   ③ 相加后再 relu，作为整个块的输出
        f = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(f + self.short(x))


# ============================================================
# 抄读材料 2：把块摞深 + 训练/评估
# ============================================================
class Stack(nn.Module):
    """stem → N 个块 → 全局池化 → 全连接。通道不变，所以块内捷径走 Identity。"""

    def __init__(self, block, n_blocks, ch=32, n_cls=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(*[block(ch, ch) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch, n_cls))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


def make_loaders(size=96, seed=1234):
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_tf)
    va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)
    g = torch.Generator(); g.manual_seed(seed)
    return (tr, va,
            DataLoader(tr, 32, shuffle=True, num_workers=0, generator=g),
            DataLoader(va, 32, shuffle=False, num_workers=0))


def train_eval(net, tl, vl, crit, dev, epochs=3, tag=""):
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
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
            ls += loss.item() * xb.size(0); tot += xb.size(0)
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
    b_id = BasicBlock(64, 64).to(dev)
    p_id = PlainBlock(64, 64).to(dev)
    b_down = BasicBlock(64, 128, stride=2).to(dev)

    # 空3：用 n_param 拿到四个数，下面三行 print 直接用
    #   ① BasicBlock(64->64) 总参数  ② PlainBlock(64->64) 总参数（下面算差）
    #   ③ BasicBlock(64->128, stride=2) 总参数  ④ 它的 shortcut 分支参数（b_down.short）
    n_param(b_id)
    n_param(p_id)
    n_param(b_down)
    n_param(b_down.short)

    print(f"  BasicBlock(64) {n_param(b_id)} | PlainBlock(64) {n_param(p_id)} | "
          f"差 {n_param(p_id) - n_param(b_id)}")
    print(f"  BasicBlock(64->128,s2) {n_param(b_down)} | 其中 shortcut {n_param(b_down.short)}")
    # 期望：73,984 / 73,984 / 差 0；230,144 / shortcut 8,448
    #   同通道时捷径是 nn.Identity()，**零参数** —— 残差在参数上是"白送"的
    #   翻通道时 1×1 卷积 = 128×64×1×1 = 8,192 + BN 256 = 8,448
    #   顺手做个 shape 检查：输入 (2,64,56,56) → b_id 出 (2,64,56,56)，b_down 出 (2,128,28,28)


# ============================================================
# 任务 3：初始化时，块是不是已经接近恒等映射
# ============================================================
def task3(dev):
    print("\n--- 任务 3: 初始化时的恒等性 ---")
    torch.manual_seed(0)
    b = BasicBlock(64, 64).to(dev)
    b.eval()
    x = torch.randn(8, 64, 32, 32, device=dev)

    # 空4：只算主干 F(x)（两次 conv+bn，不含最后的 relu 和相加），打印两个数
    #   ① ||F(x)|| / ||x||     ② cos(块输出, x)
    #   提示：F = b.bn2(b.conv2(b.relu(b.bn1(b.conv1(x)))))
    #        cos 用 torch.nn.functional.cosine_similarity 对 flatten 后的两个向量算
    #   期望：||F||/||x|| ≈ 0.2254，cos ≈ 0.6906
    #   → 初始化时 F 只有输入的 1/4 大小，块输出主要由 x 决定：网络一开始就"近似恒等"
    F = b.bn2(b.conv2(Fn.relu(b.bn1(b.conv1(x)))))
    out = b(x)   # 块输出 = relu(F + x)，这才是任务卡要算 cos 的对象
    cos_F = Fn.cosine_similarity(F.flatten(1), x.flatten(1), dim=1).mean().item()   # 附加：F 与 x 的正交程度
    cos = Fn.cosine_similarity(out.flatten(1), x.flatten(1), dim=1).mean().item()
    print(f"  ||F||/||x||: {(F.norm()/x.norm()).item():.4f}")
    print(f"  cos(块输出, x): {cos:.4f} | cos(F, x): {cos_F:.4f}")
    # 空5：把块里所有 Conv2d 的 weight 置 0，再跑一遍，把 allclose(out, relu(x)) 存进 ok
    #   提示：for m in b.modules(): if isinstance(m, nn.Conv2d): m.weight.zero_()
    #        注意置零后要 b.eval() 再跑，比较的是 torch.relu(x)
    #   期望：True —— 捷径是一条"真的能走通"的通路，不是装饰
    ok = None
    for m in b.modules(): 
        if isinstance(m, nn.Conv2d): 
            with torch.no_grad():
                m.weight.zero_()
    b.eval()
    out = b(x)
    ok = torch.allclose(out, torch.relu(x), atol=1e-6)
    print("  置零后 allclose(out, relu(x)):", ok)


# ============================================================
# 任务 4：梯度随深度怎么变（本日核心）
# ============================================================
def task4(dev):
    print("\n--- 任务 4: 第一层梯度 vs 块数 ---")
    depths = (2, 5, 10, 20, 40)
    curve = {"plain": [], "res": []}

    # 空6：两层循环
    for depth in depths:
        for kind, blk in (("plain", PlainBlock), ("res", BasicBlock)):
            torch.manual_seed(0)                      # ← 每次重建前都固定种子
            net = Stack(blk, depth, ch=32).to(dev)
            xb = torch.randn(8, 3, 32, 32, device=dev)
            net(xb).mean().backward()
            g = net.stem[0].weight.grad.norm().item()
            curve[kind].append(g)
    #   提示：loss 用 out.mean() 就行，这里只关心梯度量级，不关心任务

    for i, depth in enumerate(depths):
        print(f"  depth {depth:>2}: plain {curve['plain'][i]:.3e} | res {curve['res'][i]:.3e}")
    # 期望（本机实测）：
    #   depth  2: plain 2.9e-02 | res 1.0e-01     ← 浅层 res 反而大（捷径多一条通路）
    #   depth  5: plain 7.7e-02 | res 1.2e-01
    #   depth 10: plain 4.6e-01 | res 1.6e-01     ← 从这附近开始反过来
    #   depth 20: plain 1.9e+01 | res 3.5e-01
    #   depth 40: plain 1.6e+04 | res 1.0e+00     ← 差 1.6 万倍
    #   → 没有捷径：梯度随深度指数失控（40 块到 1e4）
    #     有捷径：第 1 层梯度量级基本不随深度变（0.1 → 1.0，只涨一个数量级）
    #   机制：梯度不必穿过 2N 层卷积回到第 1 层，可以直接从加法口回流
    #        （加法节点的反向是 1:1 分配，不衰减）


# ============================================================
# 任务 5：真数据上 plain vs res
# ============================================================
def task5(dev, tl, vl):
    print("\n--- 任务 5: plain vs res 训练对比（6 块 / 16 通道 / 3 轮）---")
    crit = nn.CrossEntropyLoss()
    res = {}

    # 空7：两组各搭一个 Stack（6 块、ch=16），固定种子后训 3 轮
    for kind, blk in (("plain", PlainBlock), ("res", BasicBlock)):
        torch.manual_seed(0)
        net = Stack(blk, 6, ch=16).to(dev)
        hist, wn = train_eval(net, tl, vl, crit, dev, 3, tag=kind)
        res[kind] = (hist, wn)

    for kind in ("plain", "res"):
        print(f"  {kind} 末轮 tr_loss {res[kind][0][-1]['tr_loss']:.4f} / "
              f"val_acc {res[kind][0][-1]['va_acc']:.4f}")
    # 期望：plain ep3 约 0.677 / 0.60（两轮跑出来 0.6777/0.5957、0.6765/0.6099），权重模 16.70
    #      res   ep3 0.6805 / 0.6312，权重模 16.67
    #   坦白讲：6 块太浅，两组 loss 差 0.003、val_acc 差 0.03，都落在噪声里（141 张验证集），
    #   不足以下结论。残差的价值不体现在"浅网络多涨两个点"，而在第 4 节的梯度稳定性 ——
    #   深了才显形。另外注意 res 的 ep1 loss 更高（0.83 vs 0.68）：
    #   初始化时块≈恒等，输出分布跟 plain 不同；但它在 ep2 就把 val_acc 拉到 0.63，收敛更快。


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
            f = self.relu(self.bn1(self.conv1(x)))
            f = self.bn2(self.conv2(f))
            return self.relu(f + x)

    # 空8：用 NoShort 处理 torch.randn(2,64,56,56)，捕获 RuntimeError 并打印原文
    #   期望：The size of tensor a (28) must match the size of tensor b (56)
    #         at non-singleton dimension 3
    #   注意报的是**空间维**（28 vs 56），不是通道维 —— 加法要求 shape 完全一致，
    #   先撞上的是被 stride=2 缩掉的 H/W。所以空1 的 (b) 分支不能省
    xbad = torch.randn(2, 64, 56, 56, device=dev)
    try:
        NoShort().to(dev)(xbad)
    except RuntimeError as e:
        print("  报错原文：")
        print("  " + str(e))
    r18 = torchvision.models.resnet18(weights=None)
    print(f"  ResNet18 总参数 {n_param(r18):,} | layer1[0] 是 {type(r18.layer1[0]).__name__}")
    for name, mod in [("conv1", r18.conv1), ("layer1", r18.layer1), ("layer2", r18.layer2),
                      ("layer3", r18.layer3), ("layer4", r18.layer4), ("fc", r18.fc)]:
        print(f"    {name:<7} {n_param(mod):>9,}")
    # 期望：总 11,689,512；conv1 9,408 / layer1 147,968 / layer2 525,568 /
    #      layer3 2,099,712 / layer4 8,393,728 / fc 513,000
    #   → layer4 一个 stage 吃掉 72% 的参数（通道 256→512 翻倍最狠）
    #   → layer2[0].downsample 就是 Conv2d(64,128,1,stride=2,bias=False) + BN(128)

    # 空9 结论：按「块怎么写 → 参数代价 → 为什么能深 → 实测看到什么 → 工程注意」写五条
    print("\n结论：")
    print("  1. 块写法：H(x) = relu(F(x) + x)，加法必须在最后一次 BN 之后、ReLU 之前；先 ReLU 再相加会把 x 的负值削掉，恒等通路就残了。")
    print("  2. 参数代价：同通道时捷径是 Identity，零参数（73,984 对 73,984，差 0）；只有翻通道/降采样时付 1x1 卷积 + BN 的门票（64→128 时 8,448，占 3.7%）。")
    print("  3.为什么能深：加法节点的反向是 1:1 分配、不衰减，梯度可以从捷径直接回流到第 1 层，不必穿过 2N 层卷积。实测 40 块时 plain 第 1 层梯度 1.6e4（指数失控），res 只有 1.03，差约 1.6 万倍，且 res 的量级几乎不随深度涨。")
    print("  4. 实测看到什么：6 块 / 16 通道的真数据对比里，plain 0.6765/0.6099、res 0.6805/0.6312，差异落在噪声内 —— 6 块太浅，残差的价值不在多涨两个点，而在深网络的梯度稳定性。")
    print("  5. 工程注意：只有 stage 第一个块带 1x1+BN 的 downsample，其余全是 Identity；对相加前的 f 不要用 inplace ReLU（Grad-CAM 这类要用中间激活的场景会拿到被覆盖的值）；部署时 BN 可以 fuse 进卷积，但加法口必须保留。")


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    tr, va, tl, vl = make_loaders()
    print("数据:", len(tr), len(va))
    task2(dev)
    task3(dev)
    task4(dev)
    task5(dev, tl, vl)
    task6(dev)


if __name__ == "__main__":
    main()
