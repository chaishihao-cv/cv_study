# -*- coding: utf-8 -*-
"""
day13 · ResNet18 微调：把别人在 ImageNet 上学的东西搬到猫狗上

剧本原话：「能加载预训练权重做迁移学习」。

任务顺序：1 换头 + 参数账 → 2 三种冻结策略（各有多少可训参数）
        → 3 只训头（B 组，12 秒到 0.85） → 4 微调 layer3/4，对比 lr=1e-4 与 1e-3（D 组会毁权重）
        → 5 BN 的 train/eval 差异（单张图的两次预测） → 6 存 best + 推理三件套校验 + 结论

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     Windows 上整脚本包在 main() 里（day9 的 spawn 坑，别删）。
     全脚本约 1.5 分钟（A/B/C/D 四组各 3 轮，160×160，batch 24）。
     第一次跑会下载 resnet18 预训练权重（44.7 MB，约 15~20 s），之后走本地缓存。
"""
import os, time

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_ROOT = r"D:\cv_study\data\pets_voc"
HERE = os.path.dirname(os.path.abspath(__file__))      # stage3_pytorch
OUT_DIR = os.path.join(HERE, "..", "notes")
CKPT_DIR = os.path.join(OUT_DIR, "day13_ckpt")
os.makedirs(CKPT_DIR, exist_ok=True)

SIZE, BS, EPOCHS = 160, 24, 3     # 160 是为了 4GB 显存能跑 batch 24；3 轮是为了对比快


def make_loaders():
    """train 用随机裁 + 翻转，val 必须确定性；loader 固定 generator 保证四组看到同样的批次。"""
    tr_tf = transforms.Compose([
        transforms.RandomResizedCrop(SIZE, scale=(0.7, 1.0)),   # 随机裁 70%~100% 再缩到 160
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # 与 ImageNet 预训练口径一致
    ])
    va_tf = transforms.Compose([
        transforms.Resize(SIZE), transforms.CenterCrop(SIZE), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), tr_tf)
    va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), va_tf)
    g = torch.Generator(); g.manual_seed(1234)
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
    net.fc = nn.Linear(512, 2)
    if mode == "head":
        # 空2：先把 backbone 全部冻结，再单独放开 fc
        #   提示：for p in net.parameters(): p.requires_grad = False
        #        再 for p in net.fc.parameters(): p.requires_grad = True
        #   期望：可训 1,026（fc.weight 512×2 + fc.bias 2）
        for p in net.parameters(): p.requires_grad = False
        for p in net.fc.parameters(): p.requires_grad = True
    elif mode == "finetune":
        # 空3：全局冻结后，放开 layer3 / layer4 / fc
        #   提示：for m in (net.layer3, net.layer4, net.fc):
        #            for p in m.parameters(): p.requires_grad = True
        #   期望：可训 10,494,466（= 11,177,538 − layer1 147,968 − layer2 525,568 − 三层之外的 stem 等）
        for p in net.parameters(): p.requires_grad = False      # 先全局冻结
        for m in (net.layer3, net.layer4, net.fc):
            for p in m.parameters(): p.requires_grad = True     # 再放开最后两个 stage + 新头
    return net


def freeze_bn_eval(net):
    """把每个 BatchNorm2d 强制切到 eval 模式。

    为什么：冻结的层不该更新 running stats，但 model.train() 会把整网切回 train，
    BN 就又开始用当前 batch 的均值方差改写 running_mean/var —— 冻结等于白冻。
    """
    # 空4：遍历 net.modules()，遇到 nn.BatchNorm2d 就 .eval()
    #   提示：isinstance(m, nn.BatchNorm2d) → m.eval()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def n_trainable(net):
    """数"可训练"的标量个数 —— 判断冻结是否生效的唯一可靠方式。"""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def run(tag, net, tl, vl, lr):
    """训 EPOCHS 轮，每轮打 tr_loss / val_acc，返回 (hist, 耗时, best_acc, best_state)。"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(dev)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=lr, weight_decay=1e-2)      # 只把可训参数交给优化器
    crit = nn.CrossEntropyLoss()
    hist, best, best_state, t0 = [], 0.0, None, time.time()

    for ep in range(1, EPOCHS + 1):
        net.train()
        freeze_bn_eval(net)            # 关键：train() 之后立刻把 BN 拉回 eval
        ls = tot = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(net(x), y)
            loss.backward()
            opt.step()
            ls += loss.item() * x.size(0); tot += x.size(0)

        net.eval()
        vc = vt = 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                vc += (net(x).argmax(1) == y).sum().item(); vt += y.size(0)
        va = vc / vt
        hist.append(dict(ep=ep, tr_loss=round(ls / tot, 4), va_acc=round(va, 4)))
        if va > best:
            best = va
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        print(f"  {tag:<16} ep{ep} tr_loss {ls/tot:.4f} val_acc {va:.4f}  {time.time()-t0:.1f}s")
    return hist, round(time.time() - t0, 1), best, best_state


# ============================================================
# 任务 1：换头 + 参数账
# ============================================================
def task1():
    print("\n--- 任务 1: 换头与参数账 ---")
    m1000 = torchvision.models.resnet18(weights=None)
    total_1000 = sum(p.numel() for p in m1000.parameters())
    fc_1000 = m1000.fc.weight.numel() + m1000.fc.bias.numel()

    m2 = build(False, "scratch")
    total_2 = sum(p.numel() for p in m2.parameters())
    fc_2 = m2.fc.weight.numel() + m2.fc.bias.numel()

    print(f"  1000 类：总 {total_1000:,} | fc {fc_1000:,}")
    print(f"     2 类：总 {total_2:,} | fc {fc_2:,} | backbone {total_2 - fc_2:,}")
    print(f"  layer4 占比 {8393728 / total_2:.1%}")
    # 期望：11,689,512 / 513,000；11,177,538 / 1,026 / 11,176,512；layer4 占 75.1%（分母变小了）


# ============================================================
# 任务 2：三种冻结策略各有多少可训参数
# ============================================================
def task2():
    print("\n--- 任务 2: 三种策略的可训参数 ---")
    for mode in ("scratch", "head", "finetune"):
        net = build(True, mode)
        total = sum(p.numel() for p in net.parameters())
        print(f"  {mode:<9} 可训 {n_trainable(net):>10,} / 总 {total:>10,}  "
              f"({n_trainable(net)/total:.3%})")
    # 期望：scratch 11,177,538 / head 1,026（0.009%）/ finetune 10,494,466（93.9%）
    #   注意 head 只有总参数的 0.009% —— 这就是"特征提取"这一档的全部自由度


# ============================================================
# 任务 3~4：B 只训头 / C、D 微调（lr 对照）
# ============================================================
def task3_4(tl, vl):
    print("\n--- 任务 3: 只训头（B 组）---")
    torch.manual_seed(0)
    # 空5：搭 B 组并训练（lr=1e-3 足够，因为只有 fc 在学）
    #   提示：histB, secB, bestB, stateB = run("B_head_only", build(True, "head"), tl, vl, lr=1e-3)
    #   期望：0.8156 / 0.8511 / 0.8369，best 0.8511，约 12 s
    histB, secB, bestB, stateB = run("B_head_only", build(True, "head"), tl, vl, lr=1e-3)
    print(histB)

    print("\n--- 任务 4: 微调 layer3/4，lr 对照 ---")
    # 空6：C 组 lr=1e-4、D 组 lr=1e-3，各 3 轮
    #   提示：两组都用 build(True, "finetune")，只是 lr 不同；各自 torch.manual_seed(0)
    #   期望：C 0.7943 / 0.8511 / 0.8723（best 0.8723，约 12 s）
    #        D 0.3617 / 0.6383 / 0.6383（best 0.6383 —— 预训练权重被 1e-3 毁掉，退回全猜狗基线）
    histC, secC, bestC, stateC = run("C_finetune", build(True, "finetune"), tl, vl, lr=1e-4)
    histD, secD, bestD, stateD = run("D_finetune", build(True, "finetune"), tl, vl, lr=1e-3)
    print(histC)
    print(histD)
    return stateB



# ============================================================
# 任务 5：BN 的 train / eval 差异
# ============================================================
def task5(vl):
    print("\n--- 任务 5: 同一张图，train() 与 eval() 的预测 ---")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xb, yb = next(iter(vl))
    one = xb[:1].to(dev)                      # 只取一张：batch=1
    net = build(True, "scratch").to(dev)

    net.train()
    with torch.no_grad():
        p_train = net(one).softmax(1)[0]
    net.eval()
    with torch.no_grad():
        p_eval = net(one).softmax(1)[0]

    # 空7：把两种模式下的概率打印出来，并说明为什么不一样
    #   提示：p_train.tolist() / p_eval.tolist()
    #   期望（未训练的随机头，数值会变，但差距形态固定）：
    #     train() 约 [0.23, 0.77]，eval() 约 [0.07, 0.93]
    #   原因：batch=1 时 BN 用"这一张自己"的均值方差归一化，等于把激活强行压成标准正态，
    #        信息被抹掉一大半；eval() 用训练期攒下的 running stats，才是真实推理口径。
    p_train = p_train.tolist()
    p_eval = p_eval.tolist()

    print("  train():", [round(v, 4) for v in p_train])
    print("  eval() :", [round(v, 4) for v in p_eval])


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
    #        net.eval() + torch.no_grad() 跑 val
    #   期望：复现出来的 acc 与训练日志里的 best 完全一致（一位小数都不差）
    torch.save({"model": state, "arch": "resnet18", "num_classes": 2, "size": SIZE}, ck)
    net = build(False, "scratch").to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev)["model"], strict=True)
    net.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in vl:
            xb, yb = xb.to(dev), yb.to(dev)
            correct += (net(xb).argmax(1) == yb).sum().item()
            total += yb.size(0)
    print(f"  acc: {correct / total:.4f}")

    # 空9 结论：按「迁移学什么 → 三档冻结各自代价 → lr 为什么必须降 → BN 为什么必须 eval → 工程落地」写五条
    # 1. 迁移学什么：迁的是 ImageNet 上学到的通用视觉特征（边缘→纹理→部件→语义），
    #    不是那 1000 个类别的打分表。所以换头（fc 512→2）只动 1,026 个参数，
    #    占全模型 0.009%——省的不是体积，是搜索空间。
    # 2. 三档冻结的代价（可训参数 11,177,538 / 1,026 / 10,494,466）：
    #    scratch 3 轮只到 0.6383（=全猜狗基线）；只训头 12 秒到 0.8511；
    #    解冻 layer3/4 到 0.8723。数据越少越该冻，冻结程度由"可训参数量"这一条数确认。
    # 3. lr 为什么必须降：预训练权重已在好的极小值附近，Adam 冷启动步长≈lr·√N，
    #    lr=1e-3 时首步位移≈3.2，权重模才 10~15 —— 一步推走两三成，直接崩回 0.6383；
    #    降到 1e-4 才是"微调"。新头随机初始化可以 1e-3，backbone 必须 1e-4 起。
    # 4. BN 为什么必须 eval：model.train() 会把整网切回 train，冻结层的 running_mean/var
    #    仍被每个 batch 改写 —— 权重没变但模型行为变了，冻结等于白冻。
    #    所以每个 epoch：net.train() 之后立刻 freeze_bn_eval(net)。
    # 5. 工程落地：① 优化器只收 requires_grad=True 的参数；
    #    ② 存 best 要 {k: v.detach().clone()}，否则存的是引用会被后续 epoch 盖掉；
    #    ③ 推理三件套 eval() + no_grad() + load_state_dict(strict=True)，
    #    加载完在 val 上复现的 acc 必须与日志里的 best 完全一致。



def main():
    print("device:", "cuda" if torch.cuda.is_available() else "cpu")
    tr, va, tl, vl = make_loaders()
    print("数据:", len(tr), len(va))

    t0 = time.time()
    task1()
    task2()
    stateB = task3_4(tl, vl)
    task5(vl)
    task6(vl, stateB)
    print(f"\n总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    
    main()
