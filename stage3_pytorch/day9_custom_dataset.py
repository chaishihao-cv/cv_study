# -*- coding: utf-8 -*-
"""
day9 · 自定义 Dataset / DataLoader

任务顺序：1 Dataset 三方法 → 2 与 ImageFolder 对齐 → 3 DataLoader 三旋钮 + num_workers 计时
        → 4 VOC bbox + collate_fn → 5 换接口训练 3 轮 → 6 WeightedRandomSampler

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     Windows 上整脚本包在 main() 里（num_workers>0 必须如此，讲义第六节）。
"""
import os
import glob
import time
import xml.etree.ElementTree as ET
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from PIL import Image

DATA_ROOT = r"D:\cv_study\data\pets_voc"
VOC = r"D:\YOLO\VOC"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "notes")
os.makedirs(OUT_DIR, exist_ok=True)

CLASSES = ["cat", "dog"]
CLASS_TO_IDX = {"cat": 0, "dog": 1}
IDX_TO_NAME = {v: k for k, v in CLASS_TO_IDX.items()}
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ============================================================
# 任务 1：写 CatDogDataset 的三个方法
# ============================================================
class CatDogDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.classes = CLASSES
        self.class_to_idx = CLASS_TO_IDX
        self.samples = []          # [(路径, 标签), ...]
        # TODO 空1：遍历 CLASSES 里的每个类目录，收集图片路径和标签
        #   for cls in CLASSES:
        #       d = os.path.join(root, cls)
        #       for name in sorted(os.listdir(d)):      ← 为什么要 sorted？写注释
        #           if 是图片扩展名: self.samples.append((完整路径, CLASS_TO_IDX[cls]))
        raise NotImplementedError("任务 1-1：填 __init__，然后删掉这一行")

    def __len__(self):
        # TODO 空2：返回样本总数
        raise NotImplementedError("任务 1-2：填 __len__")

    def __getitem__(self, i):
        # TODO 空3：五步 —— 取 (path, label) → with Image.open → convert("RGB") → transform → 返回
        raise NotImplementedError("任务 1-3：填 __getitem__")


def task1():
    print("\n--- 任务 1: CatDogDataset ---")
    tr = CatDogDataset(os.path.join(DATA_ROOT, "train"), val_tf)
    va = CatDogDataset(os.path.join(DATA_ROOT, "val"), val_tf)
    print("  len(train) =", len(tr), " len(val) =", len(va), "（应为 613 / 141）")
    print("  samples[0]  =", tr.samples[0])
    print("  samples[-1] =", tr.samples[-1])
    x, y = tr[0]
    print("  tr[0] →", tuple(x.shape), x.dtype, "label", y, "=", tr.classes[y])
    return tr, va


# ============================================================
# 任务 2：与 ImageFolder 逐条对齐（必须用确定的 val_tf）
# ============================================================
def task2(tr, va):
    print("\n--- 任务 2: 与 ImageFolder 逐条对齐 ---")
    for split, mine in (("train", tr), ("val", va)):
        ref = datasets.ImageFolder(os.path.join(DATA_ROOT, split), val_tf)
        print(f"  {split}: len ref={len(ref)} mine={len(mine)}")

        diffs = label_bad = 0
        n = min(len(ref), len(mine))
        for i in range(n):
            x1, y1 = ref[i]
            # TODO 空4：取 mine[i]，比较 label 是否相等、tensor 是否 allclose(atol=1e-5)
            #   x2, y2 = mine[i]
            #   if y1 != y2: label_bad += 1
            #   if x1.shape != x2.shape or not torch.allclose(x1, x2, atol=1e-5): diffs += 1
            raise NotImplementedError("任务 2：填逐条比较，然后删掉这一行")
        print(f"    逐条比 {n} 条：张量不一致 {diffs}，标签不一致 {label_bad}")

    # 确定性 vs 随机性：同一索引取两次
    ref = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)
    a, _ = ref[0]
    b, _ = ref[0]
    print("  val_tf  同一索引取两次相同：", torch.allclose(a, b))

    rnd = CatDogDataset(os.path.join(DATA_ROOT, "train"), train_tf)
    p, _ = rnd[0]
    q, _ = rnd[0]
    print("  train_tf 同一索引取两次 max diff：", round((p - q).abs().max().item(), 3),
          "（不是 0 才对，说明随机变换每次不同）")


# ============================================================
# 任务 3：DataLoader 三旋钮 + num_workers 计时
# ============================================================
def task3(tr, va):
    print("\n--- 任务 3: DataLoader 三旋钮 ---")
    tl = DataLoader(tr, batch_size=32, shuffle=True, num_workers=0)
    vl = DataLoader(va, batch_size=32, shuffle=False, num_workers=0)
    print("  len(train_ld) =", len(tl), "（应为 20 = 19 整批 + 尾批 5）")
    print("  len(val_ld)   =", len(vl), "（应为 5 = 4 整批 + 尾批 13）")
    x, y = next(iter(tl))
    print("  batch: x", tuple(x.shape), x.dtype, " y", tuple(y.shape), y.dtype)

    print("\n  num_workers 计时（只读+变换，遍历 train 613 张）")
    light_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    light = CatDogDataset(os.path.join(DATA_ROOT, "train"), light_tf)
    for nw in (0, 2, 4):
        ld = DataLoader(light, batch_size=32, shuffle=False, num_workers=nw)
        t0 = time.time()
        # TODO 空5：把整个 loader 走一遍（for _ in ld: pass），然后打印耗时
        #   提示：num_workers > 0 时 Windows 需要 __main__ 保护 —— 本脚本已有，别删
        raise NotImplementedError("任务 3：填计时循环")
        print(f"    num_workers={nw}: {time.time() - t0:.2f} s")


# ============================================================
# 任务 4：VOC bbox + 手写 collate_fn
# ============================================================
def parse_voc_xml(xml_path):
    """读一个 VOC xml，返回 (文件名, (W,H), boxes(N,4), labels(N))，只保留 cat/dog。
    这一部分是"抄读材料"，不用你填 —— 看懂它，你就会自己写检测数据集了。"""
    root = ET.parse(xml_path).getroot()
    fname = root.find("filename").text
    size = root.find("size")
    W = int(size.find("width").text)
    H = int(size.find("height").text)
    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name not in CLASS_TO_IDX:
            continue
        b = obj.find("bndbox")
        x1 = max(0, int(float(b.find("xmin").text)))
        y1 = max(0, int(float(b.find("ymin").text)))
        x2 = min(W, int(float(b.find("xmax").text)))
        y2 = min(H, int(float(b.find("ymax").text)))
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASS_TO_IDX[name])
    return fname, (W, H), boxes, labels


def voc_collate(batch):
    """batch = [(img, boxes, labels), ...]
    TODO 空6：图 stack 起来，boxes / labels 保持 list
    """
    raise NotImplementedError("任务 4-2：填 voc_collate")


class VocBBoxDataset(Dataset):
    def __init__(self, voc_root, transform=None, limit=None):
        self.img_dir = os.path.join(voc_root, "JPEGImages")
        all_xml = sorted(glob.glob(os.path.join(voc_root, "Annotations", "*.xml")))
        self.ann = [x for x in all_xml if parse_voc_xml(x)[2]]   # 只留含 cat/dog 的
        if limit:
            self.ann = self.ann[:limit]
        self.transform = transform

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, i):
        fname, (W, H), boxes, labels = parse_voc_xml(self.ann[i])
        with Image.open(os.path.join(self.img_dir, fname)) as im:
            img = im.convert("RGB")
        if self.transform:
            img = self.transform(img.resize((224, 224)))
        # TODO 空7（留给阶段 4）：boxes 现在是原图坐标，图被缩到 224×224 后必须同比缩放
        #   思路：sx = 224/W, sy = 224/H，四个坐标分别乘
        return img, torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)


def task4():
    print("\n--- 任务 4: VOC bbox ---")
    ds = VocBBoxDataset(VOC, transforms.ToTensor())
    print("  含 cat/dog 的图:", len(ds), "（应为 764）")
    ds200 = VocBBoxDataset(VOC, transforms.ToTensor(), limit=200)
    print("  前 200:", len(ds200))

    print("\n  ① 先故意不写 collate_fn，看默认行为：")
    try:
        for _ in DataLoader(ds200, batch_size=4, shuffle=False):
            break
    except Exception as e:
        print("    ", type(e).__name__, ":", str(e).splitlines()[0][:180])

    print("\n  ② 用自己写的 collate_fn：")
    ld = DataLoader(ds200, batch_size=4, shuffle=False, collate_fn=voc_collate)
    for imgs, boxes, labels in ld:
        print("    imgs", tuple(imgs.shape))
        print("    boxes 是", type(boxes).__name__, "长度", len(boxes),
              " boxes[0].shape", tuple(boxes[0].shape), " labels[0]", labels[0].tolist())
        print("    样例框:", boxes[0].tolist())
        break

    # 框数分布
    ns = [len(parse_voc_xml(a)[2]) for a in ds200.ann]
    print(f"    前 200 张：框数 min {min(ns)} / max {max(ns)} / 平均 {sum(ns)/len(ns):.2f}，"
          f"≥2 框的图 {sum(1 for n in ns if n >= 2)} 张")


# ============================================================
# 任务 5 / 6：训练（结构照抄 day8）
# ============================================================
def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 16), conv_block(16, 32), conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def train_eval(train_ds, val_ds, dev, epochs=3, sampler=None, tag=""):
    """同 seed、同超参，返回 [(train_acc, val_acc), ...]"""
    torch.manual_seed(0)
    tl = DataLoader(train_ds, batch_size=32,
                    shuffle=(sampler is None), sampler=sampler, num_workers=0)
    vl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    model = SmallCNN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        total = correct = 0
        loss_sum = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)

        model.eval()
        vt = vc = 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(dev), y.to(dev)
                out = model(x)
                vc += (out.argmax(1) == y).sum().item()
                vt += x.size(0)

        hist.append((correct / total, vc / vt))
        print(f"  {tag} ep{ep}: train_acc {correct/total:.4f}  val_acc {vc/vt:.4f}")
    return hist, model


def task5(dev):
    print("\n--- 任务 5: 换接口训练 3 轮，结果会变吗 ---")
    ref_tr = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), train_tf)
    ref_va = datasets.ImageFolder(os.path.join(DATA_ROOT, "val"), val_tf)
    h_ref, _ = train_eval(ref_tr, ref_va, dev, 3, tag="ImageFolder ")

    my_tr = CatDogDataset(os.path.join(DATA_ROOT, "train"), train_tf)
    my_va = CatDogDataset(os.path.join(DATA_ROOT, "val"), val_tf)
    h_mine, _ = train_eval(my_tr, my_va, dev, 3, tag="MyDataset   ")

    print("  ImageFolder:", [(round(a, 4), round(b, 4)) for a, b in h_ref])
    print("  MyDataset  :", [(round(a, 4), round(b, 4)) for a, b in h_mine])
    print("  完全一致?", h_ref == h_mine, "（第 3 轮差 1 张属 GPU 非确定性，讲义第九节）")
    return my_tr, my_va, h_mine


def task6(my_tr, my_va, dev, h_mine):
    print("\n--- 任务 6: WeightedRandomSampler ---")
    labels = [y for _, y in my_tr.samples]
    cnt = Counter(labels)
    print("  训练集类别计数:", {IDX_TO_NAME[k]: v for k, v in cnt.items()})

    # TODO 空8：按"每类权重 = 1/该类数量"算每个样本的权重，建 sampler
    #   w_per_cls = {c: 1.0 / cnt[c] for c in cnt}
    #   weights = [w_per_cls[y] for y in labels]
    #   sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    raise NotImplementedError("任务 6：填权重与 sampler，然后删掉这一行")

    print("  每类权重:", {IDX_TO_NAME[k]: round(v, 6) for k, v in w_per_cls.items()})
    print("  一个 epoch 采样分布:", {IDX_TO_NAME[k]: v for k, v in Counter([labels[i] for i in sampler]).items()})

    h_w, model_w = train_eval(my_tr, my_va, dev, 3, sampler=sampler, tag="Weighted    ")
    print("  加权 best:", max(h_w, key=lambda t: t[1]), " 不加权 best:", max(h_mine, key=lambda t: t[1]))

    wrong = cat_as_dog = 0
    model_w.eval()
    with torch.no_grad():
        for i in range(len(my_va)):
            x, y = my_va[i]
            pred = model_w(x.unsqueeze(0).to(dev)).argmax(1).item()
            if pred != y:
                wrong += 1
                if y == CLASS_TO_IDX["cat"]:
                    cat_as_dog += 1
    print(f"  加权模型分错 {wrong}/{len(my_va)}（猫→狗 {cat_as_dog}，狗→猫 {wrong - cat_as_dog}）")
    print("  注意：best 变高了，但分错方向翻了个面 —— 为什么？（讲义第十节）")


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    tr, va = task1()
    task2(tr, va)
    task3(tr, va)
    task4()
    my_tr, my_va, h_mine = task5(dev)
    task6(my_tr, my_va, dev, h_mine)


if __name__ == "__main__":
    main()
