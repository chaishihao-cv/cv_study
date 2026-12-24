# -*- coding: utf-8 -*-
"""
day14 · IoU / NMS：检测器的「裁判」和「去重员」

剧本原话：「IoU / NMS | day14_iou_nms.py | 手算 IoU，手写 NMS」
第 4 周的坎：「day14 的 IoU / NMS 是检测岗面试必问，要能手写，不能只理解。」

任务顺序：
  任务 1  手算 IoU（4 组校准样例）+ 单个版 / 矩阵版两套实现
  任务 2  real VOC 框上的 IoU：同图多框、猫狗同框、平移/缩放敏感性
  任务 3  手写 NMS（单类，合成样例验证 4 个阈值）
  任务 4  按类 NMS vs 类无关 NMS（用 001825.xml 这对猫狗框做反例）
  任务 5  模拟检测结果 → 贪心匹配 → PR / AP，扫 NMS 阈值与 IoU 阈值
  任务 6  写五条结论

规矩：每个 TODO 填完、跑通、看到对应 print，再填下一个。
     本脚本纯 Python（不用 torch），因为面试要你手写的就是这段纯逻辑。
     全脚本约 5 秒（大头是解析 5011 个 VOC xml，约 3.3 秒，day9 量过）。
"""
import glob
import json
import os
import random
import xml.etree.ElementTree as ET

VOC_ROOT = r"D:\YOLO\VOC"
HERE = os.path.dirname(os.path.abspath(__file__))      # stage3_pytorch
OUT_DIR = os.path.join(HERE, "..", "notes")

CLASS_TO_IDX = {"cat": 0, "dog": 1}
IDX_TO_CLASS = {0: "cat", 1: "dog"}


# ============================================================
# 数据：读 VOC 里的 cat / dog 框（直接沿用 day9 的 parse_voc_xml）
# ============================================================
def parse_voc_xml(xml_path):
    """解析一个 VOC xml → (文件名, (W, H), boxes, labels)。

    boxes: list of [x1, y1, x2, y2]（整数，VOC 原生的 xyxy 左上-右下，已钳到图像内）
    labels: list of int（cat→0, dog→1），只保留这两个类；其它类（person 等）直接丢掉
    """
    root = ET.parse(xml_path).getroot()
    fname = root.find("filename").text
    size = root.find("size")
    W = int(size.find("width").text)
    H = int(size.find("height").text)

    boxes, labels = [], []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name not in CLASS_TO_IDX:        # 5011 个 xml 里大部分不是猫狗，跳过
            continue
        b = obj.find("bndbox")
        x1 = max(0, int(float(b.find("xmin").text)))
        y1 = max(0, int(float(b.find("ymin").text)))
        x2 = min(W, int(float(b.find("xmax").text)))
        y2 = min(H, int(float(b.find("ymax").text)))
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASS_TO_IDX[name])
    return fname, (W, H), boxes, labels


def load_boxes():
    """遍历全部 xml，只留下至少有一个 cat/dog 框的图。

    返回 list[dict]，每项：
      {"xml": "000019.xml", "W": 500, "H": 375,
       "boxes": [[x1,y1,x2,y2], ...], "labels": [0, 1, ...]}
    """
    ann = []
    for p in sorted(glob.glob(os.path.join(VOC_ROOT, "Annotations", "*.xml"))):
        fname, (W, H), boxes, labels = parse_voc_xml(p)
        if boxes:                            # 没猫狗框的图不要
            ann.append({"xml": os.path.basename(p), "W": W, "H": H,
                        "boxes": boxes, "labels": labels})
    return ann


# ============================================================
# 任务 1：手算 IoU + 两套实现
# ============================================================
def box_iou(b1, b2):
    """两个框的 IoU。b1 / b2 都是 [x1, y1, x2, y2] → 返回一个 float ∈ [0, 1]。

    公式：IoU = 交集面积 / (A面积 + B面积 − 交集面积)
    为什么减交集：并集 = 两个矩形盖住的总面积，交叠那块被数了两次，要减掉一次。

    注意：这里按"连续坐标"算面积 = (x2−x1)·(y2−y1)。
         VOC 的原始坐标是 1 起始的"像素下标"（含端点，实际面积要 +1），
         两种口径差 1 px 量级，工程上大家默认都按连续坐标算 —— 只要前后一致即可。
    """
    # 空1：填 box_iou 的函数体
    #   提示：① 交集矩形的左上 = (max(x1), max(y1))，右下 = (min(x2), min(y2))
    #        ② iw = max(0, ix2 − ix1)，ih = max(0, iy2 − iy1) —— 不相交时 iw/ih 会被截成 0
    #        ③ inter = iw * ih
    #        ④ area_a = (b1[2]−b1[0]) * (b1[3]−b1[1])，area_b 同理
    #        ⑤ union = area_a + area_b − inter；union ≤ 0 就别除，直接 return 0.0
    #   期望：box_iou([0,0,10,10], [0,0,10,10]) = 1.0
    #        box_iou([0,0,10,10], [5,5,15,15]) = 0.1429（交集 5×5=25，并集 100+100−25=175）
    #        box_iou([0,0,10,10], [20,20,30,30]) = 0.0
    # ---- 空1：算出两个框的公共矩形（交集） ----
    # 交集左边界：两个框各有一个左边界，要同时"在 A 里"和"在 B 里"，
    #             只能从更靠右的那个开始 → max
    ix1 = max(b1[0], b2[0])
    # 交集上边界：y 轴向下，取更靠下（数值更大）的那个 → max
    iy1 = max(b1[1], b2[1])
    # 交集右边界：不能超出任何一方，只能到更靠左（数值更小）的那个 → min
    ix2 = min(b1[2], b2[2])
    # 交集下边界：同理，取更靠上（数值更小）的那个 → min
    iy2 = min(b1[3], b2[3])

    # 宽/高：右下 − 左上。不相交时这个差是负数（表示"中间有缝"），
    # 面积不能为负，所以用 max(0, ·) 截断 —— 不做这步会让负×负变正，
    # 把"完全不相交"算成 IoU=1.0（本任务最经典的 bug）
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih                       # 交集面积

    # 两个框各自的面积（同样是"右下 − 左上"）
    area_a = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area_b = (b2[2] - b2[0]) * (b2[3] - b2[1])

    # 并集 = A + B − 交集（重叠部分被数了两次，减掉一次）
    union = area_a + area_b - inter
    if union <= 0:                        # 防零除：两个退化框（零面积）时并集可能为 0
        return 0.0
    return inter / union


def iou_matrix(boxes_a, boxes_b):
    """矩阵版 IoU：boxes_a 是 list[N][4]，boxes_b 是 list[M][4] → 返回 list[N][M]。

    为什么要有矩阵版：NMS 里"当前分数最高的框"要一次性跟剩下 K 个框比，
    循环调 box_iou 是 O(K) 次纯 Python 函数调用；矩阵版（numpy/torch）一次广播就算完。
    这里先用双层循环写清楚语义，知道"输出形状是 [N, M]"比写得快重要。
    """
    # 空2：填 iou_matrix：双层循环 + 复用 box_iou
    #   提示：out = [[0.0] * len(boxes_b) for _ in range(len(boxes_a))]
    #        然后 for i, a in enumerate(boxes_a): for j, b in enumerate(boxes_b): out[i][j] = box_iou(a, b)
    #   期望：iou_matrix([[0,0,10,10]], [[0,0,10,10], [5,5,15,15]]) 形状 [1][2] = [[1.0, 0.1429]]
    # ---- 空2：把 N×M 对全部比一遍 ----
    # 外层 list 的长度 = A 的个数（= 行数），内层长度 = B 的个数（= 列数）
    # 所以返回的东西形状是 [N][M]：out[i][j] 就是 a[i] 对 b[j] 的 IoU
    out = [[0.0] * len(boxes_b) for _ in range(len(boxes_a))]
    for i, a in enumerate(boxes_a):        # i 走行
        for j, b in enumerate(boxes_b):    # j 走列
            out[i][j] = box_iou(a, b)      # 复用单框版，别重复写公式
    return out


def task1():
    print("\n--- 任务 1: 手算 IoU + 两套实现 ---")
    # 6 组"手算校准"样例：答案心里有数，代码只是核对你有没有理解交集/并集
    cases = [
        ("完全重合",     [0, 0, 10, 10], [0, 0, 10, 10], 1.0),
        ("对角错开一半", [0, 0, 10, 10], [5, 5, 15, 15], 0.1429),   # 25 / 175
        ("不相交",       [0, 0, 10, 10], [20, 20, 30, 30], 0.0),
        ("小框在大框里", [1, 1, 3, 3],   [0, 0, 10, 10], 0.04),     # 4 / 100
        ("只贴一条边",   [0, 0, 10, 10], [10, 0, 20, 10], 0.0),     # 交集是宽 0 的线 → 面积 0
        ("同心缩到 60%", [0, 0, 10, 10], [2, 2, 8, 8],   0.36),     # 36 / 100
    ]
    for name, b1, b2, want in cases:
        got = box_iou(b1, b2)
        flag = "OK " if abs(got - want) < 1e-3 else "BAD"
        print(f"  [{flag}] {name:<12} IoU = {got:.4f}   期望 {want}")
    # 期望：6 个 OK

    M = iou_matrix([[0, 0, 10, 10]],
                   [[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]])
    print(f"  iou_matrix 1×3 -> {len(M)}×{len(M[0])}: {[round(v, 4) for v in M[0]]}")
    # 期望：iou_matrix 1×3 -> 1×3: [1.0, 0.1429, 0.0]


# ============================================================
# 任务 2：真实 VOC 框上的 IoU
# ============================================================
def task2(ann):
    print("\n--- 任务 2: 真实 VOC 框上的 IoU ---")
    n_box = sum(len(a["boxes"]) for a in ann)
    n_cat = sum(l == 0 for a in ann for l in a["labels"])
    n_dog = sum(l == 1 for a in ann for l in a["labels"])
    multi = [a for a in ann if len(a["boxes"]) > 1]
    both = [a for a in ann if len(set(a["labels"])) > 1]
    print(f"  图 {len(ann)} | 框 {n_box}（cat {n_cat} / dog {n_dog}）| "
          f"多目标图 {len(multi)} | 猫狗同图 {len(both)}")

    # 同一张图里两个 GT 框的 IoU：正常实例之间基本不重叠
    same = []
    for a in multi[:30]:
        bs = a["boxes"]
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                same.append(box_iou(bs[i], bs[j]))
    print(f"  同图不同 GT 框 IoU（前 30 张多目标图，{len(same)} 对）："
          f"min {min(same):.4f} / median {sorted(same)[len(same)//2]:.4f} / max {max(same):.4f}")

    # 猫狗同图：一只猫整个蹲在狗的框里 → IoU 能到 0.57，这就是任务 4 的伏笔
    cd = []
    for a in both:
        for i in range(len(a["boxes"])):
            for j in range(i + 1, len(a["boxes"])):
                if a["labels"][i] != a["labels"][j]:
                    cd.append((box_iou(a["boxes"][i], a["boxes"][j]), a["xml"]))
    cd.sort(reverse=True)
    print("  猫狗同图 IoU 前 3：",
          [(round(v, 4), x) for v, x in cd[:3]])

    # 空3：IoU 对"平移"和"缩放"的敏感性 —— 用 200×200 的方框 base = [100,100,300,300]
    #   提示：平移 dx：框整体右移 dx → box_iou(base, [100+dx, 100, 300+dx, 300])，dx 取 0,10,20,40,60,100
    #        缩放 s ：框以中心 (200,200) 为中心缩到 s 倍 →
    #                 [200−100s, 200−100s, 200+100s, 200+100s]，s 取 1.0,0.9,0.8,0.5
    #        结果各存成 dict（键 dx / s，值 round(..., 4)）再 print
    #   期望：dx → 1.0 / 0.9048 / 0.8182 / 0.6667 / 0.5385 / 0.3333
    #        s  → 1.0 / 0.81 / 0.64 / 0.25
    #   记结论：dx=40（平移 20% 边长）IoU 还有 0.667；边长缩到 0.8 倍 IoU 就只剩 0.64。
    #            —— IoU 对"面积差"比对"位置差"更敏感，因为面积是平方关系。
    # ---- 空3：让框"挪一挪"和"缩一缩"，看 IoU 怎么掉 ----
    base = [100, 100, 300, 300]  # 200×200 的参照框
    # 平移：x 方向整体右移 dx，宽高不变（y 不动）→ 只有位置偏，面积一样
    shift = {dx: round(box_iou(base, [100 + dx, 100, 300 + dx, 300]), 4)
             for dx in (0, 10, 20, 40, 60, 100)}
    # 缩放：以中心 (200,200) 为心，边长变成原来的 s 倍
    # 左上 = 中心 − 半边长 = 200 − 100s；右下 = 中心 + 半边长 = 200 + 100s
    # 因为同心小框整个落在大框里，交集 = 小框、并集 = 大框 → IoU 恒等于 s²
    scale = {s: round(box_iou(base, [200 - 100 * s, 200 - 100 * s,
                                     200 + 100 * s, 200 + 100 * s]), 4)
             for s in (1.0, 0.9, 0.8, 0.5)}
    print("  平移 dx:", shift)
    print("  缩放 s :", scale)


# ============================================================
# 任务 3：手写 NMS（单类）
# ============================================================
def nms(boxes, scores, iou_thresh):
    """单类 NMS：输入 N 个框和 N 个分数 → 返回保留下来的下标 list（按分数从高到低）。

    算法（就这 6 行，面试要能默写）：
      1. 按分数从高到低排 idx
      2. 取当前最高分的 i，收进 keep
      3. 剩下的框里，和 i 的 IoU > 阈值的全扔掉（它们被认为是 i 的重复检测）
      4. 重复 2~3 直到没有框
    """
    # 空4：实现 nms
    #   提示：idx = sorted(range(len(scores)), key=lambda i: -scores[i])
    #        keep = []
    #        while idx:
    #            i = idx[0]; keep.append(i)
    #            if len(idx) == 1: break
    #            ious = iou_matrix([boxes[i]], [boxes[j] for j in idx[1:]])[0]
    #            idx = [j for j, v in zip(idx[1:], ious) if v <= iou_thresh]
    #        return keep
    #   注意：是 "v <= thresh 留下"（阈值上取 ≤），不是 < 也不是 >
    #   期望：见 task3 的合成样例（0.9 → [0,1,2,3]；0.7 → [0,2,3]；0.5 → [0,3]；0.3 → [0,3]）
    # ---- 空4：NMS 六行骨架 ----
    # 第 1 步：把"下标"按分数从高到低排好（排下标而不是排分数，
    #           是因为后面要用 boxes[i] 取框，必须保住"顺序 + 身份"的对应）
    idx = sorted(range(len(scores)), key=lambda i: -scores[i])

    keep = []
    while idx:                              # 只要还有候选框就继续
        i = idx[0]                          # 当前队列里分数最高的那个 → 本轮"擂主"
        keep.append(i)                      # 擂主直接保留，不参加检查
        if len(idx) == 1:                   # 只剩它自己了，没得砍
            break
        # 第 3 步：擂主 vs 剩下的每一个，形状 [1][K]，取 [0] 拉平成长度 K 的列表
        # 注意 boxes[j] 必须按 idx[1:] 的原顺序取，才能和下面的 zip 对齐
        ious = iou_matrix([boxes[i]], [boxes[j] for j in idx[1:]])[0]
        # 只留下"IoU ≤ 阈值"的（> 阈值的都是擂主的重复框，扔掉）
        idx = [j for j, v in zip(idx[1:], ious) if v <= iou_thresh]
    return keep


def task3():
    print("\n--- 任务 3: 手写 NMS（合成样例）---")
    # 三个套在一起的框 + 一个远处的框；分数 0.9 / 0.8 / 0.7 / 0.6
    # 两两 IoU：0-1 = 0.81，0-2 = 0.64，1-2 = 0.79，跟 3 都是 0
    boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [2, 2, 10, 10], [50, 50, 60, 60]]
    scores = [0.9, 0.8, 0.7, 0.6]
    print("  两两 IoU：0-1 0.81 | 0-2 0.64 | 1-2 0.79 | 与 3 全 0")
    # 空5：对 4 个阈值各跑一次 nms，打印保留的下标
    #   提示：for t in (0.9, 0.7, 0.5, 0.3): print(t, nms(boxes, scores, t))
    #   期望：0.9 → [0, 1, 2, 3]（0.81 < 0.9，谁都不砍）
    #        0.7 → [0, 2, 3]   （0 砍掉 1；0-2 的 0.64 ≤ 0.7 留下）
    #        0.5 → [0, 3]      （0 砍掉 1、2；两个都 > 0.5）
    #        0.3 → [0, 3]      （跟 0.5 一样 —— 阈值再低也没得砍了）
    #   一句话：阈值越低，砍得越狠；阈值越高，越容易留下一堆重复框。
    # 空5：对 4 个阈值各跑一次（这四行已给好，看清"阈值越低砍得越狠"）
    for t in (0.9, 0.7, 0.5, 0.3):
        print(f"  thresh={t}: keep={nms(boxes, scores, t)}")


# ============================================================
# 任务 4：按类 NMS vs 类无关 NMS
# ============================================================
def nms_per_class(boxes, scores, labels, iou_thresh):
    """按类别分开做 NMS：返回保留下来的下标 list（升序，方便对照 boxes）。

    为什么：一只猫蹲在狗前面，两个框 IoU 有 0.57；如果混在一起排队，
    低分的那个物种会被高分的那个直接当"重复框"砍掉 —— 这是真实的误杀。
    检测器的约定是：每个类别各自 NMS（同类的重复框才砍）。
    """
    # 空6：实现 nms_per_class
    #   提示：keep = []
    #        对每个出现的类别 c：把"该类的下标"聚成 idx_c
    #            sub_keep = nms([boxes[i] for i in idx_c], [scores[i] for i in idx_c], iou_thresh)
    #            keep += [idx_c[k] for k in sub_keep]
    #        return sorted(keep)
    #   期望：对 001825 那对框（cat 0.80 / dog 0.90），thresh=0.5 时
    #        类无关 NMS 只剩 [1]（dog）；按类 NMS 两个都留 [0, 1]
    # ---- 空6：按类别分堆，每堆各跑一次 NMS ----
    keep = []
    for c in set(labels):                  # set 去重 → 只遍历"出现过的类别"
        # 第一次映射：全局下标 → 该类下标。例：labels=[0,1,0,0] 时 c=0 → [0,2,3]
        idx_c = [i for i, l in enumerate(labels) if l == c]
        # 把该类那几个框"拎出来"组成子列表，对子列表做单类 NMS
        # 注意：不能写 boxes[idx_c]（纯 list 不支持花式索引，会 TypeError）
        sub_keep = nms([boxes[i] for i in idx_c],
                       [scores[i] for i in idx_c], iou_thresh)
        # 第二次映射：子列表里的第 k 个 → 全局 idx_c[k]。这步省了就会把别的类的框留下
        keep += [idx_c[k] for k in sub_keep]
    return sorted(keep)                    # 排序后与 boxes 顺序对齐，方便对照


def task4(ann):
    print("\n--- 任务 4: 按类 NMS vs 类无关 NMS ---")
    # 拿 really 的 001825.xml：dog 框 [1,3,500,372] 把 cat 框 [1,39,403,300] 整个包住
    rec = next(a for a in ann if a["xml"] == "001825.xml")
    boxes = rec["boxes"]                       # [[1,39,403,300], [1,3,500,372]]
    labels = rec["labels"]                     # [0, 1]
    scores = [0.80, 0.90]                      # 假设 dog 分更高（大框、置信度高）
    print(f"  001825.xml 框: {boxes} labels: {[IDX_TO_CLASS[l] for l in labels]} "
          f"IoU = {box_iou(boxes[0], boxes[1]):.4f}")
    print("  类无关 NMS @0.5:", nms(boxes, scores, 0.5))
    print("  按类 NMS   @0.5:", nms_per_class(boxes, scores, labels, 0.5))
    # 期望：类无关 [1]（cat 被当重复框砍了）| 按类 [0, 1]（两个都留）
    # 记结论：NMS 永远按类别分组做，不能把不同类混在一个队列里。


# ============================================================
# 任务 5：模拟检测结果 → 贪心匹配 → PR / AP
# ============================================================
def simulate_predictions(ann, seed=42):
    """造一批"假检测结果"（因为没有真检测器）。

    每个 GT 框造一个"抖动预测"：框的边缘随机偏 6% 左右，分数 0.90~0.99（当 TP 候选）；
    再随机撒 300 个位置随机的假框，分数 0.25~0.70（当 FP 候选）。
    返回 list[dict]: {"img": 图片下标, "box": [x1,y1,x2,y2], "label": 0/1, "score": float, "gt": bool}
    """
    rng = random.Random(seed)
    preds = []
    for ai, a in enumerate(ann):
        for b, l in zip(a["boxes"], a["labels"]):
            w, h = b[2] - b[0], b[3] - b[1]
            jx, jy = rng.gauss(0, 0.06 * w), rng.gauss(0, 0.06 * h)   # 中心抖动
            jw, jh = rng.gauss(0, 0.06 * w), rng.gauss(0, 0.06 * h)   # 宽高抖动
            pb = [b[0] - jw / 2 + jx, b[1] - jh / 2 + jy,
                  b[2] + jw / 2 + jx, b[3] + jh / 2 + jy]
            preds.append({"img": ai, "box": pb, "label": l,
                          "score": rng.uniform(0.90, 0.99), "gt": True})
    for _ in range(300):
        ai = rng.randrange(len(ann))
        a = ann[ai]
        bw, bh = rng.randint(30, 120), rng.randint(30, 120)
        x1 = rng.randint(0, a["W"] - bw)
        y1 = rng.randint(0, a["H"] - bh)
        preds.append({"img": ai, "box": [x1, y1, x1 + bw, y1 + bh],
                      "label": rng.choice([0, 1]),
                      "score": rng.uniform(0.25, 0.70), "gt": False})
    return preds


def match_predictions(preds, ann, nms_thresh, class_aware=True, iou_thr=0.5):
    """先按图（+类别）做 NMS，再按分数从高到低贪心匹配 GT → 返回 tp_flags（1=TP, 0=FP）。

    匹配规则（PASCAL VOC 口径）：
      · 预测按分数从高到低走
      · 去该图同类别、IoU ≥ iou_thr 的 GT 里找 IoU 最大的那个
      · 该 GT 没被别人匹配过 → TP，打上"已匹配"标记；否则 → FP（重复检测）
      · 找不到 IoU 达标的 GT → FP
    """
    # ---- 第一步：NMS 去重（这段已写好，看清"按类/类无关"只是分组键不同）----
    groups = {}
    for p in preds:
        key = (p["img"], p["label"]) if class_aware else (p["img"],)
        groups.setdefault(key, []).append(p)
    kept = []
    for g in groups.values():                      # 每组内部做 NMS
        g.sort(key=lambda x: -x["score"])          # 分数高的排前面
        keep = nms([x["box"] for x in g], [x["score"] for x in g], nms_thresh)
        kept += [g[i] for i in keep]
    kept.sort(key=lambda x: -x["score"])           # 全部保留框再按分数排一次

    # 空7：贪心匹配，生成 tp_flags
    #   提示：matched = set()   # 存 (img_idx, gt_idx) 已匹配的 GT
    #        tp_flags = []
    #        for p in kept:
    #            a = ann[p["img"]]
    #            遍历 a["boxes"] 里跟 p["label"] 同类、且 (p["img"], gi) 还没匹配的 GT，
    #            找 IoU 最大的那个（best_i, best_v）
    #            best_v >= iou_thr → TP=1，matched.add((p["img"], best_i))；否则 FP=0
    #            tp_flags.append(...)
    #        return tp_flags
    #   期望（nms_thresh=0.5, class_aware=True）：len(tp_flags) = 1224，TP 和 = 925
    # ---- 空7：按分数从高到低，逐个预测框去"认领"GT ----
    matched = set()                        # 记 (图号, 该图第几个GT)，一个 GT 只能被认领一次
    tp_flags = []
    for p in kept:                         # kept 已按分数降序排好
        a = ann[p["img"]]                  # 这个预测框所属图片的真值信息
        best_i, best_v = -1, 0.0           # 在所有候选 GT 里找 IoU 最大的那个
        for gi, (gb, gl) in enumerate(zip(a["boxes"], a["labels"])):
            # 两条过滤：类别必须一致；这个 GT 不能已经被更高分的框认领过
            if gl != p["label"] or (p["img"], gi) in matched:
                continue
            v = box_iou(p["box"], gb)
            if v > best_v:
                best_v, best_i = v, gi
        if best_v >= iou_thr:              # IoU 达标 → 真的框住了这个 GT
            tp_flags.append(1)
            matched.add((p["img"], best_i))  # 标记已认领，后来的框不许再抢
        else:
            tp_flags.append(0)             # 没框住任何 GT（或都被抢光了）→ FP
    return tp_flags


def compute_ap(tp_flags, n_gt):
    """全点插值 AP（PASCAL VOC 2010 以后的口径）：tp_flags 是按分数降序的 0/1 列表。

    步骤：
      1. 逐点算 precision = TP/(TP+FP)，recall = TP/n_gt
      2. 从右往左把 precision 取成"后缀最大值" → 单调不增的包络
      3. 首尾补 (0,0) 和 (1,0)，对每个 recall 增量 × 那个点的 precision 求和
    """
    # 空8：实现 compute_ap，返回一个 float
    #   提示：prec, rec = [], []；c_tp = c_fp = 0；for f in tp_flags: c_tp += f; c_fp += 1 - f
    #             prec.append(c_tp/(c_tp+c_fp)); rec.append(c_tp/n_gt)
    #        mrec = [0.0] + rec + [1.0]；mpre = [0.0] + prec + [0.0]
    #        for i in range(len(mpre)-2, -1, -1): mpre[i] = max(mpre[i], mpre[i+1])
    #        return sum((mrec[i+1]-mrec[i]) * mpre[i+1] for i in range(len(mrec)-1))
    #   期望：nms=0.5、类内 NMS 时 AP = 0.9978（模拟数据很干净，别指望它像真检测器）
    #        换个 nms=0.3 会掉到 0.9838 —— 为什么掉，看 task5 的 tp/recall 列
    # ---- 空8：PR 曲线 + 全点插值面积 ----
    prec, rec = [], []
    c_tp = c_fp = 0
    for f in tp_flags:                     # 按分数从高到低，一个个"报出去"
        c_tp += f                          # f=1 是 TP，f=0 是 FP
        c_fp += 1 - f
        prec.append(c_tp / (c_tp + c_fp))  # 精确率：报出的框里对的比例
        rec.append(c_tp / n_gt)            # 召回率：GT 里被找回来的比例
    # 首尾补点：起点 (recall=0, prec=0)，终点 (recall=1, prec=0)
    mrec = [0.0] + rec + [1.0]
    mpre = [0.0] + prec + [0.0]
    # 包络：从右往左取后缀最大值 → precision 随 recall 单调不增（VOC 2010 后的口径）
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    # 面积：每段 recall 增量 × 该段的 precision 高度
    return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1] for i in range(len(mrec) - 1))


def task5(ann, preds):
    print("\n--- 任务 5: 模拟检测 → NMS → 匹配 → AP ---")
    n_gt = sum(len(a["boxes"]) for a in ann)
    print(f"  GT {n_gt} 个, 预测 {len(preds)} 个")
    rows = []
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        flags = match_predictions(preds, ann, nms_thresh=t, class_aware=True)
        ap = compute_ap(flags, n_gt)
        tp = sum(flags)
        rows.append((t, len(flags), tp, len(flags) - tp, ap))
        print(f"  类内NMS thresh={t} | 保留 {len(flags):4d} | TP {tp:3d} | FP {len(flags)-tp:3d} | AP {ap:.4f}")
    # 期望：0.3 → 1209 / 912 / 297 / 0.9838
    #        0.4 → 1216 / 919 / 297 / 0.9914
    #        0.5 → 1224 / 925 / 299 / 0.9978
    #        0.6 → 1225 / 926 / 299 / 0.9989
    #        0.7 → 1226 / 927 / 299 / 1.0000
    # 看 0.3 那一行：阈值太狠，同一张图里两只猫的抖动框互相 IoU>0.3 被砍掉 13 个 TP → recall 掉。

    # 对照：类无关 NMS（把猫狗混一个队列）在 0.5 下的 AP
    flags_g = match_predictions(preds, ann, nms_thresh=0.5, class_aware=False)
    print(f"  类无关NMS thresh=0.5 | 保留 {len(flags_g)} | TP {sum(flags_g)} | AP {compute_ap(flags_g, n_gt):.4f}")
    # 期望：1223 / 924 / 0.9968 —— 只差 1 个 TP，就是 001825 那对猫狗框的误杀

    # 换个维度：匹配时 IoU 阈值（0.3 / 0.5 / 0.7）对 AP 的影响
    for it in (0.3, 0.5, 0.7):
        f = match_predictions(preds, ann, nms_thresh=0.5, class_aware=True, iou_thr=it)
        print(f"  IoU 阈值 {it} → AP {compute_ap(f, n_gt):.4f}")
    # 期望：0.9978 / 0.9978 / 0.8716 —— IoU 0.7 要求"框贴得很紧"，6% 抖动的预测就挂了一批

    # 把本次实测数字落盘，方便写讲义/复习时对照
    out = {
        "n_gt": n_gt, "n_pred": len(preds),
        "sweep_aware": {str(r[0]): {"kept": r[1], "tp": r[2], "fp": r[3], "ap": round(r[4], 4)} for r in rows},
        "agnostic_0.5": {"kept": len(flags_g), "tp": sum(flags_g),
                         "ap": round(compute_ap(flags_g, n_gt), 4)},
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "day14_result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def task6():
    print("\n--- 任务 6: 五条结论 ---")
    # 空9 结论：在下面按五条写（写成注释即可），每条一行，要能在面试里直接背出来：
    #   ① IoU 是什么（公式 + 它衡量的东西 + 为什么检测里到处是它）
    #   ② 手写 NMS 的六行骨架（排序 → 取最高分 → 算 IoU → 砍 > 阈值的 → 循环）
    #   ③ 为什么必须按类做 NMS（用 001825 的猫狗框 IoU 0.5698 做例子）
    #   ④ NMS 阈值怎么选（0.3 → 0.9978 掉在哪；0.5 是业界默认；配合 IoU 阈值 0.5）
    #   ⑤ IoU 与 AP 的关系（TP 判定靠 IoU；AP 是 PR 曲线面积；IoU 阈值 0.7 时 AP 掉到 0.8716）
    #
    # ---- 空9：五条结论（能背出来才算过） ----
    # ① IoU 是什么：IoU = 交集 ÷ 并集，衡量"两个框重合多少"。
    #    交集左上取 max、右下取 min，宽高必须 max(0, ·) 截断（否则负×负=正，
    #    不相交会被算成 1.0）；并集 = A + B − 交集，为 0 要防零除。
    #    它是检测里唯一通用的尺子：NMS 去重、判 TP、算 AP、训练时分配正样本，全用它。
    #
    # ② 手写 NMS 的六行骨架：按分数降序排下标 → 取 idx[0] 当擂主收进 keep →
    #    算擂主与剩下的 IoU → 把 > 阈值的全删 → 循环到空。O(N²)。
    #    合成样例：阈值 0.9→[0,1,2,3]｜0.7→[0,2,3]｜0.5→[0,3]｜0.3→[0,3]。
    #
    # ③ 为什么必须按类 NMS：001825 里 cat[1,39,403,300] 被 dog[1,3,500,372] 整个包住，
    #    IoU = 104922/184131 = 0.5698 > 0.5；类无关 NMS 会把低分的 cat 当重复框砍掉
    #    （只剩 [1]），按类 NMS 两个都留 [0,1]。IoU 只量几何重叠，分不清"重复检测"
    #    和"两个实例一前一后"。
    #
    # ④ 阈值怎么选：NMS 阈值 0.5 是默认；压到 0.3 会误杀同图多实例
    #    （927 GT 上 AP 0.9978→0.9838，TP 925→912）；放到 0.7 几乎不砍，
    #    真检测器会漏出成堆重复框。
    #
    # ⑤ IoU 与 AP 的关系：匹配 IoU 阈值决定"算不算检对"，AP 是 PR 曲线包络面积；
    #    阈值 0.5→0.7 时，同一批 6% 抖动的预测 AP 从 0.9978 掉到 0.8716。
    #    注意 NMS 阈值和匹配 IoU 阈值是两个独立参数，别混。
    print("  五条结论已写在源码注释里（①②③④⑤），能不看讲义复述一遍才算过")


def main():
    ann = load_boxes()
    task1()
    task2(ann)
    task3()
    task4(ann)
    preds = simulate_predictions(ann)
    task5(ann, preds)
    task6()


if __name__ == "__main__":
    main()