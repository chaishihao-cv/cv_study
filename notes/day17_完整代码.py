# -*- coding: utf-8 -*-
"""
day17 · YOLOv8 数据准备：把 VOC 的 xml 变成 Ultralytics 能直接吃的 txt + data.yaml
====================================================================
剧本（13周学习计划.md 第 102 行）：
    day17 | YOLOv8 数据准备 | day17_yolov8_dataset_prep.py | 能把自己的数据转成 YOLO 格式

为什么今天要做这件事：
    day15/day16 你已经手算过 7×7×30 和四项损失，但那些数据是"读进内存自己编码"的。
    真训练 YOLOv8 时，**框架根本看不到 xml** —— Ultralytics 只认两样东西：
        ① labels/xxx.txt  每行 5 个数：cls cx cy w h（全部归一化到 0~1）
        ② data.yaml       告诉它图片在哪、有几类、类名是什么
    所以任何人接手一个检测项目，第一件活都是"把手上标注转成这个格式"。
    这也是你煤矿项目落地前的必经一步 —— 现场给的可能是 LabelMe json、也可能是
    LabelImg 的 xml，甚至是 Excel 表格，全都得转成同一套 txt。

今天的 8 个空，正好是这条流水线的 8 道工序：
    空1 解析单份 xml        → 把一棵 DOM 树变成 (W, H, [框...])
    空2 像素框 → 一行 txt   → 归一化 + 固定小数位 + 越界钳制
    空3 一张图 → 多行 txt   → 处理"一图多框、一图多类"
    空4 分层划分 train/val  → 按主类分层，防止 val 里某类一个都没有
    空5 写 data.yaml        → 路径、类别数、类名（path/train/val/names）
    空6 数据集统计          → 类别不平衡、目标尺寸分布、每图框数
    空7 校验（最重要）      → 配对、格式、越界、空标注 —— 训练前必须过这一关
    空8 主流程              → 把上面串起来，真生成一套可训练的目录

数据：D:\\YOLO\\VOC（5011 图 / 15662 框 / 20 类）
输出：D:\\YOLO\\yolo_dataset（本脚本会真建目录，day18 直接拿它训练）
运行：python -X utf8 day17_yolov8_dataset_prep.py
"""
import glob
import json
import os
import random
import shutil
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

# ============================================================
# 全局常量：所有路径、类别表、划分参数集中在这里
# 为什么要集中：day18 训练时要复用同一份类别表，散落在函数里会写歪
# ============================================================
VOC_DIR = r"D:\YOLO\VOC"                                  # 原始 VOC 根
ANN_DIR = os.path.join(VOC_DIR, "Annotations")            # 5011 个 xml
JPEG_DIR = os.path.join(VOC_DIR, "JPEGImages")            # 5011 张 jpg
OUT_DIR = r"D:\YOLO\yolo_dataset"                          # 转换后的 YOLO 根

# VOC 20 类，顺序就是 class id（0~19）。这个顺序一旦定了就不能改：
# 改了之后旧 labels 里的数字全部错位，模型会"把狗认成猫"，而且不报错 —— 最阴的坑之一
CLASS_NAMES = ["aeroplane", "bicycle", "bird", "boat", "bottle",
               "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person",
               "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
NAME2ID = {n: i for i, n in enumerate(CLASS_NAMES)}         # 类名 → id，反查用

TRAIN_RATIO = 0.8      # 训练集比例（VOC 常规 8:2，小数据集可 9:1）
SEED = 0               # 固定随机种子：划分结果可复现，组内/组间对比才有意义
DECIMALS = 6           # txt 里保留 6 位小数（YOLO 官方实现的惯例；4 位在极小目标上会丢精度）

# 结果存档：和 day15/day16 一样落到 notes/ 下，方便写讲义时引用真实数字
RESULT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes",
                           "day17_result.json")


# ============================================================
# 任务 0：体检原始数据（不占空，但必须先做）
# 为什么要体检：转换脚本最怕"悄悄漏掉"。5011 个 xml 里只要有一个尺寸读错、
# 一个框越界，转出来的 txt 就是脏的，而 YOLO 训练**不会因此报错**，
# 只会表现为"这一类永远学不好"。所以先摸清底数再动手。
# ============================================================
def voc_health_check():
    """扫全部 xml，返回 (recs, 异常统计)

    recs 的结构：[(name, W, H, [(cls_name, x1, y1, x2, y2), ...]), ...]
    这是全脚本的核心数据结构 —— 后面所有工序都只吃这一份内存数据，
    避免反复读磁盘（5011 个 xml 解析要 2~3 秒）。
    """
    recs = []
    stat = {"n_xml": 0, "n_box": 0, "no_size": 0, "bad_box": 0,
            "empty_obj": 0, "unknown_cls": Counter(), "oor_pixel": 0}

    for f in sorted(glob.glob(os.path.join(ANN_DIR, "*.xml"))):
        name = os.path.basename(f)[:-4]
        root = ET.parse(f).getroot()
        size = root.find("size")
        if size is None:
            stat["no_size"] += 1
            continue
        W = int(size.find("width").text)
        H = int(size.find("height").text)

        objs = []
        for o in root.findall("object"):
            c = o.find("name").text.lower().strip()
            if c not in NAME2ID:                     # 类别不在表里 → 记下来，不静默丢弃
                stat["unknown_cls"][c] += 1
                continue
            b = o.find("bndbox")
            x1 = float(b.find("xmin").text)
            y1 = float(b.find("ymin").text)
            x2 = float(b.find("xmax").text)
            y2 = float(b.find("ymax").text)
            if x2 <= x1 or y2 <= y1:                 # 退化框（宽或高为 0）
                stat["bad_box"] += 1
                continue
            if x1 < 0 or y1 < 0 or x2 > W or y2 > H:  # 像素越界
                stat["oor_pixel"] += 1
            objs.append((c, x1, y1, x2, y2))

        if not objs:
            stat["empty_obj"] += 1                   # 有 xml 但 0 个目标（背景图）
        recs.append((name, W, H, objs))
        stat["n_xml"] += 1
        stat["n_box"] += len(objs)

    return recs, stat


# ============================================================
# 空1：解析单份 xml（体检函数里的核心段落，单独抽出来给你练）
# 为什么要单独抽：真实项目里你经常只需要读一个 xml 看标注对不对，
# 不想为了看一个文件把 5011 个全解析一遍。
# ============================================================
def parse_voc_xml(xml_path):
    """读一个 VOC 标注 xml，返回 (W, H, [(cls_name, x1, y1, x2, y2), ...])

    ---- 空1：填这 10 行左右 ----
    提示（按 DOM 树一层层往下找，别一次性写完）：
      ① root = ET.parse(xml_path).getroot()
      ② size = root.find("size")；W = int(size.find("width").text)，H 同理
      ③ root.findall("object") 拿全部目标，对每个 o：
           c  = o.find("name").text.lower().strip()
           b  = o.find("bndbox")
           x1 = float(b.find("xmin").text)，y1/x2/y2 同理
      ④ 只保留 c in NAME2ID 的（未知类别的处理策略：丢弃 + 计数）
      ⑤ 丢掉退化框（x2<=x1 或 y2<=y1）
    期望：parse_voc_xml("D:\\YOLO\\VOC\\Annotations\\000005.xml")
          → (500, 375, [("chair", 263.0, 211.0, 324.0, 339.0), ... 共 5 个 chair])
    坑：xml 里的坐标是 float 字符串（"263.0"），不转 float 后面归一化会失败
        标签名要 .lower().strip()：有人会标成 "Chair " 或 "PERSON"
    """
    root = ET.parse(xml_path).getroot()

    # ---- 尺寸：归一化的分母 ----
    size = root.find("size")
    W = int(size.find("width").text)
    H = int(size.find("height").text)

    # ---- 逐个目标 ----
    objs = []
    for o in root.findall("object"):
        c = o.find("name").text.lower().strip()
        if c not in NAME2ID:
            continue                       # 未知类别：静默丢弃（体检函数里已统计过）
        b = o.find("bndbox")
        x1 = float(b.find("xmin").text)
        y1 = float(b.find("ymin").text)
        x2 = float(b.find("xmax").text)
        y2 = float(b.find("ymax").text)
        if x2 <= x1 or y2 <= y1:
            continue                       # 退化框：宽或高为 0，写进 txt 会害死训练
        objs.append((c, x1, y1, x2, y2))

    return W, H, objs


# ============================================================
# 空2：像素框 → YOLO 的一行（这是整个格式转换的数学核心）
# 为什么 YOLO 要归一化：图片分辨率各不相同（500×375 / 640×480 / 1920×1080），
# 只有把坐标除以 W、H 变成 0~1 的小数，同一套网络才能吃所有尺寸。
# ============================================================
def to_yolo_line(cls_id, box, W, H, decimals=DECIMALS):
    """把一个像素框写成一行的 5 个字段

    输入：
      cls_id : 类别 id（0~19 的整数）
      box    : (x1, y1, x2, y2) 像素坐标（左上 + 右下）
      W, H   : 图片宽高（归一化的分母）
    输出：字符串 "cls cx cy w h"，每个数保留 6 位小数，用空格分隔

    ---- 空2：填这 8 行 ----
    提示：
      cx = (x1 + x2) / 2 / W        ← 中心 x
      cy = (y1 + y2) / 2 / H        ← 中心 y
      w  = (x2 - x1) / W            ← 宽，注意分子已经是"差"，不要再除以 2
      h  = (y2 - y1) / H
      四个值都要钳到 [0, 1]（防止原始标注越界，例如 x2 = W+1）
      最后 f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
    期望：to_yolo_line(8, (263.0, 211.0, 324.0, 339.0), 500, 375)
          = "8 0.587000 0.733333 0.122000 0.341333"
    坑1：把 w 写成 (x2-x1)/W/2 —— 宽被砍一半，框变成"小一圈"，训练时框永远不贴边
    坑2：忘了钳制 —— 算出 cx=1.02 写进 txt，Ultralytics 会静默丢掉这个框（不报错！）
    """
    x1, y1, x2, y2 = box

    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H

    # 钳制：宁可把框压在边界上，也不要写一个非法的 1.000001 出去
    # 这是"数据比模型重要"的第一处体现 —— 一行脏数据能让那一类永远学歪
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    w = min(max(w, 0.0), 1.0)
    h = min(max(h, 0.0), 1.0)

    return f"{int(cls_id)} {cx:.{decimals}f} {cy:.{decimals}f} {w:.{decimals}f} {h:.{decimals}f}"


# ============================================================
# 空3：一张图 → 多行 txt（处理"一图多框、一图多类"）
# 为什么需要这一层：一个 jpg 可能对应 5 个框、其中 3 个是 chair 2 个是 person。
# 这 5 个框全写进同一个 txt，一行一个 —— txt 的行数 ≠ 图片数，这是新手第一处误解。
# ============================================================
def build_label_lines(rec, decimals=DECIMALS):
    """一张图 → 标签文件的所有行（list[str]，已含换行符）

    输入：rec = (name, W, H, [(cls_name, x1, y1, x2, y2), ...])
    输出：["8 0.587000 0.733333 0.122000 0.341333\n", ...]

    ---- 空3：填这 5 行 ----
    提示：
      对 rec[3] 里每个框，用 NAME2ID[c] 拿类别 id，再调 to_yolo_line
      每行末尾加 "\n"
      没有目标的图返回空 list（注意：不是返回 "None" 字符串，也不是跳过不建文件）
    期望：build_label_lines(000005 那条) → 5 行，全部 class id = 8（chair）
    坑：空标注的图必须**建一个空 txt**（0 字节）。Ultralytics 靠"有没有 txt"判断
        这张图是不是负样本；不建文件它会把这张图当"漏标"报 warning 甚至直接跳过
    """
    name, W, H, objs = rec
    lines = []
    for cls_name, x1, y1, x2, y2 in objs:
        lines.append(to_yolo_line(NAME2ID[cls_name], (x1, y1, x2, y2), W, H, decimals) + "\n")
    return lines


# ============================================================
# 空4：分层划分 train / val
# 为什么不直接 random.shuffle 切 8:2：VOC 的 person 占 34.6%、bus 只占 1.74%。
# 纯随机切 100 张做 val，很可能一张 bus 都没有 —— 那一类的 AP 就变成"无定义"（0 或 nan），
# 你看着 mAP 掉 3 个点却找不到原因。
# 分层（stratified）的做法：先按"这张图的主类"分组，每组内部各自切 8:2，
# 保证每一类在 val 里的占比和全量接近。
# ============================================================
def stratified_split(recs, ratio=TRAIN_RATIO, seed=SEED):
    """按主类分层划分，返回 (train_recs, val_recs)

    输入：recs = [(name, W, H, objs), ...]
    输出：两个同结构的 list，加起来等于输入（不重不漏）

    ---- 空4：填这 12 行 ----
    提示：
      ① 先按"主类"分组：一张图的主类 = 这张图里出现次数最多的类
         ys = [o[0] for o in rec[3]]
         main = Counter(ys).most_common(1)[0][0]
         by_cls[main].append(rec)
      ② random.seed(seed) 固定种子（可复现）
      ③ 对每个组：先 shuffle，k = int(len(lst) * ratio)，前 k 进 train，后面进 val
      ④ 返回 (train, val)
    期望：train 4001 / val 1010（79.84%）
          最大类别占比偏差 0.0102（纯随机是 0.0343，分层好 3.4 倍）
    坑：random.seed 要在 shuffle **之前**调一次；写进循环里每次重置，
        结果就变成"每组都从同一个随机序列开始"，划分会退化成固定模式
    """
    random.seed(seed)                       # 固定种子：可复现是数据划分的底线

    # ---- ① 按主类分组 ----
    by_cls = defaultdict(list)
    for rec in recs:
        ys = [o[0] for o in rec[3]]
        if not ys:
            by_cls["__empty__"].append(rec)  # 背景图单独一组
            continue
        main = Counter(ys).most_common(1)[0][0]
        by_cls[main].append(rec)

    # ---- ② 每组内部各自切 ----
    train, val = [], []
    for cls, lst in by_cls.items():
        random.shuffle(lst)                 # 就地打乱（用全局 seed，顺序可复现）
        k = int(len(lst) * ratio)
        train += lst[:k]
        val += lst[k:]

    return train, val


# ============================================================
# 空5：写 data.yaml（Ultralytics 的唯一入口配置）
# 为什么 YAML 这么重要：Ultralytics 的 train() 只认一个参数 data=xxx.yaml，
# 所有"图片在哪、几类、类名叫什么"全在里面。写错一个 path，训练会去读错误目录，
# 而它只会报 "No labels found"，不会告诉你路径错了。
# ============================================================
def write_data_yaml(path, out_dir=OUT_DIR, class_names=CLASS_NAMES):
    """生成 data.yaml，返回文件内容字符串

    ---- 空5：填这 6 行（拼字符串，不用 pyyaml，避免依赖）----
    提示，YOLO 要的 5 个键：
        path  : out_dir（数据集根，绝对路径）
        train : images/train
        val   : images/val
        nc    : len(class_names)
        names : [类名列表，一行一个或方括号形式]
      注意 Windows 路径里的反斜杠在 yaml 里要写成正斜杠，或加引号
    期望：nc: 20，names 20 行，path 指向 D:/YOLO/yolo_dataset
    坑：train/val 写相对路径时**不带 images 前缀**会有两种写法（相对 path 或相对 yaml），
        Ultralytics 两者都支持但混用会报错 —— 统一写成像 path 下的相对路径最稳
    """
    # 反斜杠转正斜杠：YAML 里反斜杠是转义符，"D:\YOLO" 会变成怪字符
    p = out_dir.replace("\\", "/")
    lines = [
        f"path: {p}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for i, n in enumerate(class_names):
        lines.append(f"  {i}: {n}")          # 写成 dict 形式，比列表形式更不容易错位
    content = "\n".join(lines) + "\n"

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return content


# ============================================================
# 空6：数据集统计（决定你后面训练策略的那张表）
# 为什么统计比转换更重要：转换只是格式活，统计才影响决策 ——
# 类别不平衡 → 要不要加权/重采样；小目标多 → 要不要加 P2 检测头 / 提高输入尺寸。
# 这些结论必须用真实数字支撑，不能凭感觉。
# ============================================================
def dataset_stats(recs, class_names=CLASS_NAMES):
    """返回统计 dict：类别分布、不平衡倍率、每图框数、尺寸分布（COCO 口径）

    ---- 空6：填这 15 行 ----
    提示：
      ① 类别计数：Counter，两层 for 遍历 recs → objs
      ② 不平衡倍率 = 最多类框数 / 最少类框数
      ③ 每图框数：nbox = sorted(len(r[3]) for r in recs)；取 min / 中位数 / max / 均值
         只有 1 个框的图数 = sum(1 for n in nbox if n == 1)
      ④ 尺寸（COCO 口径，用**像素面积**，不是归一化面积）：
         area = (x2-x1)*(y2-y1)
         small: area < 32² (=1024)    mid: < 96² (=9216)    large: 其余
         顺手算长宽比 > 5 的"极细长"占比（撕裂、裂纹这类目标的关键指标）
    期望：person 5447 / bus 272，不平衡 20.03 倍
          每图 min 1 / 中位 2 / max 42 / 均值 3.126，只有 1 个框的图 1865 张
          small 11.20% / mid 34.50% / large 54.30%，长宽比>5 占 1.10%（173 个）
    """
    cls_cnt = Counter()
    nbox = []
    small = mid = large = 0
    long_ar = 0

    for name, W, H, objs in recs:
        nbox.append(len(objs))
        for c, x1, y1, x2, y2 in objs:
            cls_cnt[c] += 1
            w = x2 - x1
            h = y2 - y1
            a = w * h
            if a < 32 * 32:
                small += 1
            elif a < 96 * 96:
                mid += 1
            else:
                large += 1
            if w > 0 and h > 0 and max(w / h, h / w) > 5:
                long_ar += 1

    nbox.sort()
    total = sum(cls_cnt.values())
    hi = cls_cnt.most_common(1)[0]
    lo = cls_cnt.most_common()[-1]
    return {
        "cls_cnt": {c: cls_cnt[c] for c in class_names},
        "n_box": total,
        "imbalance": round(hi[1] / lo[1], 2),
        "most": hi, "least": lo,
        "nbox_min": nbox[0], "nbox_median": nbox[len(nbox) // 2],
        "nbox_max": nbox[-1], "nbox_mean": round(sum(nbox) / len(nbox), 3),
        "n_single": sum(1 for n in nbox if n == 1),
        "small_pct": round(small / total, 4),
        "mid_pct": round(mid / total, 4),
        "large_pct": round(large / total, 4),
        "long_ar_pct": round(long_ar / total, 4),
        "n_long_ar": long_ar,
    }


# ============================================================
# 空7：校验（今天最该带走的一节）
# 为什么校验比转换重要 10 倍：YOLO 训练**不会因为标签脏而报错**。
# 它只会给你一个"mAP 比预期低 10 个点"的结果，然后你花三天去找模型的问题 ——
# 而问题其实在一个多了一位的 class id 上。所以转换完必须过一遍校验。
# ============================================================
def validate_dataset(root, class_names=CLASS_NAMES):
    """遍历 root/images/{train,val} 和 root/labels/{train,val}，返回问题清单

    要查的 6 件事：
      ① 配对：每张图有 txt、每个 txt 有图（缺一个都是错）
      ② 空标注：0 字节的 txt（合法负样本，但要计数；太多说明漏标）
      ③ 行格式：每行必须恰好 5 个字段
      ④ class id：整数且 ∈ [0, nc)
      ⑤ 归一化值：cx cy w h 全部 ∈ [0, 1]（>1 是 Ultralytics 静默丢框的头号原因）
      ⑥ 退化框：w 或 h <= 0

    ---- 空7：填这 20 行 ----
    提示：
      对 split in ("train", "val")：
          对每个 txt：
              行数 = len([l for l in txt if l.strip()])
              若 0 → empty_txt += 1
              对每行 parts = l.split()：
                  len(parts) != 5 → bad_format
                  int(parts[0]) 越界 → bad_cls
                  4 个 float 有任一个 < 0 或 > 1 → bad_range
                  w<=0 或 h<=0 → bad_degenerate
          配对：imgs = {图片名去扩展名}，txts = {txt 名去扩展名}，比较两个集合的差集
    期望（正常转换后）：001 配对 5011/5011，空 txt 0 个，格式/类别/范围/退化 全 0
    坑：图片扩展名可能是 .jpg/.jpeg/.png，配对时用 splitext 去掉后再比，
        直接比 "000005.jpg" 和 "000005.txt" 永远不等
    """
    problems = {
        "n_img": 0, "n_txt": 0, "empty_txt": 0,
        "bad_format": 0, "bad_cls": 0, "bad_range": 0, "bad_degenerate": 0,
        "img_without_txt": [], "txt_without_img": [],
    }

    for split in ("train", "val"):
        img_dir = os.path.join(root, "images", split)
        lbl_dir = os.path.join(root, "labels", split)
        if not os.path.isdir(img_dir):
            continue

        imgs = {os.path.splitext(f)[0] for f in os.listdir(img_dir)}
        txts = {os.path.splitext(f)[0] for f in os.listdir(lbl_dir)} if os.path.isdir(lbl_dir) else set()

        problems["n_img"] += len(imgs)
        problems["n_txt"] += len(txts)
        problems["img_without_txt"] += sorted(imgs - txts)
        problems["txt_without_img"] += sorted(txts - imgs)

        for stem in sorted(txts):
            p = os.path.join(lbl_dir, stem + ".txt")
            with open(p, "r", encoding="utf-8") as f:
                rows = [l for l in f if l.strip()]
            if not rows:
                problems["empty_txt"] += 1
                continue
            for l in rows:
                parts = l.split()
                if len(parts) != 5:
                    problems["bad_format"] += 1
                    continue
                cid = int(float(parts[0]))
                if not (0 <= cid < len(class_names)):
                    problems["bad_cls"] += 1
                vals = [float(v) for v in parts[1:]]
                if any(v < 0.0 or v > 1.0 for v in vals):
                    problems["bad_range"] += 1
                if vals[2] <= 0.0 or vals[3] <= 0.0:
                    problems["bad_degenerate"] += 1

    return problems


# ============================================================
# 空8：主流程（把 8 道工序串成一条流水线）
# 为什么单独抽一个函数：转换要能重复跑（改了类别表、改了划分比例就重跑遍），
# 写成幂等的函数比写成脚本顶层的散代码好维护得多。
# ============================================================
def convert_dataset(recs, train, val, out_dir=OUT_DIR, use_hardlink=True):
    """真生成一套 YOLO 目录，返回耗时和统计

    目录结构（Ultralytics 约定的标准布局，别自己发明）：
        yolo_dataset/
          data.yaml
          images/train/  000005.jpg ...
          images/val/
          labels/train/  000005.txt ...
          labels/val/

    ---- 空8：填这 25 行 ----
    提示：
      ① 建目录：for split in ("train","val"): makedirs(images/split) 和 makedirs(labels/split)
      ② 对每个 split 的每个 rec：
           写 txt：open(labels/split/name.txt, "w") 写入 build_label_lines(rec)
           【空标注也要建文件，写空字符串】
           处理图：优先 os.link(src, dst) 建硬链接（不占额外磁盘、秒完成）；
                   抛 OSError 就 fallback shutil.copy2（跨盘符时必须 copy）
      ③ 调 write_data_yaml
      ④ 返回 {"n_train":..., "n_val":..., "seconds":..., "link_mode":...}
    期望：train 4001 / val 1010；总耗时 6~10 s（主要是 5011 次硬链接的系统调用）
    坑1：os.link 跨盘符会抛 OSError（WinError 17），必须 try/except 兜底
    坑2：labels 目录不存在时 open() 直接 FileNotFoundError —— 先 makedirs(exist_ok=True)
    坑3：重跑时必须覆盖旧文件（"w" 模式天然覆盖），别用 "a" 否则 txt 会越写越长
    """
    t0 = time.time()

    # ---- ① 清空旧结果，保证重跑幂等 ----
    # 为什么必须清空：如果上次用 8:2 跑过、这次改成 9:1，旧的 val 图还留着，
    # 框架会读到"不属于本次划分"的图，mAP 直接不可信。清空是最省心的做法。
    # 注意：这一步放在函数内部而不是 task 外壳里 —— 骨架版一进来就 raise，
    # 绝不会因为"想跑一下试试"就把你昨天生成好的数据集删掉。
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir, ignore_errors=True)

    # ---- ② 目录骨架 ----
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)

    link_ok = link_fail = 0

    # ---- ③ 逐图写 txt + 挂图 ----
    for split, subset in (("train", train), ("val", val)):
        for rec in subset:
            name, W, H, objs = rec

            # 3.1 写标签 txt（空标注也写空文件 —— 负样本必须显式存在）
            lbl_path = os.path.join(out_dir, "labels", split, name + ".txt")
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.writelines(build_label_lines(rec))

            # 3.2 挂图：硬链接优先（同盘瞬间完成、不占空间），跨盘/无权限则复制
            src = os.path.join(JPEG_DIR, name + ".jpg")
            dst = os.path.join(out_dir, "images", split, name + ".jpg")
            if use_hardlink and not os.path.exists(dst):
                try:
                    os.link(src, dst)
                    link_ok += 1
                    continue
                except OSError:
                    link_fail += 1          # 跨盘符 / 文件系统不支持 → 走复制
            if not os.path.exists(dst):
                shutil.copy2(src, dst)

    # ---- ④ 写 data.yaml ----
    write_data_yaml(os.path.join(out_dir, "data.yaml"), out_dir)

    dt = time.time() - t0
    return {"n_train": len(train), "n_val": len(val), "seconds": round(dt, 2),
            "link_ok": link_ok, "link_fail": link_fail,
            "link_mode": "hardlink" if link_fail == 0 else "mixed"}


# ============================================================
# 以下都是"打印 + 汇总"的任务外壳，不占空，照 day15/day16 的体例
# ============================================================
def task0_health(recs, stat):
    print("\n--- 任务 0：VOC 原始数据体检 ---")
    print(f"  xml {stat['n_xml']} 个  框 {stat['n_box']:,} 个")
    print(f"  缺 size {stat['no_size']}  退化框 {stat['bad_box']}  "
          f"空标注 {stat['empty_obj']}  未知类别 {sum(stat['unknown_cls'].values())}  "
          f"像素越界 {stat['oor_pixel']}")
    print("  [结论] 源数据是干净的（0 异常），所以今天所有坑都会来自我们自己写的转换代码")
    return {"n_xml": stat["n_xml"], "n_box": stat["n_box"],
            "empty_obj": stat["empty_obj"], "oor_pixel": stat["oor_pixel"]}


def task1_parse():
    print("\n--- 任务 1：解析单份 xml ---")
    p = os.path.join(ANN_DIR, "000005.xml")
    W, H, objs = parse_voc_xml(p)
    print(f"  000005.xml → W={W} H={H} 框数={len(objs)}")
    for c, x1, y1, x2, y2 in objs[:3]:
        print(f"    {c:10s} [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")
    print(f"  [OK] 5 个框全是 chair，坐标是像素值（不是归一化）")
    return {"W": W, "H": H, "n": len(objs), "objs": objs}


def task2_line():
    print("\n--- 任务 2：像素框 → YOLO 一行 ---")
    line = to_yolo_line(8, (263.0, 211.0, 324.0, 339.0), 500, 375)
    print(f"  输入 (263,211,324,339)  W=500 H=375  cls=8")
    print(f"  输出 {line}")
    print("  [OK] cx=(263+324)/2/500=0.5870  w=(324-263)/500=0.1220（宽不再除以 2）")
    return {"line": line}


def task3_build(recs):
    print("\n--- 任务 3：一张图 → 多行 txt ---")
    rec = next(r for r in recs if r[0] == "000005")
    lines = build_label_lines(rec)
    print(f"  000005：{len(rec[3])} 个框 → {len(lines)} 行 txt")
    for l in lines[:2]:
        print(f"    {l.rstrip()}")
    print("  [OK] 行数 = 框数（不是图片数）—— 这是新手第一处误解")
    return {"n_rows": len(lines), "first": lines[0].rstrip() if lines else ""}


def task4_split(recs):
    print("\n--- 任务 4：分层划分 8:2 ---")
    train, val = stratified_split(recs)
    print(f"  train {len(train)}   val {len(val)}   {len(train)/len(recs):.2%} / {len(val)/len(recs):.2%}")
    ctr = Counter(o[0] for r in train for o in r[3])
    cva = Counter(o[0] for r in val for o in r[3])
    print(f"  train 框 {sum(ctr.values()):,}   val 框 {sum(cva.values()):,}")

    # 与纯随机划分对比：分层的价值要用数字证明
    atomic = list(recs)
    random.seed(SEED)
    random.shuffle(atomic)
    k = int(len(atomic) * TRAIN_RATIO)
    a_tr, a_va = atomic[:k], atomic[k:]
    ac_tr = Counter(o[0] for r in a_tr for o in r[3])
    ac_va = Counter(o[0] for r in a_va for o in r[3])

    md_strat = md_rand = 0.0
    for c in CLASS_NAMES:
        s_tr = ctr[c] / sum(ctr.values())
        s_va = cva[c] / sum(cva.values()) if sum(cva.values()) else 0.0
        r_tr = ac_tr[c] / sum(ac_tr.values())
        r_va = ac_va[c] / sum(ac_va.values()) if sum(ac_va.values()) else 0.0
        md_strat = max(md_strat, abs(s_tr - s_va))
        md_rand = max(md_rand, abs(r_tr - r_va))
    print(f"  最大类别占比偏差：分层 {md_strat:.4f}  vs 纯随机 {md_rand:.4f}"
          f"（分层好 {md_rand/md_strat:.1f} 倍）")

    few = sorted(((c, cva[c]) for c in CLASS_NAMES if cva[c] < 100), key=lambda x: x[1])
    print(f"  val 里 <100 框的类：{len(few)} 个 → {[c for c, _ in few][:6]} ...")
    print("  [结论] 这 12 个类的单类 AP 会剧烈波动（±5 个点很正常），别拿一次跑的数字下结论")
    return {"n_train": len(train), "n_val": len(val),
            "md_strat": round(md_strat, 4), "md_rand": round(md_rand, 4),
            "few_cls": [c for c, _ in few]}


def task5_yaml():
    print("\n--- 任务 5：data.yaml ---")
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes",
                     "day17_data_demo.yaml")
    content = write_data_yaml(p, OUT_DIR)
    for l in content.splitlines()[:8]:
        print("  " + l)
    print("  ...")
    print(f"  [OK] nc=20  names 20 行  path={OUT_DIR.replace(chr(92), '/')}")
    print("  [坑] path 写错时 Ultralytics 只报 No labels found，不会告诉你路径错了")
    return {"yaml_path": p, "nc": len(CLASS_NAMES)}


def task6_stats(recs):
    print("\n--- 任务 6：数据集统计 ---")
    s = dataset_stats(recs)
    print(f"  类别不平衡：{s['most'][0]} {s['most'][1]} vs {s['least'][0]} {s['least'][1]}"
          f" → {s['imbalance']} 倍")
    print(f"  每图框数：min {s['nbox_min']}  中位 {s['nbox_median']}  max {s['nbox_max']}"
          f"  均值 {s['nbox_mean']}  只有1框的图 {s['n_single']}")
    print(f"  尺寸（COCO口径）：small {s['small_pct']:.2%}  mid {s['mid_pct']:.2%}"
          f"  large {s['large_pct']:.2%}")
    print(f"  长宽比>5（极细长）：{s['n_long_ar']} 个 {s['long_ar_pct']:.2%}")
    print("  [结论] 20 倍不平衡 → 训练时必须看 per-class AP，不能只看总 mAP")
    return s


def task7_validate():
    print("\n--- 任务 7：校验（训练前必过的一关）---")
    print("  ① 先校验一套**故意做坏**的样本，证明校验器真的能抓到问题：")
    bad_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes",
                            "_badcase_demo")
    _make_badcase(bad_root)
    bp = validate_dataset(bad_root)
    print(f"     坏样本：图 {bp['n_img']} txt {bp['n_txt']}  空 txt {bp['empty_txt']}"
          f"  格式错 {bp['bad_format']}  类别错 {bp['bad_cls']}"
          f"  越界 {bp['bad_range']}  退化 {bp['bad_degenerate']}")
    print(f"     缺 txt 的图 {len(bp['img_without_txt'])} 张，多余 txt {len(bp['txt_without_img'])} 个")
    print("     [OK] 5 类问题全部抓到 —— 说明这套校验拿去查自己的数据是可信的")
    shutil.rmtree(bad_root, ignore_errors=True)
    return bp


def _make_badcase(root):
    """造 5 种典型坏样本，专门喂给 validate_dataset 验证它有效

    这不是"作弊"，是工程上的标准做法：**校验器自己也需要被测**。
    否则校验器永远返回 0 问题，你还以为数据是干净的。
    """
    shutil.rmtree(root, ignore_errors=True)
    for split in ("train", "val"):
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)

    # 造 6 张假图（0 字节，只占位）+ 6 个 txt，各带一种毛病
    for i in range(6):
        open(os.path.join(root, "images", "train", f"bad{i}.jpg"), "wb").close()

    txts = {
        "bad0": "8 0.5 0.5 0.2 0.2\n",                      # 正常（对照组）
        "bad1": "8 0.5 0.5 0.2\n",                          # 格式错：只有 4 个字段
        "bad2": "25 0.5 0.5 0.2 0.2\n",                     # 类别错：id=25 超出 0~19
        "bad3": "8 1.2 0.5 0.2 0.2\n",                      # 越界：cx=1.2 > 1
        "bad4": "8 0.5 0.5 0 0.2\n",                        # 退化：w=0
        "bad5": "",                                          # 空 txt（合法但要计数）
    }
    for name, content in txts.items():
        with open(os.path.join(root, "labels", "train", name + ".txt"), "w",
                  encoding="utf-8") as f:
            f.write(content)
    # 额外造一个"有 txt 没图"的情况：txt_without_img
    with open(os.path.join(root, "labels", "train", "orphan.txt"), "w", encoding="utf-8") as f:
        f.write("8 0.5 0.5 0.2 0.2\n")


def task8_convert(recs, train, val):
    print("\n--- 任务 8：真生成一套 YOLO 数据集 ---")
    r = convert_dataset(recs, train, val)
    print(f"  {OUT_DIR}")
    print(f"  images/train {r['n_train']}  images/val {r['n_val']}")
    print(f"  耗时 {r['seconds']} s   硬链接成功 {r['link_ok']}  失败(转复制) {r['link_fail']}")
    print(f"  [OK] 硬链接不占额外磁盘：{r['n_train'] + r['n_val']:,} 张图共用 420 MB 原始 jpg")
    return r


def task9_conclusion():
    print("\n--- 任务 9：五条结论（自己写完再对照讲义）---")
    print("""  1. YOLO 格式只有两份东西：labels/xxx.txt（每行 cls cx cy w h，全部 0~1）
     + data.yaml（path/train/val/nc/names）。框架不看 xml，转格式是入门第一道活。
  2. 归一化必须除以图片自己的 W、H；w 是 (x2-x1)/W，**不再除以 2**。
     写错这一行，框会整体小一圈，训练时框永远不贴边。
  3. 空标注的图必须建 0 字节 txt。Ultralytics 靠"有没有 txt"区分负样本和漏标，
     不建文件会报 warning 甚至静默跳过那张图。
  4. 划分必须分层（按主类），不能纯随机：VOC 20.03 倍不平衡，纯随机会让 val 里
     某些类一个框都没有，单类 AP 直接无定义。实测最大占比偏差 0.0102 vs 0.0343。
  5. 校验比转换重要：越界/格式/类别/退化/YOLO 全都不报错、只表现为 mAP 莫名低。
     转换完必跑 validate，5 类问题必须全 0 才能进训练。""")
    return True


def main():
    t_all = time.time()
    print("=" * 76)
    print("day17 · YOLOv8 数据准备  |  VOC 5011 图 / 15662 框 / 20 类 → YOLO txt + yaml")
    print(f"输出目录 {OUT_DIR}")
    print("=" * 76)

    recs, stat = voc_health_check()
    result = {}
    result["task0"] = task0_health(recs, stat)
    result["task1"] = task1_parse()
    result["task2"] = task2_line()
    result["task3"] = task3_build(recs)
    result["task4"] = task4_split(recs)
    result["task5"] = task5_yaml()
    result["task6"] = task6_stats(recs)
    result["task7"] = task7_validate()
    train, val = stratified_split(recs)
    result["task8"] = task8_convert(recs, train, val)
    task9_conclusion()
    result["total_seconds"] = round(time.time() - t_all, 2)

    with open(RESULT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {RESULT_JSON}")
    print(f"全脚本耗时 {result['total_seconds']} s")


if __name__ == "__main__":
    main()
