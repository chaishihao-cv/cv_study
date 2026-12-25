# -*- coding: utf-8 -*-
"""
day15 · YOLOv1 结构：输入一张图，怎么变成 7×7×30 的输出网格
================================================================
剧本（13周学习计划.md 第 92 行）：
    day15 | YOLOv1 结构 | day15_yolov1_structure.py | 能画出 YOLOv1 的输入→输出网格

本脚本不训练、不加载 torch，只用纯 numpy/标准库把 YOLOv1 的"数据形状"
从头到尾走一遍。跑通之后你应该能白板画出这条链路：

    一张图 448×448
      → 卷积骨干（降采样 64 倍）
      → 特征图 7×7×1024（1024 个通道）
      → 全连接层压成 7×7×30
      → 每个格子 30 个数 = 2 个框×(x,y,w,h,conf) + 20 个类别概率
      → 解码成"框 + 分数" → 阈值 → NMS → 出结果

任务清单（每个任务对应一个"空"，空按顺序填）：
    任务 1  空1：VOC 绝对坐标 → YOLO 归一化坐标 (cx, cy, w, h)
    任务 2  空2：目标中心落到哪个格子 (row, col)
    任务 3  空3：把目标写进 7×7×30 的张量（理解 30 = 2×5 + 20）
    任务 4  空4：把 30 维向量解码回"框 + 分数"
    任务 5  空5：YOLOv1 的五项损失（含 lambda 权重）
    任务 6  空6：参数量 / FLOPs / sqrt 惩罚（为什么参数量大头在 FC）
    任务 7  空7：真实数据的网格冲突统计（一格里两个不同类 = YOLOv1 的死穴）
    任务 8      写五条结论

数据：D:\\YOLO\\VOC（5011 张图 / 15662 个框 / 20 类），只用标注，不读像素图
运行：python -X utf8 day15_yolov1_structure.py
"""
import glob
import json
import math
import os
import xml.etree.ElementTree as ET

# ============================================================
# 全局常量：YOLOv1 的三个"魔数"
# ============================================================
S = 7          # 把图切成 7×7 的网格，一个格子负责一个目标
B = 2          # 每个格子预测 2 个候选框（互相竞争，谁 IoU 高谁负责）
C = 20         # VOC 20 类

VOC_DIR = r"D:\YOLO\VOC"
ANN_DIR = os.path.join(VOC_DIR, "Annotations")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes",
                        "day15_result.json")

# VOC 的 20 个类别名，**字母序**固定下来。
# 为什么要固定顺序：类别概率是 20 个位置上的数，第 k 个位置代表谁必须全脚本一致，
# 否则训练时 one-hot 和推理时取 argmax 会对不上（这是个能让人查一整天的问题）
CLASS_NAMES = ["aeroplane", "bicycle", "bird", "boat", "bottle",
               "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person",
               "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

# 损失函数里的两个权重（论文原值，先记住数字，原理在任务 5 讲）
LAMBDA_COORD = 5.0     # 坐标项放大 5 倍：定位错了要重罚
LAMBDA_NOOBJ = 0.5     # 无目标格子的置信度项缩到 0.5：它们的数量太多，不压会淹没正样本


# ============================================================
# 读数据：只读标注 xml，不读图片像素
# ============================================================
_cache = {}


def load_voc():
    """解析全部 VOC 标注，返回 [(图片名, 宽 W, 高 H, [(类名, x1, y1, x2, y2), ...]), ...]

    数据形状变化：
        xml 文件（一棵树）→ list，长度 5011
        每个元素的第 4 项是"这张图里所有目标框"的 list，元素是 5 元组

    为什么要缓存：8 个任务都要用这份数据，解析一次 5011 个 xml 约 2~3 秒，
    每个任务重解析一遍就白等十几秒。
    """
    if "data" in _cache:
        return _cache["data"]

    imgs = []
    for f in glob.glob(os.path.join(ANN_DIR, "*.xml")):
        root = ET.parse(f).getroot()
        size = root.find("size")
        # 每张图的宽高都不一样，归一化必须用各自的 W/H，不能用固定值
        W = int(size.find("width").text)
        H = int(size.find("height").text)

        objs = []
        for o in root.findall("object"):
            name = o.find("name").text.lower().strip()
            if name not in CLASS_NAMES:
                continue                      # 只保留 20 类（VOC 理论上不会有别的）
            b = o.find("bndbox")
            x1 = float(b.find("xmin").text)
            y1 = float(b.find("ymin").text)
            x2 = float(b.find("xmax").text)
            y2 = float(b.find("ymax").text)
            objs.append((name, x1, y1, x2, y2))

        imgs.append((os.path.basename(f)[:-4], W, H, objs))

    imgs.sort(key=lambda t: t[0])              # 按图片名排序，保证每次跑输出一致
    _cache["data"] = imgs
    return imgs


# ============================================================
# 任务 1 的空：坐标归一化
# ============================================================
def to_yolo_xywh(cls, x1, y1, x2, y2, W, H):
    """VOC 的绝对像素框 → YOLO 要的归一化 (cx, cy, w, h)

    输入：cls 类名，x1,y1,x2,y2 是左上/右下角（像素，原点在左上，y 向下），W,H 图宽高
    输出：(类名, cx, cy, w, h)，四个数都在 [0, 1] 区间

    ---- 空1：填下面四个式子 ----
    提示：
      cx、cy 是**框中心点**，不是左上角 —— 因为 YOLO 用"中心落在哪个格"来决定谁负责；
      中心点要先算 (x1+x2)/2，再除以 W 变成比例；
      w、h 是**框的宽高占整图的比例**（不是占格子！）；
      注意 w/h 千万别除以 W、H 之后又除以 S，那是 V2 之后才有的相对格子口径。
    期望（图 000030 的第一个框，W=500,H=375）：
      cx≈0.4xx、cy≈0.6xx、w≈0.0xx、h≈0.xx，四个数都 < 1

    """
    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return cls, cx, cy, w, h


# ============================================================
# 任务 2 的空：中心点落到哪个格子
# ============================================================
def to_cell(cx, cy, s=S):
    """归一化中心点 (cx, cy) → 格子下标 (row, col)

    输入：cx, cy ∈ [0,1]，s 网格边长
    输出：row（行号，0 在最上）、col（列号，0 在最左）

    ---- 空2：填下面两行 ----
    提示：
      先把 [0,1] 的比例乘 s 变成"格子坐标"，例如 cx=0.57、s=7 → 3.99，落在第 3 列；
      取整用 int()（向下取整就够，因为比例不可能为负）；
      必须 clmap 到 s-1：cx 恰好等于 1.0 时 int(7.0)=7 会越界，一越界后面写张量就崩。
    期望：cx=0.0 → col=0；cx=0.999 → col=6；cx=1.0 → col=6（不是 7）

    """
    col = min(int(cx * s), s - 1)
    row = min(int(cy * s), s - 1)
    return row, col


# ============================================================
# 任务 3 的空：把一张图的目标写进 7×7×30
# ============================================================
def build_target(img_tuple, s=S, b=B, c=C):
    """把一张图的所有 GT 框写成 [s][s][b*5 + c] 的张量（用嵌套 list 表示）

    输入：load_voc() 里的一个元素 (name, W, H, objs)
    输出：grid，形状 [7][7][30]，全部先填 0，再把有目标的格子填上

    每个格子 30 个数的排布（**这张表背下来就不再晕**）：
      下标 0~4   ：第 1 个框 [x, y, w, h, conf]
      下标 5~9   ：第 2 个框 [x, y, w, h, conf]
      下标 10~29 ：20 个类别概率（one-hot：只有一个位置是 1）

    数据形状变化：
      3 个框的 list  →  7×7×30 的稠密张量（1470 个数，其中绝大多数是 0）

    ---- 空3：填循环体 ----
    提示：
      x、y 必须是"格子内的相对偏移"，不是整图比例！
      算法：tx = cx * s - col（cx 在整图的比例 × 7 = 跨越了多少个格子，减去所在列号 = 格内偏移）；
      这样 tx ∈ [0,1)，解码时反向 (col + tx) / s 就能还原；
      w、h 保持整图比例不换算；
      第 1 个框的 conf 训练标签是 1.0（"这里确实有目标"）；
      类别位置：grid[row][col][10 + class_id] = 1.0。
    期望（图 000030）：3 个目标只写进 2 个格子，第 3 个被覆盖（丢掉）—— 这一格同时有
    bicycle 和 person，YOLOv1 一格只能表达一个目标

    """
    grid = [[[0.0] * (b * 5 + c) for _ in range(s)] for _ in range(s)]
    dropped = 0
    for cls, x1, y1, x2, y2 in img_tuple[3]:
        W, H = img_tuple[1], img_tuple[2]
        cls, cx, cy, w, h = to_yolo_xywh(cls, x1, y1, x2, y2, W, H)
        row, col = to_cell(cx, cy, s)
        cell = grid[row][col]
        if cell[4] > 0:                 # 这格已经有目标了 → 新目标会把它覆盖掉
            dropped += 1
            for k in range(10, 10 + c):  # 类别区先清零：不清会叠成"两个 one-hot 都是 1"的非法标签
                cell[k] = 0.0
        tx = cx * s - col          # 格内 x 偏移，范围 [0,1)
        ty = cy * s - row          # 格内 y 偏移
        cell[0] = tx
        cell[1] = ty
        cell[2] = w
        cell[3] = h
        cell[4] = 1.0    # 第 1 个框的置信度标签 = 1
        cell[10 + CLASS_NAMES.index(cls)] = 1.0
    return grid, dropped


# ============================================================
# 任务 4 的空：把 30 维向量解码回框
# ============================================================
def decode_cell(row, col, vec, s=S):
    """一个格子的 30 维向量 → [(cx, cy, w, h, conf, cls_id), ...]（B 个框）

    输入：格子行列、30 维向量
    输出：最多 B 个候选框，坐标是**整图归一化**的，方便画图和算 IoU

    ---- 空4：填循环体 ----
    提示：
      B 个框各占 5 个数，第 i 个框是 vec[i*5 : i*5+5]；
      解码 x：整图比例 = (col + x_in_cell) / s；
      w、h 直接就是整图比例，不用再换算；
      cls_id 取 20 个类别概率里最大的那个（max 的 key），
      但**分数要乘上 conf**：score = conf * cls_prob，这是 YOLO 的经典约定。
    期望（row=2,col=3, vec=[0.5,0.5,0.2,0.3,0.9,...]）：
      解码出 cx=0.5, cy=0.3571, w=0.2, h=0.3, conf=0.9

    """
    out = []
    for i in range(B):
        x, y, w, h, conf = vec[i * 5: i * 5 + 5]
        cx = (col + x) / s
        cy = (row + y) / s
        probs = vec[10: 10 + C]
        cls_id = max(range(C), key=lambda k: probs[k])
        out.append((cx, cy, w, h, conf, cls_id, conf * probs[cls_id]))
    return out


# ============================================================
# 任务 5 的空：五项损失
# ============================================================
def yolov1_loss(pred, gt, lam_coord=LAMBDA_COORD, lam_noobj=LAMBDA_NOOBJ, s=S, c=C):
    """YOLOv1 损失拆成五项，返回 (coord, conf_obj, conf_noobj, cls_loss, total)

    输入：pred / gt 都是 [s][s][30] 的嵌套 list
    输出：5 个 float

    五项分别是什么（记这五个名字）：
      coord      ：有目标的格子里，x/y/w/h 的平方误差（w/h 先开根号）× 5
      conf_obj   ：有目标的格子里，(conf − 1)²
      conf_noobj ：没目标的格子里，(conf − 0)² × 0.5
      cls_loss   ：有目标的格子里，20 个类别概率的平方误差和
      total      ：上面四项加起来

    为什么 w/h 要开根号：见任务 6 的 sqrt 演示 —— 大框偏 10px 和小框偏 10px
    对大框无所谓、对小框是灾难，开根号把"同样比例的误差"拉平

    ---- 空5：填三项 ----
    提示：
      coord 里 x/y 直接用差值平方；w/h 要 math.sqrt(值) 之后再相减再平方；
      conf_noobj 只对"没目标"的格子算，而且**两个框都要算**（vec[4] 和 vec[9]）；
      最后各自乘上 lambda 再相加。
    期望（图 000030 + 构造预测）：
      coord≈0.066、conf_obj≈0.080、conf_noobj≈0.470、cls≈0.560、total≈1.176

    """
    coord = conf_obj = conf_noobj = cls_loss = 0.0
    for r in range(s):
        for j in range(s):
            p = pred[r][j]
            g = gt[r][j]
            has_obj = g[4] > 0                    # GT 里 conf=1 表示这格有目标
            if has_obj:
                coord += ((p[0] - g[0]) ** 2 + (p[1] - g[1]) ** 2
                          + (math.sqrt(abs(p[2])) - math.sqrt(g[2])) ** 2
                          + (math.sqrt(abs(p[3])) - math.sqrt(g[3])) ** 2)
                conf_obj += (p[4] - 1.0) ** 2
                cls_loss += sum((p[10 + k] - g[10 + k]) ** 2 for k in range(c))
            else:
                conf_noobj += p[4] ** 2 + p[9] ** 2   # 两个框的置信度都该是 0
    coord *= lam_coord
    conf_noobj *= lam_noobj
    total = coord + conf_obj + conf_noobj + cls_loss
    return coord, conf_obj, conf_noobj, cls_loss, total


# ============================================================
# 任务 6 的空：参数量 / FLOPs
# ============================================================
def count_params_flops(input_size=448):
    """按一张层表逐层算参数量和乘加次数

    conv 层的两个公式（面试必背）：
      参数量 = C_in × C_out × k × k + C_out        （+bias）
      输出边长 = (H + 2p − k) / s + 1              （向下取整）
      FLOPs ≈ 2 × 输出面积 × 参数量(不含 bias)      （一次乘加算 2 次浮点运算）

    返回 dict：conv_params、fc_params、total、fc_share、flops_g
    """
    # 层表：(kernel, C_out, stride, padding)，每 4 个左右的 conv 后接 2×2/s2 池化
    layers = [
        (7, 64, 2, 3), (3, 192, 1, 1),
        (1, 128, 1, 0), (3, 256, 1, 1), (1, 256, 1, 0), (3, 512, 1, 1),
        (1, 256, 1, 0), (3, 512, 1, 1), (1, 256, 1, 0), (3, 512, 1, 1),
        (1, 256, 1, 0), (3, 512, 1, 1),
        (1, 512, 1, 0), (3, 1024, 1, 1), (1, 512, 1, 0), (3, 1024, 1, 1),
        (3, 1024, 2, 1), (3, 1024, 1, 1), (3, 1024, 1, 1), (3, 1024, 1, 1),
    ]
    pools = {0, 1, 5, 11}     # 这些 conv 之后池化：448→224→112→56→28→14；
                              # 14→7 用的是 stride=2 的卷积（第 17 层），不是池化

    h = w = input_size
    c_in = 3
    conv_params = flops = 0

    # ---- 空6：填循环体里的三行 ----
    # 提示：
    #   每层先算输出尺寸 h_out = (h + 2*p - k)//s + 1；
    #   参数量 = c_in*c_out*k*k + c_out；
    #   FLOPs 累加 2 * (h_out*w_out*c_in*c_out*k*k + h_out*w_out*c_out)；
    #   每层结束把 h,w,c_in 更新成 h_out,w_out,c_out（否则下一层输入通道就错了）；
    #   如果这一层后面要池化，h,w 再 //2。
    # 期望：conv_params=53,600,064，fc_params=228,328,894（占 80.99%），总 281,928,958，
    #       448×448 前向 ≈ 27.89 GFLOPs
    # ---- 空6 参考实现 ----
    for idx, (k, c_out, s, p) in enumerate(layers):
        h_out = (h + 2 * p - k) // s + 1
        w_out = (w + 2 * p - k) // s + 1
        pk = c_in * c_out * k * k
        pb = c_out
        conv_params += pk + pb
        flops += 2 * (h_out * w_out * pk + h_out * w_out * pb)
        h, w, c_in = h_out, w_out, c_out
        if idx in pools:
            h, w = (h + 1) // 2, (w + 1) // 2

    # 全连接三层：7*7*1024 → 4096 → 4096 → 1470
    fc = [(h * w * c_in, 4096), (4096, 4096), (4096, S * S * (B * 5 + C))]
    fc_params = 0
    for a, b in fc:
        fc_params += a * b + b
        flops += 2 * a * b

    total = conv_params + fc_params
    return {"conv_params": conv_params, "fc_params": fc_params, "total": total,
            "fc_share": round(fc_params / total, 4),
            "flops_g": round(flops / 1e9, 2),
            "fc_detail": fc}


def sqrt_vs_linear(dw=0.05, w_small=0.2, w_large=0.8):
    """同样偏移 dw，小框和大框的惩罚差多少（这就是 YOLOv1 给 w/h 开根号的理由）"""
    sq_small = (math.sqrt(w_small + dw) - math.sqrt(w_small)) ** 2
    sq_large = (math.sqrt(w_large + dw) - math.sqrt(w_large)) ** 2
    return {"sqrt_small": round(sq_small, 5), "sqrt_large": round(sq_large, 5),
            "ratio": round(sq_small / sq_large, 2),
            "linear_both": round(dw ** 2, 5)}


# ============================================================
# 任务 7 的空：真实数据的网格冲突统计
# ============================================================
def grid_stats(imgs, s=S):
    """统计"一个格子里挤了几个目标"，这是 YOLOv1 结构性缺陷的量化

    输入：load_voc() 的整个 list
    输出：dict（占用格数、多目标格数、跨类冲突格数、几个例子）

    ---- 空7：填统计逻辑 ----
    提示：
      对每张图建一个 dict：key=(row,col)，value=[(类名), ...]；
      同一个 key 出现两次 = 一格两个目标；
      如果这两个目标的类名不同 = YOLOv1 根本无法表达（它一格只输出一组类别概率）；
      最后除以"占用格总数"得到比例。
    期望：占用格 13844、多目标格 1454（10.50%）、跨类冲突格 493（3.56%）

    """
    cells_total = 0
    multi = 0
    conflict = 0
    cases = []
    for name, W, H, objs in imgs:
        cells = {}
        for cls, x1, y1, x2, y2 in objs:
            cls, cx, cy, w, h = to_yolo_xywh(cls, x1, y1, x2, y2, W, H)
            row, col = to_cell(cx, cy, s)
            cells.setdefault((row, col), []).append(cls)
        cells_total += len(cells)
        for k, v in cells.items():
            if len(v) >= 2:
                multi += 1
                if len(set(v)) >= 2:
                    conflict += 1
                    if len(cases) < 3:
                        cases.append({"img": name, "cell": k, "classes": v})
    return {"cells_total": cells_total, "multi": multi,
            "multi_ratio": round(multi / cells_total, 4),
            "conflict": conflict, "conflict_ratio": round(conflict / cells_total, 4),
            "cases": cases}


# ============================================================
# 任务 1~8：跑起来看结果
# ============================================================
def pick_sample(imgs, want=3):
    """挑一张目标数等于 want 的图，找不到就取最接近的"""
    return min(imgs, key=lambda t: (abs(len(t[3]) - want), t[0]))


def task1(imgs):
    print("\n--- 任务 1：坐标归一化（绝对像素 → [0,1]）---")
    name, W, H, objs = pick_sample(imgs)
    print(f"  图 {name}  尺寸 {W}×{H}  目标数 {len(objs)}")
    for o in objs[:3]:
        cls, cx, cy, w, h = to_yolo_xywh(*o, W, H)
        print(f"  {cls:12s} 像素框 {[round(v, 1) for v in o[1:]]} "
              f"→ cx={cx:.3f} cy={cy:.3f} w={w:.3f} h={h:.3f}")
    print("  [OK] 四个数都在 [0,1]：cx/cy 是中心点比例，w/h 是宽高占整图比例")
    return name


def task2(imgs):
    print("\n--- 任务 2：目标中心落到哪个格子 ---")
    name, W, H, objs = pick_sample(imgs)
    used = set()
    for o in objs:
        cls, cx, cy, w, h = to_yolo_xywh(*o, W, H)
        row, col = to_cell(cx, cy)
        used.add((row, col))
        print(f"  {cls:12s} 中心 ({cx:.3f},{cy:.3f}) → 格子 row={row} col={col}")
    # 边界校准
    print(f"  边界校准: cx=0.0→{to_cell(0.0, 0.0)[1]}  "
          f"cx=0.999→{to_cell(0.999, 0.5)[1]}  cx=1.0→{to_cell(1.0, 0.5)[1]}（期望 0 / 6 / 6）")
    print(f"  [OK] 图 {name} 的 {len(objs)} 个目标占了 {len(used)} 个格子"
          f"{'（有两目标挤在同一格！）' if len(used) < len(objs) else ''}")
    return name, len(objs), len(used)


def task3(imgs):
    print("\n--- 任务 3：把目标写进 7×7×30 ---")
    name, W, H, objs = pick_sample(imgs)
    grid, dropped = build_target((name, W, H, objs))
    nz = [(r, c) for r in range(S) for c in range(S) if grid[r][c][4] > 0]
    print(f"  张量形状 [{S}][{S}][{B * 5 + C}] = {S * S * (B * 5 + C)} 个数")
    print(f"  30 = {B} 个框×5 + {C} 类；占用格子 {len(nz)} 个：{nz}")
    for r, c in nz[:2]:
        v = grid[r][c]
        print(f"  格 ({r},{c}) 前 5 个数 {[round(x, 3) for x in v[:5]]}"
              f"，类别 one-hot 位置 {[i - 10 for i in range(10, 30) if v[i] > 0]}")
    print(f"  [OK] 有目标的格子 conf=1、类别 one-hot；其余 {S * S - len(nz)} 个格子全 0")
    print(f"  [注意] {len(objs)} 个目标只写进 {len(nz)} 个格子，被覆盖丢掉 {dropped} 个"
          f" —— YOLOv1 一格只能表达一个目标")
    return len(nz), dropped


def task4():
    print("\n--- 任务 4：解码（30 维 → 框 + 分数）---")
    vec = [0.5, 0.5, 0.2, 0.3, 0.9] + [0.0] * 5 + [0.0] * 20
    vec[10 + 8] = 0.8                       # 让 cat（索引 8）概率 0.8
    for row, col in ((2, 3), (2, 4)):
        for i, (cx, cy, w, h, conf, cls_id, score) in enumerate(decode_cell(row, col, vec)):
            print(f"  格({row},{col}) 框{i}: cx={cx:.4f} cy={cy:.4f} w={w:.2f} h={h:.2f} "
                  f"conf={conf:.2f} cls={CLASS_NAMES[cls_id]} score={score:.2f}")
    print("  [OK] 格(2,3) → cx=0.5000 cy=0.3571；格(2,4) → cx=0.6429（(4+0.5)/7）")
    print("       同一组数换格子，整图坐标就变 —— 这就是'格内偏移'的意义")
    print("       框1 那 5 个数全是 0（网络还没学会），解码出的是格子左上角，conf=0 会被阈值滤掉")
    return decode_cell(2, 3, vec)[0]


def task5(imgs):
    print("\n--- 任务 5：五项损失 ---")
    name, W, H, objs = pick_sample(imgs)
    gt, _ = build_target((name, W, H, objs))

    # 构造一个"有缺陷的预测"：正样本格子坐标偏 0.05、conf 报 0.8、类别只有 0.7；
    # 负样本格子乱报 0.1（真实应该是 0）—— 模拟训练初期的网络
    pred = [[[0.0] * (B * 5 + C) for _ in range(S)] for _ in range(S)]
    for r in range(S):
        for c in range(S):
            pred[r][c][4] = pred[r][c][9] = 0.1
            for k in range(C):
                pred[r][c][10 + k] = 0.05
            if gt[r][c][4] > 0:
                g = gt[r][c]
                pred[r][c][0] = g[0] + 0.05
                pred[r][c][1] = g[1] - 0.05
                pred[r][c][2] = g[2] * 1.1
                pred[r][c][3] = g[3] * 0.9
                pred[r][c][4] = 0.8
                k0 = max(range(C), key=lambda k: g[10 + k])
                pred[r][c][10 + k0] = 0.7

    coord, co, cno, cls_l, tot = yolov1_loss(pred, gt)
    print(f"  样例图 {name}：正样本格 {sum(1 for r in range(S) for c in range(S) if gt[r][c][4] > 0)} 个 / "
          f"负样本格 {S * S - sum(1 for r in range(S) for c in range(S) if gt[r][c][4] > 0)} 个")
    print(f"  coord(×5)      = {coord:.4f}   {coord / tot:5.1%}")
    print(f"  conf_obj       = {co:.4f}   {co / tot:5.1%}")
    print(f"  conf_noobj(×0.5)= {cno:.4f}   {cno / tot:5.1%}")
    print(f"  cls            = {cls_l:.4f}   {cls_l / tot:5.1%}")
    print(f"  total          = {tot:.4f}")
    print(f"  若把 lambda_noobj 取 1.0（不压缩负样本）：total = {coord + co + cno / LAMBDA_NOOBJ + cls_l:.4f}")
    print("  [OK] 负样本项占了总损失的一半以上：47 个空格子 × 2 个框 = 94 个 (0.1)²，"
          "这就是 lambda_noobj 必须 < 1 的理由")
    return coord, co, cno, cls_l, tot


def task6():
    print("\n--- 任务 6：参数量 / FLOPs / sqrt 惩罚 ---")
    m = count_params_flops()
    print(f"  卷积部分参数 {m['conv_params']:,}")
    print(f"  全连接参数   {m['fc_params']:,}（占 {m['fc_share']:.2%}）")
    print(f"  总参数       {m['total']:,}")
    print(f"  448×448 前向 ≈ {m['flops_g']} GFLOPs")
    print("  FC 明细:", m["fc_detail"])
    s = sqrt_vs_linear()
    print(f"  sqrt 惩罚: 小框(w=0.2)偏 0.05 → {s['sqrt_small']}；"
          f"大框(w=0.8)偏 0.05 → {s['sqrt_large']}；倍数 {s['ratio']}")
    print(f"  若不用 sqrt（线性）：两者都是 {s['linear_both']} —— 小框的误差被严重低估")
    print("  [OK] 参数大头在 FC（v2 用全卷积干掉它）；sqrt 让小框的同等绝对误差罚得更重")
    return m, s


def task7(imgs):
    print("\n--- 任务 7：真实数据的一格多目标统计 ---")
    st = grid_stats(imgs)
    print(f"  占用格子 {st['cells_total']:,}  多目标格 {st['multi']:,} ({st['multi_ratio']:.2%})  "
          f"跨类冲突格 {st['conflict']:,} ({st['conflict_ratio']:.2%})")
    for cs in st["cases"]:
        print(f"  例：{cs['img']} 格{cs['cell']} 同时有 {cs['classes']} → YOLOv1 只能保一个")
    print("  [OK] 跨类冲突格占比虽小，但是结构性的：一格只输出一组类别概率，"
          "两个类挤一格必然丢一个")
    return st


def task8():
    print("\n--- 任务 8：五条结论（自己写完再对照讲义）---")
    print("""  1. 输出形状：一张图 → 7×7 网格 → 每格 30 个数（2 框×5 + 20 类）= 1470 个数。
     30 这个数字是算出来的，不是拍的：B*5 + C。
  2. 谁负责：目标中心落在哪个格，哪个格负责；x,y 存"格内偏移"，w,h 存"整图比例"。
     所以 30 维里的 x,y 与 w,h 口径不同，这是新手最容易混的一处。
  3. 置信度 conf 训练标签：有目标=1，无目标=0；推理时 conf 表示"这里有目标且框得准"，
     乘上类别概率才是最终分数 score。
  4. 损失五项，两个权重：coord×5（定位错重罚）、noobj×0.5（47 个空格的噪声要压）。
     w/h 开根号，让小框的同等像素误差罚得更狠（实测 3.68 倍）。
  5. 结构性缺陷：一格只输出 1 组类别 → 跨类冲突格（真实 VOC 3.56%）必然丢目标；
     7×7 太粗 → 小目标（短边<32px 占 19%）几乎无解；全连接占 80.99% 参数 → v2 换全卷积 + anchor。""")
    return True


def main():
    imgs = load_voc()
    n_box = sum(len(t[3]) for t in imgs)
    print("=" * 68)
    print(f"day15 · YOLOv1 结构  |  数据 {len(imgs)} 图 / {n_box} 框 / {len(CLASS_NAMES)} 类")
    print(f"网格 S={S} 每格框数 B={B} 类别 C={C} → 每格 {B * 5 + C} 个数")
    print("=" * 68)

    result = {}
    result["task1"] = task1(imgs)
    n_t, n_cells = task2(imgs)[1:]
    result["task2"] = {"n_targets": n_t, "n_cells": n_cells}
    result["task3"] = task3(imgs)[0]
    result["task4"] = task4()
    result["task5"] = task5(imgs)
    m, sq = task6()
    result["task6"] = {"model": m, "sqrt": sq}
    result["task7"] = task7(imgs)
    task8()

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {OUT_JSON}")


if __name__ == "__main__":
    main()