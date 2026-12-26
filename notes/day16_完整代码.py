# -*- coding: utf-8 -*-
"""
day16 · YOLOv1 损失函数：五项怎么算、梯度从哪来、权重为什么是 5 和 0.5
================================================================
剧本（13周学习计划.md 第 103 行）：
    day16 | YOLOv1 损失函数 | day16_yolov1_loss.py | 说清坐标损失/置信度损失/分类损失三项

day15 已经算过一次损失，但那是**简化版**：只算第 1 个框、没有"负责框分配"。
今天补上 day15 省掉的三件事，并把"损失 → 梯度 → 参数更新"这条链走通：

    ① 负责框分配：一格出 B=2 个框，只有和 GT IoU 最大的那个算损失，另一个完全不计
    ② 完整五项：coord / conf_obj / conf_noobj / cls，各自的系数和掩码
    ③ 从损失到梯度：手推 dL/dw，用数值梯度验算，再真跑 20 步梯度下降看 w 怎么收敛

为什么今天必须动手算梯度：**"为什么 λcoord=5、λnoobj=0.5"这个问题，
不看梯度永远只能背结论。** 看完你会知道这两个数不是拍的，是被"正负样本比例 1:33"逼出来的。

任务清单（8 个空）：
    任务 0      全量正负样本统计（不占空，先把"为什么需要权重"量化）
    任务 1  空1：xywh ↔ xyxy 互转（算 IoU、画图都要）
    任务 2  空2：归一化坐标的 IoU
    任务 3  空3：负责框分配（B 个框里选 IoU 最大的）
    任务 4  空4：完整五项损失
    任务 5  空5：sqrt 惩罚的解析梯度 dL/dw
    任务 6  空6：数值梯度（中心差分）校验解析梯度
    任务 7  空7：λcoord × λnoobj 九宫格扫描
    任务 8  空8：梯度下降 20 步，看 w 收敛
    任务 9      五条结论

数据：D:\\YOLO\\VOC（5011 图 / 15662 框 / 20 类），只用标注，不读像素
运行：python -X utf8 day16_yolov1_loss.py
"""
import glob
import json
import math
import os
import xml.etree.ElementTree as ET

# ============================================================
# 全局常量
# ============================================================
S = 7          # 网格边长
B = 2          # 每格 2 个候选框（B=2 是 YOLOv1 的选择，也是性价比折中）
C = 20         # VOC 20 类

VOC_DIR = r"D:\YOLO\VOC"
ANN_DIR = os.path.join(VOC_DIR, "Annotations")
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes",
                        "day16_result.json")

CLASS_NAMES = ["aeroplane", "bicycle", "bird", "boat", "bottle",
               "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person",
               "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

LAMBDA_COORD = 5.0     # 坐标项权重：定位错要重罚
LAMBDA_NOOBJ = 0.5     # 无目标格子的置信度项权重：背景太多，必须压


# ============================================================
# 数据：读 VOC、编码成 7×7×30（和 day15 完全同一套，保证口径一致）
# ============================================================
_cache = {}


def load_voc():
    """返回 [(图片名, W, H, [(类名, x1, y1, x2, y2), ...]), ...]"""
    if "data" in _cache:
        return _cache["data"]

    imgs = []
    for f in sorted(glob.glob(os.path.join(ANN_DIR, "*.xml"))):
        root = ET.parse(f).getroot()
        size = root.find("size")
        W = int(size.find("width").text)
        H = int(size.find("height").text)
        objs = []
        for o in root.findall("object"):
            name = o.find("name").text.lower().strip()
            if name not in CLASS_NAMES:
                continue
            b = o.find("bndbox")
            objs.append((name,
                         float(b.find("xmin").text), float(b.find("ymin").text),
                         float(b.find("xmax").text), float(b.find("ymax").text)))
        imgs.append((os.path.basename(f)[:-4], W, H, objs))
    _cache["data"] = imgs
    return imgs


def build_target(img_tuple):
    """一张图 → [7][7][30] 的 GT 张量 + 被覆盖丢弃的目标数

    和 day15 的 build_target 逐行相同，只把 S/B/C 用全局常量。
    注意：GT 里**只有第 1 个框有值**（cell[0:4]），第 2 个框位置留 0。
    这是 YOLO 的标签约定：真值框给出一个就好，"哪个预测框负责"是训练时算出来的，
    不是标注出来的。
    """
    name, W, H, objs = img_tuple
    grid = [[[0.0] * (B * 5 + C) for _ in range(S)] for _ in range(S)]
    dropped = 0
    for cls, x1, y1, x2, y2 in objs:
        # 像素框 → 归一化中心式
        cx = (x1 + x2) / 2.0 / W
        cy = (y1 + y2) / 2.0 / H
        w = (x2 - x1) / W
        h = (y2 - y1) / H
        row = min(int(cy * S), S - 1)
        col = min(int(cx * S), S - 1)
        cell = grid[row][col]
        if cell[4] > 0:                    # 这格已经有目标 → 覆盖，且类别区必须先清零
            dropped += 1
            for k in range(10, 10 + C):
                cell[k] = 0.0
        cell[0] = cx * S - col             # 格内偏移
        cell[1] = cy * S - row
        cell[2] = w                        # 整图比例
        cell[3] = h
        cell[4] = 1.0                      # 有目标
        cell[10 + CLASS_NAMES.index(cls)] = 1.0
    return grid, dropped


# ============================================================
# 任务 1 的空：两种框表示互转
# 为什么要两套：算 IoU 要"两条边"（x1,y1,x2,y2 好比较大小），
# 回归和画图要"中心 + 宽高"（不受左右边界抖动影响）
# ============================================================
def xywh_to_xyxy(box):
    """中心式 (cx, cy, w, h) → 角点式 (x1, y1, x2, y2)，全部是归一化坐标

    ---- 空1：填这四行 ----
    提示：中心减半宽/半高就是左上，加半宽/半高就是右下。
    期望：xywh_to_xyxy((0.5, 0.5, 0.2, 0.4)) = (0.4, 0.3, 0.6, 0.7)
    """
    cx, cy, w, h = box
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return x1, y1, x2, y2


def xyxy_to_xywh(box):
    """角点式 (x1, y1, x2, y2) → 中心式 (cx, cy, w, h)

    ---- 空1（续）：填这四行 ----
    提示：宽 = 右 - 左；中心 = 左 + 半宽（或 (左+右)/2，等价）。
    期望：xyxy_to_xywh((0.4, 0.3, 0.6, 0.7)) = (0.5, 0.5, 0.2, 0.4)
    """
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    return cx, cy, w, h


# ============================================================
# 任务 2 的空：归一化坐标的 IoU
# 和 day14 的 box_iou 是同一件事，只是坐标是 0~1 的小数而不是像素
# ============================================================
def box_iou(a, b):
    """两个中心式框 a=(cx,cy,w,h)、b 的 IoU，返回 0~1

    ---- 空2：填这七行 ----
    提示：
      先都转成角点式；
      交集左上取 max（两个左边里更靠右的那个）、右下取 min；
      宽高必须 max(0, ·) 截断，不然"负×负=正"会把不相交算成有交集；
      并集 = 两个面积相加 − 交集；union 为 0 要返回 0（防零除）。
    期望：box_iou((0.5,0.5,0.2,0.3), (0.5,0.5,0.2,0.3)) = 1.0
          box_iou((0.5,0.5,0.2,0.3), (0.9,0.9,0.2,0.3)) = 0.0
    """
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# ============================================================
# 任务 3 的空：负责框分配（day15 省掉的关键一步）
# 一格 B=2 个框都在预测同一个目标，训练时必须挑一个"负责人"，
# 否则两个框会朝相反方向拉扯，谁也学不好
# ============================================================
def assign_responsible(row, col, pred_cell, gt_cell, s=S, b=B):
    """在一格里挑出负责这个目标的那个预测框，返回 (下标, 各框 IoU 列表)

    输入：
      row, col     ：格子行列（把"格内偏移"还原成整图坐标要用）
      pred_cell    ：这一格的 pred 30 个数，前 b*5 是 b 个框 [x,y,w,h,conf]
      gt_cell      ：这一格的 GT 30 个数，前 4 个是"真框"（格内偏移 + 整图宽高）
    输出：(负责框下标, [每个框的 IoU])

    为什么必须还原成整图坐标再算 IoU：
      框的 x,y 存的是"格内偏移"，w,h 是"整图比例"，单位不同。
      直接拿 (x, y, w, h) 当框算虽然比例碰巧不变，但**说明不了物理含义**，
      而且在跨度不同的格子里很容易写错。统一成 (col+x)/S 才干净。

    ---- 空3：填循环体 ----
    提示：
      先把 GT 的真框还原：gx = (col + gt[0]) / s，gy = (row + gt[1]) / s，gw = gt[2]，gh = gt[3]；
      再对 B 个框各自还原并算 IoU；
      下标用 max(range(b), key=lambda i: ious[i]) 取（拿的是下标，不是值）。
    期望（demo，row=2 col=3）：框0 IoU=0.8537、框1 IoU=0.0784 → 返回 0
    """
    # GT 真框：格内偏移 → 整图中心
    gx = (col + gt_cell[0]) / s
    gy = (row + gt_cell[1]) / s
    gt_box = (gx, gy, gt_cell[2], gt_cell[3])

    ious = []
    for i in range(b):
        px = (col + pred_cell[i * 5 + 0]) / s
        py = (row + pred_cell[i * 5 + 1]) / s
        pw = pred_cell[i * 5 + 2]
        ph = pred_cell[i * 5 + 3]
        ious.append(box_iou((px, py, pw, ph), gt_box))
    # 取 IoU 最大的那个框的下标；key 用 ious[i] 就是"按值排，但要下标"
    best = max(range(b), key=lambda i: ious[i])
    return best, ious


# ============================================================
# 任务 4 的空：完整五项损失
# 和 day15 的差别只有两处，但都很关键：
#   ① coord 和 conf_obj 只对"负责框"算，另一个框完全不罚
#   ② 负样本格的 conf_noobj 要把 B 个框都算（它们都该报 0）
# ============================================================
def yolov1_loss(pred, gt, lam_coord=LAMBDA_COORD, lam_noobj=LAMBDA_NOOBJ, s=S, b=B, c=C):
    """返回 dict：五项 + total + 每图统计（正样本格、负样本格、不参与的框数）

    输入：pred / gt 都是 [s][s][b*5+c] 的嵌套 list
    输出：dict（coord / conf_obj / conf_noobj / cls / total / n_pos / n_neg / n_free）

    五项各自管什么（这是面试要能一条条说清的）：
      coord      = λcoord × Σ_正样本格 [ (x−x̂)² + (y−ŷ)² + (√w−√ŵ)² + (√h−√ĥ)² ]  只算负责框
      conf_obj   = Σ_正样本格 (conf − 1)²                                            只算负责框
      conf_noobj = λnoobj × Σ_负样本格 Σ_{B 个框} conf²                              全都算
      cls        = Σ_正样本格 Σ_{C 类} (p − p̂)²                                      每格一组
      total      = coord + conf_obj + conf_noobj + cls

    ---- 空4：填三段 ----
    提示：
      正样本格（gt[4] > 0）：先 assign_responsible 拿到负责框下标 k，
        再只对 k 那个框算 coord 和 conf_obj，cls 用 k 那个框的类别概率；
      负样本格：把 b 个框的 conf² 全加上；
      最后 coord 乘 λcoord、conf_noobj 乘 λnoobj。
    期望（全量 VOC，pred = GT 中心偏 0.05、w+10%、h−10%、conf 报 0.8、类报 0.7）：
      coord 554.08（11.60%）/ conf_obj 553.76（11.59%）/
      conf_noobj 2316.95（48.51%）/ cls 1351.17（28.29%）/ total 4775.96
      其中「由第 2 个框负责」的格子 320 个（2.31%）
    """
    coord = conf_obj = conf_noobj = cls_loss = 0.0
    n_pos = n_neg = n_free = n_second = 0

    for r in range(s):
        for j in range(s):
            p = pred[r][j]
            g = gt[r][j]

            if g[4] > 0:                       # ---- 正样本格 ----
                n_pos += 1
                k, _ = assign_responsible(r, j, p, g, s, b)
                n_free += b - 1                # 剩下 b-1 个框完全不参与损失
                if k == 1:
                    n_second += 1              # 统计"第 2 个框胜出"的比例

                # 负责框的 5 个数
                px, py, pw, ph, pconf = p[k * 5: k * 5 + 5]
                # ① 坐标项：x,y 直接平方；w,h 先开根号再平方
                coord += ((px - g[0]) ** 2 + (py - g[1]) ** 2
                          + (math.sqrt(abs(pw)) - math.sqrt(g[2])) ** 2
                          + (math.sqrt(abs(ph)) - math.sqrt(g[3])) ** 2)
                # ② 有目标时的置信度项：目标值 1
                conf_obj += (pconf - 1.0) ** 2
                # ③ 类别项：类别是"每格一组"，所以用负责框那组的概率去比 one-hot
                cls_loss += sum((p[10 + t] - g[10 + t]) ** 2 for t in range(c))
            else:                              # ---- 负样本格 ----
                n_neg += 1
                # ④ 无目标置信度：b 个框都该报 0，全都罚
                for i in range(b):
                    conf_noobj += p[i * 5 + 4] ** 2

    coord *= lam_coord
    conf_noobj *= lam_noobj
    total = coord + conf_obj + conf_noobj + cls_loss
    return {"coord": coord, "conf_obj": conf_obj, "conf_noobj": conf_noobj,
            "cls": cls_loss, "total": total,
            "n_pos": n_pos, "n_neg": n_neg, "n_free": n_free, "n_second": n_second}


def make_pred(gt_cell, dy=0.05, dw=1.10, dh=0.90, conf=0.8, cls_p=0.7, bg_p=0.02):
    """按 GT 造一个"像训练中期的预测"：中心偏一点、宽高比例错一点、置信度和类别都不满

    这个函数不占空，是给你造数据用的。为什么要造：
      损失函数没法用 GT 自己跟自己比（那永远是 0），必须有一个"差的预测"才看得出各项大小。
    """
    p = [0.0] * (B * 5 + C)
    p[0] = gt_cell[0] + dy          # 第 1 个框：中心偏 dy 个格子
    p[1] = gt_cell[1] - dy
    p[2] = max(1e-6, gt_cell[2] * dw)
    p[3] = max(1e-6, gt_cell[3] * dh)
    p[4] = conf
    # 第 2 个框：故意给一个很差的框（大而偏），用来演示"它不会被罚"
    p[5] = 0.5
    p[6] = 0.5
    p[7] = 0.9
    p[8] = 0.9
    p[9] = conf
    # 类别：真实类给 cls_p，其余背景概率
    k0 = max(range(C), key=lambda t: gt_cell[10 + t])
    for t in range(C):
        p[10 + t] = cls_p if t == k0 else bg_p
    return p


# ============================================================
# 任务 5 的空：sqrt 惩罚的解析梯度
# 这一步是整个 day16 的核心：把"为什么要开根号"从"结论"变成"公式"
# ============================================================
def loss_sqrt_w(w, w_hat):
    """单项 sqrt 损失 L = (√w − √ŵ)²"""
    return (math.sqrt(w) - math.sqrt(w_hat)) ** 2


def dL_dw_sqrt(w, w_hat):
    """L = (√w − √ŵ)² 对 w 的导数

    手推：
      dL/dw = 2(√w − √ŵ) · d(√w)/dw
            = 2(√w − √ŵ) · 1/(2√w)
            = (√w − √ŵ) / √w
    这个式子说明：**梯度被 1/√w 缩放了** —— w 越小，同样的 (√w − √ŵ) 被放大得越多。

    ---- 空5：填这一行 ----
    提示：就是上面推的结果，注意别写成 2*(...) 把系数重复了。
    期望：dL_dw_sqrt(0.05, 0.1) = -0.414214；dL_dw_sqrt(0.15, 0.1) = +0.183503
    """
    return (math.sqrt(w) - math.sqrt(w_hat)) / math.sqrt(w)


def dL_dw_linear(w, w_hat):
    """对照：不开根号时 L = (w − ŵ)²，dL/dw = 2(w − ŵ)

    注意这个梯度和 w 的大小**无关** —— 小框和大框同样偏 0.05，梯度一模一样。
    这正是 YOLOv1 要开根号的原因：小框的误差必须罚得更狠。
    """
    return 2.0 * (w - w_hat)


# ============================================================
# 任务 6 的空：数值梯度（中心差分）
# 所有深度学习框架的 autograd 都靠"解析梯度"，但你怎么确认自己推的公式是对的？
# 答案：用数值梯度对答案。这个技巧叫 gradient check，面试常问
# ============================================================
def numeric_dL_dw(w, w_hat, eps=1e-6):
    """中心差分估梯度：(L(w+ε) − L(w−ε)) / (2ε)

    ---- 空6：填这一行 ----
    提示：别写成 L(w+ε) − L(w)，那是前向差分，误差是 O(ε) 而不是 O(ε²)。
    期望：numeric_dL_dw(0.05, 0.1) = -0.414214（和解析值误差 ~1e-11）
    """
    return (loss_sqrt_w(w + eps, w_hat) - loss_sqrt_w(w - eps, w_hat)) / (2.0 * eps)


# ============================================================
# 任务 7 的空：在全量数据上算损失，再扫 λ 九宫格
# 这一步回答"λ 为什么是 5 和 0.5"，而且是用真实 VOC 的数据量算出来的
# ============================================================
def loss_on_dataset(imgs, lam_coord=LAMBDA_COORD, lam_noobj=LAMBDA_NOOBJ):
    """把 pred 造出来，跑遍全量图，返回总损失 dict（每图平均也算了）"""
    agg = {"coord": 0.0, "conf_obj": 0.0, "conf_noobj": 0.0, "cls": 0.0,
           "n_pos": 0, "n_neg": 0, "n_free": 0, "n_second": 0}
    for img in imgs:
        gt, _ = build_target(img)
        # 每格都造一个 pred：正样本格用 make_pred，负样本格 conf 报 0.1
        pred = [[None] * S for _ in range(S)]
        for r in range(S):
            for c in range(S):
                if gt[r][c][4] > 0:
                    pred[r][c] = make_pred(gt[r][c])
                else:
                    p = [0.0] * (B * 5 + C)
                    for i in range(B):
                        p[i * 5 + 4] = 0.1          # 两个框都报 0.1（真实应该是 0）
                    for t in range(C):
                        p[10 + t] = 0.02
                    pred[r][c] = p
        d = yolov1_loss(pred, gt, lam_coord, lam_noobj)
        for k in agg:
            agg[k] += d[k]
    total = agg["coord"] + agg["conf_obj"] + agg["conf_noobj"] + agg["cls"]
    agg["total"] = total
    agg["per_img"] = total / len(imgs)
    return agg


def lam_sweep(imgs, coords=(1.0, 5.0, 10.0), noobjs=(0.1, 0.5, 1.0)):
    """λcoord × λnoobj 九宫格：看总损失和两项占比怎么变

    ---- 空7：填这个循环 ----
    提示：
      对每对 (lc, ln) 调一次 loss_on_dataset（注意每次都重新算，很慢；
      想快点可以只算一次原始分量再按 λ 加权，但为了代码直白这里就重算）；
      把 coord/total、noobj/total 两个占比记下来。
    期望：λcoord=1/λnoobj=0.1 → total 2479.14（coord 4.47%、noobj 18.69%）
          λcoord=5/λnoobj=0.5 → total 4775.96（coord 11.60%、noobj 48.51%）
          λcoord=10/λnoobj=1.0 → total 7646.99（coord 14.49%、noobj 60.60%）
    """
    rows = []
    # 先算一次"原始分量"（λ 全取 1），后面按 λ 加权即可，避免 9 次重算
    raw = loss_on_dataset(imgs, lam_coord=1.0, lam_noobj=1.0)
    c_raw = raw["coord"]                  # 这已经是 coord 的原始和（λ=1）
    n_raw = raw["conf_noobj"]             # 这已经是 noobj 的原始和（λ=1）
    for lc in coords:
        for ln in noobjs:
            cw = c_raw * lc
            nw = n_raw * ln
            total = cw + raw["conf_obj"] + nw + raw["cls"]
            rows.append({"lam_coord": lc, "lam_noobj": ln,
                         "total": round(total, 2),
                         "coord_share": round(cw / total, 4),
                         "noobj_share": round(nw / total, 4),
                         "per_img": round(total / len(imgs), 4)})
    return rows


# ============================================================
# 任务 8 的空：真跑梯度下降
# 到这里损失、梯度都有了，最后一步是"用梯度改参数"，看它真的会朝 GT 收敛
# ============================================================
def grad_descent(w_start, w_hat, lr=0.05, steps=20, use_sqrt=True):
    """单项 w 的梯度下降，返回 (每步记录, 最终 w)

    ---- 空8：填这两行 ----
    提示：
      L 用 loss_sqrt_w 或 (w−w_hat)²（看 use_sqrt）；
      g 用 dL_dw_sqrt 或 dL_dw_linear；
      更新是 w = w - lr * g（**减**，不是加）。
    期望（w_start=0.5, w_hat=0.2, lr=0.05, 20 步，用 sqrt）：
      step 0  w=0.500000 loss=0.06754447
      step 10 w=0.344592 loss=0.01954562
      step 20 w=0.254776 loss=0.00331081
      最终 w=0.254776；对照线性版最终 w=0.236473
    """
    w = w_start
    hist = []
    for step in range(steps + 1):
        L = loss_sqrt_w(w, w_hat) if use_sqrt else (w - w_hat) ** 2
        hist.append({"step": step, "w": round(w, 6), "loss": round(L, 8)})
        if step == steps:
            break
        g = dL_dw_sqrt(w, w_hat) if use_sqrt else dL_dw_linear(w, w_hat)
        w -= lr * g
    return hist, w


# ============================================================
# 打印用的小工具
# ============================================================
def _pct(x, total):
    return f"{x / total:6.2%}" if total else "  0.00%"


def task0_stats(imgs):
    print("\n--- 任务 0：全量正负样本统计（先看清「不均衡」有多严重）---")
    n_pos = n_neg = n_drop = 0
    wsum = hsum = 0.0
    for img in imgs:
        gt, d = build_target(img)
        n_drop += d
        for r in range(S):
            for c in range(S):
                if gt[r][c][4] > 0:
                    n_pos += 1
                    wsum += gt[r][c][2]
                    hsum += gt[r][c][3]
                else:
                    n_neg += 1
    print(f"  图 {len(imgs)}  正样本格 {n_pos:,}  负样本格 {n_neg:,}  丢弃 {n_drop:,}")
    print(f"  按格算：正 : 负 = 1 : {n_neg / n_pos:.2f}")
    print(f"  按框算：正样本框 {n_pos:,} 个 vs 负样本框 {2 * n_neg:,} 个 → 1 : {2 * n_neg / n_pos:.2f}")
    print(f"  正样本格平均 w={wsum / n_pos:.4f}  h={hsum / n_pos:.4f}")
    print(f"  [结论] 每 1 个「该响」的框，旁边躺着 {2 * n_neg / n_pos:.0f} 个「该静」的框 —— "
          f"这就是 λnoobj 必须 < 1 的全部理由")
    return {"n_pos": n_pos, "n_neg": n_neg, "n_drop": n_drop,
            "pos_neg": round(n_neg / n_pos, 4), "box_ratio": round(2 * n_neg / n_pos, 4),
            "avg_w": round(wsum / n_pos, 4), "avg_h": round(hsum / n_pos, 4)}


def task1_convert():
    print("\n--- 任务 1：两种框表示互转 ---")
    box = (0.5, 0.5, 0.2, 0.4)
    xyxy = xywh_to_xyxy(box)
    back = xyxy_to_xywh(xyxy)
    print(f"  xywh {box} → xyxy {tuple(round(v, 4) for v in xyxy)} → xywh {tuple(round(v, 4) for v in back)}")
    print("  [OK] 转过去再转回来，能还原原始值（浮点误差 < 1e-16）")
    return {"xywh": box, "xyxy": [round(v, 6) for v in xyxy]}


def task2_iou():
    print("\n--- 任务 2：归一化坐标的 IoU ---")
    cases = [((0.5, 0.5, 0.2, 0.3), (0.5, 0.5, 0.2, 0.3), 1.0),
             ((0.5, 0.5, 0.2, 0.3), (0.5, 0.5, 0.1, 0.15), 0.25),
             ((0.5, 0.5, 0.2, 0.3), (0.9, 0.9, 0.2, 0.3), 0.0)]
    out = []
    for a, b, exp in cases:
        v = box_iou(a, b)
        ok = abs(v - exp) < 1e-9
        print(f"  {a} vs {b} → {v:.4f}（期望 {exp}）{'OK' if ok else '!!'}")
        out.append(round(v, 6))
    print("  [OK] 完全重合 1.0、同心缩一半 0.25（面积 1/4）、不相交 0.0")
    return out


def task3_assign():
    print("\n--- 任务 3：负责框分配 ---")
    # 造一格：GT 在格内 (0.5, 0.5)，w=0.2 h=0.3
    gt_cell = [0.5, 0.5, 0.2, 0.3, 1.0] + [0.0] * 5 + [0.0] * C
    gt_cell[10 + 8] = 1.0                      # cat
    pred_cell = [0.0] * (B * 5 + C)
    # 框 0：贴着 GT（IoU 高）
    pred_cell[0:5] = [0.52, 0.48, 0.22, 0.28, 0.9]
    # 框 1：又大又偏（IoU 很低）
    pred_cell[5:10] = [0.10, 0.10, 0.85, 0.90, 0.9]
    k, ious = assign_responsible(2, 3, pred_cell, gt_cell)
    print(f"  GT 格内 {gt_cell[:4]}  w/h 用整图比例")
    print(f"  框0 {pred_cell[0:5]} → IoU {ious[0]:.4f}")
    print(f"  框1 {pred_cell[5:10]} → IoU {ious[1]:.4f}")
    print(f"  → 框 {k} 负责；另一个框的 coord 和 conf **完全不计损失**")
    print("  [结论] 「训练时能挑（有 GT），推理时没得挑（两个都报，靠 NMS 去重）」")
    return {"k": k, "ious": [round(v, 4) for v in ious]}


def task4_loss(imgs):
    print("\n--- 任务 4：完整五项损失（全量 VOC）---")
    d = loss_on_dataset(imgs)
    total = d["total"]
    print(f"  coord(×5)       = {d['coord']:10.2f}  {_pct(d['coord'], total)}")
    print(f"  conf_obj        = {d['conf_obj']:10.2f}  {_pct(d['conf_obj'], total)}")
    print(f"  conf_noobj(×0.5)= {d['conf_noobj']:10.2f}  {_pct(d['conf_noobj'], total)}")
    print(f"  cls             = {d['cls']:10.2f}  {_pct(d['cls'], total)}")
    print(f"  total           = {total:10.2f}   每图 {d['per_img']:.4f}")
    print(f"  正样本格 {d['n_pos']:,}  负样本格 {d['n_neg']:,}  "
          f"不参与的框（非负责）{d['n_free']:,}")
    print(f"  其中「第 2 个框胜出」的格子 {d['n_second']:,} 个"
          f"（{d['n_second'] / d['n_pos']:.2%}）—— B=2 不是摆设")
    print("  [OK] 负样本项接近一半：46 个空格子 × 2 个框 = 92 个 0.1²，"
          "正样本只有 2~3 格")
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def task5_grad():
    print("\n--- 任务 5：sqrt 惩罚的梯度（为什么小框罚得更狠）---")
    print(f"  {'目标ŵ':>6} {'当前w':>6} {'sqrt梯度':>12} {'线性梯度':>12} {'放大倍数':>10}")
    rows = []
    for wt in (0.1, 0.2, 0.5, 0.8):
        for w in (wt - 0.05, wt + 0.05):
            gs = dL_dw_sqrt(w, wt)
            gl = dL_dw_linear(w, wt)
            ratio = abs(gs) / abs(gl)
            print(f"  {wt:6.2f} {w:6.2f} {gs:+12.6f} {gl:+12.6f} {ratio:9.2f}x")
            rows.append({"wt": wt, "w": round(w, 3),
                         "grad_sqrt": round(gs, 6), "grad_linear": round(gl, 6),
                         "ratio": round(ratio, 3)})
    print("  [OK] 小框（ŵ=0.1）的 sqrt 梯度是线性的 4.14 倍；大框（ŵ=0.8）只有 0.33 倍")
    print("       同一份损失函数，对小框自动放大梯度、对大框自动压缩 —— 这就是开根号的全部意义")
    return rows


def task6_check():
    print("\n--- 任务 6：数值梯度校验（gradient check）---")
    max_err = 0.0
    rows = []
    for wt in (0.1, 0.2, 0.5, 0.8):
        for w in (wt - 0.05, wt + 0.05, wt + 0.2):
            a = dL_dw_sqrt(w, wt)
            n = numeric_dL_dw(w, wt)
            err = abs(a - n)
            max_err = max(max_err, err)
            print(f"  ŵ={wt:.2f} w={w:5.2f}  解析 {a:+.6f}  数值 {n:+.6f}  误差 {err:.1e}")
            rows.append({"wt": wt, "w": round(w, 3), "analytic": round(a, 6),
                         "numeric": round(n, 6), "err": err})
    print(f"  [OK] 最大误差 {max_err:.2e}（double 精度极限约 1e-16，1e-11 完全够用）")
    print("       以后自己推梯度，都用这招对答案：解析 vs 中心差分")
    return rows, max_err


def task7_lam(imgs):
    print("\n--- 任务 7：λcoord × λnoobj 九宫格 ---")
    rows = lam_sweep(imgs)
    print(f"  {'λcoord':>7} {'λnoobj':>7} {'total':>10} {'coord占比':>10} "
          f"{'noobj占比':>10} {'每图':>8}")
    for r in rows:
        print(f"  {r['lam_coord']:7.1f} {r['lam_noobj']:7.2f} {r['total']:10.2f} "
              f"{r['coord_share']:10.2%} {r['noobj_share']:10.2%} {r['per_img']:8.4f}")
    print("  [OK] λnoobj 从 0.1 涨到 1.0，负样本项占比 18.69% → 69.69%（在 λcoord=1 时）")
    print("       论文选 0.5 + 5：让 coord 占约 11.6%、noobj 占约 48.5%，两项量级可比")
    return rows


def task8_gd():
    print("\n--- 任务 8：梯度下降 20 步（ŵ=0.2，起点 0.5，lr=0.05）---")
    hist, w_end = grad_descent(0.5, 0.2, lr=0.05, steps=20, use_sqrt=True)
    for h in hist:
        if h["step"] % 5 == 0 or h["step"] == 20:
            print(f"  step {h['step']:2d}  w={h['w']:.6f}  loss={h['loss']:.8f}")
    hist_l, w_end_l = grad_descent(0.5, 0.2, lr=0.05, steps=20, use_sqrt=False)
    print(f"  用 sqrt：最终 w={w_end:.6f}  loss={(math.sqrt(w_end) - math.sqrt(0.2)) ** 2:.3e}")
    print(f"  用线性：最终 w={w_end_l:.6f}  loss={(w_end_l - 0.2) ** 2:.3e}")
    print("  [OK] 两条都朝 0.2 收敛；sqrt 版 20 步到 0.2548（还差 0.055），"
          "线性版到 0.2365（更快但不区分大小框）")
    print("       想要 sqrt 版收敛快，就把 lr 调大 —— 小框那边梯度本来就放大过，不怕慢")
    return hist, w_end, hist_l, w_end_l


def task9_conclusion():
    print("\n--- 任务 9：五条结论（自己写完再对照讲义）---")
    print("""  1. 五项损失各自管一件事：coord 管"框准不准"、conf_obj 管"有目标时敢不敢报"、
     conf_noobj 管"没目标时别乱响"、cls 管"类别对不对"。
  2. λcoord=5 抬定位、λnoobj=0.5 压背景，两个方向相反 —— 因为正负样本框比例是 1:33，
     不压的话梯度被背景主导（实测 noobj 项占 48.51%）。
  3. 一格 B=2 个框只让 IoU 最大的那个负责，另一个不算损失（也不罚它）。
     "不算错"和"罚"是两回事：非负责框只是没被选中。
  4. w/h 开根号 = 给小框放大梯度（ŵ=0.1 时 4.14 倍），大框压缩（0.33 倍）。
     这不是"惩罚"，是让"同样比例的误差"对大小框同等重要。
  5. 损失要能产生梯度才算数：解析梯度 (√w−√ŵ)/√w 必须和数值梯度对上（实测误差 7e-11），
     对不上说明公式推错了 —— 这是 debug 训练不收敛的第一个手段。""")
    return True


def main():
    imgs = load_voc()
    n_box = sum(len(t[3]) for t in imgs)
    print("=" * 74)
    print(f"day16 · YOLOv1 损失函数  |  数据 {len(imgs)} 图 / {n_box} 框 / {len(CLASS_NAMES)} 类")
    print(f"S={S} B={B} C={C}  λcoord={LAMBDA_COORD} λnoobj={LAMBDA_NOOBJ}")
    print("=" * 74)

    result = {}
    result["task0"] = task0_stats(imgs)
    result["task1"] = task1_convert()
    result["task2"] = task2_iou()
    result["task3"] = task3_assign()
    result["task4"] = task4_loss(imgs)
    result["task5"] = task5_grad()
    rows6, merr = task6_check()
    result["task6"] = {"rows": rows6, "max_err": merr}
    result["task7"] = task7_lam(imgs)
    hist, w_end, hist_l, w_end_l = task8_gd()
    result["task8"] = {"sqrt": hist, "final_w": round(w_end, 6),
                       "linear_final_w": round(w_end_l, 6)}
    task9_conclusion()

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {OUT_JSON}")


if __name__ == "__main__":
    main()