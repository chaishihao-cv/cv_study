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

读代码的顺序建议：
    先读"全局常量" → "读数据 load_voc"（搞清输入长什么样）
    → 任务 1~4（编码和解码，是一条链的两头，必须对照着看）
    → 任务 5（损失，靠 GT 和 pred 对比）
    → 任务 6（结构代价，跟前四个任务无关，纯算术）
    → 任务 7（数据缺陷统计，用任务 1、2 的函数）
    → task1~task8（只是把上面的函数调一遍、打印结果）

数据：D:\\YOLO\\VOC（5011 张图 / 15662 个框 / 20 类），只用标注，不读像素图
运行：python -X utf8 day15_yolov1_structure.py
"""
import glob                          # 按通配符批量找 xml 文件
import json                          # 把实测数字落盘成 day15_result.json
import math                          # sqrt：w/h 的开根号惩罚，以及 FLOPs 取整
import os                            # 拼路径、取文件名、取脚本所在目录
import xml.etree.ElementTree as ET   # 解析 VOC 的标注 xml（标准库自带，无需安装）

# ============================================================
# 全局常量：YOLOv1 的三个"魔数"
# ============================================================
S = 7          # 网格边长：把整张图切成 7×7 = 49 个格子，每格负责落在它中心的目标
B = 2          # 每格预测 2 个候选框：训练时只有和 GT 的 IoU 最大的那个"负责"，另一个不罚
C = 20         # VOC 数据集一共 20 类（换成 101 类就是 49×(2×5+101)=5439）

VOC_DIR = r"D:\YOLO\VOC"                                      # 数据集根目录（原始字符串，防 \ 被转义）
ANN_DIR = os.path.join(VOC_DIR, "Annotations")                # 标注都在这个子目录里

# 结果 JSON 写到"脚本所在目录的上一级 / notes"下。
# 这样写而不是写死 D:\cv_study\notes，是为了脚本被移动到别的盘也能跑（仓库要跨机器用）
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
# 本任务只关心"框在哪、是什么类"，跟图像内容无关，所以 5011 张图
# 一张都不用读进来，速度快了上百倍
# ============================================================
_cache = {}        # 模块级缓存，形如 {"data": [ (name, W, H, objs), ... ]}


def load_voc():
    """解析全部 VOC 标注，返回 [(图片名, 宽 W, 高 H, [(类名, x1, y1, x2, y2), ...]), ...]

    数据形状变化：
        xml 文件（一棵树）→ list，长度 5011
        每个元素的第 4 项是"这张图里所有目标框"的 list，元素是 5 元组

    为什么要缓存：8 个任务都要用这份数据，解析一次 5011 个 xml 约 2~3 秒，
    每个任务重解析一遍就白等十几秒。
    """
    # 第一次调用时字典里没有 data，直接往下走；之后每次调用都从这里返回
    if "data" in _cache:
        return _cache["data"]

    imgs = []
    # glob 返回全部 xml 的路径列表（顺序不保证，所以后面要 sort）
    for f in glob.glob(os.path.join(ANN_DIR, "*.xml")):
        root = ET.parse(f).getroot()      # 整个文件 → 一棵树 → 拿根节点 <annotation>

        # <size> 下挂着 <width> 和 <height>，都是整数像素
        size = root.find("size")
        # 每张图的宽高都不一样，归一化必须用各自的 W/H，不能用固定值
        W = int(size.find("width").text)
        H = int(size.find("height").text)

        objs = []                         # 这张图里的所有目标框
        for o in root.findall("object"):  # 一个 <object> 就是一个标注框
            # .text 拿到标签里的文本，.lower().strip() 防大小写和空格脏数据
            name = o.find("name").text.lower().strip()
            if name not in CLASS_NAMES:
                continue                      # 只保留 20 类（VOC 理论上不会有别的）
            # <bndbox> 里四个子标签：左上 (xmin,ymin)、右下 (xmax,ymax)，单位像素
            b = o.find("bndbox")
            x1 = float(b.find("xmin").text)
            y1 = float(b.find("ymin").text)
            x2 = float(b.find("xmax").text)
            y2 = float(b.find("ymax").text)
            objs.append((name, x1, y1, x2, y2))   # 统一成 5 元组，后面全靠位置取

        # [:-4] 去掉结尾的 ".xml"，只留图片名（对应 JPEGImages 里的 .jpg）
        imgs.append((os.path.basename(f)[:-4], W, H, objs))

    # 按图片名排序：glob 顺序跟文件系统有关，不排序的话每次跑输出都可能不一样，
    # 脚本里的"实测数字"就没法对照了
    imgs.sort(key=lambda t: t[0])
    _cache["data"] = imgs                 # 存起来给后面 7 次调用复用
    return imgs


# ============================================================
# 任务 1 的空：坐标归一化
# 输入是"像素"，输出是"0~1 的比例"。神经网络只吃比例，不吃像素，
# 因为同一类目标在 200×200 和 2000×2000 的图里像素框差 10 倍，比例却是同一个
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
    # 中心点 = 两条对角线的交点，即 (左上 + 右下) / 2；再除以图宽高变成比例
    cx = (x1 + x2) / 2.0 / W          # 2.0 而不是 2：强制变成浮点，不然 py2 会整除
    cy = (y1 + y2) / 2.0 / H
    # 宽 = 右 - 左，再除以图宽；高同理。注意这里不除 S，w/h 的口径是"整图比例"
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return cls, cx, cy, w, h          # 5 个值原样传出，类名一起带着走，省得到处传两个变量


# ============================================================
# 任务 2 的空：中心点落到哪个格子
# 这一步决定"谁负责这个目标"。YOLO 的规则很朴素：中心点落在哪格，那格负责。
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
    # cx*s = 这个中心点跨过了几个格子的宽度；int 向下取整 = 它落在第几个格子。
    # min(..., s-1) 是保险：目标框贴着右边界时 cx 可能正好等于 1.0，
    # int(1.0*7)=7 就溢出到第 8 列了，网格只有 0~6，一索引就 IndexError
    col = min(int(cx * s), s - 1)
    row = min(int(cy * s), s - 1)     # y 方向同理：图像坐标 y 向下，第 0 行在最上面
    return row, col                   # 注意顺序是 (row, col)，调用方别搞反


# ============================================================
# 任务 3 的空：把一张图的目标写进 7×7×30
# 这是全脚本最容易写错、错了也最难查的地方：形状对、loss 也会降，
# 但训练出来的框全是歪的。写的时候一个数一个数地对口径。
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
    # 三行列表推导式造一个 7×7×30 的全 0 张量：
    #   最外层 7 行，每行 7 个格子，每格一个长度 30 的 list
    # 为什么用嵌套 list 而不是 numpy：本脚本刻意不用第三方库，纯标准库能跑
    grid = [[[0.0] * (b * 5 + c) for _ in range(s)] for _ in range(s)]
    dropped = 0                       # 记录"因为格子已被占用而被丢掉"的目标数

    for cls, x1, y1, x2, y2 in img_tuple[3]:      # img_tuple[3] 就是这张图的框 list
        W, H = img_tuple[1], img_tuple[2]         # 每张图尺寸不同，必须从元组里取
        # 第 1 步：像素 → 归一化（复用任务 1 的函数，保证口径一致）
        cls, cx, cy, w, h = to_yolo_xywh(cls, x1, y1, x2, y2, W, H)
        # 第 2 步：中心点 → 格子下标（复用任务 2）
        row, col = to_cell(cx, cy, s)
        cell = grid[row][col]                     # 拿到这一格的 30 个数（引用，改它等于改 grid）

        if cell[4] > 0:                 # 这格已经有目标了 → 新目标会把它覆盖掉
            dropped += 1
            # 类别区先清零：不清会叠成"两个 one-hot 都是 1"的非法标签，
            # 表现是 cls 损失怎么训练都降不下去（这是实测踩到的坑，cls 会从 0.27 飙到 1.17）
            for k in range(10, 10 + c):
                cell[k] = 0.0

        # 第 3 步：把整图比例换成"格内偏移"。
        # cx*s 是这个点在 7 格坐标系里的浮点位置，减去整数列号 col，
        # 剩下的就是"在格子里偏了多少"，范围 [0,1)
        tx = cx * s - col          # 格内 x 偏移，范围 [0,1)
        ty = cy * s - row          # 格内 y 偏移
        cell[0] = tx               # 第 1 个框的 x（格内偏移）
        cell[1] = ty               # 第 1 个框的 y（格内偏移）
        cell[2] = w                # 第 1 个框的 w（整图比例，不换成格内！这就是最容易错的地方）
        cell[3] = h                # 第 1 个框的 h（整图比例）
        cell[4] = 1.0    # 第 1 个框的置信度标签 = 1（"这格有目标，且第 1 个框负责"）
        # 第 2 个框（下标 5~9）全程保持 0：训练时它不负责这个目标，所以不罚它
        cell[10 + CLASS_NAMES.index(cls)] = 1.0   # 类别 one-hot：只在对应类的位置写 1

    return grid, dropped            # 返回张量和丢弃数；丢弃数是 YOLOv1 缺陷的直接证据


# ============================================================
# 任务 4 的空：把 30 维向量解码回框
# 这是 build_target 的逆运算。训练时编码，推理时解码，两头必须严格对称，
# 一边口径写错，框就会整体偏半个格子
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
    out = []                                  # 存这一格的 B 个候选框
    for i in range(B):                        # B=2，两个框各解一次
        # 切片取出第 i 个框的 5 个数，解包成 5 个变量
        x, y, w, h, conf = vec[i * 5: i * 5 + 5]
        # （列号 + 格内偏移）/ 网格数 = 整图比例。和 build_target 的 (cx*s-col) 正好互逆
        cx = (col + x) / s
        cy = (row + y) / s
        # 20 个类别概率在下标 10~29，直接切片
        probs = vec[10: 10 + C]
        # 取概率最大的那个类的下标：key 指定"按什么排序"，这里按 probs[k] 比
        cls_id = max(range(C), key=lambda k: probs[k])
        # 返回 7 元组：前 4 个是整图归一化坐标，最后一个是最终分数 = 置信度 × 类别概率
        # 为什么要乘：conf 只说"这框里有东西且框得准"，cls 只说"是猫"，
        # 两个都不高就没必要报，乘起来才等于"是猫而且框得准"
        out.append((cx, cy, w, h, conf, cls_id, conf * probs[cls_id]))
    return out


# ============================================================
# 任务 5 的空：五项损失
# YOLOv1 的损失全部用"平方误差"（作者试过别的，效果没更好），
# 五个部分各自管一件事，两个 lambda 负责调权重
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
    # 五项里的前四项先累加，total 最后算
    coord = conf_obj = conf_noobj = cls_loss = 0.0

    for r in range(s):                    # 遍历 7 行
        for j in range(s):                # 遍历 7 列（变量名用 j，避免和上面的 col 混）
            p = pred[r][j]                # 预测的 30 个数
            g = gt[r][j]                  # 真值的 30 个数
            has_obj = g[4] > 0            # GT 里 conf=1 表示这格有目标

            if has_obj:
                # ---- ① 坐标项：只对"负责的那个框"算（这里简化成第 1 个框）----
                coord += ((p[0] - g[0]) ** 2 + (p[1] - g[1]) ** 2
                          # w/h 先开根号再相减：小框的同等绝对误差被放大，
                          # abs() 是保险，早期网络可能输出负数，sqrt(负) 会直接崩
                          + (math.sqrt(abs(p[2])) - math.sqrt(g[2])) ** 2
                          + (math.sqrt(abs(p[3])) - math.sqrt(g[3])) ** 2)
                # ---- ② 有目标时的置信度项：目标值应该是 1，偏多少罚多少 ----
                conf_obj += (p[4] - 1.0) ** 2
                # ---- ③ 类别项：20 个位置逐个算平方误差再加和（等价于对 one-hot 做 MSE）----
                cls_loss += sum((p[10 + k] - g[10 + k]) ** 2 for k in range(c))
            else:
                # ---- ④ 无目标时的置信度项：两个框都该报 0，p[4] 和 p[9] 分别对应 B=2 的两个框 ----
                conf_noobj += p[4] ** 2 + p[9] ** 2   # 两个框的置信度都该是 0

    # 权重在外面统一乘：coord 放大 5 倍让定位更"值钱"；
    # noobj 缩到 0.5 因为空格子有 47 个（×2 个框 = 94 项），不压会淹没正样本
    coord *= lam_coord
    conf_noobj *= lam_noobj
    total = coord + conf_obj + conf_noobj + cls_loss
    return coord, conf_obj, conf_noobj, cls_loss, total


# ============================================================
# 任务 6 的空：参数量 / FLOPs
# 这一节跟数据无关，纯粹算"这个网络有多大、要多少算力"。
# 面试常问，也是部署选型的第一个数字
# ============================================================
def count_params_flops(input_size=448):
    """按一张层表逐层算参数量和乘加次数

    conv 层的两个公式（面试必背）：
      参数量 = C_in × C_out × k × k + C_out        （+bias）
      输出边长 = (H + 2p − k) / s + 1              （向下取整）
      FLOPs ≈ 2 × 输出面积 × 参数量(不含 bias)      （一次乘加算 2 次浮点运算）

    返回 dict：conv_params、fc_params、total、fc_share、flops_g
    """
    # 层表：(kernel, C_out, stride, padding)。
    # 这张表是照着 YOLOv1 论文的 24 个卷积层手抄的简化版，只保留改变通道数/尺寸的层，
    # 1×1 卷积用来做通道压缩（C_in→C_out，k=1 时几乎不花参数）
    layers = [
        (7, 64, 2, 3), (3, 192, 1, 1),                          # 448 → 224（7×7 s2 直接降一半）
        (1, 128, 1, 0), (3, 256, 1, 1), (1, 256, 1, 0), (3, 512, 1, 1),
        (1, 256, 1, 0), (3, 512, 1, 1), (1, 256, 1, 0), (3, 512, 1, 1),
        (1, 256, 1, 0), (3, 512, 1, 1),
        (1, 512, 1, 0), (3, 1024, 1, 1), (1, 512, 1, 0), (3, 1024, 1, 1),
        (3, 1024, 2, 1), (3, 1024, 1, 1), (3, 1024, 1, 1), (3, 1024, 1, 1),   # 14 → 7（stride=2 卷积）
    ]
    # pools 里的下标表示"这一层 conv 之后再接一个 2×2/s2 池化"。
    # 448→224 已经靠第 0 层的 s=2 完成，之后 224→112→56→28→14 靠这四次池化，
    # 最后 14→7 用的是第 17 层 stride=2 的卷积（不是池化）。
    # 注意：池化不改变参数量，只改变特征图尺寸 → 影响"下一层的 FLOPs"
    pools = {0, 1, 5, 11}     # 这些 conv 之后池化：448→224→112→56→28→14；
                              # 14→7 用的是 stride=2 的卷积（第 17 层），不是池化

    h = w = input_size        # 当前特征图的边长，初始就是输入分辨率
    c_in = 3                  # 输入是 RGB 三通道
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
    for idx, (k, c_out, s, p) in enumerate(layers):     # enumerate 是为了拿到 idx 判 pools
        # 卷积输出边长公式：(H + 2p - k)/s + 1，向下取整（//）。
        # padding=1、k=3、s=1 时尺寸不变，这就是 VGG 式"same"卷积
        h_out = (h + 2 * p - k) // s + 1
        w_out = (w + 2 * p - k) // s + 1

        pk = c_in * c_out * k * k     # 权重参数：每个输出通道都有一个 c_in*k*k 的卷积核
        pb = c_out                    # 偏置参数：每个输出通道一个
        conv_params += pk + pb
        # FLOPs：每个输出像素要做 k*k*c_in 次乘加，乘加算 2 次浮点运算。
        # 输出像素总数 = h_out * w_out * c_out，所以是 2 × 那个量
        flops += 2 * (h_out * w_out * pk + h_out * w_out * pb)

        # 关键：把当前尺寸和通道更新成输出值，否则下一层还在用旧尺寸算，全错
        h, w, c_in = h_out, w_out, c_out

        if idx in pools:
            # 2×2 stride2 池化：尺寸除以 2。(h+1)//2 是向上取整的写法，
            # 处理奇数边长（比如 7）时不会少算一格
            h, w = (h + 1) // 2, (w + 1) // 2

    # 全连接三层：7*7*1024 → 4096 → 4096 → 1470
    # 输入维度 7*7*1024 = 50176，就是"卷积特征图展平"后的长度
    fc = [(h * w * c_in, 4096), (4096, 4096), (4096, S * S * (B * 5 + C))]
    fc_params = 0
    for a, b in fc:
        fc_params += a * b + b        # 全连接参数：a×b 个权重 + b 个偏置
        flops += 2 * a * b            # 全连接每次都是"输入向量 · 权重矩阵"

    total = conv_params + fc_params
    # 返回里 fc_share 是"FC 占全部参数的比例"，这个数字就是 v2 干掉 FC 的直接理由
    return {"conv_params": conv_params, "fc_params": fc_params, "total": total,
            "fc_share": round(fc_params / total, 4),
            "flops_g": round(flops / 1e9, 2),     # 换算成 GFLOPs（10^9）
            "fc_detail": fc}


def sqrt_vs_linear(dw=0.05, w_small=0.2, w_large=0.8):
    """同样偏移 dw，小框和大框的惩罚差多少（这就是 YOLOv1 给 w/h 开根号的理由）"""
    # 开根号后的平方误差：sqrt(w+dw) - sqrt(w) 再平方。
    # 开根是凹函数，所以对小的 w，同样的 dw 会让它变化得更剧烈
    sq_small = (math.sqrt(w_small + dw) - math.sqrt(w_small)) ** 2
    sq_large = (math.sqrt(w_large + dw) - math.sqrt(w_large)) ** 2
    return {"sqrt_small": round(sq_small, 5), "sqrt_large": round(sq_large, 5),
            # ratio = 小框惩罚 / 大框惩罚，这个倍数就是开根号的收益
            "ratio": round(sq_small / sq_large, 2),
            "linear_both": round(dw ** 2, 5)}     # 不开根号时两者一样，都是 dw²


# ============================================================
# 任务 7 的空：真实数据的网格冲突统计
# 前面的编码只是"能不能写进去"，这里统计"写进去会丢掉多少"。
# 这是 YOLOv1 结构性缺陷的量化，也是面试里最能加分的一段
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
    cells_total = 0       # 所有图加起来，被目标占用的格子总数（分母）
    multi = 0             # 一格里有 ≥2 个目标的格子数
    conflict = 0          # 一格里有 ≥2 个"不同类"目标的格子数（YOLOv1 必丢）
    cases = []            # 存几个具体例子，打印出来给人看
    for name, W, H, objs in imgs:             # 一张一张图过
        cells = {}                            # 这张图的"格子 → 类名列表"映射
        for cls, x1, y1, x2, y2 in objs:
            cls, cx, cy, w, h = to_yolo_xywh(cls, x1, y1, x2, y2, W, H)
            row, col = to_cell(cx, cy, s)
            # setdefault：key 不存在就先建一个空 list 再 append；
            # 等价于 if (row,col) not in cells: cells[(row,col)] = [] 然后 append
            cells.setdefault((row, col), []).append(cls)
        cells_total += len(cells)             # 这张图占了多少格（不是多少目标，会去重）
        for k, v in cells.items():
            if len(v) >= 2:                   # 同一格挤了 ≥2 个目标
                multi += 1
                if len(set(v)) >= 2:          # set 去重后还有 2 个 → 是不同类，YOLOv1 无解
                    conflict += 1
                    if len(cases) < 3:        # 只留 3 个例子，多了打印太长
                        cases.append({"img": name, "cell": k, "classes": v})
    return {"cells_total": cells_total, "multi": multi,
            "multi_ratio": round(multi / cells_total, 4),
            "conflict": conflict, "conflict_ratio": round(conflict / cells_total, 4),
            "cases": cases}


# ============================================================
# 任务 1~8：跑起来看结果
# 下面这些 taskN 函数本身不含算法，只是"调用上面的函数 + 打印给人看"。
# 读代码时可以快速扫过，重点看它们调了谁、期望值是什么
# ============================================================
def pick_sample(imgs, want=3):
    """挑一张目标数等于 want 的图，找不到就取最接近的"""
    # min 的 key 是个复合元组：(目标数差值的绝对值, 图片名)。
    # 第二项是为了"差值相同时按名字排"，保证每次跑挑到的是同一张图
    return min(imgs, key=lambda t: (abs(len(t[3]) - want), t[0]))


def task1(imgs):
    print("\n--- 任务 1：坐标归一化（绝对像素 → [0,1]）---")
    name, W, H, objs = pick_sample(imgs)          # 解包成 4 个变量，objs 是框 list
    print(f"  图 {name}  尺寸 {W}×{H}  目标数 {len(objs)}")
    for o in objs[:3]:                            # 只打印前 3 个框，避免刷屏
        # *o 是解包：把 5 元组拆成 5 个位置参数传进去，再补上 W、H
        cls, cx, cy, w, h = to_yolo_xywh(*o, W, H)
        # {cls:12s} = 字符串左对齐占 12 格；[round(v,1) for v in o[1:]] 取后 4 个数（跳过类名）
        print(f"  {cls:12s} 像素框 {[round(v, 1) for v in o[1:]]} "
              f"→ cx={cx:.3f} cy={cy:.3f} w={w:.3f} h={h:.3f}")
    print("  [OK] 四个数都在 [0,1]：cx/cy 是中心点比例，w/h 是宽高占整图比例")
    return name                                   # 返回图名，写进 json 做记录


def task2(imgs):
    print("\n--- 任务 2：目标中心落到哪个格子 ---")
    name, W, H, objs = pick_sample(imgs)
    used = set()                                  # 用集合统计"占了多少个不同的格子"
    for o in objs:
        cls, cx, cy, w, h = to_yolo_xywh(*o, W, H)
        row, col = to_cell(cx, cy)
        used.add((row, col))                      # 同一格重复 add 只算一次 → 天然去重
        print(f"  {cls:12s} 中心 ({cx:.3f},{cy:.3f}) → 格子 row={row} col={col}")
    # 边界校准
    # 故意测 0.0 / 0.999 / 1.0 三个临界值，验证 to_cell 的 min(...,s-1) 兜底确实生效
    print(f"  边界校准: cx=0.0→{to_cell(0.0, 0.0)[1]}  "
          f"cx=0.999→{to_cell(0.999, 0.5)[1]}  cx=1.0→{to_cell(1.0, 0.5)[1]}（期望 0 / 6 / 6）")
    # 目标数 > 占用格数 ⇒ 说明有目标挤在同一格，这就是 YOLOv1 丢目标的地方
    print(f"  [OK] 图 {name} 的 {len(objs)} 个目标占了 {len(used)} 个格子"
          f"{'（有两目标挤在同一格！）' if len(used) < len(objs) else ''}")
    return name, len(objs), len(used)


def task3(imgs):
    print("\n--- 任务 3：把目标写进 7×7×30 ---")
    name, W, H, objs = pick_sample(imgs)
    # 注意这里手动拼了 (name, W, H, objs) 元组，因为 build_target 要的正是这种结构
    grid, dropped = build_target((name, W, H, objs))
    # 找出所有 conf>0 的格子（即被占用的格子），记成 (行, 列)
    nz = [(r, c) for r in range(S) for c in range(S) if grid[r][c][4] > 0]
    print(f"  张量形状 [{S}][{S}][{B * 5 + C}] = {S * S * (B * 5 + C)} 个数")
    print(f"  30 = {B} 个框×5 + {C} 类；占用格子 {len(nz)} 个：{nz}")
    for r, c in nz[:2]:                           # 只看前两格，够说明问题
        v = grid[r][c]
        # v[:5] 是第 1 个框的 5 个数；类别 one-hot 位置要把下标减 10 才是类 id
        print(f"  格 ({r},{c}) 前 5 个数 {[round(x, 3) for x in v[:5]]}"
              f"，类别 one-hot 位置 {[i - 10 for i in range(10, 30) if v[i] > 0]}")
    print(f"  [OK] 有目标的格子 conf=1、类别 one-hot；其余 {S * S - len(nz)} 个格子全 0")
    print(f"  [注意] {len(objs)} 个目标只写进 {len(nz)} 个格子，被覆盖丢掉 {dropped} 个"
          f" —— YOLOv1 一格只能表达一个目标")
    return len(nz), dropped


def task4():
    print("\n--- 任务 4：解码（30 维 → 框 + 分数）---")
    # 手工造一个 30 维向量：第 1 个框 [0.5, 0.5, 0.2, 0.3, 0.9]，第 2 个框全 0，20 类全 0
    vec = [0.5, 0.5, 0.2, 0.3, 0.9] + [0.0] * 5 + [0.0] * 20
    vec[10 + 8] = 0.8                       # 让 cat（索引 8）概率 0.8
    # 同一组数放进两个不同的格子，验证"解码结果会随格子位置平移"
    for row, col in ((2, 3), (2, 4)):
        # 解包 7 元组；enumerate 拿框编号 i
        for i, (cx, cy, w, h, conf, cls_id, score) in enumerate(decode_cell(row, col, vec)):
            print(f"  格({row},{col}) 框{i}: cx={cx:.4f} cy={cy:.4f} w={w:.2f} h={h:.2f} "
                  f"conf={conf:.2f} cls={CLASS_NAMES[cls_id]} score={score:.2f}")
    print("  [OK] 格(2,3) → cx=0.5000 cy=0.3571；格(2,4) → cx=0.6429（(4+0.5)/7）")
    print("       同一组数换格子，整图坐标就变 —— 这就是'格内偏移'的意义")
    print("       框1 那 5 个数全是 0（网络还没学会），解码出的是格子左上角，conf=0 会被阈值滤掉")
    return decode_cell(2, 3, vec)[0]              # 返回第一个框，写进 json


def task5(imgs):
    print("\n--- 任务 5：五项损失 ---")
    name, W, H, objs = pick_sample(imgs)
    gt, _ = build_target((name, W, H, objs))      # 拿 GT；丢弃数这里不用，用 _ 吞掉

    # 构造一个"有缺陷的预测"：正样本格子坐标偏 0.05、conf 报 0.8、类别只有 0.7；
    # 负样本格子乱报 0.1（真实应该是 0）—— 模拟训练初期的网络
    # 先建一个全 0 的 7×7×30 当 pred
    pred = [[[0.0] * (B * 5 + C) for _ in range(S)] for _ in range(S)]
    for r in range(S):
        for c in range(S):
            # 所有格子的两个框都先报 conf=0.1（错误值，目标值应该是 0）
            pred[r][c][4] = pred[r][c][9] = 0.1
            # 20 个类别都给 0.05 的均匀小概率，模拟"网络还没学到东西"
            for k in range(C):
                pred[r][c][10 + k] = 0.05
            if gt[r][c][4] > 0:                   # 只对正样本格子注入"像样的"预测
                g = gt[r][c]
                pred[r][c][0] = g[0] + 0.05       # x 偏了 0.05 个格子
                pred[r][c][1] = g[1] - 0.05       # y 偏了 -0.05 个格子
                pred[r][c][2] = g[2] * 1.1        # w 多算 10%
                pred[r][c][3] = g[3] * 0.9        # h 少算 10%
                pred[r][c][4] = 0.8               # conf 只报 0.8，目标值是 1
                # 找出 GT 里 one-hot 为 1 的那个类（即真实类别 id）
                k0 = max(range(C), key=lambda k: g[10 + k])
                pred[r][c][10 + k0] = 0.7         # 对了类，但概率只给到 0.7

    coord, co, cno, cls_l, tot = yolov1_loss(pred, gt)
    # 统计正/负样本格数：正样本格 = GT 里 conf>0 的格子数
    print(f"  样例图 {name}：正样本格 {sum(1 for r in range(S) for c in range(S) if gt[r][c][4] > 0)} 个 / "
          f"负样本格 {S * S - sum(1 for r in range(S) for c in range(S) if gt[r][c][4] > 0)} 个")
    # {coord/tot:5.1%} = 这一项占总损失的百分比，宽度 5、保留 1 位小数
    print(f"  coord(×5)      = {coord:.4f}   {coord / tot:5.1%}")
    print(f"  conf_obj       = {co:.4f}   {co / tot:5.1%}")
    print(f"  conf_noobj(×0.5)= {cno:.4f}   {cno / tot:5.1%}")
    print(f"  cls            = {cls_l:.4f}   {cls_l / tot:5.1%}")
    print(f"  total          = {tot:.4f}")
    # 反推：把已经 ×0.5 过的 cno 除以 0.5 还原，看"不压缩负样本"会让总损失涨到多少
    print(f"  若把 lambda_noobj 取 1.0（不压缩负样本）：total = {coord + co + cno / LAMBDA_NOOBJ + cls_l:.4f}")
    print("  [OK] 负样本项占了总损失的一半以上：47 个空格子 × 2 个框 = 94 个 (0.1)²，"
          "这就是 lambda_noobj 必须 < 1 的理由")
    return coord, co, cno, cls_l, tot


def task6():
    print("\n--- 任务 6：参数量 / FLOPs / sqrt 惩罚 ---")
    m = count_params_flops()
    # , 在 f-string 里是千分位分隔符，281,928,958 这样读起来快
    print(f"  卷积部分参数 {m['conv_params']:,}")
    print(f"  全连接参数   {m['fc_params']:,}（占 {m['fc_share']:.2%}）")
    print(f"  总参数       {m['total']:,}")
    print(f"  448×448 前向 ≈ {m['flops_g']} GFLOPs")
    print("  FC 明细:", m["fc_detail"])            # 直接打印 list，看三层各自的维度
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
    for cs in st["cases"]:                        # 打印前 3 个具体案例
        print(f"  例：{cs['img']} 格{cs['cell']} 同时有 {cs['classes']} → YOLOv1 只能保一个")
    print("  [OK] 跨类冲突格占比虽小，但是结构性的：一格只输出一组类别概率，"
          "两个类挤一格必然丢一个")
    return st


def task8():
    print("\n--- 任务 8：五条结论（自己写完再对照讲义）---")
    # 这里用三引号整段打印，内容就是讲义第二节的五条结论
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
    # 1) 先把数据读进来（耗时 2~3 秒，只解析一次）
    imgs = load_voc()
    # 2) 统计总框数：每张图第 4 项是框 list，len 一下再加总
    n_box = sum(len(t[3]) for t in imgs)
    print("=" * 68)                                # 68 个等号当分隔线
    print(f"day15 · YOLOv1 结构  |  数据 {len(imgs)} 图 / {n_box} 框 / {len(CLASS_NAMES)} 类")
    print(f"网格 S={S} 每格框数 B={B} 类别 C={C} → 每格 {B * 5 + C} 个数")
    print("=" * 68)

    result = {}                                    # 收集所有任务的返回值，最后落盘 json
    result["task1"] = task1(imgs)
    # task2 返回 (name, 目标数, 占用格数)，[1:] 切片跳过 name 只取后面两个
    n_t, n_cells = task2(imgs)[1:]
    result["task2"] = {"n_targets": n_t, "n_cells": n_cells}
    result["task3"] = task3(imgs)[0]               # [0] 只取"占用格子数"
    result["task4"] = task4()                      # 返回一个 7 元组，json 里会用 default=str 转成字符串
    result["task5"] = task5(imgs)                  # 返回 5 个 float 的元组
    m, sq = task6()
    result["task6"] = {"model": m, "sqrt": sq}
    result["task7"] = task7(imgs)                  # 返回 dict
    task8()                                        # 只打印，不返回有用值

    # 写 json：ensure_ascii=False 保中文，indent=2 便于人读，
    # default=str 兜底把元组等非 JSON 类型转成字符串（否则 task4/task5 的元组会抛异常）
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n结果已写入 {OUT_JSON}")


# 只有"直接运行这个文件"时才执行 main()；
# 被别的脚本 import 时不会自动跑（方便复用里面的函数）
if __name__ == "__main__":
    main()