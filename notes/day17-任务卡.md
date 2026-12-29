# day17 任务卡 · YOLOv8 数据准备

> 剧本第 102 行：「day17 | YOLOv8 数据准备 | `day17_yolov8_dataset_prep.py` | 能把自己的数据转成 YOLO 格式」
> 数据：`D:\YOLO\VOC` 5011 图 / 15,662 框 / 20 类　｜　纯 Python，不需要 GPU、不需要 ultralytics
> 时间盒：**110 分钟**（读讲义 50 + 填 8 个空 50 + 结论 10）
> 运行：`python -X utf8 day17_yolov8_dataset_prep.py`
> 骨架没填的空会自动 `[跳过]`，可以**填一个跑一次**
> 注意：**空8 会真删真建 `D:\YOLO\yolo_dataset`**（幂等），填完空8 之前不会动你的磁盘

---

## 一、8 个空一览

| 空 | 在哪 | 要写什么 | 难度 |
|---|---|---|---|
| 空1 | `parse_voc_xml` | 解析单份 xml → (W, H, 框列表) | ★★ |
| 空2 | `to_yolo_line` | 像素框 → "cls cx cy w h" 一行 | ★★★ |
| 空3 | `build_label_lines` | 一张图 → 多行 txt（含空标注） | ★ |
| 空4 | `stratified_split` | 按主类分层切 8:2 | ★★★★ |
| 空5 | `write_data_yaml` | 生成 data.yaml | ★ |
| 空6 | `dataset_stats` | 类别不平衡 / 尺寸 / 每图框数 | ★★★ |
| 空7 | `validate_dataset` | 6 项校验（今天的重点） | ★★★★ |
| 空8 | `convert_dataset` | 主流程：写 txt + 硬链接图 + yaml | ★★★ |

---

## 二、逐个空的填法与期望值

### 空1 · 解析 xml

```text
要写：
  root = ET.parse(xml_path).getroot()
  W = int(root.find("size").find("width").text)；H 同理
  for o in root.findall("object"):
      c  = o.find("name").text.lower().strip()
      b  = o.find("bndbox")
      x1 = float(b.find("xmin").text)；y1/x2/y2 同理
      只保留 c in NAME2ID 的
      丢掉 x2<=x1 或 y2<=y1 的
期望：parse_voc_xml("...000005.xml") → (500, 375, 5 个 chair)
判定：W=500 H=375 框数=5；坐标是 263.0 / 211.0 这种像素值
坑：忘了 float() → TypeError；忘了 .lower().strip() → "Chair " 映射不到 id 被静默丢弃
```

### 空2 · 像素框 → 一行

```text
要写：
  cx = (x1 + x2) / 2.0 / W
  cy = (y1 + y2) / 2.0 / H
  w  = (x2 - x1) / W          ← 不除 2！
  h  = (y2 - y1) / H
  四个值钳到 [0, 1]
  return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
期望：to_yolo_line(8, (263,211,324,339), 500, 375) = "8 0.587000 0.733333 0.122000 0.341333"
判定：4 个数全对。如果 w 是 0.061000，说明你多除了一个 2
坑1：w 除 2 → 框小一圈，训练框永远不贴边
坑2：忘了钳制 → cx=1.02 写进 txt，Ultralytics 静默丢框
```

### 空3 · 一张图 → 多行

```text
要写：
  for cls_name, x1, y1, x2, y2 in objs:
      lines.append(to_yolo_line(NAME2ID[cls_name], (x1,y1,x2,y2), W, H) + "\n")
  return lines
期望：000005 → 5 行，全部 class id = 8
判定：行数 = 框数（不是图片数）
坑：空标注要返回 []（空 list），调用方会写一个 0 字节 txt —— 千万别返回 None
```

### 空4 · 分层划分（最容易卡）

```text
要写：
  random.seed(seed)                       ← 循环外面调一次
  by_cls = defaultdict(list)
  for rec in recs:
      ys = [o[0] for o in rec[3]]
      空 → by_cls["__empty__"]
      非空 → main = Counter(ys).most_common(1)[0][0]；by_cls[main].append(rec)
  train, val = [], []
  for cls, lst in by_cls.items():
      random.shuffle(lst)
      k = int(len(lst) * ratio)
      train += lst[:k]; val += lst[k:]
  return train, val
期望：train 4001 / val 1010（79.84%）
      最大类别占比偏差 0.0102（纯随机是 0.0343）
判定：两个数都对；val 里 <100 框的类有 12 个
坑1：random.seed 写进循环 → 每组同序列，分层退化
坑2：忘了给空标注图分组 → 它们会挤到某个类里，那一类的 val 比例被污染
```

### 空5 · data.yaml

```text
要写：
  p = out_dir.replace("\\", "/")          ← 反斜杠必须转正斜杠
  lines = [f"path: {p}", "train: images/train", "val: images/val",
           "", f"nc: {len(names)}", "names:"]
  for i, n in enumerate(names): lines.append(f"  {i}: {n}")
  写文件，return 内容
期望：nc: 20，names 20 行，path: D:/YOLO/yolo_dataset
判定：把生成的 yaml 用文本编辑器打开看，path 是正斜杠
坑：写成 names: [a, b, c] 列表形式 → 漏一个逗号整行错位，模型把狗当猫训练
```

### 空6 · 统计

```text
要写：
  cls_cnt = Counter()；nbox = []；small=mid=large=0；long_ar=0
  for name, W, H, objs in recs:
      nbox.append(len(objs))
      for c, x1,y1,x2,y2 in objs:
          cls_cnt[c] += 1
          w = x2-x1; h = y2-y1; a = w*h        ← 用像素面积，不是归一化
          a < 1024 → small；a < 9216 → mid；else large
          max(w/h, h/w) > 5 → long_ar
  nbox.sort()
  imbalance = 最多类框数 / 最少类框数
期望：person 5447 / bus 272 → 20.03 倍
      每图 min 1 / 中位 2 / max 42 / 均值 3.126 / 只有1框的图 1865
      small 11.20% / mid 34.50% / large 54.30%；长宽比>5 173 个 1.10%
判定：五个数字全对
坑：用归一化面积算 small → 结果取决于图片分辨率，没有物理意义
```

### 空7 · 校验（今天的重点）

```text
要写：
  for split in ("train", "val"):
      imgs = {splitext(f)[0] for f in listdir(images/split)}
      txts = {splitext(f)[0] for f in listdir(labels/split)}
      n_img += len(imgs)；n_txt += len(txts)
      img_without_txt += sorted(imgs - txts)
      txt_without_img += sorted(txts - imgs)
      for stem in txts:
          rows = [l for l in open(txt) if l.strip()]
          if not rows: empty_txt += 1; continue
          for l in rows:
              parts = l.split()
              len(parts) != 5 → bad_format
              int(parts[0]) 越界 [0,nc) → bad_cls
              任一 float <0 或 >1 → bad_range
              w<=0 或 h<=0 → bad_degenerate
期望（坏样本）：图 6 / txt 7 / 空 txt 1 / 格式错 1 / 类别错 1 / 越界 1 / 退化 1
              缺 txt 的图 0 / 多余 txt 1
期望（正常数据集）：配对 5011/5011，其余全 0
判定：坏样本那 5 类必须全是 1（说明校验器有效）
坑：配对时忘了 splitext → "000005.jpg" 和 "000005.txt" 永远不等
```

### 空8 · 主流程

```text
要写：
  rmtree(out_dir)                          ← 幂等：清空旧结果
  for split in ("train","val"):
      makedirs(images/split)；makedirs(labels/split)
  for split, subset in (("train",train), ("val",val)):
      for rec in subset:
          写 labels/split/name.txt（writelines(build_label_lines(rec))）
          挂图：try os.link(src,dst); continue
                except OSError: pass
                shutil.copy2(src,dst)      ← 兜底
  write_data_yaml(out_dir/data.yaml, out_dir)
  return {...}
期望：images/train 4001 / labels/train 4001；images/val 1010 / labels/val 1010
      硬链接成功 5011、失败 0、耗时 ~16 秒
判定：四个目录的文件数两两相等；data.yaml 存在
坑1：os.link 跨盘抛 OSError(WinError 17) → 必须 try/except
坑2：labels 目录没 makedirs → open() 直接 FileNotFoundError
坑3：重跑不清空 → 改划分比例后旧 val 图还在，mAP 不可信
```

---

## 三、实测数字存档（自己跑出来应该一样）

| 项 | 数值 |
|---|---|
| xml 数 / 框数 | 5,011 / 15,662 |
| 源数据异常 | 全 0（缺 size / 退化框 / 空标注 / 未知类 / 越界） |
| 类别不平衡 | person 5447 vs bus 272 → **20.03 倍** |
| 每图框数 | min 1 / 中位 2 / max 42 / 均值 3.126 |
| 只有 1 个框的图 | 1,865（37.2%） |
| small <32² | 1,754（**11.20%**） |
| mid 32²~96² | 5,404（34.50%） |
| large >96² | 8,504（54.30%） |
| 长宽比 >5 | **173（1.10%）** |
| 长宽比分布 | 1~2: 68.51% / 2~3: 21.52% / 3~5: 8.86% / >5: 1.10% |
| 归一化值范围 | [0.008, 0.998] |
| train / val | **4,001 / 1,010**（79.84% / 20.16%） |
| train 框 / val 框 | 12,452 / 3,210 |
| 分层最大占比偏差 | **0.0102** |
| 纯随机最大占比偏差 | 0.0343 |
| val 里 <100 框的类 | **12 个**（bus 52 ... motorbike 91） |
| txt 文件数 / 总行数 | 5,011 / 15,662 |
| txt 总大小 | **605.5 KB**（xml 是 5.65 MB，小 9.5 倍） |
| 样例一行 | `8 0.587000 0.733333 0.122000 0.341333` |
| 硬链接成功 / 失败 | 5,011 / 0 |
| 转换耗时 | **16.1 秒**（复制需 39.3 秒 + 420.9 MB） |
| 全脚本耗时 | **20.15 秒**（首次） |

---

## 四、三个自检问题（做完必答）

1. `w = (x2-x1)/W` 为什么不像 `cx` 那样除以 2？如果把 w 也除 2，训练时会表现成什么样？
2. 一张图 0 个目标，为什么必须建一个 0 字节的 txt？不建会怎样？
3. 分层划分把"val 与 train 的类别占比最大偏差"从 0.0343 压到 0.0102，具体是靠什么机制做到的？（不许说"分层更合理"这种空话）

---

## 五、收工清单

- [ ] 8 个空全填，`[OK]` 全部出现
- [ ] `D:\YOLO\yolo_dataset` 生成成功，四个目录文件数两两相等
- [ ] 能背出 5 个字段含义，说清 w 不除 2 的理由
- [ ] 能解释空 txt 的必要性（负样本 vs 漏标）
- [ ] 能说出 6 项校验里哪几项是"静默失败"
- [ ] 能回答"20 倍不平衡怎么处理"
- [ ] 三个自检问题能答
- [ ] 把结果整理进 `notes/day17.md`，同步课件目录，git 提交

---

## 六、卡住了看哪里

| 症状 | 去讲义第几节 |
|---|---|
| 不知道 YOLO 格式长什么样 | 3.1 / 3.3 |
| 不知道归一化为什么 | 3.2 |
| 不知道 6 位小数为什么 | 3.4 |
| w 算出来偏小一半 | 3.3 + 坑表第 1 条 |
| 为什么空标注要建 txt | 4.3 |
| 分层到底怎么分 | 4.4 |
| data.yaml 写什么 | 4.5 |
| 统计这些数字有什么用 | 4.6 |
| 校验怎么验 | 4.7 |
| 硬链接报错 | 4.8 + 坑表第 7 条 |
| 训练时 mAP 莫名低 | 4.7（先跑校验，别先改模型） |
