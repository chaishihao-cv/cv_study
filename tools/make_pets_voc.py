# 从本机 PASCAL VOC 抽猫狗二分类数据集（day8 用）
# 来源：D:\YOLO\VOC（5011 张图 + xml 标注）
# 输出：D:\cv_study\data\pets_voc\{train,val}\{cat,dog}
# 跑法：& "D:\Anaconda\anaconda3\python.exe" tools\make_pets_voc.py
#
# 规则：
#   1. xml 里含 cat 且不含 dog → 标签 cat；含 dog 且不含 cat → 标签 dog
#   2. 猫狗同框（10 张）直接剔除：二分类标签二选一没有意义
#   3. 8:2 随机切分，seed 固定 42，保证每次跑结果一致

import os
import random
import re
import shutil

VOC = r"D:\YOLO\VOC"
OUT = r"D:\cv_study\data\pets_voc"

ANN_DIR = os.path.join(VOC, "Annotations")
IMG_DIR = os.path.join(VOC, "JPEGImages")
PATTERN = re.compile(r"<name>(cat|dog)</name>")


def main():
    items, skipped = [], 0
    for f in sorted(os.listdir(ANN_DIR)):
        if not f.endswith(".xml"):
            continue
        with open(os.path.join(ANN_DIR, f), encoding="utf-8", errors="ignore") as fp:
            names = set(PATTERN.findall(fp.read()))
        if "cat" in names and "dog" in names:
            skipped += 1
            continue
        cls = "cat" if "cat" in names else ("dog" if "dog" in names else None)
        if cls is None:
            continue
        stem = f[:-4]
        src = os.path.join(IMG_DIR, stem + ".jpg")
        if os.path.exists(src):
            items.append((cls, src, stem))

    print(f"可用 {len(items)} 张，剔除猫狗同框 {skipped} 张")
    print("cat", sum(c == "cat" for c, _, _ in items), "dog", sum(c == "dog" for c, _, _ in items))

    for split in ("train", "val"):
        for cls in ("cat", "dog"):
            os.makedirs(os.path.join(OUT, split, cls), exist_ok=True)

    random.seed(42)
    for cls, src, stem in items:
        split = "val" if random.random() < 0.2 else "train"
        dst = os.path.join(OUT, split, cls, stem + ".jpg")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)

    for split in ("train", "val"):
        for cls in ("cat", "dog"):
            print(split, cls, len(os.listdir(os.path.join(OUT, split, cls))))


if __name__ == "__main__":
    main()
