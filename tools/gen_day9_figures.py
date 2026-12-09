# -*- coding: utf-8 -*-
"""day9 教学图：VOC 的 bbox 长什么样（含多目标、小目标）
用法：& D:\\Anaconda\\anaconda3\\python.exe D:\\cv_study\\tools\\gen_day9_figures.py
"""
import os, glob, xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

VOC = r"D:\YOLO\VOC"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notes")
CLASS_TO_IDX = {"cat": 0, "dog": 1}
NAME = {0: "cat", 1: "dog"}


def parse_ann(xml_path):
    root = ET.parse(xml_path).getroot()
    fname = root.find("filename").text
    size = root.find("size")
    W = int(size.find("width").text)
    H = int(size.find("height").text)
    boxes, labels = [], []
    for o in root.findall("object"):
        nm = o.find("name").text.strip().lower()
        if nm not in CLASS_TO_IDX:
            continue
        b = o.find("bndbox")
        x1 = max(0, int(float(b.find("xmin").text)))
        y1 = max(0, int(float(b.find("ymin").text)))
        x2 = min(W, int(float(b.find("xmax").text)))
        y2 = min(H, int(float(b.find("ymax").text)))
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASS_TO_IDX[nm])
    return fname, (W, H), boxes, labels


def main():
    anns = sorted(glob.glob(os.path.join(VOC, "Annotations", "*.xml")))
    multi = small = single = None
    for a in anns:
        fname, (W, H), boxes, labels = parse_ann(a)
        if not boxes:
            continue
        if len(boxes) >= 2 and multi is None:
            multi = (a, fname, W, H, boxes, labels)
        if len(boxes) == 1:
            x1, y1, x2, y2 = boxes[0]
            area = (x2 - x1) * (y2 - y1) / (W * H)
            if area < 0.06 and small is None:
                small = (a, fname, W, H, boxes, labels)
            elif single is None:
                single = (a, fname, W, H, boxes, labels)
    picks = [multi, single, small]
    tags = ["2 boxes", "1 box", "1 tiny box"]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
    for ax, item, tag in zip(axes, picks, tags):
        if item is None:
            ax.axis("off")
            continue
        _, fname, W, H, boxes, labels = item
        img = Image.open(os.path.join(VOC, "JPEGImages", fname)).convert("RGB")
        ax.imshow(img)
        for b, l in zip(boxes, labels):
            x1, y1, x2, y2 = b
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                           edgecolor="red", lw=2))
            ax.text(x1 + 2, max(y1 - 4, 12), NAME[l], color="white", fontsize=9,
                    bbox=dict(facecolor="red", alpha=0.75, pad=1.5))
            area = (x2 - x1) * (y2 - y1) / (W * H)
            ax.text(x1 + 2, y2 - 6, f"area {area:.1%}", color="yellow", fontsize=8)
        ax.set_title(f"{tag}   {W}x{H}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    path = os.path.join(OUT, "day9_voc_bbox.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("saved", path)

    for item, tag in zip(picks, tags):
        if item:
            _, fname, W, H, boxes, labels = item
            print(f"  {tag}: {fname} {W}x{H} boxes={boxes} labels={labels}")


if __name__ == "__main__":
    main()
