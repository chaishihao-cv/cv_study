# 生成 day8 讲义里的四张教学图（可重复执行，不覆盖 pets_sample.png）
# 输出目录：D:\cv_study\notes\
# 跑法：& "D:\Anaconda\anaconda3\python.exe" tools\gen_day8_figures.py
#
# 四张图：
#   1 day8_randomresizedcrop.png  原图 + 5 次随机裁剪（看 scale 的作用）
#   2 day8_transforms_demo.png   翻转 / 亮度 / 对比度 / 饱和度
#   3 day8_val_pipeline.png      直接 Resize 压扁 vs Resize+CenterCrop
#   4 day8_train_samples.png     一个 batch 里的 4 张增强图（需 unnorm）

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

SRC = r"D:\cv_study\data\pets_voc\train\cat\000019.jpg"
DATA_ROOT = r"D:\cv_study\data\pets_voc"
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notes")
os.makedirs(OUT_DIR, exist_ok=True)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=115)
    plt.close(fig)
    print("saved", path)


def fig_rrc():
    im = Image.open(SRC).convert("RGB")
    torch.manual_seed(0)
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for ax in axes.flatten():
        ax.axis("off")

    axes[0][0].imshow(im)
    axes[0][0].set_title(f"original {im.size[0]}x{im.size[1]} (W x H)", fontsize=9)

    for ax in axes.flatten()[1:]:
        i, j, h, w = transforms.RandomResizedCrop.get_params(im, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3))
        crop = im.crop((i, j, i + w, j + h))
        area = (w * h) / (im.size[0] * im.size[1])
        ax.imshow(crop.resize((224, 224), Image.BILINEAR))
        ax.set_title(f"crop {w}x{h} = {area * 100:.0f}% area -> 224x224", fontsize=9)
        print(f"  box=({i},{j},{w},{h}) area={area * 100:.1f}% ratio={w / h:.2f}")

    fig.suptitle("RandomResizedCrop(224, scale=(0.6, 1.0)): 5 random draws, seed=0", fontsize=10)
    save(fig, "day8_randomresizedcrop.png")


def fig_aug():
    im = Image.open(SRC).convert("RGB")
    torch.manual_seed(3)
    panels = [
        ("original", im),
        ("RandomHorizontalFlip", transforms.RandomHorizontalFlip(p=1.0)(im)),
        ("ColorJitter brightness 0.8", transforms.ColorJitter(brightness=0.2)(im)),
        ("ColorJitter brightness 1.2", transforms.ColorJitter(brightness=0.2)(im)),
        ("ColorJitter contrast 0.8", transforms.ColorJitter(contrast=0.2)(im)),
        ("ColorJitter saturation 1.2", transforms.ColorJitter(saturation=0.2)(im)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for ax in axes.flatten():
        ax.axis("off")
    for ax, (name, img) in zip(axes.flatten(), panels):
        ax.imshow(img)
        ax.set_title(name, fontsize=9)
    fig.suptitle("three train-only transforms on the same image", fontsize=10)
    save(fig, "day8_transforms_demo.png")


def fig_val_pipeline():
    im = Image.open(SRC).convert("RGB")
    direct = transforms.Resize((224, 224))(im)
    resized = transforms.Resize(256)(im)
    cropped = transforms.CenterCrop(224)(resized)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(im)
    axes[0].set_title(f"original {im.size[0]}x{im.size[1]} (ratio {im.size[0] / im.size[1]:.2f})", fontsize=9)
    axes[1].imshow(direct)
    axes[1].set_title("Resize((224,224))\nratio forced to 1.00 (squashed)", fontsize=9)
    axes[2].imshow(cropped)
    axes[2].set_title("Resize(256)+CenterCrop(224)\nratio kept, edges cropped", fontsize=9)
    fig.suptitle("val pipeline: direct resize vs resize-then-crop", fontsize=10)
    save(fig, "day8_val_pipeline.png")
    print("  Resize((224,224)) 缩放系数: 宽 %.3f 高 %.3f; Resize(256) 后 %s"
          % (224 / im.size[0], 224 / im.size[1], resized.size))


def unnorm(t):
    return (t * STD + MEAN).clamp(0, 1)


def fig_train_samples():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), transform=train_tf)
    ld = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
    x, y = next(iter(ld))
    x = x.cpu()

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6))
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, range(4)):
        ax.imshow(unnorm(x[i]).permute(1, 2, 0).numpy())
        ax.set_title(ds.classes[y[i]], fontsize=10)
    fig.suptitle("4 augmented training samples after unnorm()", fontsize=10)
    save(fig, "day8_train_samples.png")
    print("  batch 范围 %.3f ~ %.3f" % (x.min().item(), x.max().item()))


if __name__ == "__main__":
    fig_rrc()
    fig_aug()
    fig_val_pipeline()
    fig_train_samples()
