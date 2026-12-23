"""复核 AVIID 光度扰动和实拍通道统计。只读训练图，不加载模型。

运行 python aviid_photometry.py <包含 AVIID1-paired-8.zip 等文件的目录>
依赖 numpy 和 Pillow。所有像素差采用 0 到 255 刻度。
"""
from io import BytesIO
from pathlib import Path
from sys import argv
from zipfile import ZipFile

import numpy as np
from PIL import Image


LEVEL = np.arange(256, dtype=np.float64) / 255
COL = np.arange(256)
WEIGHT = np.clip((COL - 127.5) / 32, -1, 1)
# 列位置和原始像素值分别对应查找表的两个轴
LOCAL = [np.rint(255 * LEVEL[None, :] ** (1 + d * WEIGHT[:, None])).astype(np.uint8)
         for d in (-0.1, 0.1)]
GLOBAL = [np.rint(255 * LEVEL ** g).astype(np.uint8) for g in (0.9, 1.1)]


def quantile(hist, q):
    return int(np.searchsorted(hist.cumsum(), hist.sum() * q))


def normalized(a):
    hist = np.bincount(a.ravel(), minlength=256)
    m = quantile(hist, 0.5) / 255.0
    if not 0 < m < 1:
        raise ValueError("median at endpoint")
    power = (LEVEL ** (np.log(0.5) / np.log(m)))[a]
    stretch = np.empty_like(a, dtype=np.float64)
    for c in range(3):
        plane = a[:, :, c]
        h = np.bincount(plane.ravel(), minlength=256)
        lo, hi = quantile(h, .01), quantile(h, .99)
        if hi <= lo:
            raise ValueError("degenerate channel")
        stretch[:, :, c] = np.clip((np.arange(256) - lo) / (hi - lo), 0, 1)[plane]
    return a / 255.0, stretch, power


def compare(a, b):
    return [255 * np.mean(np.abs(u - v)) for u, v in zip(normalized(a), normalized(b))]


def run(path):
    rows, infrared = [], []
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not (name.startswith("train/") and name.endswith(".png")):
                continue
            with Image.open(BytesIO(z.read(name))) as im:
                assert im.mode == "RGB" and im.width % 2 == 0
                mid = im.width // 2
                x = np.asarray(im.crop((0, 0, mid, im.height)).resize(
                    (256, 256), Image.Resampling.BICUBIC))
                rgb = np.asarray(im)[:, mid:].mean(axis=(0, 1), dtype=np.float64)
            infrared.append(np.r_[rgb.mean(), rgb - rgb.mean()])
            g = compare(*(lut[x] for lut in GLOBAL))
            local = compare(*(lut[COL[None, :, None], x] for lut in LOCAL))
            rows.append(g + local)
    a = np.array(rows)
    corr = np.corrcoef(np.array(infrared).T)[0, 1:]
    print(path.name, len(a), "mean of per-image MAE (raw, stretch, median)", flush=True)
    print("global", a.mean(0)[:3], "local", a.mean(0)[3:], flush=True)
    print("corr with real IR mean (R/G/B residual)", corr, flush=True)


if __name__ == "__main__":
    paths = sorted(Path(argv[1]).glob("AVIID*-paired-8.zip"))
    if not paths:
        raise SystemExit("No AVIID*-paired-8.zip in the specified directory")
    for p in paths:
        run(p)
