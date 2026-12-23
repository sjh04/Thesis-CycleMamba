"""CPU-only post-hoc analysis of the EXP-005 AVIID-1 sweep.

python analyze_sweep.py sweep_....zip --data AVIID/AVIID1-paired-8.zip
The optional dataset lets us check RGB support. No model or GPU required.
Uses only fixed CSV/JSON members of the report. Neither ZIP is extracted.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

import cyclemamba_sweep as sw


def load_report(path):
    with ZipFile(path) as archive:
        def read(name):
            return list(csv.DictReader(io.StringIO(archive.read(name + ".csv").decode("utf-8"))))
        info = json.loads(archive.read("summary.json"))
        base, sweep = read("baseline"), read("sweep")
    names = [r["image"] for r in base]
    if len(set(names)) != len(names) or not names or len(names) != info["count"]:
        raise ValueError("Missing or duplicate baseline IDs")
    groups = {}
    for r in sweep:
        groups.setdefault((r["case"], float(r["level"])), []).append(r)
    if len(groups) != len(info["cases"]) or set(groups) != {
            (g["case"], g["level"]) for g in info["cases"]}:
        raise ValueError("CSV and JSON conditions differ")

    def checked(rows, stats):
        if [r["image"] for r in rows] != names:
            raise ValueError("Mismatched IDs or row order")
        cols = {k: np.array([float(r[k]) for r in rows]) for k in stats}
        for k, v in cols.items():
            if not np.isfinite(v).all():
                raise ValueError(f"Nonfinite {k}")
            expected = [stats[k][q] for q in ("mean", "median", "p10", "p90", "n_pos")]
            np.testing.assert_allclose([v.mean(), *np.quantile(v, [.5, .1, .9]), (v > 0).sum()],
                                       expected, rtol=0, atol=1e-10, err_msg=k)
        return cols

    b = checked(base, info["baseline"])
    data = {}
    for g in info["cases"]:
        key = g["case"], g["level"]
        r = data[key] = checked(groups[key], g["stats"])
        for side in ("plus", "minus"):
            np.testing.assert_allclose(r[side + "_extra"], r[side + "_ir"] - b["clean_ir_mae"],
                                       rtol=0, atol=1e-10)
        np.testing.assert_allclose(r["extra_ir_mae"], .5*(r["plus_extra"] + r["minus_extra"]),
                                   rtol=0, atol=1e-10)
    return info["metadata"], names, b, data


def outside_bound(g, local):
    # Each outer 96-column strip receives identical pixels in the two
    # conditions after reversing the +/- pairing on the left. The triangle
    # inequality gives a lower bound averaged over two sides and two signs.
    return (abs(local["left_shift"] + g["left_shift"])
            + abs(local["right_shift"] - g["right_shift"])) / 4


def report(meta, names, b, data):
    clean = b["clean_ir_mae"]
    print(f"Images {len(names)}, rows {len(names)*len(data)}, clean {clean.mean():.6f}")
    print("control: raw, corrected, clean corrected, residual, n_clean_worse, n_improved")
    for case, ref in (("global", "gamma"), ("tint", "tint")):
        orig = clean + data["original_"+case, 0]["extra_ir_mae"]
        corrected = clean + data["anchored_"+case, 0]["extra_ir_mae"]
        clean_corr = b["clean_"+ref+"_anchor_ir"]
        print(case, *(f"{v.mean():.6f}" for v in (orig, corrected, clean_corr, corrected-clean_corr)),
              (clean_corr > clean).sum(), (corrected < orig).sum())
    print("level case: extra, %clean, n_mean_worse, n_both_worse, n_minus_gt_plus, n_gt_gray")
    for level in meta["levels"]:
        for key in ("global_gray", "global_rb", "global_iso", "local_gray", "local_iso"):
            r = data[key, level]
            e, p, m = (r[k] for k in ("extra_ir_mae", "plus_extra", "minus_extra"))
            gray = data[key.split("_")[0]+"_gray", level]
            np.testing.assert_allclose(r["input_mae"], gray["input_mae"], atol=2e-5, rtol=0)
            if key.endswith("iso"):
                for k in ("input_luma_mae", "input_mean_mae"):
                    np.testing.assert_allclose(r[k], 0, atol=2e-5, rtol=0)
            print(level, key, f"{e.mean():.6f}", f"{100*e.mean()/clean.mean():.3f}",
                  (e > 0).sum(), ((p > 0) & (m > 0)).sum(), (m > p).sum(),
                  "-" if key.endswith("gray") else (e > gray["extra_ir_mae"]).sum())
        for axis in ("gray", "iso"):
            bound = outside_bound(data["global_"+axis, level], data["local_"+axis, level])
            print(level, axis, f"outside lower bound {bound.mean():.6f}")


def rgb(archive, name):
    with Image.open(io.BytesIO(archive.read(name))) as im:
        if im.width % 2:
            raise ValueError(f"Not a paired image: {name}")
        return im.crop((0, 0, im.width//2, im.height)).convert("RGB")


def crop_stats(im):
    # All 31 x 31 legal windows. Horizontal flipping negates left-minus-right.
    x = np.asarray(im.resize((286, 286), sw.cm.BICUBIC), dtype=np.int32)
    area = np.pad(x[..., 0]-x[..., 2], ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    stripe = area[256:] - area[:-256]

    def rect(a, b):
        return (stripe[:, b:b+31] - stripe[:, a:a+31]) / (256*(b-a))

    full = rect(0, 256)
    diff = rect(0, 96) - rect(160, 256)
    return full.min(), full.max(), np.max(abs(diff))


def support(path, meta, names, data):
    ref = meta["train_reference_01"]
    with ZipFile(path) as archive:
        def files(part):
            return sorted(n for n in archive.namelist() if n.startswith(part+"/") and n.endswith(".png"))
        train = files("train")
        if len(train) != ref["train_n"] or files("test") != ["test/"+n for n in names]:
            raise ValueError("Training count or test manifest differs")
        ranges = np.array([crop_stats(rgb(archive, n)) for n in train])
        lo, hi, limit = ranges[:, 0].min(), ranges[:, 1].max(), ranges[:, 2].max()
        print(f"Training crop R-B [{lo:.5f}, {hi:.5f}], abs(left-right) <= {limit:.5f}")
        levels = meta["levels"]
        measures = {l: [] for l in levels}
        for i, name in enumerate(names):
            im = rgb(archive, "test/"+name).resize((256, 256), sw.cm.BICUBIC)
            x = np.asarray(im, dtype=np.float32)/255
            for l in levels:
                r = data["local_iso", l]
                pair = sw.matched(x, l, "iso", local=True)
                contrast = []
                for u, label in zip(pair, ("plus_rb", "minus_rb")):
                    rb = 255*(u[..., 0]-u[..., 2])
                    if abs(rb.mean(dtype=np.float64)-r[label][i]) > 2e-5:
                        raise ValueError(f"Cannot reproduce {name} at {l}")
                    contrast.append(abs(rb[:, :96].mean(dtype=np.float64)
                                        - rb[:, -96:].mean(dtype=np.float64)))
                corr = [sw.anchor(v, "tint", ref) for v in pair]
                measures[l].append([*contrast, sw.cm.mae(*corr)])
        print("level: global_rb whole in, local_iso whole in, local_iso spatial in (both/either),"
              " local input MAE before/after global R-B correction (no model)")
        for l in levels:
            def inside(key):
                r = data[key, l]
                v = np.stack([r["plus_rb"], r["minus_rb"]])
                return ((v >= lo) & (v <= hi)).all(0).sum()
            a = np.array(measures[l])
            ok = a[:, :2] <= limit
            raw = data["local_iso", l]["input_mae"].mean()
            print(l, inside("global_rb"), inside("local_iso"), ok.all(1).sum(), ok.any(1).sum(),
                  f"{raw:.6f}", f"{a[:, 2].mean():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--data", type=Path, help="AVIID1-paired-8.zip with train/ and test/")
    args = parser.parse_args()
    metadata, images, baseline, conditions = load_report(args.report)
    report(metadata, images, baseline, conditions)
    if args.data:
        support(args.data, metadata, images, conditions)
