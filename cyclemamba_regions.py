"""EXP-006. Change one side of a photo, measure generated IR on the untouched side.
Run beside cyclemamba_sweep.py. Defaults to the EXP-005 AVIID-1 checkpoint and test set.
python cyclemamba_regions.py --self-test
python cyclemamba_regions.py --limit 3
python cyclemamba_regions.py
python cyclemamba_regions.py --data /path/to/visible_only --rgb-only
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

import cyclemamba_probe as cm
import cyclemamba_sweep as sw

# Column intervals ordered from the untouched side toward the edited side.
BANDS = {"far": (0, 32), "middle": (32, 64), "near": (64, 96),
         "unchanged": (0, 96), "edited": (160, 256)}


def versions(x, level, axis, side):
    # Smoothly ramp up on columns 96..159. The first 96 columns have zero shift.
    if x.shape != (256, 256, 3):
        raise ValueError("Expected 256x256 RGB")
    u = np.clip((np.arange(256, dtype=np.float32)-95.5)/64, 0, 1)
    if side == "left":
        u = u[::-1]
    margin = np.minimum(x.min(-1), 1-x.max(-1))
    amp = np.minimum(margin, level/255.) * u[None, :]
    delta = amp[..., None]*sw.VECTORS[axis]
    return x+delta, x-delta


def measure(name, x, ir, predict, levels):
    def g(u):
        return cm.mono(predict(u))

    clean, repeat = g(x), g(x)
    y = None if ir is None else cm.mono(ir)
    for side in ("left", "right"):
        def view(v):
            return v[:, ::-1] if side == "left" else v
        for level in levels:
            for axis in ("gray", "iso"):
                xp, xm = versions(x, level, axis, side)
                for v in (xp, xm):
                    if not np.array_equal(view(v)[:, :96], view(x)[:, :96]):
                        raise ValueError("Input changed inside the control region")
                zp, zm = g(xp), g(xm)
                for band, (a, b) in BANDS.items():
                    def crop(v):
                        return view(v)[:, a:b]
                    p, m, c = map(crop, (zp, zm, clean))
                    row = dict(image=name, edited_side=side, level=level, axis=axis, band=band,
                               input_gap=cm.mae(crop(xp), crop(xm)),
                               repeat=cm.mae(c, crop(repeat)), output_gap=cm.mae(p, m),
                               move=.5*(cm.mae(p, c)+cm.mae(m, c)),
                               centered_gap=cm.mae(p-m, (p-m).mean()))
                    if y is not None:
                        t = crop(y)
                        raw = cm.mae(c, t)
                        pe, me = cm.mae(p, t)-raw, cm.mae(m, t)-raw
                        row.update(clean_mae=raw, plus_extra=pe, minus_extra=me, extra=.5*(pe+me))
                    yield row


def save(dest, meta, rows):
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/"regions.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = ("edited_side", "level", "axis", "band")
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    summaries = []
    for key, group in groups.items():
        if len(group) != meta["count"] or len({r["image"] for r in group}) != meta["count"]:
            raise ValueError("Unbalanced regions")
        summaries.append(dict(zip(keys, key), stats=sw.summarize(group, {"image", *keys})))
    obj = dict(metadata=meta, bands=BANDS, cases=summaries)
    (dest/"summary.json").write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    with ZipFile(dest.with_suffix(".zip"), "x", ZIP_DEFLATED) as z:
        for n in ("regions.csv", "summary.json"):
            z.write(dest/n, n)
    print("Archive:", dest.with_suffix(".zip"), flush=True)


def self_test():
    from tempfile import TemporaryDirectory
    x = np.random.default_rng(6).uniform(.15, .85, (256, 256, 3)).astype(np.float32)
    x[0], x[-1] = 0, 1
    for side in ("left", "right"):
        for level in (1, 10.2):
            gaps = []
            for axis in ("gray", "iso"):
                p, m = versions(x, level, axis, side)
                assert min(p.min(), m.min()) >= -1e-6 and max(p.max(), m.max()) <= 1.000001
                gaps.append(cm.mae(p, m))
                if axis == "iso":
                    assert cm.mae((p-m) @ sw.LUMA, 0) < 2e-5 and cm.mae(cm.mono(p), cm.mono(m)) < 2e-5
            assert abs(gaps[0]-gaps[1]) < 2e-5
    fixed = list(measure("a", x, x, lambda u: u, [1, 10.2]))
    assert len(fixed) == 40
    for r in fixed:
        if r["band"] != "edited":
            assert r["input_gap"] == r["move"] == r["extra"] == 0
        elif r["axis"] == "gray":
            assert r["input_gap"] > 1 and r["extra"] > .5
    # A toy generator reading red across the entire image must affect the far band.
    spread = list(measure("a", x, None, lambda u: np.full_like(u, u[..., 0].mean()), [1]))
    assert all(r["move"] > .25 and "extra" not in r for r in spread)
    with TemporaryDirectory() as tmp:
        save(Path(tmp)/"example", dict(count=1), fixed)
        with ZipFile(Path(tmp)/"example.zip") as z:
            assert z.testzip() is None and len(json.loads(z.read("summary.json"))["cases"]) == 40
    print("CPU synthetic tests passed. No model loaded.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--root", type=Path, default=cm.ROOT)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent)
    for k in ("data", "forward", "reverse", "out"):
        p.add_argument("--"+k, type=Path)
    p.add_argument("--rgb-only", action="store_true", help="Use a folder of single RGB photos; omit IR errors")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--levels", nargs="+", type=float, default=[1., 2., 5., 10.2])
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.rgb_only and args.data is None:
        p.error("Use --data with a separate visible-only directory")
    if args.limit < 0 or len(set(args.levels)) != len(args.levels) or not all(0 < v <= 255 for v in args.levels):
        p.error("Use a nonnegative limit and unique levels in (0,255]")
    args.data = args.data or args.root/"raw/aviid1/test"
    args.forward = args.forward or args.root/"checkpoints"/cm.FORWARD
    args.reverse = args.reverse or args.root/"checkpoints"/cm.REVERSE
    args.out = args.out or args.root/"results/cyclemamba_regions"
    paths = sw.images(args.data)
    print("Available images:", len(paths), flush=True)
    paths = paths[:args.limit or None]
    G, reverse, meta = cm.load_models(args)
    del reverse
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    files = dict(forward=args.forward, reverse=args.reverse, networks=args.repo/"models/networks.py",
                 script=Path(__file__), probe=Path(cm.__file__), sweep=Path(sw.__file__))
    meta.update(utc=stamp, count=len(paths), seed=args.seed, levels=args.levels, rgb_only=args.rgb_only,
                numpy=np.__version__, hashes={k: cm.digest(v) for k, v in files.items()})
    rows = []
    for i, path in enumerate(paths, 1):
        if args.rgb_only:
            with Image.open(path) as im:
                x = np.asarray(im.convert("RGB").resize((256, 256), cm.BICUBIC), dtype=np.float32)/255
            y = None
        else:
            x, y = cm.read_pair(path)
        rows.extend(measure(path.relative_to(args.data).as_posix(), x, y, G, args.levels))
        if i == 1 or i % 10 == 0 or i == len(paths):
            print(f"{i}/{len(paths)} {path.name}", flush=True)
    save(args.out/("regions_"+stamp), meta, rows)


if __name__ == "__main__":
    main()
