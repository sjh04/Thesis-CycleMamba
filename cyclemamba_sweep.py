#!/usr/bin/env python3
"""EXP-005. Paired photometric sensitivity sweep, inference only.
Run next to cyclemamba_probe.py in the EXP-003 checkout. No training.
  python cyclemamba_sweep.py --self-test
  python cyclemamba_sweep.py --limit 3
  python cyclemamba_sweep.py
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import cyclemamba_probe as cm

# RGB code values in [0,1]. Y' is a numerical control, not calibrated radiance.
LUMA = np.array([.299, .587, .114], dtype=np.float32)
# Cross product of the all-ones vector and Y' weights, L1-normalized to 2.
VECTORS = {
    "gray": np.full(3, 2 / 3, dtype=np.float32),
    "rb": np.array([1, 0, -1], dtype=np.float32),
    "iso": np.array([473, -185, -288], dtype=np.float32) / 473,
}


def matched(x, level, axis, local=False):
    # Same safe distance to a channel endpoint for all directions. This
    # matches input L1 exactly (up to float error) within each spatial mask.
    mask = np.minimum(x.min(-1), 1-x.max(-1))
    mask = np.minimum(mask, level / 255.)
    if local:
        w = x.shape[1]
        ramp = (np.arange(w, dtype=np.float32) - (w-1)/2) / (w/8)
        mask = mask * np.clip(ramp, -1, 1)[None, :]
    shift = mask[..., None] * VECTORS[axis]
    return x + shift, x - shift


def midpoint(x):
    k = (x.size-1)//2
    return float(np.partition(x.ravel(), k)[k])


def cast(x):
    return float((x[..., 0] - x[..., 2]).mean(dtype=np.float64))


def anchor(x, key, ref):
    if key == "tint":
        return np.clip(x - .5*(cast(x)-ref["rb"])*VECTORS["rb"], 0, 1)
    m = midpoint(x)
    if m <= 0 or m >= 1:
        raise ValueError("Gamma calibration requires a median strictly between 0 and 1")
    return x ** float(np.log(ref["mid"])/np.log(m))


def train_ref(paths):
    # Compute dataset-specific references before reading any test pixels.
    mids, colors = [], []
    for path in paths:
        x, _ = cm.read_pair(path)
        mids.append(midpoint(x))
        colors.append(cast(x))
    ref = dict(mid=float(np.median(mids)), rb=float(np.median(colors)), train_n=len(mids))
    if not 0 < ref["mid"] < 1:
        raise ValueError("Check the RGB half of the training pairs")
    return ref


def cases(x, levels, ref):
    for level in levels:
        for axis, local in (("gray",False), ("rb",False), ("iso",False),
                            ("gray",True), ("iso",True)):
            name = ("local_" if local else "global_") + axis
            yield name, level, *matched(x, level, axis, local)
    for case in ("global", "tint"):
        xp, xm = cm.versions(x, case)
        yield "original_" + case, 0, xp, xm
        yield "anchored_" + case, 0, anchor(xp,case,ref), anchor(xm,case,ref)


def get_metrics(xp, xm, zp, zm, y, clean_mae):
    d = zp - zm
    err_p, err_m = cm.mae(zp, y), cm.mae(zm, y)
    w = d.shape[1]
    side = 3*w//8
    dy = ((xp-xm) * LUMA).sum(axis=-1)
    return dict(input_mae=cm.mae(xp,xm), input_luma_mae=cm.mae(dy,0),
                input_mean_mae=cm.mae(cm.mono(xp),cm.mono(xm)),
                plus_rb=255*cast(xp), minus_rb=255*cast(xm),
                plus_ir=err_p, minus_ir=err_m,
                plus_extra=err_p-clean_mae, minus_extra=err_m-clean_mae,
                extra_ir_mae=.5*(err_p+err_m)-clean_mae,
                gray_mae=cm.mae(zp,zm), signed_shift=float(255*d.mean()),
                centered_mae=cm.mae(d,d.mean()), mean_abs_shift=abs(float(255*d.mean())),
                left_shift=float(255*d[:,:side].mean()), right_shift=float(255*d[:,-side:].mean()))


def measure(name, x, ir, G, levels, ref):
    y = cm.mono(ir)
    def pred(a):
        return cm.mono(G(a))
    z = pred(x)
    clean = cm.mae(z, y)
    base = dict(image=name, clean_ir_mae=clean, repeat_mae=cm.mae(z,pred(x)),
                clean_gamma_anchor_ir=cm.mae(pred(anchor(x,"global",ref)),y),
                clean_tint_anchor_ir=cm.mae(pred(anchor(x,"tint",ref)),y))
    results = []
    for tag,level,xp,xm in cases(x, levels, ref):
        row = get_metrics(xp, xm, pred(xp), pred(xm), y, clean)
        results.append(dict(image=name, case=tag, level=level, **row))
    return base, results


def summarize(rows, skip):
    out = {}
    for key in rows[0]:
        if key in skip:
            continue
        a = np.asarray([r[key] for r in rows], dtype=float)
        if not np.isfinite(a).all():
            raise ValueError(f"Bad value in {key}")
        out[key] = dict(mean=float(a.mean()), median=float(np.median(a)),
                        p10=float(np.quantile(a,.1)), p90=float(np.quantile(a,.9)),
                        n_pos=int((a > 0).sum()))
    return out


def report(dest, meta, base, rows):
    dest.mkdir(parents=True, exist_ok=False)
    for name, table in (("baseline",base), ("sweep",rows)):
        with (dest / (name+".csv")).open("w",encoding="utf-8",newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    by_case = {}
    for row in rows:
        by_case.setdefault((row["case"],row["level"]),[]).append(row)
    data = dict(metadata=meta, count=len(base), baseline=summarize(base,{"image"}), cases=[])
    lines = ["# EXP-005", "", f"Test pairs = {len(base)}. MAE units = 0-255. Level 0 labels fixed controls.",
             "", "## Unperturbed inputs", ""]
    lines += [f"- {k} = {v['mean']:.6g}" for k,v in data["baseline"].items()]
    lines += ["","## Per-case means","",
              "| Case | Level | RGB diff | Y' diff | Output diff | Centered diff | + IR error | - IR error | Extra IR error | N extra > 0 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for (tag,level),group in by_case.items():
        if len(group) != len(base):
            raise ValueError("Unbalanced groups")
        metrics = summarize(group, {"image","case","level"})
        data["cases"].append(dict(case=tag, level=level, stats=metrics))
        numbers = [metrics[k]["mean"] for k in ("input_mae","input_luma_mae","gray_mae",
                   "centered_mae","plus_ir","minus_ir","extra_ir_mae")]
        lines.append(f"| {tag} | {level:g} | " + " | ".join(f"{v:.6g}" for v in numbers)
                     + f" | {metrics['extra_ir_mae']['n_pos']} |")
    (dest/"summary.json").write_text(json.dumps(data,indent=2,allow_nan=False), encoding="utf-8")
    (dest/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    archive = dest.parent / (dest.name+".zip")
    with ZipFile(archive,"x",compression=ZIP_DEFLATED) as z:
        for path in sorted(dest.iterdir()):
            z.write(path,arcname=path.name)
    print("Archive:", archive, flush=True)
    return archive


def self_test():
    rng = np.random.default_rng(123)
    x = rng.uniform(0,1,(64,64,3)).astype(np.float32)
    x[0]=0
    x[-1]=1
    for level in (.25,1.,10.2):
        for local in [False,True]:
            changes = []
            for axis in VECTORS:
                xp,xm = matched(x,level,axis,local)
                assert min(xp.min(),xm.min()) >= -1e-6 and max(xp.max(),xm.max()) <= 1.000001
                changes.append(cm.mae(xp,xm))
                if axis=="iso":
                    assert cm.mae(cm.mono(xp),cm.mono(xm)) < 2e-5
                    assert cm.mae((xp-xm)@LUMA,0) < 2e-5
            assert np.ptp(changes) < 2e-5
    target = dict(rb=cast(x),mid=midpoint(x))
    assert cm.mae(x,anchor(x,"tint",target)) < .00001
    assert cm.mae(x,anchor(x,"global",target)) < .00001
    raw, rows = measure("control",x,cm.gray3(x),cm.gray3,[1.,10.2],target)
    assert len(rows)==14
    for row in rows:
        if row["case"].endswith("iso"):
            assert row["gray_mae"] < .00002
    with TemporaryDirectory() as tmp:
        path = report(Path(tmp)/"controls", {"mode":"synthetic"}, [raw], rows)
        with ZipFile(path) as z:
            assert z.testzip() is None
            assert len(json.loads(z.read("summary.json"))["cases"])==14
    print("Self-test passed. Synthetic controls only. Temporary archive removed.")


def images(folder):
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")
                   and p.suffix.lower() in {".png",".bmp",".jpg",".jpeg",".tif",".tiff"})
    if not paths:
        raise FileNotFoundError(f"No paired images found in {folder}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--root",type=Path,default=cm.ROOT)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parent)
    for key in ("train","data","out","forward","reverse"):
        parser.add_argument("--"+key,type=Path)
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--seed",type=int,default=20261223)
    parser.add_argument("--limit",type=int,default=0,help="0 = all test images")
    parser.add_argument("--levels",type=float,nargs="+",default=[.25,.5,1.,2.,5.,10.2])
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.limit < 0 or len(set(args.levels))!=len(args.levels) or not all(0<d<=255 for d in args.levels):
        parser.error("Use nonnegative limit and unique levels in (0,255].")
    args.train = args.train or args.root/"raw/aviid1/train"
    args.data = args.data or args.root/"raw/aviid1/test"
    args.forward = args.forward or args.root/"checkpoints"/cm.FORWARD
    args.reverse = args.reverse or args.root/"checkpoints"/cm.REVERSE
    args.out = args.out or args.root/"results/cyclemamba_sweep"
    train, test = images(args.train), images(args.data)
    if set(p.resolve() for p in train).intersection(p.resolve() for p in test):
        parser.error("Train and test must be disjoint")
    print("Available train/test pairs:",len(train),len(test),flush=True)
    if args.limit:
        test = test[:args.limit]
    # Reuse the verified EXP-004 loader for strict checkpoint compatibility.
    # No reverse inference is needed here.
    G, reverse, meta = cm.load_models(args)
    del reverse
    print("Computing RGB calibration on the training set",flush=True)
    ref = train_ref(train)
    print("Training midpoint, R-B reference (0-255):",255*ref["mid"],255*ref["rb"],flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    meta.update(utc=stamp, mode="forward inference", seed=args.seed, levels=args.levels,
                numpy=np.__version__, train_reference_01=ref,
                hashes={k:cm.digest(p) for k,p in dict(forward=args.forward,reverse=args.reverse,
                        networks=args.repo/"models/networks.py",probe=Path(cm.__file__),
                        script=Path(__file__)).items()})
    base, rows = [], []
    for i,path in enumerate(test,1):
        name = path.relative_to(args.data).as_posix()
        x,y = cm.read_pair(path)
        one, sweep = measure(name,x,y,G,args.levels,ref)
        base.append(one)
        rows.extend(sweep)
        if i==1 or i%10==0 or i==len(test):
            print(f"{i}/{len(test)} {name}",flush=True)
    report(args.out / ("sweep_"+stamp),meta,base,rows)


if __name__ == "__main__":
    main()
