#!/usr/bin/env python3
"""CycleMamba EXP-003. Inference only. Run from the repository root.
python cyclemamba_probe.py --self-test
python cyclemamba_probe.py --limit 3
python cyclemamba_probe.py
Input: paired RGB | TIR images. All diagnostics use floating-point model outputs.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/root/gpufree-data/cyclemamba-data")
FORWARD = "aviid1_vis2ir_cyclefix_full_bs8/latest_net_G_A.pth"
REVERSE = "aviid1_ir2vis_full_bs8/latest_net_G.pth"
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC
SIZE = 256


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def load_models(args):
    # Exact EXP-003 architecture. No option-file writes, discriminator or optimizer.
    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Use the server's cyclemamba environment with CUDA and its scan extensions.")
    torch.cuda.set_device(args.gpu)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    from models.networks import define_G

    def load(path):
        print("Loading", path, flush=True)
        net = define_G(3, 3, 64, "unet_256", norm="batch", use_dropout=True,
                       init_type="normal", init_gain=0.02, gpu_ids=[args.gpu])
        if isinstance(net, torch.nn.DataParallel):
            net = net.module
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        for key in ("state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
        if all(k.startswith("module.") for k in state):
            state = {k[7:]: v for k, v in state.items()}
        net.load_state_dict(state, strict=True)
        net.eval().requires_grad_(False)

        @torch.no_grad()
        def predict(im):
            t = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1), dtype=np.float32))
            t = t.unsqueeze(0).cuda(args.gpu) * 2.0 - 1.0
            out = net(t)
            if out.shape != t.shape or not torch.isfinite(out).all().item():
                raise RuntimeError("Unexpected shape or non-finite generator output")
            a = (out[0].permute(1, 2, 0).float().cpu().numpy() + 1.0) / 2.0
            if a.min() < -1e-5 or a.max() > 1 + 1e-5:
                raise ValueError("Expected Tanh output in [-1,1]")
            return a
        return predict

    meta = dict(torch=str(torch.__version__), cuda=str(torch.version.cuda),
                gpu_name=torch.cuda.get_device_name(args.gpu))
    return load(args.forward), load(args.reverse), meta


def read_pair(path):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if w % 2:
            raise ValueError(f"Odd width for paired image: {path}")
        return tuple(np.asarray(im.crop((i, 0, i + w//2, h)).resize((SIZE, SIZE), BICUBIC),
                                dtype=np.float32) / 255 for i in (0, w//2))


def mono(z):
    return z.mean(axis=-1, keepdims=True)


def gray3(z):
    return np.repeat(mono(z), 3, axis=-1)


def mae(x, y):
    return float(255 * np.mean(np.abs(x - y), dtype=np.float64))


def median_norm(x):
    # One lower median of the pooled RGB values; a global Gamma control.
    k = (x.size - 1) // 2
    mid = float(np.partition(x.ravel(), k)[k])
    if not 0.0 < mid < 1.0:
        raise ValueError("Degenerate image median; exclude blank/corrupt images before testing.")
    return x ** (np.log(.5) / np.log(mid))


def versions(x, kind):
    # Bright member first. Local version changes sign across a smooth ramp.
    if kind == "tint":
        a = np.minimum(np.minimum(x[..., 0], 1-x[..., 0]),
                       np.minimum(x[..., 2], 1-x[..., 2]))
        shift = np.minimum(a, .04)[..., None] * np.array([1., 0., -1.], np.float32)
        return x + shift, x - shift
    w = x.shape[1]
    ramp = np.clip((np.arange(w, dtype=np.float64)-(w-1)/2)/(w/8), -1, 1)
    d = .1 if kind == "global" else .1 * ramp[None, :, None]
    # Quantize only the perturbed RGB inputs, as in the AVIID pilot.
    levels = np.rint(255 * x).astype(np.float64) / 255
    return tuple((np.rint(255 * levels ** exp) / 255).astype(np.float32)
                 for exp in (1 - d, 1 + d))


def shuffled(r1, r2, mean, rng):
    # Shuffle paired residuals together inside 32 similar-gray bins.
    # Retains channel-wise means and the paired residual difference distribution
    # before the common range correction. Global offsets may survive this control.
    bins = np.clip((mean.ravel()*32).astype(int), 0, 31)
    idx = np.arange(bins.size)
    for b in np.unique(bins):
        ids = np.flatnonzero(bins == b)
        idx[ids] = rng.permutation(ids)
    return tuple(r.reshape(-1, 3)[idx].reshape(r.shape) for r in (r1, r2))


def crossover(xp, xm, zp, zm, F, rng):
    # i indexes the mean, j the zero-sum residual. Protect the mean of
    # swapped inputs: shrink all residuals by the same per-pixel factor.
    mp, mm = mono(zp), mono(zm)
    rp, rm = zp - mp, zm - mm
    up, um = shuffled(rp, rm, (mp+mm)/2, rng)
    all_r = np.stack((rp, rm, up, um))
    lo = np.maximum(1e-12, -all_r.min(axis=(0, 3))[..., None])
    hi = np.maximum(1e-12, all_r.max(axis=(0, 3))[..., None])
    factor = np.minimum(1., np.minimum(np.minimum(mp, mm)/lo,
                                      (1. - np.maximum(mp, mm))/hi))
    factor = np.maximum(factor, 0.)
    dx = xp.astype(np.float64) - xm
    denom = np.sum(dx * dx)
    if denom < 1.e-10:
        raise ValueError("Perturbation has no effect on the input.")

    def project(v):
        return float(np.sum(dx*v) / denom)

    def read(a, b):
        def decode(m, r):
            t = m + factor*r
            if t.min() < -1e-5 or t.max() > 1+1e-5:
                raise AssertionError("Invalid crossover input range")
            return F(t)
        pp = decode(mp, a)
        pm = decode(mp, b)
        mp_ = decode(mm, a)
        mm_ = decode(mm, b)
        return pp, pm, mp_, mm_

    pp, pm, np_, nn = read(rp, rm)
    drp, drm = pp - pm, np_ - nn
    dr = (drp + drm)/2
    dm = ((pp - np_) + (pm - nn))/2
    s_r, s_m = project(dr), project(dm)
    sp, sm, tp, tm = read(up, um)
    s_null = project(((sp-sm)+(tp-tm))/2)
    penalty = (mae(pm,xp) + mae(np_,xm) - mae(pp,xp) - mae(nn,xm))/2
    s_raw = project(F(zp)-F(zm)) if np.any(factor < 1) else project(pp-nn)
    stats = dict(S_r=s_r, S_m=s_m, S_total=project(pp-nn),
                 S_raw=s_raw,
                 S_r_plus=project(drp), S_r_minus=project(drm),
                 S_shuffle=s_null, S_excess=s_r-s_null,
                 swap_penalty=penalty, rescale_pct=float(100*np.mean(factor < .99999)),
                 rescale_mean=float(factor.mean()),
                 perturb_residual_mae=mae(rp, rm))
    return stats, dr


def baseline(x, y, G, F):
    z = G(x)
    rec = F(z)
    yz = F(y)
    gray_rec = F(gray3(z))
    gray_real = F(gray3(y))
    stats = dict(repeat_g_mae=mae(z, G(x)), repeat_f_mae=mae(rec, F(z)),
                 clean_ir_mae=mae(mono(z), mono(y)), clean_cycle_mae=mae(rec, x),
                 norm_clean_ir_mae=mae(mono(G(median_norm(x))), mono(y)),
                 real_spread=float(np.mean(np.ptp(y, axis=-1)) * 255),
                 gen_spread=float(np.mean(np.ptp(z, axis=-1)) * 255),
                 gen_remove_change=mae(gray_rec, rec),
                 real_remove_change=mae(gray_real, yz),
                 gen_remove_penalty=mae(gray_rec,x)-mae(rec,x),
                 real_remove_penalty=mae(gray_real,x)-mae(yz,x),
                 gen_quantize_change=mae(F(np.rint(255*z)/255), rec))
    return z, stats


def measure(x, y, z, G, F, kind, rng):
    xp, xm = versions(x, kind)
    zp, zm = G(xp), G(xm)
    mp, mm = mono(zp), mono(zm)
    pair_ir = (mae(mp, mono(y)) + mae(mm, mono(y)))/2
    out = dict(input_mae=mae(xp,xm), gray_mae=mae(mp,mm),
               gray_to_clean_mae=(mae(mp,mono(z))+mae(mm,mono(z)))/2,
               perturbed_ir_mae=pair_ir, extra_ir_mae=pair_ir-mae(mono(z),mono(y)))
    if kind != "tint":
        pn, mn = median_norm(xp), median_norm(xm)
        ap, am = mono(G(pn)), mono(G(mn))
        out.update(norm_input_mae=mae(pn,mn), norm_gray_mae=mae(ap,am),
                   norm_ir_mae=(mae(ap, mono(y))+mae(am, mono(y)))/2)
    swap, dr = crossover(xp, xm, zp, zm, F, rng)
    out.update(swap)
    panels = [
        ("RGB", x), ("Real IR", y), ("G RGB", z), ("G channel spread x10", 10*np.ptp(z,axis=-1)),
        ("RGB +", xp), ("G +", mp), ("RGB -", xm), ("G -", mm),
        ("abs input diff x4", 4*np.abs(xp-xm)), ("abs gray diff x8", 8*np.abs(mp-mm)),
        ("abs residual diff x30", 30*np.abs((zp-mp)-(zm-mm))), ("abs readout x8", 8*np.abs(dr))]
    return out, panels


def save_panels(panels, path):
    side = panels[0][1].shape[0]
    canvas = Image.new("RGB", (side*4, (side+22)*3), "#202530")
    draw = ImageDraw.Draw(canvas)
    for i,(label,data) in enumerate(panels):
        left, top = (i%4)*side, (i//4)*(side+22)
        a = np.rint(255*np.clip(data.squeeze(),0,1)).astype("uint8")
        canvas.paste(Image.fromarray(a).convert("RGB"), (left, top+22))
        draw.text((left+4, top+4), label, fill="white")
    canvas.save(path)


def summarize(rows):
    report = {}
    for key in rows[0]:
        if key == "image":
            continue
        vals = np.asarray([r[key] for r in rows], dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite diagnostic: {key}")
        report[key] = dict(mean=float(vals.mean()), median=float(np.median(vals)),
                           p10=float(np.quantile(vals,.1)), p90=float(np.quantile(vals,.9)),
                           positive_fraction=float((vals>0).mean()))
    return report


def report_run(folder, groups, meta):
    result = dict(metadata=meta, summaries={})
    lines = ["# CycleMamba diagnostic", "", f"Mode = {meta['mode']}   ",
             f"Images = {meta['count']}   ", "MAE units = 0-255. S scores are signed and dimensionless.",
             "Descriptive results only. One permutation per image. No training attribution.", ""]
    for group, rows in groups.items():
        with (folder/f"{group}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        s = summarize(rows)
        result["summaries"][group] = s
        lines += ["## " + group, "", "| Metric | Mean | Median | P10 | P90 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for key, vals in s.items():
            lines.append(f"| {key} | {vals['mean']:.6g} | {vals['median']:.6g} | "
                         f"{vals['p10']:.6g} | {vals['p90']:.6g} |")
        lines.append("")
    (folder/"summary.md").write_text("\n".join(lines), encoding="utf-8")
    (folder/"summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
                                        encoding="utf-8")
    archive = folder.parent / (folder.name + ".zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for file in sorted(folder.iterdir()):
            if file.is_file():
                z.write(file, arcname=file.name)
    print("Report:", folder/"summary.md")
    print("Archive:", archive)
    return result


def probe(paths, G, F, args, folder, meta):
    groups = {key: [] for key in ["baseline"] + args.cases}
    sample_idx = {0, len(paths)//2, len(paths)-1} if not args.no_images else set()
    for i,path in enumerate(paths):
        x, y = read_pair(path)
        z, base = baseline(x, y, G, F)
        name = path.relative_to(args.data).as_posix()
        groups["baseline"].append(dict(image=name, **base))
        for kind in args.cases:
            tag = f"{args.seed}|{name}|{kind}".encode("utf-8")
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(tag).digest()[:8], "big"))
            stats, panels = measure(x, y, z, G, F, kind, rng)
            groups[kind].append(dict(image=name, **stats))
            if i in sample_idx:
                save_panels(panels, folder/f"{kind}_{i+1:04d}.png")
        if i == 0 or (i+1) % 10 == 0 or i+1 == len(paths):
            print(f"{i+1}/{len(paths)}  {name}", flush=True)
    return report_run(folder, groups, dict(meta, count=len(paths)))


def self_test():
    from tempfile import TemporaryDirectory
    rng = np.random.default_rng(12)
    x = rng.uniform(.2,.8,(32,32,3)).astype(np.float32)
    xa, xb = versions(gray3(x), "local")
    identity = lambda z: z.copy()
    metrics, _ = crossover(xa, xb, xa, xb, identity, rng)
    np.testing.assert_allclose([metrics["S_r"], metrics["S_m"]],[0,1],atol=1e-5)
    # Positive control: encode only in the R-B difference, read it out exactly.
    encode = lambda a: .5 + (mono(a)-.5)*np.array([.1,0,-.1])
    decode = lambda a: np.repeat(.5 + (a[...,0:1]-a[...,2:3])/.2,3,axis=-1)
    metrics, _ = crossover(xa, xb, encode(xa), encode(xb), decode, rng)
    np.testing.assert_allclose([metrics["S_r"], metrics["S_m"]],[1,0],atol=1e-5)
    assert metrics["swap_penalty"] > 0
    p, m = versions(x, "tint")
    np.testing.assert_allclose(mono(p), mono(m), atol=2e-7)
    for case in ("global","local","tint"):
        p, m = versions(x, case)
        metrics, _ = crossover(p, m, (p>.62)*1., m, identity, rng)
        assert metrics["rescale_pct"] > 0
        np.testing.assert_allclose(metrics["S_r"]+metrics["S_m"], metrics["S_total"], atol=1e-5)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        sample = root/"paired.png"
        Image.fromarray(np.rint(255*np.concatenate((x, gray3(x)), axis=1)).astype("uint8")).save(sample)
        dest = root/"control"
        dest.mkdir()
        args = argparse.Namespace(data=root, seed=9, cases=["global","local","tint"], no_images=False)
        res = probe([sample], gray3, identity, args, dest, dict(mode="synthetic"))
        assert res["summaries"]["tint"]["gray_mae"]["mean"] < .001
        with ZipFile(root/"control.zip") as z:
            assert z.testzip() is None and "local.csv" in z.namelist()
    print("Self-test passed (synthetic controls only, temporary reports removed).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="No CUDA, data or weights required")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent,
                        help="Thesis-CycleMamba checkout (defaults to the script directory)")
    parser.add_argument("--root", type=Path, default=ROOT, help="Parent of raw/, checkpoints/ and results/")
    parser.add_argument("--data", type=Path, help="Test directory containing side-by-side RGB|TIR pairs")
    parser.add_argument("--forward", type=Path, help="Stage 2 *_net_G_A.pth")
    parser.add_argument("--reverse", type=Path, help="Stage 1 *_net_G.pth")
    parser.add_argument("--out", type=Path, help="Parent of a new timestamped output directory")
    parser.add_argument("--limit", type=int, default=0, help="First N sorted images, 0 = all")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--cases", nargs="+", default=["global","local","tint"],
                        choices=["global","local","tint"])
    parser.add_argument("--no-images", action="store_true", help="Produce tabular data only")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.limit < 0 or len(set(args.cases)) != len(args.cases):
        parser.error("Limit must be nonnegative and cases unique.")
    args.repo = args.repo.resolve()
    args.data = args.data or args.root/"raw/aviid1/test"
    args.forward = args.forward or args.root/"checkpoints"/FORWARD
    args.reverse = args.reverse or args.root/"checkpoints"/REVERSE
    args.out = args.out or args.root/"results/cyclemamba_probe"
    for path in (args.repo/"models/networks.py", args.forward, args.reverse):
        if not path.is_file():
            parser.error(f"Missing {path}. Check --repo, --root, --forward or --reverse.")
    paths = sorted(p for p in args.data.rglob("*") if p.is_file() and not p.name.startswith(".")
                   and p.suffix.lower() in {".png",".bmp",".jpg",".jpeg",".tif",".tiff"})
    if not paths:
        parser.error(f"No image pairs found in {args.data}. Use --data PATH.")
    print("Available pairs:", len(paths), flush=True)
    if args.limit:
        paths = paths[:args.limit]
    G, F, meta = load_models(args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder = args.out / ("probe_" + stamp)
    folder.mkdir(parents=True, exist_ok=False)
    print("Output folder:", folder, flush=True)
    meta.update(mode="checkpoint inference",
                utc=stamp, seed=args.seed, cases=args.cases, data=args.data.name,
                numpy=np.__version__, python=platform.python_version(), image_size=SIZE,
                forward=args.forward.name, reverse=args.reverse.name,
                hashes={k:digest(v) for k,v in dict(forward=args.forward, reverse=args.reverse,
                        networks=args.repo/"models/networks.py", script=Path(__file__)).items()})
    probe(paths, G, F, args, folder, meta)


if __name__ == "__main__":
    main()
