"""Evaluate matched generated and reference images saved by test.py."""

import argparse
import random
from pathlib import Path
from statistics import mean, stdev

import piq
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision.transforms.functional import pil_to_tensor


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
PAIRED_METRICS = ("MAE", "MSE", "SSIM", "MS-SSIM", "LPIPS")
METRIC_DIRECTIONS = {
    "MAE": "lower",
    "MSE": "lower",
    "SSIM": "higher",
    "MS-SSIM": "higher",
    "LPIPS": "lower",
    "FID": "lower",
    "IS": "higher",
}
# PIQ uses an 11x11 window, five MS-SSIM scales and VGG16 for LPIPS.
MIN_SIDE = {"SSIM": 11, "MS-SSIM": 161, "LPIPS": 16}


class ImageFiles(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return pil_to_tensor(image.convert("RGB"))


def images_by_stem(directory):
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    images = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in images:
                raise ValueError(f"Duplicate image stem {path.stem!r} in {directory}")
            images[path.stem] = path
    return images


def matched_images(fake_dir, real_dir):
    fake, real = images_by_stem(fake_dir), images_by_stem(real_dir)
    if not fake or not real:
        raise ValueError(f"Both folders must contain images: {fake_dir} and {real_dir}")
    if fake.keys() != real.keys():
        only_fake = sorted(fake.keys() - real.keys())
        only_real = sorted(real.keys() - fake.keys())
        raise ValueError(
            "Image stems must match. "
            f"Generated only ({len(only_fake)}): {', '.join(only_fake[:5]) or '-'}; "
            f"reference only ({len(only_real)}): {', '.join(only_real[:5]) or '-'}"
        )
    names = sorted(fake)
    return ImageFiles([fake[name] for name in names]), ImageFiles([real[name] for name in names])


@torch.inference_mode()
def paired_scores(fake, real, indices, batch_size, device):
    results = {}
    lpips = None
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        generated, reference = [], []
        for index in batch:
            fake_image, real_image = fake[index], real[index]
            if fake_image.shape != real_image.shape:
                raise ValueError(f"Different image sizes for pair {fake.paths[index].stem!r}")
            generated.append(fake_image)
            reference.append(real_image)
        if any(image.shape != generated[0].shape for image in generated):
            raise ValueError("Image sizes vary across pairs. Use --batch-size 1.")

        x = torch.stack(generated).to(device=device, dtype=torch.float32).div_(255)
        y = torch.stack(reference).to(device=device, dtype=torch.float32).div_(255)
        diff = x - y
        values = {
            "MAE": diff.abs().mean(dim=(1, 2, 3)),
            "MSE": diff.square().mean(dim=(1, 2, 3)),
        }
        side = min(x.shape[-2:])
        if side >= MIN_SIDE["SSIM"]:
            values["SSIM"] = piq.ssim(x, y, data_range=1.0, reduction="none")
        if side >= MIN_SIDE["MS-SSIM"]:
            values["MS-SSIM"] = piq.multi_scale_ssim(x, y, data_range=1.0, reduction="none")
        if side >= MIN_SIDE["LPIPS"]:
            if lpips is None:
                lpips = piq.LPIPS(reduction="none").to(device).eval()
            values["LPIPS"] = lpips(x, y)
        values = {metric: scores.reshape(-1).tolist() for metric, scores in values.items()}
        for position, index in enumerate(batch):
            results[index] = {metric: scores[position] for metric, scores in values.items()}
    return results


def distribution_scores(calculate_metrics, fake, real, indices, batch_size, device, splits, seed):
    scores = calculate_metrics(
        input1=Subset(fake, indices), input2=Subset(real, indices),
        cuda=device.type == "cuda", batch_size=batch_size, fid=True, isc=True,
        isc_splits=splits, rng_seed=seed, cache=False, verbose=False,
    )
    return {"FID": scores["frechet_inception_distance"], "IS": scores["inception_score_mean"]}


def print_report(args, fake_dir, real_dir, count, sample_size, device, splits, runs):
    count_label = "all pairs" if sample_size == count else "pairs sampled without replacement per run"
    print("Image generation evaluation")
    print(f"Generated folder   {fake_dir}")
    print(f"Reference folder   {real_dir}")
    print(f"Matched pairs      {count}")
    print(f"Pairs per run      {sample_size} ({count_label})")
    print(f"Runs / seed        {args.repeats} / {args.seed}")
    print(f"Device             {device}")
    print("Pixel range        [0, 1] (RGB)")
    print(f"IS splits per run  {splits if splits else '-'}")
    print()
    print(f"{'Metric':<10} {'Better':<8} {'Mean':>12} {'Run std':>12}")
    print(f"{'-' * 10} {'-' * 8} {'-' * 12} {'-' * 12}")
    unavailable = set()
    for metric, direction in METRIC_DIRECTIONS.items():
        scores = [run.get(metric) for run in runs]
        if None in scores:
            unavailable.add(metric)
            average, spread = "N/A", "-"
        else:
            average = f"{mean(scores):.8g}"
            spread = f"{stdev(scores):.8g}" if len(scores) > 1 else "-"
        print(f"{metric:<10} {direction:<8} {average:>12} {spread:>12}")

    if unavailable & {"FID", "IS"}:
        reason = "requires at least 2 pairs per run" if sample_size < 2 else "disabled by --paired-only"
        print(f"\nFID / IS: {reason}.")
    for metric, side in MIN_SIDE.items():
        if metric in unavailable:
            print(f"{metric}: every evaluated image must be at least {side} x {side} pixels.")


def positive_int(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", nargs="?", type=Path, help="Directory with images/fake_B and images/real_B")
    parser.add_argument("--fake-dir", type=Path, help="Directory of generated images")
    parser.add_argument("--real-dir", type=Path, help="Directory of reference images")
    parser.add_argument("--sample-size", type=positive_int, help="Matched pairs to sample per run (default: all)")
    parser.add_argument("--repeats", type=positive_int, default=1, help="Number of runs (default: 1)")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42)")
    parser.add_argument("--batch-size", type=positive_int, default=8, help="Metric batch size (default: 8)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--paired-only", action="store_true", help="Skip FID and IS")
    args = parser.parse_args(argv)

    if args.results_dir and not (args.fake_dir or args.real_dir):
        fake_dir = args.results_dir / "images" / "fake_B"
        real_dir = args.results_dir / "images" / "real_B"
    elif args.fake_dir and args.real_dir and not args.results_dir:
        fake_dir, real_dir = args.fake_dir, args.real_dir
    else:
        parser.error("provide a results directory or both --fake-dir and --real-dir")

    try:
        fake, real = matched_images(fake_dir, real_dir)
    except ValueError as error:
        parser.error(str(error))
    count = len(fake)
    sample_size = args.sample_size or count
    if sample_size > count:
        parser.error(f"--sample-size {sample_size} exceeds available matched pairs ({count})")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or check your PyTorch CUDA setup.")

    splits = None
    if sample_size >= 2 and not args.paired_only:
        try:
            from torch_fidelity import calculate_metrics
        except ModuleNotFoundError as error:
            if error.name != "torch_fidelity":
                raise
            parser.error("FID / IS require torch-fidelity==0.3.0. Install it or use --paired-only.")
        splits = min(10, sample_size // 2)

    rng = random.Random(args.seed)
    all_indices = list(range(count))
    subsets = [
        sorted(rng.sample(all_indices, sample_size)) if sample_size < count else all_indices
        for _ in range(args.repeats)
    ]
    selected = sorted({index for subset in subsets for index in subset})
    try:
        scores = paired_scores(fake, real, selected, args.batch_size, device)
        runs = []
        for subset in subsets:
            run = {}
            for metric in PAIRED_METRICS:
                values = [scores[index].get(metric) for index in subset]
                if None not in values:
                    run[metric] = mean(values)
            if splits:
                run.update(distribution_scores(
                    calculate_metrics, fake, real, subset, args.batch_size, device, splits,
                    args.seed % (2 ** 32),
                ))
            runs.append(run)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print_report(args, fake_dir, real_dir, count, sample_size, device, splits, runs)


if __name__ == "__main__":
    main()
