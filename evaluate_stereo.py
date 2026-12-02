"""Evaluate SGT on the five zero-shot settings in the paper."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time


# Names, official training-split sizes, and primary outlier metrics.
BENCHMARKS = {
    "kitti2012": (194, "d1", 3.0),
    "kitti2015": (200, "d1", 3.0),
    "eth3d": (27, "bad1", 1.0),
    "middlebury-q": (15, "bad2", 2.0),
    "middlebury-h": (15, "bad2", 2.0),
}


@dataclass(frozen=True)
class StereoPair:
    name: str
    left: Path
    right: Path
    disparity: Path
    nonocc: Path


def discover_pairs(root, benchmark, mask="all"):
    """Match files by sample name and reject incomplete benchmark splits."""
    root = Path(root)
    pairs = []
    if benchmark.startswith("kitti"):
        year = benchmark[-4:]
        folder = root / ("kitti12" if year == "2012" else "kitti15") / "training"
        left_dir, right_dir, all_dir, noc_dir = (
            ("colored_0", "colored_1", "disp_occ", "disp_noc") if year == "2012"
            else ("image_2", "image_3", "disp_occ_0", "disp_noc_0")
        )
        for left in sorted((folder / left_dir).glob("*_10.png")):
            pairs.append(StereoPair(left.stem, left, folder / right_dir / left.name,
                                    folder / all_dir / left.name, folder / noc_dir / left.name))
    elif benchmark == "eth3d":
        folder = root / "ETH3D"
        for left in sorted((folder / "two_view_training").glob("*/im0.png")):
            gt = folder / "two_view_training_gt" / left.parent.name
            pairs.append(StereoPair(left.parent.name, left, left.with_name("im1.png"),
                                    gt / "disp0GT.pfm", gt / "mask0nocc.png"))
    elif benchmark in ("middlebury-q", "middlebury-h"):
        resolution = benchmark[-1].upper()
        folder = root / "Middlebury" / "MiddEval3" / f"training{resolution}"
        for left in sorted(folder.glob("*/im0.png")):
            pairs.append(StereoPair(left.parent.name, left, left.with_name("im1.png"),
                                    left.with_name("disp0GT.pfm"), left.with_name("mask0nocc.png")))
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    expected = BENCHMARKS[benchmark][0]
    if len(pairs) != expected:
        raise ValueError(f"{benchmark}: expected {expected} pairs under {root}, found {len(pairs)}. "
                         "Check --data-root and ensure the complete training split is extracted.")
    for pair in pairs:
        paths = [pair.left, pair.right, pair.disparity]
        if mask in ("noc", "both"):
            paths.append(pair.nonocc)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"{benchmark}/{pair.name}: missing {path}")
    return pairs


def read_pfm(path):
    """Read a single-channel benchmark disparity PFM, including its byte order."""
    import numpy as np

    with Path(path).open("rb") as stream:
        def header_line():
            while True:
                line = stream.readline()
                if not line:
                    raise ValueError(f"Incomplete PFM header: {path}")
                line = line.strip()
                if line and not line.startswith(b"#"):
                    return line

        if header_line() != b"Pf":
            raise ValueError(f"Expected a single-channel disparity PFM: {path}")
        width, height = map(int, header_line().split())
        scale = float(header_line())
        if width <= 0 or height <= 0 or not np.isfinite(scale) or scale == 0:
            raise ValueError(f"Invalid PFM header: {path}")
        values = np.fromfile(stream, dtype="<f4" if scale < 0 else ">f4")
    if values.size != width * height:
        raise ValueError(f"Incorrect PFM payload size: {path}")
    # Benchmark disparity values are already in pixels; the sign of the scale
    # specifies byte order, as in the reference benchmark reader.
    return np.flipud(values.reshape(height, width)).astype(np.float32).copy()


def load_pair(pair, benchmark, mask="all"):
    """Load native-resolution RGB inputs and the original benchmark masks."""
    import numpy as np
    from PIL import Image
    import torch

    def image(path, rgb=False):
        with Image.open(path) as source:
            return np.array(source.convert("RGB") if rgb else source)

    left, right = image(pair.left, True), image(pair.right, True)
    if benchmark.startswith("kitti"):
        disparity = image(pair.disparity).astype(np.float32) / 256.0
    else:
        disparity = read_pfm(pair.disparity)
    if left.shape != right.shape or disparity.shape != left.shape[:2]:
        raise ValueError(f"Mismatched image/disparity dimensions: {benchmark}/{pair.name}")

    def ground_truth(values, extra_mask=None):
        valid = np.isfinite(values) & (values > 0) & (values < 1000)
        if extra_mask is not None:
            valid &= extra_mask
        if not valid.any():
            raise ValueError(f"No valid pixels: {benchmark}/{pair.name}")
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.from_numpy(values), torch.from_numpy(valid)

    truth = {}
    if mask in ("all", "both"):
        truth["all"] = ground_truth(disparity)
    if mask in ("noc", "both"):
        noc = image(pair.nonocc)
        if noc.shape != disparity.shape:
            raise ValueError(f"Mismatched non-occluded mask: {benchmark}/{pair.name}")
        if benchmark.startswith("kitti"):
            truth["noc"] = ground_truth(noc.astype(np.float32) / 256.0)
        else:
            truth["noc"] = ground_truth(disparity, noc == 255)
    inputs = [torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float() for x in (left, right)]
    return *inputs, truth


class Metrics:
    """Reference aggregation: image-mean EPE/Bad-X and pixel-weighted D1."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.records = []

    def update(self, name, prediction, disparity, valid):
        import torch

        if prediction.shape != disparity.shape or valid.shape != disparity.shape:
            raise ValueError(f"Prediction and ground-truth shapes differ for {name}")
        if not torch.isfinite(prediction).all():
            raise FloatingPointError(f"Nonfinite prediction for {name}")
        if not valid.any() or not torch.isfinite(disparity[valid]).all():
            raise ValueError(f"Invalid ground truth for {name}")
        error = (prediction - disparity).abs()[valid]
        self.records.append({
            "name": name,
            "epe": error.mean().item(),
            "bad_fraction": (error > self.threshold).float().mean().item(),
            "d1_pixels": int(((error > 3) & (error / disparity[valid] > 0.05)).sum().item()),
            "valid_pixels": int(valid.sum().item()),
        })

    def summary(self):
        import torch

        if not self.records:
            raise ValueError("Cannot summarize an empty benchmark")

        def values(key):
            # The reference evaluator aggregates per-image values in FP32.
            return torch.tensor([r[key] for r in self.records], dtype=torch.float32)

        return {
            "epe": values("epe").mean().item(),
            "d1": values("d1_pixels").sum().item() / values("valid_pixels").sum().item() * 100,
            f"bad{self.threshold:g}": values("bad_fraction").mean().item() * 100,
            "sample_count": len(self.records),
            "valid_pixels": sum(r["valid_pixels"] for r in self.records),
        }


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints/SGT.pth")
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--datasets", nargs="+", choices=["all", *BENCHMARKS], default=["all"])
    parser.add_argument("--mask", choices=("all", "noc", "both"), default="all",
                        help="All valid pixels (main paper), non-occluded pixels, or both.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-samples", type=int,
                        help="Run a subset for a quick check; results are marked as partial.")
    args = parser.parse_args()
    if "all" in args.datasets:
        if args.datasets != ["all"]:
            parser.error("Use --datasets all alone, or list individual benchmarks.")
        args.datasets = list(BENCHMARKS)
    args.datasets = list(dict.fromkeys(args.datasets))
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive.")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    return args


def main():
    args = parse_args()
    datasets = {name: discover_pairs(args.data_root, name, args.mask) for name in args.datasets}
    import torch
    from sgt import SGT

    device = torch.device(args.device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Supported devices are cuda and cpu.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch or use --device cpu.")
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    # Match the PyTorch convolution default used in the reported evaluation.
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    model = SGT.from_pretrained(args.checkpoint, device=device)
    checksum = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    args.output.mkdir(parents=True, exist_ok=True)
    masks = ["all", "noc"] if args.mask == "both" else [args.mask]
    rows = []
    with torch.inference_mode():
        for benchmark, pairs in datasets.items():
            expected, primary, threshold = BENCHMARKS[benchmark]
            selected = pairs[:args.max_samples] if args.max_samples is not None else pairs
            partial = len(selected) != expected
            metrics = {mask: Metrics(threshold) for mask in masks}
            start = time.monotonic()
            for index, pair in enumerate(selected, 1):
                left, right, truth = load_pair(pair, benchmark, args.mask)
                prediction = model(left.to(device), right.to(device))[0].float()
                for mask, (disparity, valid) in truth.items():
                    metrics[mask].update(pair.name, prediction, disparity.to(device), valid.to(device))
                if index == 1 or index % 10 == 0 or index == len(selected):
                    print(f"{benchmark}: {index}/{len(selected)} pairs", flush=True)
            summary = {mask: metric.summary() for mask, metric in metrics.items()}
            payload = {
                "benchmark": benchmark, "status": "partial" if partial else "complete",
                "expected_pairs": expected, "evaluated_pairs": len(selected),
                "checkpoint": args.checkpoint.name, "checkpoint_sha256": checksum.hexdigest(),
                "protocol": {"precision": "fp32", "input_scale": 1.0, "crop": None,
                             "iterations": 4, "valid_disparity": "0 < disparity < 1000",
                             "tf32_matmul": False, "tf32_convolution": True,
                             "aggregation": "image-mean EPE/Bad-X; pixel-weighted D1"},
                "runtime": {"torch": torch.__version__, "device": str(device),
                            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
                "elapsed_seconds": time.monotonic() - start,
                "metrics": summary,
                "per_image": {mask: metric.records for mask, metric in metrics.items()},
            }
            suffix = "-subset" if partial else ""
            write_json(args.output / f"{benchmark}-{args.mask}{suffix}.json", payload)
            for mask, values in summary.items():
                row = {"benchmark": benchmark, "mask": mask, "pairs": len(selected),
                       "status": payload["status"], "epe": values["epe"],
                       "outlier_metric": primary, "outlier_percent": values[primary]}
                rows.append(row)
                print(f"{benchmark:14} {mask:3}  EPE {values['epe']:.4f}  "
                      f"{primary} {values[primary]:.4f}%  ({payload['status']})", flush=True)
    suffix = "-subset" if any(row["status"] == "partial" for row in rows) else ""
    summary_path = args.output / f"summary-{args.mask}{suffix}"
    write_json(summary_path.with_suffix(".json"), rows)
    with summary_path.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved evaluation results to {args.output}")


if __name__ == "__main__":
    main()
