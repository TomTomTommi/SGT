"""Run the SGT stereo demo and save disparity in left-image pixels."""

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--restore_ckpt", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints/SGT.pth")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--left", type=Path, help="Left image; requires --right.")
    inputs.add_argument("--stereo_file", type=Path, help="Side-by-side image, left view first.")
    parser.add_argument("--right", type=Path, help="Right image paired with --left.")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda, cuda:1, cpu.")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="Input scale in (0, 1]. Output remains at the original size and pixel units.")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                        help="FP32 matches the evaluation protocol; BF16 trades accuracy for memory/speed.")
    args = parser.parse_args()
    if bool(args.left) != bool(args.right):
        parser.error("Use --left and --right together, or use --stereo_file alone.")
    args.bundled_pair = args.left is None and args.stereo_file is None
    if args.bundled_pair:
        assets = Path(__file__).resolve().parent / "assets"
        args.left = assets / "kitchen_sink_left.png"
        args.right = assets / "kitchen_sink_right.png"
    if not 0 < args.scale <= 1:
        parser.error("--scale must be in (0, 1].")
    for path in (args.checkpoint, args.left, args.right, args.stereo_file):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    return args


def load_pair(left=None, right=None, stereo_file=None):
    import numpy as np
    from PIL import Image

    def read(path):
        with Image.open(path) as image:
            return np.array(image.convert("RGB"))

    if stereo_file is not None:
        pair = read(stereo_file)
        if pair.shape[1] % 2:
            raise ValueError("Side-by-side image width must be even.")
        width = pair.shape[1] // 2
        image1, image2 = pair[:, :width], pair[:, width:]
    else:
        image1, image2 = read(left), read(right)
    if image1.shape != image2.shape:
        raise ValueError("Left and right images must have the same dimensions.")
    if min(image1.shape[:2]) < 17:
        raise ValueError("Each image dimension must be at least 17 pixels.")
    return image1, image2


def colorize(disparity, display_max_px=None):
    """Convert disparity to RGB, using the project scale for the bundled pair."""
    import numpy as np

    if display_max_px is not None:
        from matplotlib import colormaps

        rgb = colormaps["turbo"](np.clip(disparity / display_max_px, 0, 1), bytes=True)
        rgb[disparity < 0, :3] = 112
        return rgb[..., :3].copy()

    low, high = np.percentile(disparity, (2, 98))
    values = np.clip((disparity - low) / max(float(high - low), 1e-6), 0, 1)
    colors = np.array([[13, 8, 135], [126, 3, 168], [204, 71, 120],
                       [248, 149, 64], [240, 249, 33]], dtype=np.float32)
    position = values * (len(colors) - 1)
    index = np.minimum(position.astype(np.int32), len(colors) - 2)
    fraction = (position - index)[..., None]
    return np.rint(colors[index] * (1 - fraction) + colors[index + 1] * fraction).astype(np.uint8)


def save_point_cloud(path, rgb, disparity, calibration):
    """Export the raw points on the same pixel grid as the project viewer."""
    import numpy as np

    (fx, _, cx), (_, fy, cy), _ = calibration["K"]
    stride = calibration["point_cloud_stride"]
    width = disparity.shape[1]
    sampled = disparity[::stride, ::stride].astype(np.float64)
    x = np.arange(0, width, stride)
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = fx * calibration["baseline_m"] / sampled
    valid = (sampled > 0) & np.isfinite(depth) & (depth > 0)
    valid &= (x - sampled >= 0) & (x - sampled < width)
    # Match the viewer's float32 depth grid before projecting the points.
    z = depth[valid].astype(np.float32).astype(np.float64)
    points = np.empty(len(z), dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    rows, cols = np.nonzero(valid)
    points["x"] = (cols * stride - cx) * z / fx
    points["y"] = (rows * stride - cy) * z / fy
    points["z"] = z
    points["red"], points["green"], points["blue"] = rgb[::stride, ::stride][valid].T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment Coordinates in metres: x right, y down, z forward\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        points.tofile(stream)


def main():
    args = parse_args()
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from sgt import SGT

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch or use --device cpu.")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Supported devices are cpu and cuda.")
    if args.precision == "bf16":
        if device.type != "cuda":
            raise ValueError("--precision bf16 requires a CUDA device.")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("The selected GPU does not support BF16.")
    image1, image2 = load_pair(args.left, args.right, args.stereo_file)
    height, width = image1.shape[:2]
    size = (round(height * args.scale), round(width * args.scale))
    if min(size) < 17:
        raise ValueError("--scale makes an input dimension smaller than 17 pixels.")
    left, right = [torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).to(
        device=device, dtype=torch.float32) for image in (image1, image2)]
    if size != (height, width):
        left, right = [F.interpolate(image, size=size, mode="bilinear", align_corners=True)
                       for image in (left, right)]
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    model = SGT.from_pretrained(args.checkpoint, device=device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=args.precision == "bf16"
    ):
        disparity = model(left, right).float()
    if size != (height, width):
        disparity = F.interpolate(disparity[:, None], size=(height, width),
                                  mode="bilinear", align_corners=True)[:, 0]
        disparity = disparity * (width / size[1])
    disparity = disparity[0].cpu().numpy()
    if not np.isfinite(disparity).all():
        raise FloatingPointError("SGT produced nonfinite disparity values.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "kitchen_sink" if args.bundled_pair else (args.stereo_file or args.left).stem
    raw_path = args.out_dir / f"{stem}_disparity.npy"
    np.save(raw_path, disparity)
    calibration = None
    if args.bundled_pair:
        calibration = json.loads(args.left.with_name("kitchen_sink_calibration.json").read_text())
        cloud_path = args.out_dir / f"{stem}_point_cloud.ply"
        save_point_cloud(cloud_path, image1, disparity, calibration)
        print(f"Saved raw point cloud: {cloud_path}")
    preview = colorize(disparity, calibration["display_max_px"] if calibration else None)
    Image.fromarray(preview).save(args.out_dir / f"{stem}_disparity.png")
    Image.fromarray(np.concatenate([image1, preview], axis=0)).save(
        args.out_dir / f"{stem}_preview.png"
    )
    print(f"Saved {height}x{width} disparity in left-image pixels: {raw_path}")


if __name__ == "__main__":
    main()
