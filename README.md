<h1 align="center">Stereo Geometry Transformer (SGT)</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.01501"><img src="https://img.shields.io/badge/SGT-Paper-red" alt="SGT paper on arXiv"></a>
  <a href="https://tomtomtommi.github.io/SGT/"><img src="https://img.shields.io/badge/SGT-Project%20Page-blue" alt="SGT project page"></a>
</p>

**Junpeng Jing · Yihan Wang · Zhelun Shen · Rolandos Alexandros Potamias · Stefanos Zafeiriou · Jiankang Deng**


## Overview

SGT maintains matching features, recurrent states, and disparity predictions at
full image resolution. A shared Depth Anything V2 Large encoder extracts stereo
features, a ViT-S initializes disparity, and a shared ViT-L updater performs
four refinement iterations using warped right-view features. The model is
trained with Simplified Mixture-of-Laplace.

## Performance Snapshot

<p align="center">
  <img src="./assets/sgt_radar.png" alt="SGT zero-shot and leaderboard performance compared with the best prior result for each metric" width="680">
</p>


## Installation

Use Python 3.10 or newer. Install PyTorch and torchvision for your CUDA version
from [PyTorch](https://pytorch.org/get-started/locally/), then run:

```bash
python -m pip install -r requirements.txt
```

A CUDA GPU is recommended. `xformers` is optional; no custom CUDA build or
separate backbone checkpoint is required.

## Checkpoint

Download **SGT.pth** from [Hugging Face](https://huggingface.co/tomtomtommi/SGT)
and place it at `./checkpoints/SGT.pth`.

## Demo

Run the kitchen-sink example from the project page:

```bash
python demo.py
```

The demo runs at 2208 × 1242 and saves raw disparity (`.npy`), a color
visualization, a combined preview, and a raw point cloud (`.ply`) in `outputs/`.
It uses the same color scale and camera calibration as the project page.
Disparity is measured in pixels and point coordinates are in metres.
The project outputs were reproduced exactly on an NVIDIA H200 with
PyTorch 2.12.1 and xFormers 0.0.35. On the same GPU, the demo without
xFormers peaked at 31.3 GiB of allocated GPU memory and showed small numerical
differences.

## Evaluation

Download the training images and ground truth from [KITTI 2012](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo),
[KITTI 2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo),
[ETH3D](https://www.eth3d.net/datasets#low-res-two-view), and
[Middlebury](https://vision.middlebury.edu/stereo/submit3/).
Place them under `datasets/` in `kitti12`, `kitti15`, `ETH3D`, and `Middlebury`,
respectively. Use the color images for KITTI 2012.

Run zero-shot evaluation on all five benchmarks:

```bash
bash evaluate.sh
```

To evaluate one benchmark:

```bash
python evaluate_stereo.py --datasets eth3d --data-root datasets
```

Supported benchmarks are `kitti2012`, `kitti2015`, `eth3d`, `middlebury-q`, and
`middlebury-h`. Results are saved in `results/`.

## Citation

If you find SGT useful, please cite:

```bibtex
@article{jing2026stereogeometrytransformer,
  title         = {Stereo Geometry Transformer},
  author        = {Junpeng Jing and Yihan Wang and Zhelun Shen and
                   Rolandos Alexandros Potamias and Stefanos Zafeiriou and
                   Jiankang Deng},
  year          = {2026},
  eprint        = {2612.01501},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.01501},
}
```
