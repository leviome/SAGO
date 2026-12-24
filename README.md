# SAGO — Segment Any Gaussians Online

Official code for **Online Segment 3D Gaussians via Launching Virtual Drones** (ECCV 2026), by Liwei Liao, Rongjie Wang, and Ronggang Wang.

[Paper](https://arxiv.org/abs/2607.01628) · [Desktop installation](SAGO_desktop/README.md) · [Web installation](SAGO_web/README.md) · [Releases](https://github.com/leviome/SAGO/releases)

> [!TIP]
> **We recommend [SAGO Desktop](SAGO_desktop/README.md) · 推荐使用 Desktop 版。** Use the native app for interactive segmentation and the Desktop scripts to reproduce the results below. [Linux setup](SAGO_desktop/README.md#linux--run-from-source) · [macOS preview](SAGO_desktop/MACOS.md)

SAGO turns 2D object prompts into 3D Gaussian selections, then refines them from multiple Virtual Drone viewpoints. This repository contains two complete applications. Each includes its own renderer and segmentation backend and can run independently of the other.

<h2 align="center">Why SAGO?<br>Segment in under a second. No per-scene optimization required.</h2>

![24 segmented 3D objects in a 12-column, 2-row animated gallery](assets/gallery.gif)

## NVOS on FastGS

We used one box per object in SAGO Desktop. These **prompt tuning results** use carefully selected camera poses and boxes (【精心挑选的相机位姿和提示框】). We used ground-truth scores to choose the views, boxes and SAM2 candidates.

| Scene | mIoU | mAcc |
|---|---:|---:|
| Fern | 86.38% | 95.68% |
| Flower | 97.63% | 99.46% |
| Fortress | 98.47% | 99.71% |
| Horns (2 objects) | 96.84% | 99.70% |
| Leaves | 97.14% | 99.82% |
| Orchids | 95.87% | 99.31% |
| T. rex | 91.20% | 98.87% |
| **Mean over 8 objects** | **95.05%** | **99.03%** |

<details>
<summary><strong>Details · NVOS reproduction and LERF-Mask results ｜ 详情与复现步骤</strong></summary>

### NVOS reproduction

Horns Center and Horns Left share one reconstruction. Their mIoU / mAcc scores are 98.13% / 99.68% and 95.55% / 99.73%, respectively. The Horns row averages the two objects. The overall mean weights all eight objects equally.

[Camera poses and boxes](SAGO_desktop/desktop/nvos_fastgs.txt) · [Seven FastGS scenes](https://github.com/leviome/SAGO/releases/tag/nvos-fastgs-v1) · [Per-object scores and instructions](SAGO_desktop/README.md#replay-the-fastgs-results)

### LERF-Mask results

We evaluated 23 objects across 61 annotated views. We used one box per object, selected with ground-truth feedback, and fixed mask expansion at 3 pixels. [Table 3 of the paper](https://arxiv.org/pdf/2607.01628#page=11) reports only mIoU for LERF-Mask. We also report pixel accuracy including the background.

| Scene | Paper mIoU | Desktop mIoU | Desktop mAcc |
|---|---:|---:|---:|
| Figurines | 93.90% | 93.22% | 99.92% |
| Ramen | 90.60% | 90.75% | 99.59% |
| Teatime | 88.60% | 89.88% | 99.70% |
| **Mean over 3 scenes** | **91.00%** | **91.29%** | **99.74%** |

[Camera poses and boxes](SAGO_desktop/desktop/lerf_fastgs.txt) · [Three FastGS scenes](https://github.com/leviome/SAGO/releases/tag/lerf-mask-fastgs-v1) · [Evaluation protocol and other settings](SAGO_desktop/README.md#lerf-mask-evaluation)

### Run the evaluations

Set up the [Desktop source environment](SAGO_desktop/README.md#linux--run-from-source). Place the [NVOS annotations](https://jason718.github.io/nvos/) under `~/Data/NVOS` and the [LERF-Mask scenes](https://huggingface.co/mqye/Gaussian-Grouping/tree/main/data/lerf_mask) under `~/Data/lerf-mask`. Run either command from `SAGO_desktop/`. Each script downloads and verifies the corresponding FastGS scenes if absent and replays the bundled prompts.

```bash
.venv/bin/python scripts/replay_nvos.py --download-scenes
.venv/bin/python scripts/replay_lerf.py --download-scenes
```

</details>

## Applications

| | SAGO Web | SAGO Desktop |
|---|---|---|
| Source | [`SAGO_web/`](SAGO_web/) | [`SAGO_desktop/`](SAGO_desktop/) |
| Interface | Browser UI with a local Python/CUDA backend | Native PySide6 / Qt Widgets; no browser or HTTP server |
| Segmentation | SAM2; optional SAM3 / SAM3.1 | SAM2 only |
| Prompts | Foreground/background points and boxes; optional text prompts | Foreground/background points and boxes |
| Platform | Linux NVIDIA/CUDA backend | Linux x86-64 with NVIDIA/CUDA, or [macOS](SAGO_desktop/MACOS.md) with CPU rendering |
| Start | `python run.py` inside `SAGO_web/` | Linux users can run `./sago scene.ply` or install the Debian package. Mac users can run the Python app or build `SAGO Desktop.app`. |

Both interfaces support English and Chinese. Desktop defaults to Chinese on macOS and English on Linux.

The [macOS preview](SAGO_desktop/MACOS.md) targets Apple Silicon on macOS 14+ and Intel on macOS 13+. Gaussian rendering and SAM2 run locally on the CPU. The [validation notes](SAGO_desktop/VALIDATION.md#macbook-build-160) cover Linux tests and package checks. Testing on Mac hardware is still pending.

## Get the code

```bash
git clone https://github.com/leviome/SAGO.git
cd SAGO
```

Then follow the complete environment instructions for your application:

- **[SAGO Web](SAGO_web/README.md#environment-installation):** install a compatible CUDA-enabled PyTorch environment, build the included rasterizers, obtain the model checkpoint, and launch the local web interface.
- **[SAGO Desktop for macOS](SAGO_desktop/MACOS.md)** includes instructions for running from source and building a local app bundle.
- **[SAGO Desktop for Linux](SAGO_desktop/README.md):** install the Linux Debian package from [Releases](https://github.com/leviome/SAGO/releases), or prepare a CUDA Python environment and run the native application from source.

The Web and Linux Desktop backends require an NVIDIA GPU, compatible drivers, and a CUDA/PyTorch runtime. A matching CUDA toolkit and C++ compiler are needed to build the bundled extensions. Installing the Debian package does not install NVIDIA drivers or PyTorch.

## Repository layout

```text
SAGO/
├── assets/         # Animated object gallery
├── SAGO_web/       # Independent browser application and Python/CUDA backend
├── SAGO_desktop/   # Native Linux and macOS application with CUDA and CPU backends
├── CITATION.cff
├── THIRD_PARTY_NOTICES.md
└── README.md
```

Run application commands from the corresponding application directory. The two backends are intentionally self-contained; neither imports code from its sibling directory.

## Main features

- Automatic 2D mask updates after point or box prompts, followed by six-view 3D refinement.
- Multiple object IDs, editable names, merging, renumbering, foreground coloring, and scene-local persistence.
- Ground calibration from three points, upright bounding boxes, and Cube/cylinder foreground completion.
- Visible-Gaussian correction with preview and confirmation.
- RGB, Splats, Points, and Depth rendering, plus Virtual Drone trajectories and camera frustums.
- Foreground PLY/mask exports and single-orbit GIFs for the current selection or all saved objects.
- Per-object Gaussian PLY, colored point cloud and mesh asset bundles, with ZIP download.
- Selected-object OBJ mesh reconstruction on Linux with CUDA and NeuS2 through **Mesh exporting**, with parallel workers, progress and cancellation.
- GaussianRAG spatial knowledge and API-backed scene questions; no-API Codex validation helpers.
- Four-view CLIP semantic knowledge saved per scene; text search returns object IDs and highlights the top match with coloring and a 3D bbox.
- Black/white background switching, right-drag panning and held-key WASD navigation.

Desktop additionally provides automatic high-DPI rendering, **C** to cancel the current segmentation round, and **Esc** to exit. See each application's README for supported shortcuts and detailed behavior.

## Models and releases

Desktop **v1.6.0** adds colored GLB point clouds and lets you select the asset formats for each export. Each selected object gets its own folder in the batch ZIP. Selecting OBJ runs mesh reconstruction. See the [Desktop build instructions](SAGO_desktop/README.md#debian-package) to build the v1.6.0 Linux installer.

Model checkpoints, scenes, virtual environments, caches, generated outputs (apart from the curated gallery in `assets/`), and installer packages are **not stored in Git**. Download model weights from the upstream projects as described in each application's model guide:

- [Web model setup](SAGO_web/models/README.md)
- [Desktop SAM2 setup](SAGO_desktop/models/README.md)

Installers are published as GitHub Release assets. The current Linux installer is available in [v1.5.1](https://github.com/leviome/SAGO/releases/tag/v1.5.1). Release tags use application prefixes, such as `web-v2.0` and `desktop-v1.1.11`, so Web and Desktop can be versioned independently. Desktop 1.1.7 and later installers include Qt and download SAM2 weights automatically on first entering segmentation prompts. Download progress, resume and retry are supported; checkpoints are verified and cached locally. Earlier Desktop installers bundled SAM2 weights.

The former standalone Web repository has been consolidated here. Its commit history is retained in this repository; the previous v2.0 snapshot is available under `legacy-web-v2.0`. Earlier commits remain accessible through the retained history. New development and releases belong to `leviome/SAGO`.

## Citation and licenses

If you use SAGO in your research, please cite [the paper](https://arxiv.org/abs/2607.01628); machine-readable metadata is in [CITATION.cff](CITATION.cff).

License files and third-party notices are preserved in both application directories. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing code, model weights, or installers; vendored components retain their own licenses.
