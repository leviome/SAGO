# SAGO Desktop

Part of the [SAGO repository](../README.md). For the browser application, see [SAGO Web](../SAGO_web/README.md).

A native desktop application for interactive 3D Gaussian segmentation on Linux and macOS. The interface uses **PySide6 / Qt Widgets**, a QWidget viewport painted by QPainter, and native dialogs. There is no browser, WebEngine, Flask server, listening port, HTML, JavaScript, or dependency on a SAGO Web checkout. The Gaussian renderer and segmentation algorithms are vendored into this project.

## MacBook / macOS

[中文安装说明与构建方法](MACOS.md) · Apple Silicon (macOS 14+) and Intel (macOS 13+). The application includes Python, Qt, PyTorch and a multi-threaded CPU splat renderer. SAM2 downloads on first use. The NeuS2 OBJ pipeline requires CUDA and is disabled on this platform.

## Linux · Run from source

An NVIDIA GPU, a compatible driver, and a CUDA-enabled PyTorch runtime are required for scene rendering. Python 3.10+ and a Linux x86-64 desktop are supported. Qt itself can start without a GPU, so settings and help remain accessible when the CUDA environment is incomplete.

On Debian/Ubuntu, the Qt X11 plugin may also require `sudo apt install libxcb-cursor0`.

```bash
git clone https://github.com/leviome/SAGO.git
cd SAGO/SAGO_desktop

# Reuse a compatible CUDA Python installation without changing that environment:
/path/to/cuda/python -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-build-isolation \
  ./vendor/simple-knn ./vendor/rasterizer-depth ./vendor/rasterizer-mask ./vendor/rasterizer-topk
./sago
./sago path/to/gaussians.ply
```

Run source and build commands from `SAGO_desktop/`. Checkpoints and virtual environments are not included in Git. The SAM2 checkpoint downloads automatically on first use as described below. No SAGO Web checkout is required.

[NVOS replay](#replay-the-fastgs-results) · [LERF-Mask results and replay](#lerf-mask-evaluation)

## NVOS evaluation

1. Click **NVOS** on the toolbar and choose **Paths…** to change the dataset and scene directories. Defaults are `~/Data/NVOS` (containing `llff/masks`) and `~/gaussian-splatting/output/llff`. Each scene needs `cameras.json` and a 3DGS PLY. Both Horns targets use the `horns` scene.
2. Choose a target and click **Open target** to start at the reference view. Drag to orbit, right/Shift-drag to pan, scroll to zoom or use WASD to move. **Original camera** switches to a saved pose. NVOS keeps the view at 1008 × 756. Press **M** or **Box here** to freeze the chosen view and draw a box. **Adjust view** clears view-specific prompts and restores full-scene navigation. **Reference view + preset box** returns to the original pose and previews its SAM2 candidate. Enable **Start with preset box** to do this automatically on open.
3. Run **3D segmentation**. Scoring always uses the target's fixed NVOS evaluation camera. **Adjust view** followed by **Box here** starts a fresh attempt on the full scene. Pressing **M** while viewing the current foreground refines that selection. Each attempt is saved. Only the latest score for each object contributes to the session mIoU and mAcc. Use **Next target** to continue and **End NVOS session** to stop scoring.
4. **Records** opens `<output>/NVOS/<session>`. Each attempt has its own folder. `record.json` contains the actual input, reference and evaluation camera poses, intrinsics, prompt previews, selected SAM2 level, operation, drone views, timing and scores. Coordinates are in pixels from the top left. Camera axes point right, down and forward. `selection.npz` contains the Boolean array `selected` in the recorded model's Gaussian order. The PNGs show the input, prompt overlay, initial mask, prediction and errors (green overlap, red extra, blue missing). `scores.csv` tracks attempts and running means.

**GT-tuned view + box** appears for matching FastGS models. A local `nvos_prompts.json` in the scene root overrides the bundled TXT file. It restores a named camera or free view and previews a single box with its selected SAM2 level. Use padding 2 and adversarial background for the FastGS presets. Scores used to choose prompts are tuning results and should be reported separately from independent evaluations.

After scoring, the NVOS panel shows **GT differences** and foreground recall for the latest attempt at the fixed evaluation camera. Red marks extra foreground, blue marks missed foreground and green marks overlap. Counts are in pixels. Click the preview to enlarge it and switch between the overlay, mask comparison, prediction and GT mask. The comparison window leaves the 3D camera free to move. Each attempt saves `comparison.png` and the scored `gt.png` alongside `errors.png`. The overlay uses a neutral background when the evaluation photo is unavailable.

Evaluation composites the selected Gaussians as white and all others as black in full-scene depth order at the separate NVOS target camera. It thresholds at 0.5 and compares against the grayscale mask resized by area to 1008 × 756 and thresholded above 127. Use reconstructions that exclude the evaluation photos and match NVOS undistortion for benchmark comparisons. The app cannot verify this training split.

### Replay the FastGS results

**【精心挑选的相机位姿和提示框】** 在七个 FastGS 场景的八个 NVOS 目标上，每个目标只用一个框，得到 **95.05% mIoU、99.03% mAcc、97.60% 平均前景召回率**。我们根据 GT 评分挑选了输入视角、提示框和 SAM2 候选层。这是提示调优结果，不能作为独立测试成绩与论文直接比较。

We carefully selected the camera poses, boxes and SAM2 candidates using NVOS ground-truth scores. We kept the evaluation cameras fixed and supplied SAM2 with one box and no clicks. These are **GT-guided tuning results**. The GT masks are used for scoring only during replay. The means give each of the eight objects equal weight.

1. Set up the [Desktop source environment](#linux--run-from-source). Extract the annotations from the [NVOS project](https://jason718.github.io/nvos/) to a directory containing `llff/masks/<target>/*_mask.png` or `masks/<target>/*_mask.png`. The original images are optional for the error overlay.
2. Run the following in `SAGO_desktop/`. Replace `~/Data/NVOS` with that directory. The script reads [nvos_fastgs.txt](desktop/nvos_fastgs.txt) directly, downloads and verifies the [seven FastGS scenes](https://github.com/leviome/SAGO/releases/tag/nvos-fastgs-v1) if absent, and uses Desktop's SAM2 Hiera Large checkpoint cache. It runs without opening Qt.

```bash
.venv/bin/python scripts/replay_nvos.py --prompts desktop/nvos_fastgs.txt \
  --dataset ~/Data/NVOS --download-scenes
```

For manual installation, extract [FastGS-NVOS.zip](https://github.com/leviome/SAGO/releases/download/nvos-fastgs-v1/FastGS-NVOS.zip) and replace `--download-scenes` with `--models /path/to/FastGS-NVOS/models`. The default is `<dataset>/fastgs/models`. The script leaves existing models in place. Add `--target trex` for a single target or `--checkpoint /path/to/sam2_hiera_large.pt` for an existing checkpoint. Each run writes measured scores, camera records, masks and 3D selections to `outputs/nvos-replay/NVOS/<session>/`. The script checks the model fingerprint and both camera poses before segmentation. It computes scores from the rendered masks and reports the IoU difference from the saved run.

| Object | Box at 1008 × 756 | SAM2 level | IoU | Accuracy | Recall |
|---|---|---:|---:|---:|---:|
| Fern | (82, 19) → (927, 715) | 0 | 86.38% | 95.68% | 94.85% |
| Flower | (409, 172) → (951, 690) | 0 | 97.63% | 99.46% | 98.78% |
| Fortress | (524, 142) → (865, 638) | 3 | 98.47% | 99.71% | 98.57% |
| Horns Center | (266, 17) → (730, 687) | 0 | 98.13% | 99.68% | 99.13% |
| Horns Left | (332, 163) → (662, 604) | 0 | 95.55% | 99.73% | 98.88% |
| Leaves | (565, 351) → (828, 704) | 0 | 97.14% | 99.82% | 97.75% |
| Orchids | (233, 79) → (745, 635) | 0 | 95.87% | 99.31% | 97.79% |
| T. rex | (165, 14) → (817, 718) | 0 | 91.20% | 98.87% | 95.06% |
| **Mean** | | | **95.05%** | **99.03%** | **97.60%** |

The UTF-8 TXT file contains JSON. Each target includes the source camera name, corner coordinates in pixels from the upper left, zero-based SAM2 level, intrinsics and 4 × 4 camera-to-world matrices. Camera axes point right, down and forward. When `view` is present, it stores the complete free camera, including the up vector and vertical field of view in degrees. Selecting the source image alone will give different framing. The run used black background, 2 px padding, adversarial drone backgrounds and six tracking views.

The reconstructions used FastGS revision `44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f` for 30,000 iterations. Original LLFF COLMAP calibration used all views. FastGS training excluded the evaluation photograph and sparse points tracked in it. Each model's `split.json` lists the train and test views. Scores were reproduced on Linux with an RTX 4090. Other renderers and hardware can change mask boundaries.

## LERF-Mask evaluation

The [LERF-Mask replay](scripts/replay_lerf.py) runs without Qt. Prepare the [Linux source environment](#linux--run-from-source) and extract the [original LERF-Mask dataset](https://huggingface.co/mqye/Gaussian-Grouping/tree/main/data/lerf_mask) so that the masks are at `~/Data/lerf-mask/<scene>/test_mask/<view>/<object>.png`. The three scene directories are `figurines`, `ramen` and `teatime`. Original test photos are optional for the comparison overlays.

Run the default configuration from `SAGO_desktop/`. The script downloads the [three FastGS reconstructions](https://github.com/leviome/SAGO/releases/tag/lerf-mask-fastgs-v1) when the model directory is absent and verifies the SHA-256 checksum before extraction.

```bash
.venv/bin/python scripts/replay_lerf.py --dataset ~/Data/lerf-mask --download-scenes
```

For manual setup, extract [FastGS-LERF-Mask.zip](https://github.com/leviome/SAGO/releases/download/lerf-mask-fastgs-v1/FastGS-LERF-Mask.zip) into `<dataset>/sago/`. Pass `--models` to override the default `<dataset>/sago/fastgs/models` directory. To compare the [first manual boxes](desktop/lerf_first.txt) with [per-object expansion](desktop/lerf_variable.txt), run the two additional configurations with the same models.

```bash
.venv/bin/python scripts/replay_lerf.py --prompts desktop/lerf_first.txt
.venv/bin/python scripts/replay_lerf.py --prompts desktop/lerf_variable.txt
```

The default [camera poses and boxes](desktop/lerf_fastgs.txt) use three pixels of mask expansion throughout. The first-prompt file records the initial manual boxes. The variable file also tunes expansion per object. Each UTF-8 file contains JSON with camera-to-world rotation and position, focal lengths, image size, pixel box corners, SAM2 candidate index and expansion. Roll, direction and focal length may differ from the source training camera. A single box and no clicks produce one 3D selection per object. Replay checks the model and camera file hashes, rejects test viewpoints as prompts, and renders that selection from every annotated test view before scoring it against the ground truth. The recorded scores only measure replay drift.

**GT-guided prompt tuning.** We used the test annotations to select the views, boxes and SAM2 candidates. These results do not measure generalization to unseen annotations. [Table 3 of SAGO](https://arxiv.org/pdf/2607.01628#page=11) reports mIoU only. We compute mAcc as full-image binary pixel accuracy including background. All values are percentages.

| Scene | Objects / masks | Paper mIoU | First mIoU | Tuned mIoU (3 px) | Tuned mAcc (3 px) | Variable expansion mIoU |
|---|---:|---:|---:|---:|---:|---:|
| Figurines | 7 / 28 | 93.9 | 86.46 | 93.22 | 99.92 | 93.23 |
| Ramen | 6 / 18 | 90.6 | 79.39 | 90.75 | 99.59 | 91.00 |
| Teatime | 10 / 15 | 88.6 | 83.96 | 89.88 | 99.70 | 89.98 |
| Mean | 23 / 61 | 91.0 | 83.27 | 91.29 | 99.74 | 91.40 |

The initial boxes yield 83.27% mIoU and 99.31% mAcc. Per-object expansion yields 91.40% mIoU and 99.74% mAcc.

The evaluation uses the native image dimensions. The renderer composites the selected Gaussians in white and the others in black in full-scene depth order. Binary thresholds are above 0.5 for the render and above 128 for grayscale GT. We average annotated views per object, then objects per scene, then scenes equally. Teatime has ten annotations in view 0 and five in view 2. Missing labels never count as negative masks. Every run writes `scores.csv`, `objects.csv`, `views.csv`, prompt records, 3D selections and PNGs under `<dataset>/sago/results/`. Red pixels indicate extra foreground, blue pixels indicate omissions and green pixels indicate overlap. Use `--scene ramen` for a single scene and `--output` to select a new result directory.

We trained FastGS revision `44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f` for 30,000 iterations with 299, 131 and 177 training photos respectively. The supplied COLMAP calibration used all views. FastGS excluded all test photos and sparse points observed in them. Test camera entries were appended for evaluation after training. The local replay uses SAM2 Hiera Large and Desktop's six fixed drone views with a 0.8 consistency cutoff. The paper describes adaptive view selection and a 0.95 cutoff. This comparison measures the Desktop implementation on these reconstructions.

## Debian package

Desktop **v1.6.0** can export the selected foreground as a colored GLB point cloud. In **Export assets**, choose any combination of Gaussian PLY, colored PLY, colored GLB and mesh OBJ for each batch. Only OBJ export requires the separate mesh reconstruction runtime.

Desktop **1.1.11** adds four-view CLIP semantic object retrieval with automatic top-match coloring and an up-aligned 3D bbox. It also includes Cube/cylinder foreground completion, Esc to exit, black/white backgrounds, live right-drag panning and WASD roaming. Model weights remain external and are downloaded on first use.

Build the Debian package from the **v1.6.0** source tag using the build command below. Run the installation command from the resulting `dist/` directory.

```bash
sudo dpkg -i ./sago-desktop_1.6.0_amd64.deb
# If system libraries are missing, let apt resolve them:
sudo apt-get -f install
sago
sago path/to/gaussians.ply
```

Installation provides a desktop-menu entry, the `sago` command, and a PLY MIME association. It installs resources under `/opt/sago-desktop` and writes application data only to user-owned XDG directories. It does not change your default PLY handler without your desktop's confirmation.

**Version 1.1.7 and later package the app, algorithm source and Qt (when built with `--qt-site`), without model weights. SAM2 downloads on first use. NVIDIA drivers and CUDA Python runtimes are not bundled.** The older published 1.1.2 installer includes weights. On a new machine, configure a compatible CUDA Python environment first:

```bash
/opt/sago-desktop/scripts/setup-runtime.sh --python /path/to/cuda/python
# Or use an existing fully configured environment:
SAGO_PYTHON=/path/to/cuda/python sago scene.ply
```

The launcher checks the project virtual environment, the user runtime created by the setup script, and local Conda environments. Set `SAGO_PYTHON` to choose explicitly. A CUDA toolkit compatible with PyTorch is required to compile the bundled rasterizers. PyTorch and torchvision should be installed as a matching CUDA pair before installing other requirements.

Build the package:

```bash
python3 scripts/build-deb.py --qt-site .venv/lib/python3.10/site-packages
```

The build runs without root, sets archive ownership to root, and excludes virtual environments, outputs, caches, and test files. All builds exclude model weights; `--without-models` remains a compatibility option.

## Models

The Desktop version supports **SAM2 only**, using point and box prompts. The default checkpoint is `$XDG_CACHE_HOME/sago-desktop/models/sam2_hiera_large.pt` (normally `~/.cache/sago-desktop/models/sam2_hiera_large.pt`). Use **Preferences** or `--checkpoint` to select an existing compatible SAM2 checkpoint. Clear the Preferences checkpoint field to restore automatic download. Existing custom files are never overwritten.

The model downloads and loads lazily when first entering prompt mode (**M**). The first download requires internet access and about 857 MiB of disk space. The dialog shows download progress, transferred MiB, verification and loading; interrupted downloads retain partial data for resume. A failed download offers **Retry download** and a cancel button stops the request after the current network read (up to 20 seconds). The official SAM2 file is checked against its expected size and SHA-256 before becoming usable. Later launches reuse the verified cache without downloading. The timing dialog closes automatically after loading; GPU loading time is reported separately from downloading. For offline use, supply an existing checkpoint in Preferences or via `--checkpoint`. Image features are reused while updating prompts in the same view.

The installer includes SAM2 tracking code; its checkpoint is downloaded from Meta’s official SAM2 endpoint. Model terms remain those of the original owner; see `THIRD_PARTY_NOTICES.md` and `models/README.md`.

## Foreground completion

**Cube completion** uses the same upright bounding box as the 3D BBOX display (minimum horizontal area, independent side lengths). **Cylinder completion** fits the minimum enclosing circle of the horizontal foreground projection and uses the foreground's lowest/highest positions for its caps. Both align to the current up vector.

All Gaussian centers inside the fitted volume join the current foreground, including occluded centers. Gaussian ellipse intersections are not used. Outside centers, Gaussian geometry and saved object IDs stay unchanged, and existing object visibility settings remain in effect. The result appears as Current foreground, supports Undo/Redo, and can be exported or assigned through the normal Add ID workflow. Empty foregrounds, prompts, ground calibration and correction disable completion.

## Desktop workflow

The **Camera** panel provides normalized RGB background controls (0–1) and a color picker, defaulting to **(0, 0, 0)** (black); **(1, 1, 1)** is white. The **Black / White** button switches directly to white for a dark background or black for a light background. The color applies to RGB, Splats, Points, Depth, prompt captures and image exports. Exit prompts or ground calibration before changing it. GIF exports keep their white background.

**Delete** removes the selected object record and returns all of its Gaussians to ID **0** (background), preserving their geometry. It also removes them from the current foreground. Undo/Redo restores or reapplies the edit; use **Save IDs** / **Save segmentation** to persist it to `SAGO_knowledge.json`. Other object IDs keep their numbers.

**Adversarial background** is enabled by default in the 3D segmentation panel. Before mask padding, SAGO samples the selected prompt mask’s one-pixel inner boundary in the original RGB capture. A mean brightness below 0.5 selects white; otherwise black. The same background is used for all six drone tracking inputs and preview renders, while the main viewport keeps its manual color. Turn the option off to use the manual background for drone views too.

- Open a PLY or training scene directory with native file dialogs, drag a PLY into the viewport, choose a recent scene, or pass a path to `sago`. On startup, Desktop opens `~/gaussian-splatting/output/for_seg1` if that directory exists. A scene supplied on the command line takes priority.
- Drag to orbit, right-drag or Shift-drag to pan continuously, and scroll to zoom. Hold **W/S** to move forward/backward along the viewing direction and **A/D** to strafe. Eye and target translate together; orbit radius and viewing angles stay fixed. Speed scales with the current orbit radius, and diagonal movement is normalized. Releasing a key or leaving the window stops roaming. Text fields, dialogs, prompts, calibration and correction suspend roaming. The viewport fills available space while preserving the rendered aspect ratio. Original scene cameras, FOV, resolution, target and up vector can be selected. Render size defaults to Auto, matching the viewport in physical screen pixels (512–2560 long edge, rounded up in steps of 64). Manual sizes include 512, 768, 1024, 1536, 1920 and 2560. Navigation uses up to 768 pixels and refreshes at the selected quality after 450 ms of inactivity. Prompt and ground capture use the selected quality with fixed pixel coordinates. Image display uses smooth scaling.
- Press **M** to enter segmentation prompt mode. Left-click foreground points, right-click background points, or draw a box. 2D segmentation updates automatically after each change. Choose the desired candidate and press **P** for six-view Virtual Drone refinement. Padding defaults to 2 pixels.
- Press **Esc** to exit the application, including when a text field has focus. Running jobs use the existing cancellation/wait flow, and unsaved object IDs retain the Save/Discard/Cancel check. Dialogs keep their normal Esc-to-close behavior.
- Press **C** to cancel the current round and return to camera navigation. Prompts and 2D candidates are cleared. Running 3D refinement stops after the current GPU step; a completed, uncommitted 3D result reverts to the selection before that refinement. Saved object IDs are preserved. Shortcuts do not activate while typing in input fields.
- Use **Add ID** to save and hide the current object and begin the next round. Save selections, rename, select, hide, delete, merge and renumber objects. **Save IDs** persists the integer label vector (0 = background) to the scene's `SAGO_knowledge.json`.
- Use three ground points to calibrate a plane, flip its up vector if needed, and apply. Ground knowledge is persisted by the backend and restored on load.
- In **All**, show background/foreground independently, filter object IDs, and optionally color foreground by ID. **Current foreground/background** refer to the current selection. RGB, Splats, Points and Depth are available above the viewport.
- **Correction** supports ellipse or point selection, a target ID (default 0), repeated clicks to accumulate visible Gaussians and a drag box to replace the pending selection. Only visible Gaussians are selected. Confirm highlighted Gaussians before committing. Undo/redo remains available.
- Optional upright bounding boxes and a single route/frustum toggle show the initial camera and Virtual Drone trajectory. The gallery provides each drone render, segmentation overlay and binary mask, with native save dialogs.
- Export foreground PLY, per-Gaussian masks, the rendered image, 2D masks, the current GIF, or all saved object GIFs. Each object has an independent single camera orbit, configurable elevation (default 60°), white background and original RGB. GIF defaults: 512 × 512, 72 frames, 20 FPS. QMovie provides native playback, object selection and named save dialogs.
- Every control module can collapse. English is the default, with a Chinese toggle. Computation uses one serialized background worker. Segmentation/GIF jobs support cancellation; the window remains responsive.
- Closing with dirty object IDs asks whether to save. Closing during a job offers cancellation and waits for the current GPU operation before cleaning up the worker. Undo history and incomplete prompts are session state and are not restored after exiting.

## Data locations

- Settings and recent paths: `$XDG_CONFIG_HOME/sago-desktop/settings.json` (default `~/.config/sago-desktop/`).
- Exports and diagnostics: `$XDG_DATA_HOME/sago-desktop/outputs/` (default `~/.local/share/sago-desktop/outputs/`).
- Cache: `$XDG_CACHE_HOME/sago-desktop/` (default `~/.cache/sago-desktop/`); downloaded weights and resumable `.part` files are in `models/`.
- Scene ground and labels: scene-local `SAGO_knowledge.json` and its associated data, using the backend's existing format.

**Preferences** can change the export directory and SAM2 checkpoint path. The source tree and installed `/opt` directory remain read-only during normal use. Opening an existing scene reads its knowledge; only explicit save/ground-apply operations persist scene edits.

## Validation

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/gpu-smoke.py /path/to/gaussians.ply
```

The tests exercise native viewport coordinate mapping, worker serialization/cancellation, model timing, automatic prompts, candidate selection, correction preview/commit, multi-ID operations, GIF settings, language switching, CLI and package contents. GPU smoke checks load a real PLY, render all four styles and generate a GIF using the independent backend. See `VALIDATION.md` for the actual checks run on the development machine.

### Semantic object knowledge

After assigning object IDs, open **Semantic knowledge** and select **Build / update semantic knowledge**. This indexes every object, including hidden IDs, and saves both the current ID segmentation and its features atomically in the scene's `SAGO_knowledge.json`.

Each object is rendered alone against white at four azimuths 90° apart. The camera uses the GIF settings for resolution and orbit elevation (60° by default), the same object-fit distance calculation, scene FOV, and calibrated up vector. Four normalized 512-dimensional CLIP image embeddings are stored per object, along with the exact model revisions and rendering parameters. Rendered views are temporary in-memory images; model weights remain in the external Hugging Face cache (`HF_HOME`, if configured) and are downloaded only on first use. No checkpoint is added to the project or installer.

Enter a description and select **Find object IDs**. The same `openai/clip-vit-base-patch32` model encodes the text; results list object IDs, names, and the highest cosine similarity across their four views. These scores indicate relative similarity, not confidence probabilities. English descriptions work best with this CLIP model; queries must fit its 77-token context.

Indices are reused after reopening a scene. Object membership changes invalidate the affected entries, deleted IDs are omitted, and renaming or renumbering preserves valid embeddings. Search reports IDs that need rebuilding and excludes their old features. A changed up vector also requires rebuilding. Updating the index refreshes changed entries and reuses unchanged ones with identical render settings. Cancellation or failure leaves the previous knowledge file intact.

After a successful semantic search, the viewport switches to **All**, highlights the top-ranked object in gold, and enables its up-aligned 3D bounding box. A hidden or unchecked match is temporarily revealed without changing its visibility setting, ID membership, or current segmentation selection. The highlight follows camera movement. Use **Clear search highlight** to restore normal rendering; starting segmentation, editing objects, or loading a scene also clears it.

### GaussianRAG (API prototype)

Open **GaussianRAG** to build spatial knowledge and ask natural-language questions about saved object IDs. This prototype uses a configurable **Chat Completions-compatible API** with function/tool calling. It does not load a local LLM. Provider credentials and a model name are required for questions; no provider or model is silently selected. A vision-capable model is additionally required for optional image descriptions.

In **API settings**, enter the provider's Base URL (ending in `/v1` for providers that use that prefix), model name, and key, then select **Test API connection**. The application appends `/chat/completions`. These fields are session-only; keys are not stored in browser storage, Desktop preferences, or scene knowledge. Alternatively, configure the backend process:

```bash
export SAGO_RAG_BASE_URL='https://your-provider.example/v1'
export SAGO_RAG_MODEL='your-tool-capable-model'
# Set SAGO_RAG_API_KEY securely in your shell/session before starting the app.
```

`OPENAI_BASE_URL` and `OPENAI_API_KEY` are accepted as fallback environment variables. Environment variables must be available to the running backend/Desktop process; this feature does not automatically read `.env` files. The API connection test checks basic text access; asking spatial questions also requires tool-call support.

1. Name/assign object IDs and calibrate the ground if available. Hidden objects are included.
2. Select **Build / update spatial knowledge**. This works offline using existing object names and geometry, and also saves current IDs. To enrich names with semantic labels, colors and descriptions, enable **Generate object descriptions with a vision API**. This sends four isolated object images per changed object to the configured API, using the GIF elevation, resolution and auto-fit distance. Unchanged compatible descriptions are reused.
3. Ask a question such as “Which object is closest to ID 2?”, “What is above the table?”, or “How many chairs are in the catalog?” The model sees the object catalog and can call a local spatial tool to obtain requested geometry and all other objects ordered by centroid distance. Answers cite `[ID N]`; the UI also lists cited IDs and time spent. Each question starts a fresh context.

Knowledge is stored in the current scene's `SAGO_knowledge.json` under `gaussian_rag` and exported to a readable `SAGO_spatial_<scene-key-hash>.json` beside it. The document records names, optional API descriptions and their model provenance, Gaussian counts, centroids, up-aligned boxes, common-frame bounds, signed ground-height ranges (when calibrated), and the six nearest saved objects' spatial relationships. Arbitrary requested relationships are computed from the same document during questioning. CLIP embeddings are not interpreted as textual class labels. The catalog covers positive object IDs only; it does not describe background or unsegmented objects.

Distances are **scene units**, not guaranteed metres. Nearest-object ranking uses centroid distance. Box-gap values are lower bounds from common-frame bounds, and box overlap/containment does not prove physical contact, support, or containment of real surfaces. Left/right/front/back require an explicit reference frame. The model is instructed to state uncertainty, but answers and visual descriptions still require review. Updating IDs, names, scene identity, up direction or ground calibration invalidates the saved spatial document until rebuilt; visibility changes alone do not. API failures or cancellation before persistence preserve existing knowledge. Network requests time out after 60 seconds; cancellation is checked between requests and render steps.

Enabling visual descriptions sends images to your chosen endpoint. Asking questions sends the catalog, question and retrieved spatial facts. No raw Gaussian arrays or CLIP vectors are sent. Provider data handling and API charges follow the configured provider's terms. A real provider/model must be configured to validate answer quality; deterministic API fixtures verify transport and integration only.

### GaussianRAG validation with Codex (no API)

To test grounded reasoning directly in a Codex conversation, export an existing saved scene using the project's Python environment:

```bash
python scripts/rag-local.py export --scene /path/to/scene.ply --output outputs/rag-validation \
  --question "Which saved object is closest to ID 1?"
python scripts/rag-local.py facts --document outputs/rag-validation/spatial.json --ids 1
```

Ask Codex to read the exported `request.json` and `spatial.json`, query local facts, and answer with object IDs. A scene folder is also accepted when its knowledge file identifies exactly one saved segmented PLY. The exporter validates Gaussian ordering, includes hidden objects, and leaves the original PLY and knowledge unchanged. It uses CPU geometry without SAM, CLIP, rendering, or network requests. Distances retain scene units; physical support and viewer-relative directions require further evidence.

Codex supplies the natural-language reasoning in the conversation. This workflow does not connect the application's question box to Codex; automatic in-app answers still use the configured API. Optional rendered images can be reviewed separately and must be identified as visual observations rather than measured geometry.

### Export foreground objects as meshes

In **Export**, choose **Export object meshes**, select saved foreground IDs, and start reconstruction. Each selected ID produces a separate **OBJ triangle mesh with vertex colors**, restored to the original scene coordinates. Hidden IDs can also be exported. This does not change segmentation IDs or scene knowledge.

The pipeline follows SAGO's `mega_use()` workflow: render four orbits at 0°, 20°, 30° and 60°, export COLMAP cameras and Gaussian centers, prepare masked RGBA images, optimize NeuS2, extract a marching-cubes surface, and remove unused vertices. Masks come from accumulated opacity of the selected object's splats, thresholded at 0.5, so exporting saved IDs does not require an earlier SAM tracking session. Only the selected object's Gaussians are rendered. Views of missing surfaces cannot recover real unseen geometry reliably.

Mesh extraction requires a separate, working **CUDA NeuS2 installation and matching Python environment**. NeuS2 and its initialization weights are not bundled or downloaded by SAGO. Set the **Mesh exporting directory**, **Mesh exporting Python executable**, and **network configuration** in the mesh dialog, or configure:

```bash
export SAGO_MESH_ROOT=/path/to/NeuS2
export SAGO_MESH_PYTHON=/path/to/neus2/environment/bin/python
```

The NeuS2 directory must contain its compiled `pyngp` extension under `build*`, `utils/mlp_weights*.txt`, and the selected network configuration (default `configs/nerf/workspace_mask002.json`). Install and compile NeuS2 according to its upstream instructions before exporting. If paths are blank, SAGO checks these environment variables, then `~/NeuS2` and common local NeuS2 virtual/Conda environments. It checks the extension before rendering. Custom builds must provide the same `pyngp` training/extraction API and network schema as the original SAGO NeuS2 workflow.

Defaults are **512 × 512 images, 72 views per orbit (288 total), 15,000 training steps, and a 512³ extraction grid**. These settings are independent of GIF settings and require substantially more time and GPU memory than segmentation; lower view counts, training steps or grid resolution can be used for a quick test. Multiple selected objects are reconstructed in parallel by independent workers (default **2**, configurable **1–4** under **Parallel exports**). More concurrent jobs use more GPU memory; rendering remains on the main engine thread and overlaps reconstruction. Results remain ordered by object ID. Progress aggregates all objects; **Cancel** terminates every active worker, and a failed worker cancels the rest of the batch. The `SAGO_NEUS2_ROOT` and `SAGO_NEUS2_PYTHON` environment variables remain supported as compatibility aliases.

Meshes are saved under the application's output directory as `mesh-<run-id>/ID_<number>/ID_<number>_<name>.obj`. Web shows download links and saved paths; Desktop offers **Save as…** and **Open output folder**. The run directory also contains rendered inputs, camera data, normalization metadata, training logs and a result manifest. Failed/cancelled runs keep diagnostic files but remove final OBJ exports from that batch; their temporary raw mesh files are not offered as completed exports. No NeuS2 training checkpoints are bundled into the application.

### Export object assets

To save the current foreground as a colored point cloud, click **Export → Export colored point cloud GLB**. For a saved object, choose its row and click **Select** first. The GLB stores one point per selected Gaussian in scene coordinates. Its vertex colors follow the `tag_widget.py` mapping `clip((features_dc + 1) / 2, 0, 1)`. This export runs independently of mesh reconstruction.

In **Export assets**, choose one or more saved object IDs and check the asset types to include for this run. All four start checked. Each selected object gets its own folder with the chosen files.

- `gaussians.ply`: the object's complete Gaussian splat parameters, including spherical harmonics, opacity, scale and rotation.
- `point_cloud.ply`: conventional XYZ/RGB points at the selected Gaussian centers. RGB comes from degree-zero spherical harmonics; this is not a mesh surface sample.
- `point_cloud.glb` contains the same points and colors as the standalone GLB export.
- `ID_<number>_<name>.obj`: the reconstructed triangle mesh, in the same scene coordinates as the point clouds.

The run is saved as `outputs/assets-<run-id>/ID_<number>/` (relative to the application's configured output directory). A manifest records object IDs and file paths. Web provides individual downloads and **Download all assets ZIP**; Desktop provides individual **Save as…**, **Save assets ZIP…**, and **Open output folder**. The Desktop ZIP contains the selected assets for each object and the manifest, excluding intermediate renders and training data. Intermediate files are kept separately under `.work/` for diagnosis. Selecting **Reconstructed mesh (OBJ)** enables mesh settings and runs reconstruction with the configured mesh exporting runtime. Gaussian and point cloud exports run directly from the scene. Cancellation or failure removes that batch's final assets. Original IDs and scene knowledge are unchanged.
