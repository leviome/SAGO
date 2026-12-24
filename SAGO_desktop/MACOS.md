# SAGO Desktop 1.6.0 · MacBook

## 安装

点苹果菜单里的「关于本机」查看芯片，按下表选择压缩包。

| 设备 | 本地安装包 |
| --- | --- |
| Apple 芯片（M 系列），macOS 14 及以上 | `dist/SAGO-Desktop-1.6.0-macOS-arm64.zip` |
| Intel 处理器，macOS 13 及以上 | `dist/SAGO-Desktop-1.6.0-macOS-x86_64.zip` |

双击 ZIP 解压，把 **SAGO Desktop.app** 拖进「应用程序」后打开。应用内含 Python 3.11、Qt、PyTorch 和 CPU 渲染器，无需另装 Python、Homebrew、CUDA 或 Xcode。

这是本地测试版，使用临时签名，未经过 Apple Developer ID 签名或公证。如果 macOS 提示无法验证开发者，先确认文件来自可信来源。可以对照同目录下的 `.zip.sha256` 文件校验压缩包，再到「系统设置 → 隐私与安全性」为此应用选择「仍要打开」。无需关闭系统安全保护。

## 第一次分割

1. 按 **⌘O** 打开 3D Gaussian Splatting 的 PLY，或用 **⇧⌘O** 选择训练输出目录。也可以将 PLY 拖入视口。普通 XYZ 点云缺少尺度、旋转、不透明度和球谐系数。
2. 拖动旋转，按 Shift 拖动平移，触控板捏合或双指滚动缩放。相机分辨率为「自动」时静止画面长边最多 1280 像素，交互时最多 768 像素。可手动选择更高分辨率。
3. 按 **M** 进入提示模式。首次使用从 Meta 下载并校验约 857 MiB 的 SAM2 权重。离线使用可在「设置」中选择可信的 `sam2_hiera_large.pt`，重启生效。
4. 单击前景，右键或触控板辅助点按标记背景，也可切换到框选。检查各个候选掩码，选择覆盖目标的候选后按 **P** 运行六视角分割。按 **C** 可取消本轮。
5. 点击「增加 ID」，再按 **⌘S** 保存。撤销用 **⌘Z**，重做用 **⇧⌘Z**。场景知识仍写入场景旁的 `SAGO_knowledge.json`。跨平台使用时要保留高斯顺序以及关联的知识文件。
6. 在「导出资产」中可批量导出高斯 PLY、彩色点云 PLY 或 GLB。单独的图像、掩码和 GIF 导出也可用。NeuS2 的 OBJ 网格重建依赖 NVIDIA CUDA，在本版中禁用。

渲染与 SAM2 在本机 CPU 上执行。多线程渲染保留各向异性椭圆、视角相关的球谐颜色、透明度合成和深度。CPU 和 CUDA 的像素截断、浮点精度有差异，边缘掩码可能不同。百万级以上场景和六视角跟踪耗时较长，内存紧张时可先将渲染长边调到 512 或 768。CLIP 首次检索需要额外下载模型。GaussianRAG 的远程问答与视觉描述需要自行配置 API。

## NVOS 评测

在工具栏点击 **NVOS**，通过「路径…」指定含 `llff/masks` 的 NVOS 根目录和含 `fern`、`flower` 等子目录的 LLFF 高斯场景根目录。每个场景需要相应的 PLY 和 `cameras.json`。

点击「打开目标」后，可从参考视角开始拖动旋转，右键或 Shift 拖动平移，滚轮或触控板缩放，WASD 移动。也可以从「原始场景相机」选择已有机位。NVOS 画面固定为 1008 × 756。按 **M** 或点「当前视角框选」固定画面后画框。点击「调整视角」可清除当前提示，回到完整场景重新选角度。要复现预设提示，可点「回到参考视角并使用预设框」，也可以在打开目标前勾选「使用预设框开始分割」。

分割后，点「调整视角」再框选可从完整场景重新尝试。在当前前景模式直接按 **M** 可继续细化选区。更换输入视角不会改变评分相机。

[下载七个 FastGS 场景](https://github.com/leviome/SAGO/releases/tag/nvos-fastgs-v1) 并选择解压后的 `models` 目录。内置的 [TXT](desktop/nvos_fastgs.txt) 与当前模型指纹匹配时，可点「优化视角与框（GT 筛选）」恢复机位、单个框和 SAM2 候选层。FastGS 预设使用边缘扩展 2 像素，并开启对抗背景。该方案用 GT 筛选提示，成绩应与独立评测分开报告。面板中的召回率表示 GT 前景中被正确选中的像素比例。

使用【精心挑选的相机位姿和提示框】，在 Linux RTX 4090 上复跑八个目标得到 95.05% mIoU、99.03% mAcc、97.60% 平均前景召回率。参见[脚本复现步骤](README.md#replay-the-fastgs-results)。macOS 的 CPU 渲染结果可能略有差异。

点击「三维分割」后，视口上方显示独立评测视角的 IoU、像素准确率和本次会话的 mIoU、mAcc。重做同一目标只用最新成绩计算均值。「下一个目标」用于继续评测。「评测记录」打开输出目录中的 `NVOS/<会话>`，包含成绩表、每次尝试的相机内外参、提示历史、候选层、初始掩码、三维选区、预测图和误差图。误差图中绿色为命中、红色为多选、蓝色为漏选。

评分后，NVOS 面板会显示本次评测视角的「GT 差异」。红色表示误分，蓝色表示漏分，绿色表示重合，数字是对应的像素数。点击预览图可放大并切换差异叠加、掩码对比、预测掩码和 GT 掩码。对比窗口不会锁定三维视角。每次评测会额外保存差异叠加图 `comparison.png` 和实际参与评分的 `gt.png`。缺少评测照片时使用深色底图。

## 数据位置

| 内容 | 路径 |
| --- | --- |
| 偏好设置和最近打开记录 | `~/Library/Application Support/SAGO Desktop/settings.json` |
| 默认导出目录 | `~/Library/Application Support/SAGO Desktop/outputs/` |
| SAM2 缓存 | `~/Library/Caches/SAGO Desktop/models/` |
| 从 Finder 启动时的日志 | `~/Library/Logs/SAGO Desktop.log` |

## 开发和验证

在 `SAGO_desktop` 目录执行命令。Mac 源码运行需要 Python 3.11 和 Apple Command Line Tools。

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r packaging/macos/requirements.in
cc -O3 -std=c11 -dynamiclib backend/splat.c -o "backend/splat-$(uname -m).dylib"
.venv/bin/python run.py
```

在 Linux 或 macOS 上构建 ZIP 时，将 uv 0.8.22、Zig 0.13.0、rcodesign 0.29.0 和 zip 放在 PATH 中。构建解释器需安装 PySide6 和 Pillow。构建工具会从 python-build-standalone 和 PyPI 获取对应架构的解释器与固定版本的二进制依赖。

```sh
.venv/bin/python scripts/build-macos.py
# 单独打包 Apple 芯片版
.venv/bin/python scripts/build-macos.py --arch arm64
```

使用 `packaging/macos/requirements.in` 更新依赖时，分别用 `uv pip compile --python-version 3.11 --python-platform aarch64-apple-darwin --only-binary :all:` 和 `x86_64-apple-darwin` 生成对应的 .txt 文件。

Linux 开发机可以独立测试 Mac 计算路径。下列命令不会调用 CUDA。

```sh
cc -O3 -fPIC -shared -std=c11 backend/splat.c -lm -o backend/splat.so
SAGO_DEVICE=cpu .venv/bin/python run.py /path/to/scene.ply
.venv/bin/python -m unittest discover -s tests -p 'test_cpu_renderer.py' -v
```
