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
