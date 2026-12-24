#!/usr/bin/env python3
"""Native desktop entry point. Accepts `sago path/to/scene.ply`."""
import argparse
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
# The deb bundles Qt bindings; development can use its isolated .venv instead.
for folder in (ROOT/'.runtime/qt',ROOT/'.runtime/extensions'):
    if folder.is_dir():sys.path.insert(0,str(folder))


def main():
    parser=argparse.ArgumentParser(description='SAGO Desktop — native Gaussian segmentation')
    parser.add_argument('scene',nargs='?',help='Gaussian PLY or training output directory')
    parser.add_argument('--checkpoint',help='SAM2 checkpoint override')
    parser.add_argument('--output',help='Export directory override')
    parser.add_argument('--version',action='version',version='SAGO Desktop 1.6.0')
    args=parser.parse_args()
    # Resolve relative CLI paths before switching to writable application data.
    scene=str(Path(args.scene).expanduser().resolve()) if args.scene else None
    if scene is None:
        default_scene = Path.home() / 'gaussian-splatting' / 'output' / 'for_seg1'
        if default_scene.is_dir():
            scene = str(default_scene)
    native_cursor=ROOT/'.runtime/lib/libxcb-cursor.so.0'
    if native_cursor.is_file():
        import ctypes
        ctypes.CDLL(str(native_cursor),mode=ctypes.RTLD_GLOBAL)
    from PySide6.QtWidgets import QApplication
    from desktop.config import MACOS, read_config, configure
    if MACOS:
        import certifi
        os.environ.setdefault('SSL_CERT_FILE', certifi.where())
        os.environ.setdefault('OMP_NUM_THREADS', str(min(8, os.cpu_count() or 1)))
    settings=read_config()
    if args.checkpoint:settings['sam2_checkpoint']=str(Path(args.checkpoint).expanduser().resolve())
    if args.output:settings['output']=str(Path(args.output).expanduser().resolve())
    checkpoint,output=configure(settings)
    from PySide6.QtCore import QEvent, QTimer

    class Application(QApplication):
        window = None
        pending_scene = None

        def event(self, event):
            if event.type() == QEvent.FileOpen and event.file():
                path = event.file()
                if self.window is None:
                    self.pending_scene = path
                else:
                    QTimer.singleShot(0, lambda: self.window.load_scene(path))
                return True
            return super().event(event)

    app=Application([sys.argv[0]])
    app.setApplicationName('SAGO Desktop');app.setOrganizationName('SAGO')
    app.setDesktopFileName('sago-desktop')
    from desktop.theme import STYLE
    from desktop.window import MainWindow
    from desktop.engine import DesktopEngine
    app.setStyleSheet(STYLE)
    window=MainWindow(lambda:DesktopEngine(checkpoint,output),output,app.pending_scene or scene)
    app.window = window
    window.show()
    return app.exec()


if __name__=='__main__':raise SystemExit(main())
