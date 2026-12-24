#!/usr/bin/env python3
"""Build relocatable macOS bundles on Linux or macOS using Zig and uv."""
import argparse
import hashlib
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MAC = ROOT / 'packaging/macos'
PYTHON = '3.11.13'
VERSION = '1.6.0'
ARCHES = {'arm64': 'aarch64', 'x86_64': 'x86_64'}
# PyTorch 2.7.1 for arm64 ships libomp built for Sonoma.
MIN_OS = {'arm64': '14.0', 'x86_64': '13.0'}


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def icon(target):
    from PIL import Image
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer
    renderer = QSvgRenderer(str(ROOT / 'packaging/sago.svg'))
    if not renderer.isValid():
        raise ValueError('Invalid application icon')
    image = QImage(1024, 1024, QImage.Format_RGBA8888)
    image.fill(0)
    painter = QPainter(image)
    renderer.render(painter)
    painter.end()
    Image.frombytes('RGBA', (1024, 1024), bytes(image.bits())).save(target, format='ICNS')


def dependencies(cache, cpu):
    arch = ARCHES[cpu]
    key = f'cpython-{PYTHON}-macos-{arch}-none'
    run('uv', 'python', 'install', '--install-dir', cache/'python', '--no-bin', key)
    libs = cache/f'libs-{arch}'
    run('uv', 'pip', 'sync', '--target', libs, '--python-platform', arch+'-apple-darwin',
        '--python-version', '3.11', '--only-binary', ':all:', '--index-url', 'https://pypi.org/simple',
        MAC/f'{arch}.txt', env=dict(os.environ, MACOSX_DEPLOYMENT_TARGET=MIN_OS[cpu]))
    return cache/'python'/key/'lib', libs


def runtime_ignore(folder, names):
    """Retain the Qt Widgets runtime, Cocoa integration and file format plugins."""
    path = Path(folder)
    skip = {'.lock', '__pycache__'}
    if path.name.startswith('libs-'):
        # uv generates host-specific CLI wrappers unrelated to the GUI.
        skip.add('bin')
    if path.name == 'PySide6':
        modules = {'QtCore', 'QtGui', 'QtWidgets', 'QtSvg', 'QtNetwork', 'QtPrintSupport'}
        skip.update(name for name in names if name.endswith(('.app', '.pyi')) or
                    name.startswith('Qt') and name.endswith('.so') and name.split('.')[0] not in modules)
        skip.update(('lrelease', 'lupdate', 'qmllint', 'qmlformat', 'qmlls', 'svgtoqml',
                     'rcc', 'uic', 'include', 'typesystems', 'libpyside6qml.abi3.6.8.dylib'))
    if path.parts[-2:] == ('PySide6', 'Qt'):
        skip.update(('qml', 'libexec', 'metatypes'))
    if path.parts[-3:] == ('PySide6', 'Qt', 'lib'):
        frameworks = {'QtCore', 'QtGui', 'QtWidgets', 'QtSvg', 'QtNetwork', 'QtPrintSupport',
                      'QtDBus', 'QtOpenGL', 'QtXml'}
        skip.update(n for n in names if n.endswith('.framework') and n.split('.')[0] not in frameworks)
    if path.parts[-3:] == ('Qt', 'plugins', 'imageformats'):
        skip.add('libqpdf.dylib')
    if path.parts[-3:] == ('PySide6', 'Qt', 'plugins'):
        skip.update(set(names) - {'platforms', 'imageformats', 'iconengines', 'styles',
                                  'platformthemes', 'printsupport', 'tls', 'networkinformation'})
    return skip.intersection(names)


def assemble(contents, cpu, stdlib, libs):
    arch = ARCHES[cpu]
    macos = contents/'MacOS'
    resources = contents/'Resources'
    src = resources/'sago'
    macos.mkdir(parents=True)
    src.mkdir(parents=True)
    icon(resources/'SAGO.icns')
    info = dict(CFBundleExecutable='SAGO', CFBundleName='SAGO Desktop',
                CFBundleDisplayName='SAGO Desktop', CFBundleIdentifier='org.sago.desktop',
                CFBundleShortVersionString=VERSION, CFBundleVersion=VERSION,
                CFBundleIconFile='SAGO.icns', CFBundlePackageType='APPL',
                CFBundleDevelopmentRegion='zh_CN', CFBundleInfoDictionaryVersion='6.0',
                LSMinimumSystemVersion=MIN_OS[cpu], NSHighResolutionCapable=True,
                CFBundleDocumentTypes=[dict(CFBundleTypeExtensions=['ply'],
                    CFBundleTypeName='3D Gaussian PLY', CFBundleTypeRole='Editor',
                    LSHandlerRank='Alternate')])
    (contents/'Info.plist').write_bytes(plistlib.dumps(info))
    for name in ('desktop', 'backend', 'gs', 'sago_core'):
        shutil.copytree(ROOT/name, src/name, ignore=shutil.ignore_patterns(
            '__pycache__', '*.pyc', '*.so', '*.dylib', 'experiments', 'simple_examples', 'scene_card.py', '.git'))
    for name in ('run.py', 'LICENSE', 'MACOS.md', 'THIRD_PARTY_NOTICES.md', 'packaging/sago.svg'):
        (src/name).parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT/name, src/name)
    shutil.copy2(MAC/f'{arch}.txt', resources/'requirements.txt')
    dest = resources/'python/lib'
    shutil.copytree(stdlib, dest, symlinks=True, ignore=shutil.ignore_patterns(
        'pkgconfig', 'pip', 'pip-*.dist-info', '__pycache__', '*.pyc'))
    shutil.copytree(libs, dest/'python3.11/site-packages', dirs_exist_ok=True, symlinks=True,
                    ignore=runtime_ignore)
    cc = ['zig', 'cc', '-target', f'{arch}-macos.{MIN_OS[cpu]}', '-O3', '-g0', '-std=c11', '-Wall', '-Werror']
    if cpu == 'x86_64':
        # Leave room for the LC_CODE_SIGNATURE command on Intel.
        cc.append('-Wl,-headerpad,0x400')
    run(*cc, MAC/'main.c', '-o', macos/'SAGO')
    run(*cc, '-dynamiclib', src/'backend/splat.c', '-o', src/f'backend/splat-{cpu}.dylib')


def build(cpu, args):
    stdlib, libs = dependencies(args.cache, cpu)
    name = f'SAGO-Desktop-{VERSION}-macOS-{cpu}'
    with tempfile.TemporaryDirectory(dir=args.cache) as tmp:
        app = Path(tmp)/'SAGO Desktop.app'
        assemble(app/'Contents', cpu, stdlib, libs)
        # Ad-hoc signing is for local testing only. No developer identity or network service.
        run('rcodesign', 'sign', app)
        run('zip', '-q', '-r', '-y', '-4', Path(tmp)/'app.zip', app.name, cwd=tmp)
        archive = args.output / (name + '.zip')
        with zipfile.ZipFile(Path(tmp)/'app.zip') as z:
            if z.testzip() is not None:
                raise RuntimeError('ZIP integrity check failed')
        shutil.move(str(Path(tmp)/'app.zip'), archive)
        digest = hashlib.sha256()
        with archive.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                digest.update(chunk)
        archive.with_suffix('.zip.sha256').write_text(f'{digest.hexdigest()}  {archive.name}\n')
        print(archive, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', choices=ARCHES)
    parser.add_argument('--cache', type=Path, default=ROOT/'.runtime/mac-build')
    parser.add_argument('--output', type=Path, default=ROOT/'dist')
    args = parser.parse_args()
    args.cache = args.cache.resolve()
    args.output = args.output.resolve()
    for directory in (args.cache, args.output):
        directory.mkdir(parents=True, exist_ok=True)
    for cpu in ([args.arch] if args.arch else ARCHES):
        build(cpu, args)
