#!/usr/bin/env python3
"""Inspect an unpacked macOS build from Linux or macOS. Requires macholib."""
import argparse
import plistlib
from pathlib import Path

from macholib.MachO import MachO


def check(app, arch):
    root = app.resolve() / 'Contents'
    cpu = {'arm64': 0x100000c, 'x86_64': 0x1000007}[arch]
    info = plistlib.loads((root / 'Info.plist').read_bytes())
    major, minor = map(int, info['LSMinimumSystemVersion'].split('.'))
    deployment = major << 16 | minor << 8
    resources = root / 'Resources'
    site = resources / 'python/lib/python3.11/site-packages'
    required = [
        root / 'MacOS' / info['CFBundleExecutable'], root / '_CodeSignature/CodeResources',
        resources / 'python/lib/libpython3.11.dylib', resources / 'sago/run.py',
        resources / f'sago/backend/splat-{arch}.dylib', resources / 'sago/desktop/backend_messages.json',
        site / 'torch/_C.cpython-311-darwin.so', site / 'PySide6/Qt/plugins/platforms/libqcocoa.dylib',
        site / 'cv2/cv2.abi3.so', site / 'PySide6/QtWidgets.abi3.so',
        site / 'numpy/core/_multiarray_umath.cpython-311-darwin.so',
    ]
    errors = [f'Missing {path}' for path in required if not path.is_file()]
    files = [path for path in root.rglob('*') if path.is_file()]
    names = {path.name for path in files}
    count = 0
    for path in files:
        with path.open('rb') as stream:
            if stream.read(4) not in (b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe'):
                continue
        header = next((h for h in MachO(str(path)).headers if h.header.cputype == cpu), None)
        if not header:
            errors.append(f'{path} lacks the {arch} slice')
            continue
        count += 1
        commands = {lc.get_cmd_name(): cmd for lc, cmd, _ in header.commands}
        if 'LC_CODE_SIGNATURE' not in commands:
            errors.append(f'{path} has no signature load command')
        if 'LC_BUILD_VERSION' in commands and commands['LC_BUILD_VERSION'].minos > deployment:
            errors.append(f'{path} needs a newer macOS version than Info.plist specifies')
        # Basename check catches omitted frameworks. Actual dyld resolution,
        # Gatekeeper and signature validity must still be tested on a Mac.
        for _, _, dep in header.walkRelocatables():
            if dep.startswith(('/usr/lib/', '/System/Library/', '/Library/Apple/')):
                continue
            if Path(dep).name not in names:
                errors.append(f'{path} references missing library {dep}')
    if errors or not count:
        raise SystemExit('\n'.join(errors) or 'No Mach-O binaries found')
    print(f'{arch} | macOS {major}.{minor}+ | {count} Mach-O files checked')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', type=Path)
    parser.add_argument('arch', choices=('arm64', 'x86_64'))
    args = parser.parse_args()
    check(args.app, args.arch)
