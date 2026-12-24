#!/usr/bin/env python3
"""Replay the GT-selected FastGS prompts through SAGO Desktop without launching Qt."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desktop import nvos
from desktop.config import DEFAULT_CHECKPOINT
from desktop.engine import DesktopEngine

ARCHIVE_URL = 'https://github.com/leviome/SAGO/releases/download/nvos-fastgs-v1/FastGS-NVOS.zip'
ARCHIVE_SHA256 = '9ff60804f432aac82793702bc9ddc648bf3ef2d744f0d6b2ac2b6e8551249f0a'


def download_models(models):
    """Install the verified archive once, leaving existing reconstructions alone."""
    if models.exists():
        return
    models.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {ARCHIVE_URL}', flush=True)
    with tempfile.TemporaryDirectory(dir=models.parent) as staging:
        archive = Path(staging) / 'FastGS-NVOS.zip'
        digest = hashlib.sha256()
        with urlopen(ARCHIVE_URL, timeout=120) as response, archive.open('wb') as out:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError('FastGS archive checksum mismatch')
        with ZipFile(archive) as z:
            z.extractall(staging)
        (Path(staging) / 'FastGS-NVOS/models').rename(models)


def read_prompts(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if (data['format'] != 'SAGO-NVOS-1' or (data['width'], data['height']) != (nvos.WIDTH, nvos.HEIGHT)
            or data['threshold'] != .5 or data['padding'] != 2 or data['adversarial_background'] is not True
            or set(data['targets']) != set(nvos.TARGETS)):
        raise ValueError(f'Incompatible NVOS replay settings or missing targets in {path}')
    return data


def check_camera(name, camera, expected):
    actual = nvos.pose_record(camera)
    for k in ('fx', 'fy', 'cx', 'cy', 'camera_to_world'):
        recorded = np.asarray(expected[k], dtype=float)
        if recorded.shape != np.shape(actual[k]) or not np.allclose(recorded, actual[k], atol=1e-5, rtol=1e-6):
            raise ValueError(f'{name}: {k} differs from the recorded camera')


def replay(engine, dataset, models, data, key):
    def act(action, **params):
        return engine.execute(action, params, lambda *args: None, threading.Event())

    spec = data['targets'][key]
    scene = models / nvos.scene_name(key)
    act('load', path=str(scene), nvos=dict(root=str(dataset), target=key))
    prompt = nvos.resolve_prompt(spec, key, engine.camera_entries, engine.gaussian_fingerprint)
    # Free cameras need the original orbit parameters to preserve roll and rounding.
    act('view', mode='all', **prompt['view'])
    evaluation = spec['evaluation_camera']
    if evaluation['image'] != nvos.TARGETS[key][2]:
        raise ValueError(f'{key}: unexpected evaluation camera')
    check_camera(key + ' evaluation', engine.evaluation.test, evaluation)
    capture = act('capture', full_scene=True)['capture']
    check_camera(key + ' input', engine.capture['cam'], spec['input_camera'])
    act('preview', capture=capture, box=prompt['box'], foreground=[], background=[])
    result = act('apply', capture=capture, level=prompt['level'], drone=True, operation='set',
                 padding=data['padding'], adversarial_background=data['adversarial_background'])
    if 'nvos_error' in result:
        raise RuntimeError(result['nvos_error'])
    return result['nvos_result']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompts', type=Path, default=nvos.FASTGS_PROMPTS, help='UTF-8 JSON text file')
    parser.add_argument('--dataset', type=Path, default=Path.home() / 'Data/NVOS',
                        help='NVOS root containing llff/masks or masks')
    parser.add_argument('--models', type=Path, help='Scene root (default: <dataset>/fastgs/models)')
    parser.add_argument('--download-scenes', action='store_true', help='Fetch the seven scenes if the root is absent')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output', type=Path, default=Path('outputs/nvos-replay'))
    parser.add_argument('--target', choices=list(nvos.TARGETS), help='Run one object instead of all eight')
    args = parser.parse_args()
    dataset = args.dataset.expanduser().resolve()
    models = (args.models or dataset / 'fastgs/models').expanduser().resolve()
    try:
        data = read_prompts(args.prompts.expanduser())
        keys = [args.target] if args.target else list(nvos.TARGETS)
        masks = dataset / 'masks' if (dataset / 'masks').is_dir() else dataset / 'llff/masks'
        for key in keys:
            mask = masks / key / (nvos.TARGETS[key][2] + '_mask.png')
            if not mask.is_file():
                parser.error(f'Missing {mask}. Supply the NVOS annotations with --dataset.')
        if args.download_scenes:
            download_models(models)
        for key in keys:
            scene = models / nvos.scene_name(key)
            if not (scene / 'cameras.json').is_file():
                parser.error(f'Missing {scene}/cameras.json. Set --models or use --download-scenes with a new path.')
        engine = DesktopEngine(args.checkpoint.expanduser(), args.output.expanduser().resolve())
        recalls = []
        print('FastGS / NVOS | GT-selected prompts | measured scores in percent', flush=True)
        for key in keys:
            row = replay(engine, dataset, models, data, key)
            m = row['metrics']
            recalls.append(m['recall'])
            delta = round(m['iou'], 6) - data['targets'][key]['expected_percent']['iou']
            print(f"{key:14} IoU {m['iou']:6.2f}  Acc {m['accuracy']:6.2f}  Recall {m['recall']:6.2f}  "
                  f"IoU vs recorded {delta:+.3f} pp", flush=True)
        print(f"{len(keys)} targets | mIoU {row['miou']:.2f}% | mAcc {row['macc']:.2f}% | "
              f"mean recall {np.mean(recalls):.2f}%")
        print(f"Records: {row['session']}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
