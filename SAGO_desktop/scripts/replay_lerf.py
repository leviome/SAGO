#!/usr/bin/env python3
"""Replay single-box SAGO Desktop prompts and score all annotated LERF-Mask views."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
import threading

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.runtime import DEVICE
from desktop.config import DEFAULT_CHECKPOINT
from desktop.engine import DesktopEngine
from desktop.nvos import comparison_images, score
from gs.scene.cameras import CustomCam
from scripts.scene_archive import install_scenes

ARCHIVE_URL = 'https://github.com/leviome/SAGO/releases/download/lerf-mask-fastgs-v1/FastGS-LERF-Mask.zip'
ARCHIVE_SHA256 = '716dea03afcb5718a57f0d6015130cf3e1f8f3e7e12954d16824d0ea6ccf46a5'

PROMPTS = Path(__file__).resolve().parents[1] / 'desktop/lerf_fastgs.txt'
PAPER = {'figurines': 93.9, 'ramen': 90.6, 'teatime': 88.6}
COUNTS = {'figurines': (7, 28), 'ramen': (6, 18), 'teatime': (10, 15)}
METRICS = ('iou', 'accuracy', 'recall')


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def camera(entry):
    w, h = entry['width'], entry['height']
    pose = torch.eye(4, device=DEVICE)
    pose[:3, :3] = torch.tensor(entry['rotation'])
    pose[:3, 3] = torch.tensor(entry['position'])
    cam = CustomCam(w, h, 2 * math.atan(.5 * h / entry['fy']), 2 * math.atan(.5 * w / entry['fx']),
                    pose, image_name=entry['img_name'])
    cam.camera_center = pose[:3, 3]
    return cam


def validate(scene, data, entries, masks):
    refs = {c['img_name']: c for c in entries}
    if len(refs) != len(entries):
        raise ValueError(f'{scene}: duplicate camera')
    targets = data['targets']
    pairs = {(view, key) for key, spec in targets.items() for view in spec['views']}
    found = {(int(p.parent.name), p.stem) for p in masks.glob('*/*.png')}
    if (len(targets), len(pairs)) != COUNTS[scene] or pairs != found:
        raise ValueError(f'{scene}: unexpected annotations in {masks}, differences {pairs ^ found}')
    for key, spec in targets.items():
        if sorted(set(spec['views'])) != spec['views'] or not spec['views']:
            raise ValueError(f'{key}: invalid views')
        for view in spec['views']:
            if f'test_{view}' not in refs:
                raise ValueError(f'{scene}: missing test_{view}')
        c = spec['camera']
        name = c['img_name']
        if not name.startswith('frame_') or name not in refs:
            raise ValueError(f'{key}: expected a training camera')
        if any(c[k] != refs[name][k] for k in ('position', 'width', 'height')):
            raise ValueError(f'{key}: wrong camera center or dimensions')
        rotation = np.asarray(c['rotation'], dtype=float)
        if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or np.linalg.det(rotation) < 0 or not all(0 < c[k] < 1e5 for k in ('fx', 'fy'))):
            raise ValueError(f'{key}: invalid camera')
        x, y, r, b = spec['box']
        if (not all(type(i) is int for i in (x, y, r, b, spec['level'], spec['padding']))
                or not (0 <= x < r < c['width'] and 0 <= y < b < c['height'])
                or not 0 <= spec['level'] <= 3 or not 0 <= spec['padding'] <= 40):
            raise ValueError(f'{key}: invalid prompt')
    return refs


class Replay(DesktopEngine):
    prompt_camera = None

    def camera(self):
        return self.prompt_camera if self.prompt_camera is not None else super().camera()

    def segment(self, spec, out):
        c = spec['camera']
        self.selection = self.drone_path = None
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.adopt_camera(next(i for i, v in enumerate(self.camera_entries) if v['img_name'] == c['img_name']))
        self.prompt_camera = camera(c)
        self.view['up'] = (-self.prompt_camera.world_view_transform[:3, 1]).tolist()
        self.invalidate()
        self.freeze(False)
        capture = self.capture
        x, y, r, b = spec['box']
        self.preview(dict(capture=capture['id'], box=[[x, y], [r, b]], foreground=[], background=[]))
        self.apply(dict(capture=capture['id'], level=spec['level'], padding=spec['padding'],
                        drone=True, operation='set', adversarial_background=True),
                   lambda *args: None, threading.Event())
        image = capture['rgb'][:, :, ::-1].copy()
        cv2.rectangle(image, (x, y), (r, b), (0, 245, 255), 3)
        save_image(out / 'prompt.jpg', image)
        np.savez_compressed(out / 'selection.npz', selected=self.selection.cpu().numpy())
        (out / 'prompt.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')

    def predict(self, test):
        colors = self.selection[:, None].expand(-1, 3).float().contiguous()
        render = self.render_simple(test, self.model, override_color=colors)['render'][0]
        return (render > .5).cpu().numpy()


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Cannot write {path}')


@torch.no_grad()
def replay(args):
    cv2.setNumThreads(2)
    data = json.loads(args.prompts.read_text(encoding='utf-8'))
    if data['format'] != 'SAGO-LERF-1' or set(data['scenes']) != set(PAPER):
        raise ValueError('Expected the three LERF-Mask scenes in SAGO-LERF-1 format')
    models = args.models or args.dataset / 'sago/fastgs/models'
    if args.download_scenes:
        install_scenes(models, ARCHIVE_URL, ARCHIVE_SHA256, 'fastgs/models')
    out = args.output or args.dataset / 'sago/results' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    engine = Replay(args.checkpoint, out)
    views, objects, scenes = [], [], []
    print(data['selection'], flush=True)
    for scene in ([args.scene] if args.scene else PAPER):
        info = data['scenes'][scene]
        src = args.dataset / scene
        masks = src / 'test_mask'
        folder = models / scene
        engine.prompt_camera = None
        engine.load(dict(path=str(folder)))
        if (hashlib.sha256(engine.scene_path.read_bytes()).hexdigest() != info['ply_sha256']
                or hashlib.sha256((folder / 'cameras.json').read_bytes()).hexdigest() != info['cameras_sha256']):
            raise ValueError(f'{scene}: reconstruction or cameras differ from prompt file')
        refs = validate(scene, info, engine.camera_entries, masks)
        for key, spec in info['targets'].items():
            dest = out / scene / key.replace(' ', '_')
            dest.mkdir(parents=True, exist_ok=True)
            engine.segment(spec, dest)
            scores = []
            for v in spec['views']:
                stem = f'test_{v}'
                pred = engine.predict(camera(refs[stem]))
                gt = cv2.imread(str(masks / str(v) / (key + '.png')), cv2.IMREAD_GRAYSCALE)
                if gt is None or gt.shape != pred.shape or not (gt > 128).any():
                    raise ValueError(f'{scene}/{stem}/{key}: invalid mask')
                metrics = score(pred, gt > 128)
                scores.append(metrics)
                views.append(dict(scene=scene, target=key, view=stem, **metrics))
                photo = src / 'images' / (stem + '.jpg')
                image = cv2.imread(str(photo)) if photo.is_file() else None
                images = comparison_images(pred, gt > 128, image)
                for filename, img in images.items():
                    save_image(dest / f'{stem}_{filename}', img)
            row = dict(scene=scene, target=key, views=len(scores), **average(scores))
            row['iou_delta_pp'] = row['iou'] - spec['expected_percent']['iou']
            objects.append(row)
            print(f"{scene:10} {key:25} IoU {row['iou']:6.2f}  Acc {row['accuracy']:6.2f}  "
                  f"vs recorded {row['iou_delta_pp']:+.4f} pp", flush=True)
        scenes.append(dict(scene=scene, paper_miou=PAPER[scene],
                           **average([row for row in objects if row['scene'] == scene])))
    if not args.scene:
        scenes.append(dict(scene='mean', paper_miou=91., **average(scenes)))
    for row in scenes:
        row['delta_pp'] = row['iou'] - row['paper_miou']
        print(f"{row['scene']:10} mIoU {row['iou']:.2f}%   mAcc {row['accuracy']:.2f}%   "
              f"paper mIoU {row['paper_miou']:.1f}%")
    write_csv(out / 'views.csv', views)
    write_csv(out / 'objects.csv', objects)
    write_csv(out / 'scores.csv', scenes)
    (out / 'prompts.txt').write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{len(objects)} objects, {len(views)} masks, output {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path.home() / 'Data/lerf-mask')
    parser.add_argument('--models', type=Path, help='Defaults to <dataset>/sago/fastgs/models')
    parser.add_argument('--download-scenes', action='store_true', help='Fetch all three models if the root is absent')
    parser.add_argument('--prompts', type=Path, default=PROMPTS)
    parser.add_argument('--output', type=Path, help='Defaults to a new folder under <dataset>/sago/results')
    parser.add_argument('--scene', choices=list(PAPER))
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    replay(parser.parse_args())


if __name__ == '__main__':
    main()
