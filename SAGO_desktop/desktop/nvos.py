"""NVOS reference cameras, novel-view scoring and per-session records."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
import uuid

import numpy as np

from backend.runtime import DEVICE

FASTGS_PROMPTS = Path(__file__).with_name('nvos_fastgs.txt')
WIDTH, HEIGHT = 1008, 756
# Reference filename, LLFF camera alias, target filename, target alias, box, SAM2 level.
# The aliases refer to the numbered LLFF workspace images (zero based).
TARGETS = {
    'fern': ('IMG_4038', 'image012', 'IMG_4027', 'image001', [[68, 0], [1007, 717]], 0),
    'flower': ('IMG_2983', 'image021', 'IMG_2962', 'image000', [[240, 65], [785, 585]], 0),
    'fortress': ('IMG_1821', 'image021', 'IMG_1800', 'image000', [[382, 115], [726, 608]], 0),
    'horns_center': ('DJI_20200223_163055_437', None, 'DJI_20200223_163024_597', None,
                     [[275, 0], [729, 668]], 0),
    'horns_left': ('DJI_20200223_163055_437', None, 'DJI_20200223_163024_597', None,
                   [[0, 278], [262, 623]], 3),
    'leaves': ('IMG_3011', 'image013', 'IMG_2997', 'image000', [[409, 344], [674, 648]], 2),
    'orchids': ('IMG_4479', 'image012', 'IMG_4480', 'image013', [[218, 57], [871, 643]], 0),
    'trex': ('DJI_20200223_163607_906', None, 'DJI_20200223_163619_411', None,
             [[193, 122], [1007, 549]], 0),
}


def scene_name(target):
    if target not in TARGETS:
        raise ValueError(f'Unknown NVOS object: {target}')
    return target.split('_')[0]


def resolve_camera(entries, stem, alias):
    for name in (stem, alias):
        if not name:
            continue
        matches = [i for i, c in enumerate(entries)
                   if Path(str(c.get('img_name', ''))).stem.casefold() == name.casefold()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f'NVOS: ambiguous camera {name}')
    raise ValueError(f'NVOS: missing camera {stem} in cameras.json')


def resolve_prompt(spec, target, entries, fingerprint):
    """Resolve a single prompt against the loaded model, without trusting array order."""
    if spec['gaussian_fingerprint'] != fingerprint:
        raise ValueError(f'{target}: Gaussian fingerprint mismatch. Use the matching FastGS model.')
    index = resolve_camera(entries, spec['camera'], None)
    if index == resolve_camera(entries, *TARGETS[target][2:4]):
        raise ValueError(f'{target}: the evaluation camera cannot be used for prompting')
    (x0, y0), (x1, y1) = spec['box']
    level = spec['level']
    if (not all(type(v) is int for v in (x0, y0, x1, y1, level))
            or not (0 <= x0 < x1 < WIDTH and 0 <= y0 < y1 < HEIGHT and 0 <= level <= 3)):
        raise ValueError(f'{target}: invalid box or SAM2 level')
    view = dict(preset=index)
    if 'view' in spec:
        # Only camera geometry may be restored. Engine.update_view validates ranges.
        v = spec['view']
        view = {k: float(v[k]) for k in ('radius', 'yaw', 'pitch', 'fov')}
        for k in ('up', 'target'):
            if not isinstance(v[k], list) or len(v[k]) != 3:
                raise ValueError(f'{target}: invalid camera {k}')
            view[k] = [float(x) for x in v[k]]
    return dict(view=view, box=spec['box'], level=level)


def tuned_prompt(scene, target, entries, fingerprint):
    """A local preset may override the bundled FastGS example."""
    path = scene.parent / 'nvos_prompts.json'
    try:
        if not path.is_file():
            path = FASTGS_PROMPTS
        spec = json.loads(path.read_text(encoding='utf-8'))['targets'][target]
        return resolve_prompt(spec, target, entries, fingerprint)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, IndexError):
        # Incompatible optional presets must not prevent manual evaluation.
        return None


def exact_camera(entry):
    import torch
    from gs.scene.cameras import CustomCam
    pose = torch.eye(4, device=DEVICE)
    pose[:3, :3] = torch.tensor(entry['rotation'])
    pose[:3, 3] = torch.tensor(entry['position'])
    fovx = 2 * math.atan(0.5 * entry['width'] / entry['fx'])
    fovy = 2 * math.atan(0.5 * entry['height'] / entry['fy'])
    cam = CustomCam(WIDTH, HEIGHT, fovy, fovx, pose, image_name=entry['img_name'])
    cam.camera_center = pose[:3, 3]
    return cam


def pose_record(cam):
    width, height = cam.image_width, cam.image_height
    world_to_camera = cam.world_view_transform.T.detach().cpu().double().numpy()
    return dict(image=getattr(cam, 'image_name', ''), width=width, height=height,
                fx=width / (2 * math.tan(cam.FoVx / 2)), fy=height / (2 * math.tan(cam.FoVy / 2)),
                cx=width / 2, cy=height / 2, near=cam.znear, far=cam.zfar,
                world_to_camera=world_to_camera.tolist(),
                camera_to_world=np.linalg.inv(world_to_camera).tolist())


def score(prediction, truth):
    pred, gt = np.asarray(prediction, bool), np.asarray(truth, bool)
    if pred.shape != gt.shape or gt.ndim != 2 or not gt.any():
        raise ValueError('NVOS: invalid ground truth or mask size')
    intersection = int((pred & gt).sum())
    union = int((pred | gt).sum())
    return dict(iou=100 * intersection / union, accuracy=float((pred == gt).mean() * 100),
                recall=100 * intersection / int(gt.sum()),
                false_positive=int((pred & ~gt).sum()), false_negative=int((gt & ~pred).sum()),
                intersection=intersection, union=union, pixels=int(gt.size))


def comparison_images(pred, gt, photo=None):
    """Use the same binary masks as scoring. All output colors are OpenCV BGR."""
    missed, overlap, extra = gt & ~pred, gt & pred, pred & ~gt
    errors = np.stack([missed, overlap, extra], axis=2).astype(np.uint8) * 255
    if photo is None:
        overlay = np.full_like(errors, (31, 25, 20))
    else:
        import cv2
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        overlay = cv2.cvtColor(gray // 2, cv2.COLOR_GRAY2BGR)
    overlay[overlap] = overlay[overlap] // 2 + np.array([90, 135, 22], np.uint8)
    overlay[extra] = (81, 62, 255)
    overlay[missed] = (255, 158, 49)
    return {'errors.png': errors, 'comparison.png': overlay,
            'gt.png': gt.astype(np.uint8) * 255, 'prediction.png': pred.astype(np.uint8) * 255}


class Session:
    """One entry per completed attempt, one latest score per object in the mean."""
    def __init__(self, output, roots):
        self.roots = roots
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        self.folder = Path(output) / 'NVOS' / f'{stamp}-{uuid.uuid4().hex[:8]}'
        self.latest = {}
        self.rows = []

    def summary(self, row):
        latest = {**self.latest, row['target']: row}
        return dict(completed=len(latest), total=len(TARGETS),
                    miou=sum(r['iou'] for r in latest.values()) / len(latest),
                    macc=sum(r['accuracy'] for r in latest.values()) / len(latest))

    def save(self, record, images, selection, cancel):
        import cv2
        from backend.engine import Cancelled
        self.folder.mkdir(exist_ok=True, parents=True)
        key = record['target']
        attempt = len(self.rows) + 1
        name = f'{attempt:03d}-{key}'
        row = dict(attempt=attempt, target=key, iou=record['metrics']['iou'],
                   accuracy=record['metrics']['accuracy'], record=f'{name}/record.json')
        row.update(self.summary(row))
        record.update(summary=row, timestamp_utc=datetime.now(timezone.utc).isoformat())
        dest = self.folder / name
        with tempfile.TemporaryDirectory(dir=self.folder) as stage:
            tmp = Path(stage)
            for filename, image in images.items():
                if not cv2.imwrite(str(tmp / filename), image):
                    raise OSError(f'NVOS: unable to write {filename}')
            np.savez_compressed(tmp / 'selection.npz', selected=selection)
            (tmp / 'record.json').write_text(json.dumps(record, ensure_ascii=False, indent=2,
                                                         allow_nan=False), encoding='utf-8')
            with (tmp / 'scores.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
                writer.writerows([*self.rows, row])
            if cancel.is_set():
                raise Cancelled('NVOS: cancelled')
            tmp.rename(dest)
        self.rows.append(row)
        self.latest[key] = row
        result = dict(row, folder=str(dest), session=str(self.folder), metrics=record['metrics'])
        try:
            (dest / 'scores.csv').replace(self.folder / 'scores.csv')
        except OSError as exc:
            result['warning'] = str(exc)
        return result


class Evaluation:
    def __init__(self, root, scene, target, session):
        import cv2
        self.target = target
        self.session = session
        self.scene = Path(scene).expanduser().resolve()
        if self.scene.name != scene_name(target):
            raise ValueError(f'NVOS: expected scene {scene_name(target)}')
        ref, alias, test, test_alias, box, level = TARGETS[target]
        self.preset = dict(target=target, box=box, level=level)
        root = Path(root).expanduser().resolve()
        masks = root / 'masks' if (root / 'masks').is_dir() else root / 'llff/masks'
        self.mask_path = masks / target / f'{test}_mask.png'
        if not self.mask_path.is_file():
            raise ValueError(f'NVOS: missing mask {self.mask_path}')
        gt = cv2.imread(str(self.mask_path), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise ValueError(f'NVOS: unreadable mask {self.mask_path}')
        self.truth = cv2.resize(gt, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) > 127
        self.test_photo = None
        if not self.truth.any():
            raise ValueError(f'NVOS: empty mask {self.mask_path}')
        entries = json.loads((self.scene / 'cameras.json').read_text(encoding='utf-8'))
        self.ref_entry = entries[resolve_camera(entries, ref, alias)]
        self.test_entry = entries[resolve_camera(entries, test, test_alias)]
        self.reference = exact_camera(self.ref_entry)
        self.test = exact_camera(self.test_entry)
        # Browsing changes only the input camera. The scoring camera stays fixed.
        self.input_camera = self.reference

    def evaluate(self, engine, capture, data, result, cancel):
        import cv2
        with engine.torch.no_grad():
            colors = engine.selection[:, None].expand(-1, 3).float().contiguous()
            # All Gaussians participate in occlusion. Display filters never enter scoring.
            pred = engine.render_simple(self.test, engine.model, override_color=colors)['render'][0]
            pred = pred.detach().cpu().numpy() > .5
        metrics = score(pred, self.truth)
        # A masks-only dataset still supports a color-coded comparison.
        if self.test_photo is None:
            stem = self.mask_path.stem.removesuffix('_mask')
            for suffix in ('.JPG', '.jpg', '.jpeg', '.png', '.PNG'):
                path = self.mask_path.with_name(stem + suffix)
                if path.is_file():
                    photo = cv2.imread(str(path))
                    if photo is not None:
                        self.test_photo = cv2.resize(photo, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                        break
        level = int(data.get('level', 0))
        initial = capture['masks'][level].detach().cpu().numpy() > 0
        prompt = capture['prompt_history'][-1]
        bgr = cv2.cvtColor(capture['rgb'], cv2.COLOR_RGB2BGR)
        overlay = bgr.copy()
        overlay[initial] = overlay[initial] * .5 + np.array([78, 105, 23])
        if prompt['box']:
            corners = np.rint(prompt['box']).astype(int).tolist()
            cv2.rectangle(overlay, *corners, (255, 198, 46), 2)
        for kind, color in [('foreground', (255, 230, 34)), ('background', (26, 22, 255))]:
            for x, y in prompt[kind]:
                point = (round(x), round(y))
                cv2.circle(overlay, point, 6, (0, 0, 0), -1)
                cv2.circle(overlay, point, 4, color, -1)
        images = {
            'input.png': bgr, 'prompt.png': overlay,
            'initial.png': initial.astype(np.uint8) * 255,
            **comparison_images(pred, self.truth, self.test_photo),
        }
        record = dict(target=self.target, scene=str(self.scene), ply=str(engine.scene_path),
                      ground_truth=str(self.mask_path),
                      gaussian_fingerprint=engine.gaussian_fingerprint, gaussian_count=len(engine.selection),
                      selected=int(engine.selection.sum()), checkpoint=str(engine.checkpoint), device=DEVICE,
                      input_camera=pose_record(capture['cam']), evaluation_camera=pose_record(self.test),
                      reference_camera=pose_record(self.reference), up=engine.view['up'],
                      prompt=prompt, previews=capture['prompt_history'],
                      level=level, capture_scope='foreground' if capture['restricted'] else 'all',
                      operation=data.get('operation', 'set'), padding=int(data.get('padding', 2)),
                      background=engine.background_color, adversarial_background=data.get('adversarial_background', True),
                      drone_views=result['route'], timing=result['timing'], threshold=.5, metrics=metrics)
        return self.session.save(record, images, engine.selection.detach().cpu().numpy(), cancel)
