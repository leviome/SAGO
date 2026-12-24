"""NVOS metrics, camera mapping, cancellation, and lossless audit output."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from backend.engine import Cancelled, Engine
from desktop.engine import DesktopEngine
from desktop.nvos import Evaluation, Session, comparison_images, resolve_camera, scene_name, score, tuned_prompt


class NvosTests(unittest.TestCase):
    def test_tuned_prompt_is_optional_and_specific_to_the_model(self):
        with tempfile.TemporaryDirectory() as folder:
            scene = Path(folder)/'fern'
            entries = [dict(img_name='IMG_4027'), dict(img_name='IMG_4033')]
            def read():
                return tuned_prompt(scene, 'fern', entries, 'matching')
            self.assertIsNone(read())
            spec = dict(camera='IMG_4033', box=[[3, 20], [970, 750]], level=3,
                        gaussian_fingerprint='matching')
            def save(**changes):
                data = dict(targets=dict(fern=dict(spec, **changes)))
                (scene.parent/'nvos_prompts.json').write_text(json.dumps(data))
            save()
            self.assertEqual(read()['view'], dict(preset=1))
            free = dict(yaw=1, pitch=2, radius=30, up=[0,1,0], target=[1,2,4], fov=45)
            save(view=dict(free, preset=0))
            self.assertEqual(read()['view'], free)
            for changes in (dict(gaussian_fingerprint='other'), dict(camera='IMG_4027'), dict(camera='img_4027'),
                            dict(camera='absent'), dict(box=[[0,0],[1008,756]]), dict(level=4)):
                save(**changes)
                self.assertIsNone(read())

    def test_binary_comparison_matches_scoring_and_bgr_file_colors(self):
        gt = np.array([[0, 1, 1], [0, 0, 1]], bool)
        pred = np.array([[1, 0, 1], [0, 0, 0]], bool)
        metrics = score(pred, gt)
        self.assertEqual((metrics['false_positive'], metrics['false_negative'], metrics['intersection']), (1, 2, 1))
        for photo in (None, np.full((2, 3, 3), 127, np.uint8)):
            images = comparison_images(pred, gt, photo)
            np.testing.assert_array_equal(images['gt.png'], gt*255)
            np.testing.assert_array_equal(images['prediction.png'], pred*255)
            for name in ('errors.png', 'comparison.png'):
                pixels = images[name]
                self.assertEqual(pixels.dtype, np.uint8)
                self.assertEqual(list(pixels[0].argmax(axis=1)), [2, 0, 1])
            self.assertFalse(images['errors.png'][1, 0].any())
            self.assertEqual(np.count_nonzero(images['errors.png']), metrics['union'])
        self.assertFalse(comparison_images(gt, gt)['errors.png'][:, :, [0, 2]].any())

    def test_camera_browsing_never_moves_evaluation_camera(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = DesktopEngine('unused', folder)
            ref, test, free = object(), object(), object()
            engine.evaluation = SimpleNamespace(input_camera=ref, test=test)
            self.assertIs(engine.camera(), ref)
            with patch.object(Engine, 'update_view', side_effect=ValueError):
                with self.assertRaises(ValueError):
                    engine.update_view({'radius': -1})
            self.assertIs(engine.camera(), ref)
            with patch.object(Engine, 'update_view'), patch.object(Engine, 'camera', return_value=free):
                engine.update_view({'yaw': 5})
                self.assertIs(engine.camera(), free)
            self.assertIs(engine.evaluation.test, test)

    def test_full_scene_retry_keeps_nvos_aspect_and_does_not_clip_to_last_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = DesktopEngine('unused', folder)
            engine.evaluation = object()
            engine.view = dict(size=768, aspect=1.7)
            engine.selection = object()
            with patch.object(engine, 'freeze') as freeze:
                engine.execute('capture', dict(full_scene=True, aspect=1.7, render_size=768),
                               None, threading.Event())
                freeze.assert_called_once_with(foreground=False)
                self.assertEqual(engine.dimensions(engine.view), (1008, 756))
                engine.execute('capture', {}, None, threading.Event())
                freeze.assert_called_with(foreground=True)

    def test_foreground_iou_and_full_image_accuracy(self):
        metrics = score([[1, 1], [0, 0]], [[1, 0], [1, 0]])
        self.assertAlmostEqual(metrics['iou'], 100/3)
        self.assertEqual(metrics['recall'], 50)
        self.assertEqual(metrics['accuracy'], 50)
        self.assertEqual(score([[0]], [[1]])['iou'], 0)
        with self.assertRaises(ValueError):
            score([[1]], [[0]])
        with self.assertRaises(ValueError):
            score([[1, 1]], [[1]])

    def test_mapping_uses_names_before_numbered_aliases(self):
        entries = [dict(img_name='image012'), dict(img_name='IMG_4038.JPG')]
        self.assertEqual(resolve_camera(entries, 'IMG_4038', 'image012'), 1)
        self.assertEqual(resolve_camera(entries[:1], 'IMG_4038', 'image012'), 0)
        self.assertEqual(scene_name('horns_left'), scene_name('horns_center'))
        with self.assertRaises(ValueError):
            resolve_camera(entries, 'IMG_4027', 'image001')
        with self.assertRaises(ValueError):
            resolve_camera(entries * 2, 'IMG_4038', 'image012')
        with self.assertRaises(ValueError):
            scene_name('../fern')

    def test_unavailable_mask_blocks_only_the_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'missing mask'):
                Evaluation(folder, Path(folder)/'fern', 'fern', None)

    def test_aggregate_uses_latest_and_retains_every_successful_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            session = Session(folder, ())
            cancel = threading.Event()
            def submit(target, iou, accuracy):
                return session.save(dict(target=target, metrics=dict(iou=iou, accuracy=accuracy)),
                                    {'prediction.png': np.ones((4,4), np.uint8)},
                                    np.array([True, False]), cancel)
            first = submit('horns_left', 5, 10)
            submit('horns_center', 80, 95)
            last = submit('horns_left', 60, 85)
            self.assertEqual((last['miou'], last['macc'], last['completed']), (70, 90, 2))
            self.assertEqual(json.loads((session.folder / first['record']).read_text())['metrics']['iou'], 5)
            with (session.folder/'scores.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)
            cancel.set()
            with self.assertRaises(Cancelled):
                submit('fern', 100, 100)
            self.assertEqual(len(session.rows), 3)
            self.assertEqual(len(list(session.folder.glob('*/record.json'))), 3)

    def test_preview_history_is_copied_and_only_tracks_success(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = DesktopEngine('unused', folder)
            engine.evaluation = object()
            engine.capture = dict(prompt_history=[])
            points = dict(box=[[1, 2], [12, 31]], foreground=[])
            with patch.object(Engine, 'preview', return_value={}):
                engine.preview(points)
                points['foreground'].append([5, 8])
                engine.preview(points)
            with patch.object(Engine, 'preview', side_effect=ValueError):
                with self.assertRaises(ValueError):
                    engine.preview({})
            history = engine.capture['prompt_history']
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]['foreground'], [])
            self.assertEqual(history[1]['foreground'], [[5, 8]])

    def test_regular_scene_and_failed_segment_never_score(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = DesktopEngine('unused', folder)
            event = threading.Event()
            with patch.object(Engine, 'apply', return_value=dict(selected=12)):
                self.assertEqual(engine.apply({}, None, event), dict(selected=12))
            with patch.object(Evaluation, 'evaluate') as evaluate:
                engine.evaluation = Evaluation.__new__(Evaluation)
                with patch.object(Engine, 'apply', side_effect=Cancelled):
                    with self.assertRaises(Cancelled):
                        engine.apply({}, None, event)
                evaluate.assert_not_called()
