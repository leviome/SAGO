"""Portable FastGS replay data and CLI guards. No GPU or external downloads."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from desktop import nvos
from scripts import replay_nvos as replay


class ReplayTests(unittest.TestCase):
    def test_all_prompts_resolve_by_camera_name_and_preserve_recorded_means(self):
        data = replay.read_prompts(nvos.FASTGS_PROMPTS)
        with tempfile.TemporaryDirectory() as root:
            for key, spec in data['targets'].items():
                with self.subTest(target=key):
                    test = spec['evaluation_camera']
                    self.assertEqual(test['image'], nvos.TARGETS[key][2])
                    entries = [dict(img_name=name) for name in (test['image'], spec['camera'])]
                    scene = Path(root) / nvos.scene_name(key)
                    preset = nvos.tuned_prompt(scene, key, entries, spec['gaussian_fingerprint'])
                    self.assertEqual(preset['view'], spec.get('view', dict(preset=1)))
                    self.assertEqual(preset['box'], spec['box'])
                    self.assertEqual(preset['level'], spec['level'])
                    camera = spec['input_camera']
                    self.assertFalse(np.allclose(camera['camera_to_world'], test['camera_to_world']))
                    with patch.object(nvos, 'pose_record', return_value=camera):
                        replay.check_camera(key, None, camera)
                        with self.assertRaises(ValueError):
                            replay.check_camera(key, None, test)
                    with self.assertRaisesRegex(ValueError, 'fingerprint'):
                        nvos.resolve_prompt(spec, key, entries, 'different-model')
        for metric, mean in [('iou', 'miou'), ('accuracy', 'macc'), ('recall', 'mean_recall')]:
            scores = [x['expected_percent'][metric] for x in data['targets'].values()]
            self.assertAlmostEqual(np.mean(scores), data['expected_percent'][mean], places=5)

    def test_download_rejects_wrong_bytes_and_leaves_existing_models_alone(self):
        with tempfile.TemporaryDirectory() as root:
            models = Path(root) / 'models'
            with patch('scripts.scene_archive.urlopen', return_value=io.BytesIO(b'incomplete')) as download:
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    replay.download_models(models)
                self.assertFalse(models.exists())
                models.mkdir()
                (models / 'existing').write_text('keep')
                replay.download_models(models)
                download.assert_called_once()
                self.assertEqual((models / 'existing').read_text(), 'keep')
