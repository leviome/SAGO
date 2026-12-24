"""Regression checks for the LERF-Mask replay and its fixed evaluation split."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts.scene_archive import install_scenes

from scripts.replay_lerf import PROMPTS, COUNTS, METRICS, average, validate


class LerfTests(unittest.TestCase):
    def test_average_gives_objects_equal_weight(self):
        def row(value):
            return dict.fromkeys(METRICS, value)
        self.assertEqual(average([average([row(20), row(40)]), average([row(90)])]), row(60))

    def test_download_installs_verified_model_root(self):
        content = io.BytesIO()
        with ZipFile(content, 'w') as z:
            z.writestr('fastgs/models/ramen/cameras.json', '[]')
        digest = hashlib.sha256(content.getvalue()).hexdigest()
        content.seek(0)
        with tempfile.TemporaryDirectory() as tmp, patch('scripts.scene_archive.urlopen', return_value=content):
            dest = Path(tmp) / 'chosen'
            install_scenes(dest, 'https://example.org/models.zip', digest, 'fastgs/models')
            self.assertEqual((dest / 'ramen/cameras.json').read_text(), '[]')

    def test_completeness_and_prompt_validation(self):
        for name in ('lerf_fastgs.txt', 'lerf_first.txt', 'lerf_variable.txt'):
            with self.subTest(name=name):
                self.check_prompts(json.loads(PROMPTS.with_name(name).read_text(encoding='utf-8')))

    def check_prompts(self, data):
        self.assertEqual(set(COUNTS), set(data['scenes']))
        for scene, info in data['scenes'].items():
            with self.subTest(scene=scene), tempfile.TemporaryDirectory() as tmp:
                masks = Path(tmp)
                cameras = {}
                count = 0
                for key, target in info['targets'].items():
                    c = target['camera']
                    cameras[c['img_name']] = c.copy()
                    for view in target['views']:
                        name = f'test_{view}'
                        cameras[name] = dict(img_name=name)
                        path = masks / str(view) / (key + '.png')
                        path.parent.mkdir(exist_ok=True)
                        path.touch()
                        count += 1
                self.assertEqual((len(info['targets']), count), COUNTS[scene])
                entries = list(cameras.values())[::-1]
                validate(scene, info, entries, masks)

                def invalid():
                    with self.assertRaises(ValueError):
                        validate(scene, info, entries, masks)

                old = c['img_name']
                c['img_name'] = name
                invalid()
                c['img_name'] = old
                target['box'][0] = -1
                invalid()
                target['box'][0] = 0
                path.unlink()
                invalid()


if __name__ == '__main__':
    unittest.main()
