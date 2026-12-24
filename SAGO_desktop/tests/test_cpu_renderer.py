"""Exercise the actual Mac renderer without requiring GPU hardware or a scene."""
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from backend import cpu_renderer as cpu
from gs.scene.cameras import CustomCam
from gs.scene.gaussian_model import GaussianModel


@unittest.skipUnless(shutil.which('cc'), 'C compiler required for CPU renderer tests')
class CpuRendererTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        source = Path(cpu.__file__).with_name('splat.c')
        target = Path(directory.name)/'test.so'
        subprocess.run(['cc', '-O2', '-std=c11', '-fPIC',
                        '-dynamiclib' if sys.platform == 'darwin' else '-shared',
                        source, '-lm', '-o', target], check=True)
        native = cpu.ctypes.CDLL(str(target))
        cpu.library.cache_clear()
        with patch.object(cpu.ctypes, 'CDLL', return_value=native):
            cpu.library()
        cls.addClassCleanup(cpu.library.cache_clear)

    def setUp(self):
        self.camera = CustomCam(129, 129, math.pi/2, math.pi/2, torch.eye(4))
        self.camera.camera_center = torch.zeros(3)
        self.pc = pc = GaussianModel(0, True)
        # Back splat, front splat, and one behind the camera.
        pc._xyz = torch.tensor([[0., 0., 4.], [0., 0., 2.], [0., 0., -1.]])
        pc._rotation = torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1)
        pc._scaling = torch.tensor([[.15, .03, .05]]).log().repeat(3, 1)
        pc._opacity = torch.zeros(3, 1)
        pc._features_dc = torch.zeros(3, 1, 3)
        pc._features_rest = torch.zeros(3, 0, 3)

    def test_color_depth_and_first_contributor(self):
        result = cpu.render_simple(self.camera, self.pc, override_color=torch.eye(3))
        torch.testing.assert_close(result['render'][:, 64, 64], torch.tensor([.25, .5, 0.]))
        self.assertAlmostEqual(result['depth'][0, 64, 64].item(), 8/3, places=5)
        self.assertEqual(result['gs_per_pixel'][0, 64, 64], 1)
        self.assertEqual(result['gs_per_pixel'][0, 0, 0], -1)

    def test_visibility_and_original_indices(self):
        rendered = cpu.render_simple(self.camera, self.pc, bg='white',
                                     extra_gau_mask=torch.tensor([True, False, True]))
        self.assertEqual(rendered['gs_per_pixel'][0, 64, 64], 0)
        self.assertEqual(rendered['depth'][0, 64, 64], 4.)
        torch.testing.assert_close(rendered['render'][:, 64, 64], torch.full((3,), .75))
        self.assertTrue((rendered['render'][:, 0, 0] == 1).all())

    def test_quaternion_rotates_anisotropic_splat(self):
        def red():
            return cpu.render_simple(self.camera, self.pc)['render'][0]
        horizontal = red()
        self.pc._rotation[:] = torch.tensor([1., 0., 0., 1.])
        vertical = red()
        self.assertGreater(horizontal[64, 70], horizontal[70, 64])
        torch.testing.assert_close(horizontal.T, vertical, atol=1e-5, rtol=1e-5)

    def test_projection_and_frustum_agree_at_pixel_centers(self):
        pose = torch.eye(4)
        pose[:3, 3] = torch.tensor([2., 1., -3.])
        camera = cpu.Camera(CustomCam(130, 80, .9, 1.2, pose))
        pixels = torch.tensor([[4., 70.], [62., 32.], [132., 0.]])
        self.pc._xyz = camera.unproject(pixels, torch.tensor([3., 2., 4.]))
        mask = torch.zeros((80, 130), dtype=torch.bool)
        mask[32, 62] = True
        for outside in (False, True):
            self.assertEqual(camera.prune_gaussians_by_mask(self.pc, mask, outside).tolist(),
                             [False, True, outside])

    def test_gaussian_ply_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'test.ply')
            self.pc.save_ply(path)
            loaded = GaussianModel(3, True)
            loaded.load_ply(path, device='cpu')
            self.assertEqual(loaded.active_sh_degree, 0)
            torch.testing.assert_close(loaded.get_xyz, self.pc.get_xyz)
            torch.testing.assert_close(loaded.get_rotation, self.pc.get_rotation)
