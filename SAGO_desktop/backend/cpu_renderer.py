"""CPU Gaussian inference for the desktop, independent of CUDA and camlab."""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import platform

import numpy as np
import torch

from gs.utils.sh_utils import eval_sh


class Camera:
    def __init__(self, cam):
        self.view = cam.world_view_transform
        self.focal = self.view.new_tensor([cam.K[0, 0], cam.K[1, 1]])
        self.center = self.view.new_tensor([cam.image_width-1, cam.image_height-1]) / 2

    def unproject(self, pixels, depth):
        xy = (pixels-self.center) / self.focal * depth[:, None]
        points = torch.cat([xy, depth[:, None]], dim=1)
        inverse = self.view.inverse()
        return points @ inverse[:3, :3] + inverse[3, :3]

    def prune_gaussians_by_mask(self, model, mask, keep_out_screen):
        points = model.get_xyz @ self.view[:3, :3] + self.view[3, :3]
        pixels = ((points[:, :2] / points[:, 2:] * self.focal + self.center) + .5).floor().long()
        x, y = pixels.unbind(1)
        height, width = mask.shape
        inside = (points[:, 2] > .2) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        keep = torch.full_like(inside, keep_out_screen)
        keep[inside] = mask[y[inside], x[inside]].bool()
        return keep


def load_3dgs_camera(cam, device='cpu'):
    return Camera(cam)


@lru_cache(maxsize=1)
def library():
    filename = f'splat-{platform.machine()}.dylib' if platform.system() == 'Darwin' else 'splat.so'
    path = Path(__file__).with_name(filename)
    lib = ctypes.CDLL(str(path))
    f32 = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
    i32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    lib.project.argtypes = [ctypes.c_int]*3 + [ctypes.c_float]*3 + [f32]*6
    lib.composite.argtypes = [ctypes.c_int]*4 + [i32] + [f32]*5 + [i32]
    lib.project.restype = lib.composite.restype = None
    return lib


def array(tensor, shape):
    data = np.ascontiguousarray(tensor.detach().numpy(), dtype=np.float32)
    if data.shape != shape:
        raise ValueError(f'Expected array of shape {shape}, got {data.shape}')
    return data


@torch.no_grad()
def render_simple(viewpoint_camera, pc, *, bg_color=None, bg='black', scaling_modifier=1.,
                  extra_gau_mask=None, show_gau=False, override_color=None,
                  make_topk=False, render_mask=False, **options):
    cam = viewpoint_camera
    w, h = cam.image_width, cam.image_height
    n = len(pc.get_xyz)
    if not (0 < w <= 16384 and 0 < h <= 16384 and n < 2**31):
        raise ValueError('Unsupported scene or image size')
    lib = library()
    opacity = pc.get_opacity.reshape(n)
    if show_gau:
        opacity = torch.full_like(opacity, 10)
    if extra_gau_mask is not None:
        opacity = opacity.masked_fill(~extra_gau_mask, 0)
    opacity = array(opacity, (n,))
    projected = np.empty((n, 8), np.float32)
    lib.project(n, w, h, cam.K[0, 0], cam.K[1, 1], scaling_modifier,
                array(cam.world_view_transform, (4, 4)), array(pc.get_xyz, (n, 3)),
                array(pc.get_rotation, (n, 4)), array(pc.get_scaling, (n, 3)), opacity, projected)
    visible = np.flatnonzero(projected[:, 2] > 0)
    order = visible[np.argsort(projected[visible, 2], kind='stable')].astype(np.int32)

    if render_mask or make_topk:
        colors = torch.full((n, 3), .5)
    elif override_color is not None:
        colors = override_color
    else:
        colors = torch.zeros((n, 3))
        # Bound peak memory on laptops with unified memory. Avoid concatenating
        # the full scene's SH coefficients just to shade a narrow field of view.
        for start in range(0, len(visible), 131072):
            ids = torch.from_numpy(visible[start:start+131072])
            direction = torch.nn.functional.normalize(pc.get_xyz[ids] - cam.camera_center)
            sh = torch.cat([pc._features_dc[ids], pc._features_rest[ids]], dim=1)
            colors[ids] = (eval_sh(pc.active_sh_degree, sh.transpose(1, 2), direction) + .5).clamp_min(0)
    colors = array(colors, (n, 3))
    if bg_color is None:
        bg_color = torch.full((3,), float(bg == 'white'))
    background = array(bg_color, (3,))
    output = np.zeros((h, w, 5), dtype=np.float32)
    owners = np.full((h, w), -1, dtype=np.int32)

    def band(bounds):
        lib.composite(len(order), w, *bounds, order, projected, colors, opacity,
                      background, output, owners)

    workers = min(8, os.cpu_count() or 1, max(1, h//64))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(band, [(h*i//workers, h*(i+1)//workers) for i in range(workers)]))
    result = torch.from_numpy(output).permute(2, 0, 1)
    if render_mask:
        return {'mask': result[:3]}
    return {'render': result[:3], 'depth': result[3:4],
            'gs_per_pixel': torch.from_numpy(owners)[None]}
