"""Full Gaussian attributes and conventional XYZ/RGB points for a saved object."""
import json
from pathlib import Path
import struct
from urllib.parse import quote
import zipfile

import numpy as np
from plyfile import PlyData, PlyElement


def file_record(output, path, kind):
    path = Path(path)
    relative = path.relative_to(output).as_posix()
    return dict(kind=kind, filename=path.name, saved_path=str(path.resolve()),
        download='/downloads/'+quote(relative, safe='/')+'?filename='+quote(path.name, safe=''))


def write_point_cloud_glb(path, xyz, dc):
    """Write scene-space Gaussian centers as one unindexed glTF POINTS primitive."""
    xyz = np.ascontiguousarray(xyz, dtype='<f4')
    if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(dc).all():
        raise ValueError('Invalid object coordinates or colors for asset export')
    # Match tag_widget.py's GLB vertex colors.
    colors = np.ascontiguousarray(np.clip((dc + 1) / 2, 0, 1), dtype='<f4')
    binary_length = xyz.nbytes + colors.nbytes
    vec3 = dict(componentType=5126, count=len(xyz), type='VEC3')
    document = {
        'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0}],
        'meshes': [{'primitives': [{'mode': 0, 'attributes': {'POSITION': 0, 'COLOR_0': 1},
                                    'material': 0}]}],
        'extensionsUsed': ['KHR_materials_unlit'],
        'materials': [{'extensions': {'KHR_materials_unlit': {}}}],
        'accessors': [dict(vec3, bufferView=0, min=xyz.min(axis=0).tolist(), max=xyz.max(axis=0).tolist()),
                      dict(vec3, bufferView=1)],
        'bufferViews': [dict(buffer=0, byteLength=xyz.nbytes, target=34962),
                        dict(buffer=0, byteOffset=xyz.nbytes, byteLength=colors.nbytes, target=34962)],
        'buffers': [{'byteLength': binary_length}],
    }
    metadata = json.dumps(document, allow_nan=False, separators=(',', ':')).encode('utf-8')
    metadata += b' ' * (-len(metadata) % 4)
    # GLB header (12 bytes) and two chunk headers (8 bytes each).
    total_length = 28 + len(metadata) + binary_length
    if total_length > 0xffffffff:
        raise ValueError('Point cloud exceeds the 4 GiB GLB file size limit')
    pending = path.with_suffix('.glb.tmp')
    try:
        with pending.open('wb') as output:
            output.write(struct.pack('<4sII', b'glTF', 2, total_length))
            output.write(struct.pack('<I4s', len(metadata), b'JSON'))
            output.write(metadata)
            output.write(struct.pack('<I4s', binary_length, b'BIN\0'))
            output.write(memoryview(xyz))
            output.write(memoryview(colors))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def save_object_assets(engine, selection, folder, cancel):
    from backend.mesh_export import check_cancel
    check_cancel(cancel)
    with engine.torch.no_grad():
        target = engine.utils.masking_for_fg(engine.model, selection.clone())
        target.save_ply(str(folder/'gaussians.ply'))
        check_cancel(cancel)
        xyz = target.get_xyz.detach().cpu().numpy()
        dc = target._features_dc.detach().cpu().numpy()[:, 0, :]
        # The degree-zero spherical harmonic is view-independent RGB.
        rgb = np.rint(np.clip(.5 + .28209479177387814*dc, 0, 1)*255).astype(np.uint8)
        if not np.isfinite(xyz).all() or not np.isfinite(dc).all():
            raise ValueError('Invalid object coordinates or colors for asset export')
        vertices = np.empty(len(xyz), dtype=[(key, '<f4') for key in ('x','y','z')]+
            [(key, 'u1') for key in ('red','green','blue')])
        for axis, key in enumerate(('x','y','z')):
            vertices[key] = xyz[:, axis]
        for channel, key in enumerate(('red','green','blue')):
            vertices[key] = rgb[:, channel]
        PlyData([PlyElement.describe(vertices, 'vertex')], text=False).write(str(folder/'point_cloud.ply'))
        check_cancel(cancel)
        write_point_cloud_glb(folder/'point_cloud.glb', xyz, dc)
    check_cancel(cancel)
    return dict(gaussian_count=len(xyz), files=[file_record(engine.output, folder/'gaussians.ply', 'gaussians'),
        file_record(engine.output, folder/'point_cloud.ply', 'point_cloud'),
        file_record(engine.output, folder/'point_cloud.glb', 'point_cloud_glb')])


def archive_assets(batch, items, cancel):
    from backend.mesh_export import check_cancel
    destination = batch/'assets.zip'
    pending = batch/'assets.zip.tmp'
    try:
        with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for item in items:
                for file in item['files']:
                    check_cancel(cancel)
                    path = Path(file['saved_path'])
                    # Stream large Gaussian files and check cancellation between chunks.
                    with path.open('rb') as source, archive.open(path.relative_to(batch).as_posix(), 'w', force_zip64=True) as output:
                        while chunk := source.read(1024*1024):
                            check_cancel(cancel)
                            output.write(chunk)
            check_cancel(cancel)
            archive.write(batch/'manifest.json', 'manifest.json')
        check_cancel(cancel)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    return destination
