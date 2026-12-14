"""Asset folders contain complete splat parameters, ordinary colored points, and a mesh."""
import json
from pathlib import Path
from itertools import combinations
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from plyfile import PlyData, PlyElement
import torch

from backend.assets_export import ASSET_TYPES, save_object_assets
from backend.engine import Cancelled, Engine
from backend.mesh_export import generate_mesh
from test_mesh_export import dataset


class AssetsTest(unittest.TestCase):
    def test_current_foreground_glb(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Engine('unused', tmp)
            engine.torch = torch
            engine.model = SimpleNamespace(
                get_xyz=torch.tensor([[1., 2., 3.], [8., 9., 10.], [-2., 4., 6.]]),
                _features_dc=torch.tensor([[[-2., 0., 2.]], [[1., 1., 1.]], [[.5, -1., 0.]]]))
            engine.selection = torch.tensor([False, False, False])
            with self.assertRaises(ValueError):
                engine.export({'kind': 'glb'})
            self.assertEqual(list(Path(tmp).iterdir()), [])
            engine.selection = torch.tensor([True, False, True])
            result = engine.export({'kind': 'glb'})
            path = Path(tmp) / Path(result['download']).name
            raw = path.read_bytes()
            self.assertEqual(struct.unpack_from('<4sII', raw), (b'glTF', 2, len(raw)))
            size, kind = struct.unpack_from('<I4s', raw, 12)
            self.assertEqual(kind, b'JSON')
            doc = json.loads(raw[20:20 + size])
            primitive = doc['meshes'][0]['primitives'][0]
            self.assertEqual(primitive['mode'], 0)
            binary = raw[28 + size:]
            self.assertEqual(struct.unpack_from('<I4s', raw, 20 + size), (len(binary), b'BIN\0'))
            for key, expected in [('POSITION', [[1, 2, 3], [-2, 4, 6]]),
                                  ('COLOR_0', [[0, .5, 1], [.75, 0, .5]])]:
                accessor = doc['accessors'][primitive['attributes'][key]]
                view = doc['bufferViews'][accessor['bufferView']]
                self.assertEqual((accessor['componentType'], accessor['type'], accessor['count']), (5126, 'VEC3', 2))
                offset = view.get('byteOffset', 0)
                values = np.frombuffer(binary[offset:offset + view['byteLength']], dtype='<f4')
                np.testing.assert_allclose(values.reshape(-1, 3), expected)

    def fixture(self,root):
        root=Path(root);neus=root/'neus';(neus/'utils').mkdir(parents=True);(neus/'configs/nerf').mkdir(parents=True)
        (neus/'utils/mlp_weights.txt').write_text('0');(neus/'configs/nerf/workspace_mask002.json').write_text('{}')
        xyz=torch.tensor([[10.,20.,30.],[11.,21.,31.],[99.,99.,99.]])
        dc=torch.tensor([[[0.,1.,-1.]],[[1.,0.,-1.]],[[0.,0.,0.]]])
        def subset(model,mask):
            target=SimpleNamespace(get_xyz=xyz[mask],_features_dc=dc[mask])
            def save(path):
                points=target.get_xyz.numpy();values=np.empty(len(points),dtype=[('x','f4'),('y','f4'),('z','f4'),('opacity','f4'),('scale_0','f4'),('f_dc_0','f4')])
                for a,key in enumerate(('x','y','z')):values[key]=points[:,a]
                values['opacity']=-2.;values['scale_0']=-3.;values['f_dc_0']=target._features_dc[:,0,0].numpy()
                PlyData([PlyElement.describe(values,'vertex')]).write(path)
            target.save_ply=save;return target
        engine=SimpleNamespace(output=root/'out',torch=torch,model=SimpleNamespace(get_xyz=xyz,_features_dc=dc),utils=SimpleNamespace(masking_for_fg=subset),
            objects=[dict(id='a',number=1,name='Duck',hidden=True)],require_scene=lambda:None,object_mask=lambda number:torch.tensor([True,True,False]))
        options=dict(ids=['a'],include_assets=True,neus2_root=str(neus),neus2_python=sys.executable,steps=100,size=128,views_per_orbit=8,resolution=64)
        return engine,options

    def test_gaussian_parameters_and_standard_point_colors(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine,_=self.fixture(tmp);folder=engine.output/'ID_1';folder.mkdir(parents=True)
            result=save_object_assets(engine,engine.object_mask(1),folder,threading.Event())
            splats=PlyData.read(folder/'gaussians.ply')['vertex'].data;points=PlyData.read(folder/'point_cloud.ply')['vertex'].data
            self.assertEqual(len(splats),2);self.assertEqual(len(points),2)
            self.assertIn('opacity',splats.dtype.names);self.assertNotIn('opacity',points.dtype.names)
            np.testing.assert_allclose(splats['opacity'],[-2,-2]);np.testing.assert_allclose(splats['scale_0'],[-3,-3])
            self.assertEqual(points.dtype.names,('x','y','z','red','green','blue'))
            np.testing.assert_allclose(points['x'],[10,11]);self.assertEqual(tuple(points[0][key] for key in ('red','green','blue')),(128,199,56))
            self.assertEqual(result['gaussian_count'],2)

    def test_asset_batch_archive_is_complete_and_excludes_work_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine,options=self.fixture(tmp)
            def render(e,selection,path,options,progress,cancel):dataset(path);return 32
            def reconstruct(pipeline,progress,cancel):
                raw=pipeline.output_dir/'raw.obj';raw.write_text('v 0 0 0\nv .1 0 0\nv 0 .1 0\nf 1 2 3\n');return raw
            with patch('backend.mesh_export.run_process'),patch('backend.mesh_export.render_dataset',side_effect=render),patch('backend.mesh_export.run_neus2',side_effect=reconstruct):
                result=generate_mesh(engine,options,lambda *a:None,threading.Event())
            self.assertEqual(result['format'],'assets');item=result['items'][0]
            self.assertEqual({p.name for p in Path(item['directory']).iterdir()},{'gaussians.ply','point_cloud.ply','point_cloud.glb','ID_1_Duck.obj'})
            self.assertEqual({f['kind'] for f in item['files']},{'gaussians','point_cloud','point_cloud_glb','mesh'})
            with zipfile.ZipFile(result['archive_path']) as archive:
                self.assertEqual(set(archive.namelist()),{'ID_1/gaussians.ply','ID_1/point_cloud.ply','ID_1/point_cloud.glb','ID_1/ID_1_Duck.obj','manifest.json'})
                self.assertIsNone(archive.testzip());manifest=json.loads(archive.read('manifest.json'));self.assertEqual(manifest['items'][0]['gaussian_count'],2)
            self.assertTrue((Path(result['output_directory'])/'.work/ID_1/dataset').is_dir())

    def test_cancel_packaging_removes_partial_final_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine,options=self.fixture(tmp);event=threading.Event()
            def render(e,selection,path,options,progress,cancel):dataset(path);return 32
            def reconstruct(pipeline,progress,cancel):
                raw=pipeline.output_dir/'raw.obj';raw.write_text('v 0 0 0\nv .1 0 0\nv 0 .1 0\nf 1 2 3\n');return raw
            def cancelled(*args):event.set();raise Cancelled('cancel packaging')
            with patch('backend.mesh_export.run_process'),patch('backend.mesh_export.render_dataset',side_effect=render),patch('backend.mesh_export.run_neus2',side_effect=reconstruct),patch('backend.assets_export.archive_assets',side_effect=cancelled):
                with self.assertRaises(Cancelled):generate_mesh(engine,options,lambda *a:None,event)
            batch=next(engine.output.glob('assets-*'));self.assertEqual(list((batch/'ID_1').iterdir()),[])
            self.assertFalse((batch/'assets.zip').exists());self.assertFalse((batch/'manifest.json').exists())

    def test_selected_files_in_folder_manifest_and_zip(self):
        filenames = dict(gaussians='gaussians.ply', point_cloud='point_cloud.ply',
                         point_cloud_glb='point_cloud.glb', mesh='ID_1_Duck.obj')
        def render(engine, selection, path, options, progress, cancel):
            dataset(path)
            return 32
        def reconstruct(pipeline, progress, cancel):
            raw = pipeline.output_dir/'raw.obj'
            raw.write_text('v 0 0 0\nv .1 0 0\nv 0 .1 0\nf 1 2 3\n')
            return raw
        with tempfile.TemporaryDirectory() as tmp:
            engine, options = self.fixture(tmp)
            for size in range(1, len(ASSET_TYPES) + 1):
                for kinds in combinations(ASSET_TYPES, size):
                    with self.subTest(kinds=kinds), patch('backend.mesh_export.run_process') as probe, \
                            patch('backend.mesh_export.render_dataset', side_effect=render) as renders, \
                            patch('backend.mesh_export.run_neus2', side_effect=reconstruct) as meshes:
                        data = dict(options, asset_types=list(kinds))
                        if 'mesh' not in kinds:
                            data['neus2_root'] = '/missing-neus2'
                        result = generate_mesh(engine, data, lambda *a: None, threading.Event())
                        self.assertEqual((probe.called, renders.called, meshes.called), ('mesh' in kinds,) * 3)
                        folder = Path(result['items'][0]['directory'])
                        names = {filenames[kind] for kind in kinds}
                        self.assertEqual({p.name for p in folder.iterdir()}, names)
                        with zipfile.ZipFile(result['archive_path']) as archive:
                            self.assertEqual(set(archive.namelist()), {'ID_1/'+n for n in names} | {'manifest.json'})
                            manifest = json.loads(archive.read('manifest.json'))
                            self.assertEqual({f['kind'] for f in manifest['items'][0]['files']}, set(kinds))
            for invalid in ([], ['other'], 'mesh'):
                with self.assertRaises(ValueError):
                    generate_mesh(engine, dict(options, asset_types=invalid), lambda *a: None, threading.Event())


if __name__=='__main__':unittest.main()
