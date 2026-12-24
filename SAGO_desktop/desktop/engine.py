"""Desktop session lifecycle and cancellation around the vendored engine."""
from copy import deepcopy
import math
from pathlib import Path

from backend.engine import Engine, Cancelled
from desktop import nvos


class DesktopEngine(Engine):
    evaluation = None
    nvos_session = None

    def load(self, data):
        spec = data.get('nvos')
        evaluation = None
        if spec:
            self.initialize()
            scene = Path(data['path']).expanduser().resolve()
            roots = (Path(spec['root']).expanduser().resolve(), scene.parent)
            session = self.nvos_session
            if session is None or session.roots != roots:
                session = nvos.Session(self.output, roots)
            evaluation = nvos.Evaluation(roots[0], scene, spec['target'], session)
            data = dict(data, aspect=4/3, render_size=nvos.WIDTH)
        previous, version = self.evaluation, self.scene_version
        self.evaluation = None
        try:
            result = super().load(data)
        except Exception:
            if self.scene_version == version:
                self.evaluation = previous
            raise
        if evaluation is None:
            self.nvos_session = None
            return result
        self.evaluation = evaluation
        self.nvos_session = evaluation.session
        index = self.camera_entries.index(evaluation.ref_entry)
        self.adopt_camera(index)
        self.invalidate()
        preset = dict(evaluation.preset, camera_index=index, has_scores=bool(self.nvos_session.rows))
        preset['tuned'] = nvos.tuned_prompt(scene, evaluation.target, self.camera_entries, self.gaussian_fingerprint)
        return dict(self.frame(), nvos_preset=preset)

    def adopt_camera(self, index):
        super().adopt_camera(index)
        if self.evaluation:
            entry = self.camera_entries[index]
            cam = nvos.exact_camera(entry)
            self.evaluation.input_camera = cam
            # sphere2params interprets fov as vertical. Keep the original
            # framing and camera roll on the first step away from a preset.
            up = -cam.world_view_transform[:3, 1]
            radius, yaw, pitch = self.utils.params2sphere(cam, up, self.view['target'])
            self.view.update(up=up.tolist(), fov=math.degrees(cam.FoVy),
                             radius=float(radius), yaw=math.degrees(yaw), pitch=math.degrees(pitch))

    def camera(self):
        if self.evaluation and self.evaluation.input_camera is not None:
            return self.evaluation.input_camera
        return super().camera()

    def update_view(self, data):
        if not self.evaluation:
            return super().update_view(data)
        previous = self.evaluation.input_camera
        self.evaluation.input_camera = None
        try:
            return super().update_view(data)
        except Exception:
            self.evaluation.input_camera = previous
            raise

    def freeze(self, foreground=False):
        result = super().freeze(foreground)
        if self.evaluation:
            self.capture.update(restricted=result['capture_mode'] == 'foreground', prompt_history=[])
        return result

    def preview(self, data):
        result = super().preview(data)
        if self.evaluation:
            self.capture['prompt_history'].append({
                k: deepcopy(data.get(k, [])) for k in ('box', 'foreground', 'background')
            })
        return result

    def apply(self, data, progress, cancel):
        capture = self.capture
        result = super().apply(data, progress, cancel)
        if self.evaluation:
            try:
                result['nvos_result'] = self.evaluation.evaluate(self, capture, data, result, cancel)
            except Cancelled:
                if getattr(self, '_round_rollback', None) is not None:
                    self.selection, self.drone_path, self.undo_stack, self.redo_stack = self._round_rollback
                    self._round_rollback = None
                raise
            except Exception as exc:
                # A failed evaluation must not discard an otherwise valid segmentation.
                import traceback
                traceback.print_exc()
                result['nvos_error'] = str(exc)
        return result

    def load_model(self, data):
        self.validate_segmenter(data)
        if self.tracker is None:
            from desktop.checkpoints import resolve_checkpoint
            self.checkpoint = resolve_checkpoint(self.checkpoint,
                getattr(self, '_checkpoint_progress', None), getattr(self, '_checkpoint_cancel', None))
            progress = getattr(self, '_checkpoint_progress', None)
            if progress:
                progress(0, 'Loading SAM2…', dict(kind='model_loading', stage='Loading SAM2…'))
        return super().load_model(data)

    def execute(self, action, data, progress, cancel):
        self._checkpoint_progress, self._checkpoint_cancel = progress, cancel
        if self.evaluation and action in ('frame', 'view', 'capture', 'release', 'cancel_round'):
            # The window aspect can change when controls or scores appear.
            # Keep box coordinates and free-camera framing stable across captures.
            data = dict(data, aspect=nvos.WIDTH / nvos.HEIGHT, render_size=nvos.WIDTH)
            if action == 'view' and 'size' in data:
                data['size'] = nvos.WIDTH
        if action == 'nvos_stop':
            self.evaluation = self.nvos_session = None
            self.invalidate()
            return self.frame(data.get('mode', 'all'))
        if action == 'cancel_round':
            previous = getattr(self, '_round_rollback', None)
            if previous is not None:
                self.selection, self.drone_path, self.undo_stack, self.redo_stack = previous
                self._round_rollback = None
            self.invalidate()
            return super().execute('frame', data, progress, cancel)
        # A new capture starts another round. Object edits commit ownership of
        # the previous result and must never be undone by round cancellation.
        if action in ('load', 'capture', 'objects') or action == 'ground' and data.get('operation') == 'apply':
            self._round_rollback = None
        if action == 'apply':
            # apply replaces selection tensors rather than modifying them in place.
            # Preserve history too: cancellation must not add a bogus Undo entry.
            self._round_rollback = (self.selection, self.drone_path,
                                    list(self.undo_stack), list(self.redo_stack))
        if action == 'release':
            self.invalidate()
            return super().execute('frame', data, progress, cancel)
        return super().execute(action, data, progress, cancel)
