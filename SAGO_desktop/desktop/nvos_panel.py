"""NVOS target selection and progress in the native desktop window."""
from pathlib import Path

from PySide6.QtCore import Qt, QSize, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QComboBox, QDialog,
                               QDialogButtonBox, QLineEdit, QFileDialog, QSizePolicy, QToolButton)

from desktop.config import write_config
from desktop.nvos import TARGETS, scene_name


class ComparisonDialog(QDialog):
    """Inspect a saved evaluation without changing the interactive camera."""
    def __init__(self, window):
        super().__init__(window)
        self.resize(1040, 850)
        self.folder = None
        self.image = QPixmap()
        self.mode = window.combo([('GT differences', 'comparison.png'), ('Mask comparison', 'errors.png'),
                                  ('Prediction', 'prediction.png'), ('GT mask', 'gt.png')])
        self.mode.currentIndexChanged.connect(self.refresh)
        self.legend = QLabel()
        self.view = QLabel()
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout = QVBoxLayout(self)
        layout.addWidget(window.row(self.mode, self.legend))
        layout.addWidget(self.view, 1)

    def refresh(self):
        self.image = QPixmap(str(self.folder / self.mode.currentData())) if self.folder else QPixmap()
        self.fit()

    def fit(self):
        if self.image.isNull():
            self.view.clear()
        else:
            self.view.setPixmap(self.image.scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


class NvosPanel(QWidget):
    def __init__(self, window):
        super().__init__()
        self.host = window
        self.active = self.last = None
        self.error = ''
        self.pending_level = None
        self.root = window.settings.get('nvos_root', str(Path.home() / 'Data/NVOS'))
        self.scenes = window.settings.get('nvos_scenes', str(Path.home() / 'gaussian-splatting/output/llff'))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 4)
        self.targets = QComboBox()
        for name in TARGETS:
            self.targets.addItem(name, name)
        self.paths = window.button('Paths…', self.configure)
        self.open = window.button('Open target', self.start)
        self.next = window.button('Next target', self.advance)
        self.use_box = window.check('Start with preset box')
        self.browse = window.button('Adjust view', self.adjust_view, True)
        self.prompt = window.button('Box here', self.box_here)
        self.reference = window.button('Reference view + preset box', lambda: self.apply_preset(self.preset))
        self.tuned = window.button('GT-tuned view + box', lambda: self.apply_preset(self.preset['tuned']))
        self.stop = window.button('End NVOS session', self.finish)
        self.records = window.button('Records', self.show_records)
        layout.addWidget(window.label('NVOS evaluation'))
        layout.addWidget(window.row(self.targets, self.paths))
        layout.addWidget(self.use_box)
        layout.addWidget(window.row(self.open, self.next))
        layout.addWidget(window.row(self.browse, self.prompt))
        layout.addWidget(self.reference)
        layout.addWidget(self.tuned)
        layout.addWidget(window.row(self.records, self.stop))
        self.compare = QToolButton()
        self.compare.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.compare.setIconSize(QSize(208, 156))
        self.compare.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.compare.clicked.connect(self.show_comparison)
        self.legend = QLabel()
        self.legend.setAlignment(Qt.AlignCenter)
        self.legend.setWordWrap(True)
        self.dialog = ComparisonDialog(window)
        layout.addWidget(self.compare)
        layout.addWidget(self.legend)
        self.score = QLabel()
        self.score.setStyleSheet('color:#92e9d4; padding:3px; font-weight:bold')
        self.score.setWordWrap(True)
        self.score.setMinimumHeight(2 * self.score.fontMetrics().lineSpacing() + 12)
        self.score.hide()
        self.hide()

    def configure(self):
        w = self.host
        dialog = QDialog(w)
        dialog.setWindowTitle(w.text('NVOS evaluation'))
        dialog.resize(540, 180)
        layout = QVBoxLayout(dialog)
        fields = []
        def browse(field):
            folder = QFileDialog.getExistingDirectory(dialog, 'NVOS', field.text())
            if folder:
                field.setText(folder)
        for key, value in [('NVOS dataset folder', self.root), ('LLFF scene folders', self.scenes)]:
            edit = QLineEdit(value)
            fields.append(edit)
            layout.addWidget(QLabel(w.text(key)))
            layout.addWidget(w.row(edit, w.button('…', lambda field=edit: browse(field))))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.Accepted:
            self.root, self.scenes = (field.text().strip() for field in fields)
            w.settings.update(nvos_root=self.root, nvos_scenes=self.scenes)
            write_config(w.settings)

    def update_controls(self):
        w = self.host
        ready = not (w.bridge.busy or w.ground or w.correction)
        self.open.setEnabled(ready)
        self.paths.setEnabled(ready)
        self.targets.setEnabled(ready)
        self.use_box.setEnabled(ready)
        self.browse.setEnabled(bool(ready and self.active))
        self.browse.setChecked(bool(self.active and not w.capture and w.mode == 'all'))
        self.prompt.setEnabled(bool(ready and self.active and not w.capture))
        self.reference.setEnabled(bool(ready and self.active))
        self.tuned.setVisible(bool(self.active and self.preset.get('tuned')))
        self.tuned.setEnabled(bool(ready and self.active))
        self.next.setEnabled(bool(ready and self.active and self.active != list(TARGETS)[-1]))
        self.stop.setEnabled(bool(ready and self.active))
        self.records.setEnabled(self.last is not None)
        self.score.setVisible(bool(self.active))
        available = bool(self.active and self.last and self.last['target'] == self.active
                         and not self.error and self.dialog.folder)
        self.compare.setVisible(available)
        self.legend.setVisible(available)
        if available:
            # Keep the prompt controls in reach while editing the next attempt.
            self.compare.setToolButtonStyle(Qt.ToolButtonTextOnly if w.capture else Qt.ToolButtonTextUnderIcon)
            self.compare.setText(f"#{self.last['attempt']}  " + w.text('GT differences · Enlarge'))
            m = self.last['metrics']
            recall = m.get('recall', 100 * m['intersection'] / max(1, m['intersection'] + m['false_negative']))
            labels = [('Extra', '#ff6578', m['false_positive']), ('Missed', '#56afff', m['false_negative']),
                      ('Overlap', '#53dbac', m['intersection'])]
            legend = ' &nbsp; '.join(f'<span style="color:{color}">{w.text(key)}&nbsp;{count:,}</span>'
                                      for key, color, count in labels)
            self.legend.setText(legend + f"<br>{w.text('Recall')} {recall:.2f}%")
            self.dialog.legend.setText(legend)
            self.dialog.setWindowTitle(f"NVOS · {self.active} · {w.text('Evaluation view')} "
                                       f"#{self.last['attempt']} · IoU {self.last['iou']:.2f}%"
                                       f" · {w.text('Recall')} {recall:.2f}%")
        if not self.active:
            return
        text = f'NVOS · {self.active}'
        if self.error:
            text += '  ·  ' + w.text('Evaluation failed')
        elif self.last and self.last['target'] == self.active:
            text += f"    IoU {self.last['iou']:.2f}%    Acc {self.last['accuracy']:.2f}%"
        else:
            text += '  ·  ' + w.text('Awaiting segmentation')
        if self.last:
            r = self.last
            text += (f"\n{w.text('Session')} {r['completed']}/{r['total']}    "
                     f"mIoU {r['miou']:.2f}%    mAcc {r['macc']:.2f}%")
        self.score.setText(text)
        self.score.setToolTip(self.error or (self.last['folder'] if self.last else ''))

    def start(self):
        name = self.targets.currentData()
        scene = Path(self.scenes).expanduser() / scene_name(name)
        self.host.load_scene(str(scene), nvos=dict(root=self.root, target=name))

    def advance(self):
        if self.active:
            i = self.targets.findData(self.active) + 1
            if i < self.targets.count():
                self.targets.setCurrentIndex(i)
                self.start()

    def loaded(self, preset):
        w = self.host
        self.clear_comparison()
        self.preset = preset
        self.active = preset['target'] if preset else None
        w.canvas.live_orbit = bool(self.active)
        self.error = ''
        if not preset:
            self.last = None
            w.set_tool('point')
            w.update_controls()
            return
        if not preset['has_scores']:
            self.last = None
        elif self.last and self.last['target'] == self.active:
            self.set_comparison(self.last)
        self.targets.setCurrentIndex(self.targets.findData(self.active))
        w.preset.setCurrentIndex(preset['camera_index'] + 1)
        w.operation.setCurrentIndex(0)
        w.set_tool('box')
        w.canvas.setFocus()
        w.update_controls()
        if self.use_box.isChecked():
            self.box_here(preset)

    def adjust_view(self):
        w = self.host
        w.release()
        w.mode = 'all'
        w.display.setCurrentIndex(0)
        w.canvas.setFocus()
        w.call('release', dict(mode='all'))

    def box_here(self, preset=None):
        w = self.host
        w.set_tool('box')
        w.set_prompt_checked(True)
        w.toggle_prompts(preset, full_scene=True)

    def apply_preset(self, preset):
        w = self.host
        w.release()
        w.mode = 'all'
        w.display.setCurrentIndex(0)
        w.operation.setCurrentIndex(0)
        view = preset['view'] if 'view' in preset else dict(preset=preset['camera_index'])
        w.preset.setCurrentIndex(view.get('preset', -1) + 1)
        w.call('view', dict(view, mode='all'), lambda _: self.box_here(preset))

    def scored(self, result):
        if not self.active:
            return
        self.error = result.get('nvos_error', '')
        if 'nvos_result' in result:
            self.last = result['nvos_result']
            self.set_comparison(self.last)
            warning = self.last.get('warning')
            if warning:
                self.host.message(warning, True)
            else:
                self.host.message(self.host.text('NVOS saved') + '  ' + self.last['folder'])
        elif self.error:
            self.clear_comparison()
            self.host.message(self.host.text('Evaluation failed') + '  ' + self.error, True)
        self.update_controls()

    def clear_comparison(self):
        self.dialog.hide()
        self.dialog.folder = None
        self.dialog.mode.setCurrentIndex(0)
        self.dialog.refresh()
        self.compare.setIcon(QIcon())

    def set_comparison(self, row):
        folder = Path(row['folder'])
        image = QPixmap(str(folder / 'comparison.png'))
        if image.isNull() or 'metrics' not in row:
            self.clear_comparison()
            return
        self.compare.setIcon(QIcon(image))
        self.dialog.folder = folder
        if self.dialog.isVisible():
            self.dialog.refresh()

    def show_comparison(self):
        if self.dialog.folder:
            self.dialog.show()
            self.dialog.refresh()
            self.dialog.raise_()

    def show_records(self):
        if self.last:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last['session']))

    def finish(self):
        w = self.host
        w.release()
        def done(_):
            self.loaded(None)
            w.nvos_button.setChecked(False)
        w.call('nvos_stop', dict(mode=w.mode), done)
