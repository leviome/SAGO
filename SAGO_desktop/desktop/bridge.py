"""Serialized direct engine calls. No network server, browser, or web view."""
from queue import SimpleQueue
import threading
import traceback
from PySide6.QtCore import QObject, QThread, Signal, Slot


class EngineWorker(QObject):
    progress = Signal(int, str, object)
    done = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, factory, requests):
        super().__init__()
        self.factory = factory
        self.requests = requests
        self.engine = None

    @Slot()
    def serve(self):
        # Keep one Python thread state for all native PyTorch calls. Re-entering
        # Python from separate Qt callbacks can detach that state between jobs.
        while True:
            request = self.requests.get()
            if request is None:
                break
            self.execute(*request)
        self.engine = None
        self.stopped.emit()


    def execute(self, action, data, cancel):
        try:
            if self.engine is None:
                self.engine = self.factory()
            result = self.engine.execute(action, data,
                lambda n, message, views=None: self.progress.emit(n, message, views), cancel)
            self.done.emit(result)
        except Exception as error:
            if not isinstance(error, ValueError):traceback.print_exc()
            self.failed.emit(str(error))


class EngineBridge(QObject):
    progress = Signal(int, str, object)
    completed = Signal(str, object)
    error = Signal(str, str)
    idle = Signal()

    def __init__(self, factory, parent=None):
        super().__init__(parent)
        self.thread = QThread(self)
        self.requests = SimpleQueue()
        self.worker = EngineWorker(factory, self.requests)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.serve)
        self.worker.progress.connect(self.progress)
        self.worker.done.connect(self._done)
        self.worker.failed.connect(self._failed)
        # Finish deleting the worker in its own event loop before reporting
        # thread completion. Otherwise the window can release the last Python
        # reference while Qt is still processing deferred deletes at shutdown.
        self.worker.stopped.connect(self.worker.deleteLater)
        self.worker.destroyed.connect(self.thread.quit)
        self.busy = False
        self.action = ''
        self.cancel_event = threading.Event()
        self.thread.start()

    def submit(self, action, data):
        if self.busy:
            return False
        self.busy = True
        self.action = action
        self.cancel_event = threading.Event()
        self.requests.put((action, data, self.cancel_event))
        return True

    def cancel(self):
        self.cancel_event.set()

    @Slot(object)
    def _done(self, result):
        action = self.action
        self.busy = False
        self.completed.emit(action, result)
        self.idle.emit()

    @Slot(str)
    def _failed(self, message):
        action = self.action
        self.busy = False
        self.error.emit(action, message)
        self.idle.emit()

    def close(self):
        if self.busy:
            self.cancel()
            return False
        self.requests.put(None)
        return True
