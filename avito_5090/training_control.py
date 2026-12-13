"""Request a graceful pause; never serialize from a signal handler."""
import json
import signal
import threading
import uuid
from pathlib import Path

from .checkpoint import write_json


class PauseControl:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.path = self.directory / 'pause.request'
        self.enabled = False
        self._requested = False
        self._previous = {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for name in ('SIGINT', 'SIGTERM'):
                sig = getattr(signal, name, None)
                if sig is not None:
                    self._previous[sig] = signal.getsignal(sig)
                    signal.signal(sig, self._on_interrupt)
        return self

    def _on_interrupt(self, signum, frame):
        # First signal requests a complete update and durable checkpoint. A
        # second forces exit, without serializing a half-updated optimizer.
        if not self.enabled or self._requested:
            raise KeyboardInterrupt
        self._requested = True

    def requested(self):
        return self.enabled and (self._requested or self.path.is_file())

    def acknowledge(self, result):
        request_id = None
        try:
            value = json.loads(self.path.read_text(encoding='utf-8'))
            request_id = value.get('request_id') if isinstance(value, dict) else None
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        result['request_id'] = request_id
        write_json(result, self.directory / 'pause.json')
        self.path.unlink(missing_ok=True)

    def __exit__(self, *exc):
        for sig, previous in self._previous.items():
            signal.signal(sig, previous)


def request_pause(directory):
    directory = Path(directory).resolve()
    if not (directory / 'config.json').is_file():
        raise ValueError('pause requires an existing training run directory')
    request_id = uuid.uuid4().hex
    # Invalidate an old acknowledgement before publishing this request.
    write_json({'status': 'pause_requested', 'request_id': request_id}, directory / 'pause.json')
    write_json({'request': 'pause', 'request_id': request_id}, directory / 'pause.request')
    return {'status': 'pause_requested', 'request_id': request_id, 'run': str(directory),
            'message': 'Wait for matching pause.json status paused/completed before terminating.'}
