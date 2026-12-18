"""Cooperative allocation limits and process locks; no training in signal handlers."""
import os
from pathlib import Path
import signal
import time


class Paused(Exception):
    """Expected allocation boundary, distinct from a failed scientific trial."""


class Busy(Exception):
    pass


def atomic_replace(source, target):
    """Keep the old file intact during transient Windows sync/scanner locks."""
    for attempt in range(8):
        try:
            Path(source).replace(target)
            return
        except PermissionError:
            if os.name != 'nt' or attempt == 7:
                raise
            time.sleep(min(.05*2**attempt, .5))


class FileLock:
    """Kernel lock released even after SIGKILL; persistent file avoids inode races."""
    def __init__(self, path):
        from run import local_path
        self.path = local_path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open('a+b')
        self.stream.seek(0,2)
        if self.stream.tell() == 0:
            self.stream.write(b'0'); self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise Busy(f'Another process owns {self.path}') from exc
        return self

    def __exit__(self, *exc):
        self.stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


class Allocation:
    def __init__(self, seconds=86400., reserve=900., epoch_limit=0):
        if seconds <= reserve or reserve < 0 or epoch_limit < 0:
            raise ValueError('Invalid allocation duration/reserve/epoch limit.')
        self.started = time.monotonic()
        self.deadline = self.started+seconds-reserve
        self.epoch_limit = epoch_limit
        self.epochs = 0
        self.last_epoch_seconds = 0.
        self.request = None
        self.handlers = {}

    def __enter__(self):
        for name in ('SIGUSR1','SIGTERM'):
            sig = getattr(signal,name,None)
            if sig is not None:
                self.handlers[sig] = signal.getsignal(sig)
                signal.signal(sig,self._signal)
        return self

    def __exit__(self,*exc):
        for sig,handler in self.handlers.items(): signal.signal(sig,handler)

    def _signal(self, sig, frame):
        # Only set a flag. Finish the epoch before serialising CUDA/optimizer state.
        self.request = f'signal {signal.Signals(sig).name}'

    def check(self, before_epoch=False):
        if self.request: raise Paused(self.request)
        if before_epoch and self.epoch_limit and self.epochs >= self.epoch_limit:
            raise Paused('test epoch limit')
        margin = 1.5*self.last_epoch_seconds if before_epoch else 0.
        if time.monotonic()+margin >= self.deadline:
            raise Paused('allocation checkpoint reserve')

    def completed_epoch(self, seconds):
        self.epochs += 1
        self.last_epoch_seconds = max(self.last_epoch_seconds, seconds)


class CaseJournal:
    """Checkpoint evaluation at case boundaries, with immutable prediction identity."""
    def __init__(self, cfg, name, identity):
        from run import read
        self.path = Path(cfg.outdir)/f'{name}_progress.json'
        self.identity = identity
        self.rows = {}
        if self.path.exists():
            saved = read(self.path)
            if saved['identity'] != identity:
                raise ValueError(f'Stale evaluation progress: {self.path}')
            self.rows = saved['rows']

    def get(self, case_id):
        return self.rows.get(str(int(case_id)))

    def put(self, case_id, value):
        from run import write
        self.rows[str(int(case_id))] = value
        write(self.path,dict(identity=self.identity,rows=self.rows))
