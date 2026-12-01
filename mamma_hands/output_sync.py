"""Bounded local output snapshots with an independent NAS publisher process.

Training touches only local files. Keep at most one immutable in-flight snapshot
and one pending snapshot; newer pending snapshots replace older ones. Current
local last/best checkpoints are never removed by the publisher.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

FILES = ('run.json', 'initial_validation.json', 'history.json', 'latest_metrics.json',
         'metrics.jsonl', 'curves.png', 'validation_predictions.jpg', 'best.pt', 'last.pt', 'status.json')


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


@contextmanager
def locked(queue):
    with (queue/'queue.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def copy_verified(source, target):
    """Never replace a durable file with an incomplete/unverified transfer."""
    expected = sha256(source)
    tmp = target.with_name('.'+target.name+'.uploading')
    shutil.copyfile(source, tmp)
    with tmp.open('rb') as f: os.fsync(f.fileno())
    if tmp.stat().st_size != source.stat().st_size or sha256(tmp) != expected:
        raise IOError(f'Failed sync verification: {target.name}')
    tmp.replace(target)
    return expected


class BackgroundSync:
    def __init__(self, local, remote, *, start=True):
        self.local = Path(local).absolute()
        self.remote = Path(remote).absolute()  # Avoid resolving/statting NAS here.
        if self.local == self.remote: raise ValueError('Local and remote outputs must differ')
        self.local.mkdir(parents=True, exist_ok=True)
        self.queue = self.local/'.sync'
        self.queue.mkdir(exist_ok=True)
        config = dict(local=str(self.local), remote=str(self.remote))
        with locked(self.queue):
            path = self.queue/'config.json'
            if path.exists() and json.loads(path.read_text()) != config:
                raise ValueError('This local run is already linked to a different sync destination')
            atomic_json(path, config)
            (self.queue/'finish.json').unlink(missing_ok=True)
        self.process = None
        if start: self.start()

    def start(self):
        # A separate process survives trainer exit and holds no CUDA tensors.
        # Its worker lock serializes any worker left over from an earlier run.
        with (self.queue/'worker.log').open('a') as log:
            self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                '--local', str(self.local)], stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
        return self.process.pid

    def enqueue(self, epoch, *, final=False):
        generation = f'{time.time_ns()}-{uuid.uuid4().hex[:8]}'
        staging = self.queue/('building-'+generation)
        staging.mkdir()
        try:
            names = []
            for name in FILES:
                source = self.local/name
                if not source.is_file(): continue
                if name.endswith('.pt'):
                    # Trainer replaces checkpoints atomically; this inode is immutable.
                    os.link(source, staging/name)
                else:
                    # Reports/images may be rewritten or appended: take a private copy.
                    shutil.copyfile(source, staging/name)
                names.append(name)
            if 'last.pt' not in names: raise ValueError('Snapshot requires a completed last.pt')
            manifest = dict(generation=generation, epoch=epoch, final=final, files=names)
            atomic_json(staging/'manifest.json', manifest)
            with locked(self.queue):
                pending = self.queue/'pending'
                if pending.exists(): shutil.rmtree(pending)
                staging.rename(pending)
                if final: atomic_json(self.queue/'finish.json', dict(generation=generation))
            return generation
        finally:
            if staging.exists(): shutil.rmtree(staging)


def publish_once(local, *, copier=copy_verified):
    """Publish one snapshot. Slow NAS operations NEVER hold the local queue lock."""
    local = Path(local); queue = local/'.sync'
    config = json.loads((queue/'config.json').read_text()); remote = Path(config['remote'])
    with locked(queue):
        active = queue/'inflight'
        if not active.exists():
            if not (queue/'pending').exists(): return False
            (queue/'pending').rename(active)
        manifest = json.loads((active/'manifest.json').read_text())
    atomic_json(queue/'worker_status.json', dict(state='syncing', **manifest))
    remote.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in manifest['files']:
        hashes[name] = copier(active/name, remote/name)
    completed = dict(**manifest, sha256=hashes, completed_unix=time.time())
    # Only advertise this generation after every file has been verified/published.
    atomic_json(remote/'sync_complete.json', completed)
    with locked(queue):
        atomic_json(queue/'ack.json', completed)
        shutil.rmtree(active)
    atomic_json(queue/'worker_status.json', dict(state='synced', **completed))
    return True


def finished(local):
    queue = Path(local)/'.sync'
    with locked(queue):
        if (queue/'pending').exists() or (queue/'inflight').exists(): return False
        finish, ack = queue/'finish.json', queue/'ack.json'
        return finish.exists() and ack.exists() and json.loads(finish.read_text())['generation'] == json.loads(ack.read_text())['generation']


def worker(local, poll_seconds=2):
    local = Path(local); queue = local/'.sync'
    with (queue/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        atomic_json(queue/'worker_pid.json', dict(pid=os.getpid()))
        while True:
            try:
                if publish_once(local): continue
                if finished(local):
                    atomic_json(queue/'worker_status.json', dict(state='complete', **json.loads((queue/'ack.json').read_text())))
                    print('SYNC COMPLETE', flush=True)
                    return
            except Exception as e:
                atomic_json(queue/'worker_status.json', dict(state='retrying', error=f'{type(e).__name__}: {e}', time=time.time()))
                print('SYNC RETRY', repr(e), flush=True)
            time.sleep(poll_seconds)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--local',type=Path,required=True);a=p.parse_args()
    worker(a.local)
