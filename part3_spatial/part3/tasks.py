"""Output layout, completion checks and the file-based task claim protocol.

Layout under ``paths.output_root``::

    masks/<ratio>/<family>/<index>.npz                     shared observation masks
    masks/features.csv                                     coverage features of every mask
    results/<method>/<dataset>/<prior>/<ratio>/<family>/<index>.json        metrics (task is done)
    results/.../<index>_recon.npy, <index>_curves.npz      optional arrays
    claims/<task>.claim                                    a worker is running this task
    failures/<task>.txt                                    traceback of a failed task
    logs/                                                  one log file per worker

How workers share work: before running a task a worker creates its claim file with
O_CREAT|O_EXCL, which is atomic on local disks and on NFS v3+/Lustre/GPFS. Only the
worker that created the file runs the task. So any number of workers, on any number of
GPUs and servers that share ``output_root``, can run at once without a scheduler.
A claim older than ``stale_hours`` (a crashed worker) can be taken over.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Dict

from .config import Condition, Task


class Layout:
    """All paths of one experiment output folder."""

    def __init__(self, output_root: str | Path):
        self.root = Path(output_root)
        self.masks = self.root / "masks"
        self.results = self.root / "results"
        self.claims = self.root / "claims"
        self.failures = self.root / "failures"
        self.logs = self.root / "logs"
        self.analysis = self.root / "analysis"

    def make_dirs(self) -> None:
        for d in (self.masks, self.results, self.claims, self.failures, self.logs):
            d.mkdir(parents=True, exist_ok=True)

    def mask_path(self, ratio_tag: str, family: str, index: int) -> Path:
        return self.masks / ratio_tag / family / f"{index:05d}.npz"

    def condition_dir(self, c: Condition) -> Path:
        return self.results / c.method / c.dataset / c.prior / c.ratio_tag / c.family

    def result_path(self, t: Task) -> Path:
        return self.condition_dir(t.condition) / f"{t.index:05d}.json"

    def array_path(self, t: Task, suffix: str) -> Path:
        return self.condition_dir(t.condition) / f"{t.index:05d}_{suffix}"

    def _flat(self, t: Task) -> str:
        return t.key().replace("/", "__")

    def claim_path(self, t: Task) -> Path:
        return self.claims / f"{self._flat(t)}.claim"

    def failure_path(self, t: Task) -> Path:
        return self.failures / f"{self._flat(t)}.txt"


def is_done(layout: Layout, t: Task) -> bool:
    return layout.result_path(t).exists()


def try_claim(layout: Layout, t: Task, worker_id: str, stale_hours: float) -> bool:
    """Atomically claim a task. Returns True if this worker now owns it."""
    path = layout.claim_path(t)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            try:
                age_h = (time.time() - path.stat().st_mtime) / 3600.0
            except FileNotFoundError:
                continue  # released meanwhile, try again
            if age_h < stale_hours:
                return False
            # Stale: move it aside atomically; only one worker wins the rename.
            try:
                os.rename(path, f"{path}.stale.{worker_id}.{int(time.time())}")
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps({"worker": worker_id, "host": socket.gethostname(),
                                "pid": os.getpid(), "time": time.time()}))
        return True
    return False


def touch_claim(layout: Layout, t: Task) -> None:
    """Refresh the claim's timestamp (heartbeat for long tasks)."""
    try:
        os.utime(layout.claim_path(t))
    except FileNotFoundError:
        pass


def release_claim(layout: Layout, t: Task) -> None:
    try:
        layout.claim_path(t).unlink()
    except FileNotFoundError:
        pass


def _is_live_worker(pid: int) -> bool:
    """True if ``pid`` is a running part3 worker on this machine (Linux /proc)."""
    try:
        return b"part3.worker" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def clear_dead_claims(layout: Layout) -> int:
    """Remove claims left on this host by workers that no longer run. Returns the count.

    Without this, an interrupted task would be skipped until its claim turns stale.
    Claims from other hosts are never touched, because their processes cannot be checked.
    """
    n = 0
    for path in layout.claims.glob("*.claim"):
        try:
            info = json.loads(path.read_text())
            if info["host"] == socket.gethostname() and not _is_live_worker(int(info["pid"])):
                path.unlink()
                n += 1
        except (OSError, ValueError, KeyError, TypeError):
            continue  # just released, or being written right now
    return n


def write_json_atomic(path: Path, data: Dict) -> None:
    """Write JSON so that readers never see a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)
