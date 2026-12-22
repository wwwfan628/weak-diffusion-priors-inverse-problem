"""Start one worker per GPU on this machine and wait for them.

* ``--gpus all`` (default) uses every visible GPU; ``--gpus 0,2`` picks some.
* ``--workers-per-gpu 2`` runs two workers per GPU (useful on 32 GB+ cards; Ours needs
  roughly 8-12 GB per worker, DPS less).
* ``--cpu-workers N`` runs N workers on the CPU instead (smoke tests only; very slow).
* Several servers: run the same command on each of them with the same ``output_root``
  on a shared filesystem; the claim files split the work automatically. Without a shared
  filesystem, give each server ``--shard i/n`` and merge the ``results/`` folders later.

Each worker is a separate process pinned to one GPU with CUDA_VISIBLE_DEVICES, and logs
to ``<output_root>/logs/``. Ctrl-C stops all workers; running the command again resumes.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from .config import iter_tasks
from .tasks import Layout, clear_dead_claims


def visible_gpus() -> List[int]:
    try:
        import torch
        return list(range(torch.cuda.device_count()))
    except Exception:
        return []


def count_progress(cfg: Dict, methods: Optional[List[str]] = None) -> tuple[int, int, int]:
    """(done, failed, total) over the whole grid (all shards)."""
    layout = Layout(cfg["paths"]["output_root"])
    done = failed = total = 0
    for t in iter_tasks(cfg):
        if methods and t.condition.method not in methods:
            continue
        total += 1
        if layout.result_path(t).exists():
            done += 1
        elif layout.failure_path(t).exists():
            failed += 1
    return done, failed, total


def launch(config_path: str, overrides: List[str], cfg: Dict, gpus: str = "all",
           workers_per_gpu: int = 1, cpu_workers: int = 0, shard: str = "0/1",
           methods: Optional[List[str]] = None, retry_failed: bool = False,
           stale_hours: float = 2.0, poll_s: int = 60) -> int:
    """Spawn the workers, print progress every ``poll_s`` seconds, return failed count."""
    layout = Layout(cfg["paths"]["output_root"])
    layout.make_dirs()
    n_dead = clear_dead_claims(layout)
    if n_dead:
        print(f"released {n_dead} task(s) that an interrupted worker had left claimed", flush=True)
    if cpu_workers > 0:
        slots = [("cpu", None)] * cpu_workers
    else:
        ids = visible_gpus() if gpus == "all" else [int(g) for g in gpus.split(",") if g != ""]
        if not ids:
            raise SystemExit("No GPU found. Use --cpu-workers N for a CPU smoke run.")
        slots = [("cuda:0", g) for g in ids for _ in range(workers_per_gpu)]

    host = socket.gethostname()
    procs = []
    for n, (device, gpu) in enumerate(slots):
        env = os.environ.copy()
        pkg_root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = pkg_root + os.pathsep + env.get("PYTHONPATH", "")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        else:  # CPU workers: share the cores instead of oversubscribing them
            env["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 1) // len(slots)))
        wid = f"{host}-{'gpu' + str(gpu) if gpu is not None else 'cpu'}-w{n}"
        cmd = [sys.executable, "-u", "-m", "part3.worker", "--config", config_path,
               "--device", device, "--worker-id", wid, "--shard", shard,
               "--stale-hours", str(stale_hours)]
        for o in overrides:
            cmd += ["--set", o]
        if methods:
            cmd += ["--methods", *methods]
        if retry_failed:
            cmd.append("--retry-failed")
        logf = open(layout.logs / f"{wid}.log", "a")
        procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env), logf))
        print(f"started worker {wid} (log: {layout.logs / (wid + '.log')})", flush=True)

    def stop(*_):
        print("stopping workers ...", flush=True)
        for p, _ in procs:
            p.terminate()
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    t0 = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(poll_s)
        d, f, tot = count_progress(cfg, methods)
        print(f"[{(time.time() - t0) / 3600:.2f} h] done {d}/{tot}, failed {f}", flush=True)
    for _, logf in procs:
        logf.close()
    for p, logf in procs:
        if p.returncode:
            print(f"WARNING: a worker exited with code {p.returncode}, see {logf.name}", flush=True)
    d, f, tot = count_progress(cfg, methods)
    print(f"all workers exited: done {d}/{tot}, failed {f}", flush=True)
    if d + f < tot:
        print(f"{tot - d - f} tasks not run yet (stopped, crashed, or running elsewhere); "
              "run the same command again to continue", flush=True)
    if f:
        print(f"see {layout.failures} for tracebacks; rerun with --retry-failed", flush=True)
    return f
