"""A worker: one process on one device that runs tasks until none are left.

Usually started by the launcher (``python run.py run``), one per GPU. It can also be
started by hand, which is handy on a SLURM cluster (one worker per allocated GPU)::

    python -m part3.worker --config config.yaml --device cuda:0

For every task in the grid the worker skips it if it is done, already claimed, failed
before (unless --retry-failed) or belongs to another shard; otherwise it claims it,
runs it and writes the result JSON last. A crash therefore never leaves a "done" task
without results, and re-running the same command resumes where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import signal
import socket
import sys
import time
import traceback
import zlib
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from . import __version__
from .config import Task, iter_tasks, list_images, load_config
from .diffusion import linear_alphas_cumprod, load_prior
from .masks import coverage_features, load_mask, make_mask, save_mask
from .measurement import load_image, make_measurement, tensor_hash
from .methods import reconstruct_dps, reconstruct_ours
from .metrics import Metrics, to01
from .tasks import (Layout, is_done, release_claim, try_claim, write_json_atomic)


def parse_overrides(items: Optional[Sequence[str]]) -> Dict:
    """Turn ['n_images=5', 'ours.iters=10'] into a dict with YAML-typed values."""
    import yaml

    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def config_fingerprint(cfg: Dict, method: str) -> str:
    """Hash of every setting that changes a result, stored in each result file."""
    keys = {"noise_sigma": cfg["noise_sigma"], "seed": cfg["seed"], "image_size": cfg["image_size"],
            "stripe_height": cfg["stripe_height"], "method": cfg[method], "priors": cfg["priors"]}
    return hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


def in_shard(task: Task, shard: tuple[int, int]) -> bool:
    i, n = shard
    return n <= 1 or zlib.crc32(task.key().encode()) % n == i


def get_mask(cfg: Dict, layout: Layout, task: Task) -> np.ndarray:
    """Load the task's mask, creating it (deterministically) if it does not exist yet."""
    c = task.condition
    path = layout.mask_path(c.ratio_tag, c.family, task.index)
    if path.exists():
        return load_mask(path)
    mask = make_mask(c.family, c.ratio, task.index, cfg["seed"], cfg["image_size"],
                     cfg["image_size"], cfg["stripe_height"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    save_mask(tmp, mask)
    os.replace(tmp, path)
    return mask


class Worker:
    """Holds the models, schedule and metric networks for one device."""

    def __init__(self, cfg: Dict, device: str, worker_id: str):
        self.cfg = cfg
        self.device = torch.device(device)
        self.worker_id = worker_id
        self.layout = Layout(cfg["paths"]["output_root"])
        self.layout.make_dirs()
        self.models: Dict[str, torch.nn.Module] = {}
        beta, alpha, ac = linear_alphas_cumprod(1000)
        self.schedule = (beta.to(self.device), alpha.to(self.device), ac.to(self.device))
        self.metrics = Metrics(self.device, use_lpips=cfg["metrics"]["lpips"])
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

    def model(self, prior: str):
        if prior not in self.models:
            log(f"loading prior '{prior}' ({self.cfg['priors'][prior]}) on {self.device}")
            self.models[prior] = load_prior(self.cfg["priors"][prior], self.device,
                                            self.cfg["paths"].get("hf_cache"))
        return self.models[prior]

    def run_task(self, task: Task) -> Dict:
        cfg, c, dev = self.cfg, task.condition, self.device
        mask = get_mask(cfg, self.layout, task)
        img_path = list_images(cfg, c.dataset)[task.index]
        x = load_image(img_path, cfg["image_size"])
        y, mask3 = make_measurement(x, mask, cfg["noise_sigma"], cfg["seed"], task.index)
        model = self.model(c.prior)

        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        t0 = time.time()
        if c.method == "ours":
            out = reconstruct_ours(model, x, y, mask3, self.schedule[2], cfg["ours"],
                                   cfg["seed"], task.index, dev)
        else:
            out = reconstruct_dps(model, x, y, mask3, self.schedule, cfg["dps"],
                                  cfg["seed"], task.index, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        runtime = time.time() - t0

        ref01 = to01(x.to(dev))
        record = {
            "method": c.method, "dataset": c.dataset, "prior": c.prior,
            "ratio": c.ratio, "family": c.family, "index": task.index,
            "image": img_path.name, "mismatch": c.mismatch,
            "y_hash": tensor_hash(y), "mask_hash": tensor_hash(torch.from_numpy(mask)),
            **coverage_features(mask),
        }
        record.update(self.metrics(to01(out["final"]), ref01, "final"))
        if c.method == "ours":
            record.update(self.metrics(to01(out["es"]), ref01, "es"))
            record.update(self.metrics(to01(out["oracle"]), ref01, "oracle"))
            record.update({"es_iter": out["es_iter"], "oracle_iter": out["oracle_iter"]})
            main = "es"
        else:
            main = "final"
        for m in ("psnr", "ssim", "lpips"):
            record[f"main_{m}"] = record[f"{main}_{m}"]
        record.update({
            "runtime_s": runtime,
            "peak_mem_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None,
            "device_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor() or "cpu",
            "host": socket.gethostname(), "worker": self.worker_id,
            "torch": torch.__version__, "package_version": __version__,
            "config_sha": config_fingerprint(cfg, c.method),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })

        self.layout.condition_dir(c).mkdir(parents=True, exist_ok=True)
        if cfg["save"]["recon"]:
            np.save(self.layout.array_path(task, "recon.npy"),
                    to01(out[main]).squeeze(0).cpu().numpy().astype(np.float16))
        if cfg["save"].get("oracle_recon") and c.method == "ours":
            np.save(self.layout.array_path(task, "oracle.npy"),
                    to01(out["oracle"]).squeeze(0).cpu().numpy().astype(np.float16))
        np.savez_compressed(self.layout.array_path(task, "curves.npz"), curves=out["curves"])
        write_json_atomic(self.layout.result_path(task), record)  # last: marks the task done
        return record


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_worker(cfg: Dict, device: str, worker_id: str, shard=(0, 1), methods=None,
               retry_failed: bool = False, stale_hours: float = 2.0,
               max_tasks: Optional[int] = None) -> int:
    """Run tasks until none are left. Returns the number of tasks this worker finished."""
    w = Worker(cfg, device, worker_id)
    layout = w.layout
    tasks = [t for t in iter_tasks(cfg)
             if in_shard(t, shard) and (methods is None or t.condition.method in methods)]
    log(f"worker {worker_id} on {device}: {len(tasks)} tasks in its shard")
    finished = 0
    for t in tasks:
        if max_tasks is not None and finished >= max_tasks:
            break
        if is_done(layout, t):
            continue
        if layout.failure_path(t).exists() and not retry_failed:
            continue
        if not try_claim(layout, t, worker_id, stale_hours):
            continue
        if is_done(layout, t):  # finished by someone else between the check and the claim
            release_claim(layout, t)
            continue
        try:
            rec = w.run_task(t)
            layout.failure_path(t).unlink(missing_ok=True)
            finished += 1
            log(f"done {t.key()}  PSNR {rec['main_psnr']:.2f}  {rec['runtime_s']:.0f}s")
        except Exception:
            tb = traceback.format_exc()
            layout.failure_path(t).write_text(tb)
            log(f"FAILED {t.key()}\n{tb}")
            if "out of memory" in tb.lower() and w.device.type == "cuda":
                torch.cuda.empty_cache()
        finally:
            release_claim(layout, t)
    log(f"worker {worker_id} finished {finished} tasks, nothing left to claim")
    return finished


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    ap.add_argument("--worker-id", default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: run only the i-th of n disjoint task slices")
    ap.add_argument("--methods", nargs="*", default=None, help="restrict to these methods")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--stale-hours", type=float, default=2.0)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set n_images=5")
    a = ap.parse_args(argv)
    # Turn SIGTERM (sent by the launcher on Ctrl-C) into SystemExit, so the running task's
    # claim is released and the next launch can pick the task up at once.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    cfg = load_config(a.config, parse_overrides(a.set))
    i, n = (int(s) for s in a.shard.split("/"))
    wid = a.worker_id or f"{socket.gethostname()}-{a.device.replace(':', '')}-{os.getpid()}"
    run_worker(cfg, a.device, wid, (i, n), a.methods, a.retry_failed, a.stale_hours, a.max_tasks)


if __name__ == "__main__":
    sys.exit(main())
