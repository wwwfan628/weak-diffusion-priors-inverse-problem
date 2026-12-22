#!/usr/bin/env python
"""Command-line entry point for the Part III experiment.

Typical session (from this folder):

    python run.py smoke-test             # 2-5 min on CPU: checks the whole pipeline end to end
    python run.py make-masks             # writes all masks and masks/features.csv (CPU, seconds)
    python run.py pilot                  # 5 CelebA images, every condition, in-domain prior
    python run.py status --pilot         # timings and memory -> projected GPU-hours of the full run
    python run.py run                    # the full grid on every visible GPU (resumable)
    python run.py status                 # progress
    python run.py analyze                # statistics, figures and REPORT.md

Common options of ``run`` / ``pilot``:
    --gpus all | 0,1,3        which GPUs of this machine to use
    --workers-per-gpu N       several workers per GPU (big cards)
    --shard i/n               split the grid over servers without a shared filesystem
    --methods ours            run only some methods
    --retry-failed            re-run tasks that failed before
    --set key=value           override any config value, e.g. --set n_images=10
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from part3.config import iter_conditions, iter_tasks, load_config, dump_config  # noqa: E402
from part3.worker import parse_overrides  # noqa: E402

PILOT_OVERRIDES = {
    "n_images": 5,
    "datasets": ["celeba"],
    "methods.ours.priors_used": ["celeba"],
}


def pilot_overrides(cfg_path: str, user_overrides: dict) -> dict:
    base = load_config(cfg_path, user_overrides)
    o = dict(PILOT_OVERRIDES)
    o["paths.output_root"] = str(base["paths"]["output_root"]).rstrip("/") + "_pilot"
    o.update(user_overrides)
    return o


def as_set_args(overrides: dict) -> list[str]:
    import json
    return [f"{k}={json.dumps(v)}" for k, v in overrides.items()]


# ------------------------------------------------------------------------ subcommands
def cmd_make_masks(args) -> None:
    """Generate every mask of the grid and a CSV of their coverage features."""
    import pandas as pd
    from part3.masks import coverage_features, make_mask, save_mask
    from part3.tasks import Layout

    cfg = load_config(args.config, parse_overrides(args.set))
    layout = Layout(cfg["paths"]["output_root"])
    layout.make_dirs()
    rows = []
    seen = set()
    for c in iter_conditions(cfg):
        if (c.ratio, c.family) in seen:
            continue
        seen.add((c.ratio, c.family))
        for idx in range(cfg["n_images"]):
            m = make_mask(c.family, c.ratio, idx, cfg["seed"], cfg["image_size"],
                          cfg["image_size"], cfg["stripe_height"])
            p = layout.mask_path(c.ratio_tag, c.family, idx)
            p.parent.mkdir(parents=True, exist_ok=True)
            save_mask(p, m)
            rows.append({"ratio": c.ratio, "family": c.family, "index": idx, **coverage_features(m)})
    df = pd.DataFrame(rows)
    df.to_csv(layout.masks / "features.csv", index=False)
    print(f"wrote {len(df)} masks to {layout.masks}")
    print(df.groupby(["ratio", "family"])[["rho_actual", "D_mean", "D_p95", "D_max", "n_holes"]]
          .mean().round(3).to_string())


def _run(args, overrides: dict) -> int:
    from part3.launcher import launch

    cfg = load_config(args.config, overrides)
    dump_config(cfg, Path(cfg["paths"]["output_root"]) / f"config_used_{time.strftime('%Y%m%d_%H%M%S')}.yaml")
    return launch(str(Path(args.config).resolve()), as_set_args(overrides), cfg, gpus=args.gpus,
                  workers_per_gpu=args.workers_per_gpu, cpu_workers=args.cpu_workers,
                  shard=args.shard, methods=args.methods, retry_failed=args.retry_failed,
                  stale_hours=args.stale_hours, poll_s=args.poll)


def cmd_run(args) -> int:
    return _run(args, parse_overrides(args.set))


def cmd_pilot(args) -> int:
    return _run(args, pilot_overrides(args.config, parse_overrides(args.set)))


def cmd_status(args) -> None:
    """Progress, failures, timings, memory and the projected worker-hours of the full grid."""
    import json
    from part3.tasks import Layout

    user = parse_overrides(args.set)
    cfg = load_config(args.config, pilot_overrides(args.config, user) if args.pilot else user)
    full = load_config(args.config, user)
    layout = Layout(cfg["paths"]["output_root"])
    per = {}
    for t in iter_tasks(cfg):
        s = per.setdefault(t.condition.method, {"total": 0, "done": 0, "failed": 0, "claimed": 0,
                                                "runtime": [], "mem": [], "dev": set()})
        s["total"] += 1
        rp = layout.result_path(t)
        if rp.exists():
            s["done"] += 1
            with open(rp) as f:
                r = json.load(f)
            s["runtime"].append(r["runtime_s"])
            if r.get("peak_mem_gb") is not None:
                s["mem"].append(r["peak_mem_gb"])
            s["dev"].add(r.get("device_name", "?"))
        elif layout.failure_path(t).exists():
            s["failed"] += 1
        elif layout.claim_path(t).exists():
            s["claimed"] += 1
    full_counts = {}
    for t in iter_tasks(full):
        full_counts[t.condition.method] = full_counts.get(t.condition.method, 0) + 1

    print(f"output: {layout.root}")
    total_proj = total_left = 0.0
    for m, s in per.items():
        rt = np.mean(s["runtime"]) if s["runtime"] else float("nan")
        mem = max(s["mem"]) if s["mem"] else float("nan")
        remaining = (s["total"] - s["done"]) * rt / 3600
        proj_full = full_counts.get(m, 0) * rt / 3600
        total_proj += 0 if np.isnan(proj_full) else proj_full
        total_left += 0 if np.isnan(remaining) else remaining
        print(f"\n[{m}] done {s['done']}/{s['total']}  running {s['claimed']}  failed {s['failed']}")
        print(f"   mean time per image {rt:.1f} s   peak GPU memory {mem:.2f} GB   devices {sorted(s['dev'])}")
        print(f"   remaining here ~{remaining:.1f} worker-h;  full grid ({full_counts.get(m, 0)} tasks) ~{proj_full:.1f} worker-h")
    print(f"\nprojected full-grid compute: ~{total_proj:.0f} worker-hours on the device(s) above")
    print("(one worker-hour = one GPU-hour with 1 worker per GPU; with 2 per GPU, divide by 2)")
    running = sum(s["claimed"] for s in per.values())
    if running and total_left:
        print(f"{running} tasks running now: about {total_left / running:.1f} h left at this pace")
    if any(s["failed"] for s in per.values()):
        print(f"failed tasks: tracebacks in {layout.failures}")


def cmd_analyze(args) -> None:
    from part3.analysis import analyze
    user = parse_overrides(args.set)
    cfg = load_config(args.config, pilot_overrides(args.config, user) if args.pilot else user)
    analyze(cfg)


def cmd_smoke_test(args) -> int:
    """Run the whole pipeline on the CPU with a tiny random UNet and 2 images per dataset.

    It checks the plumbing (masks, measurements, both methods, claims, multi-worker
    launching, resuming, analysis), not the science: the tiny model is untrained.
    """
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="part3_smoke_"))
    overrides = {
        "paths.data_root": str(HERE / "smoke_data"),
        "paths.output_root": str(out),
        "n_images": 2,
        "image_size": 64,          # smoke_data holds 64x64 copies so the CPU run takes minutes
        "ratios": [0.25, 0.111111],
        "priors.celeba": "tiny-random",
        "priors.bedroom": "tiny-random",
        "ours.iters": 4,
        "ours.holdout_top_k": 3,
        "dps.steps": 4,
        "metrics.lpips": False,
    }
    from part3.launcher import launch
    from part3.analysis import analyze

    cfg = load_config(args.config, overrides)
    n_tasks = sum(1 for _ in iter_tasks(cfg))
    print(f"smoke test: {n_tasks} tasks, 2 CPU workers, output {out}")
    failed = launch(str(Path(args.config).resolve()), as_set_args(overrides), cfg,
                    cpu_workers=2, poll_s=5)
    # Second launch must find nothing to do (resume logic).
    launch(str(Path(args.config).resolve()), as_set_args(overrides), cfg, cpu_workers=1, poll_s=1)
    analyze(cfg)
    validation = (out / "analysis" / "validation.txt").read_text()
    ok = failed == 0 and validation.startswith("ALL CHECKS PASSED")
    print("\nSMOKE TEST", "PASSED" if ok else "FAILED")
    print(validation)
    if ok and not args.keep:
        shutil.rmtree(out, ignore_errors=True)
    return 0 if ok else 1


# ------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    def runopts(p):
        common(p)
        p.add_argument("--gpus", default="all")
        p.add_argument("--workers-per-gpu", type=int, default=1)
        p.add_argument("--cpu-workers", type=int, default=0)
        p.add_argument("--shard", default="0/1")
        p.add_argument("--methods", nargs="*", default=None)
        p.add_argument("--retry-failed", action="store_true")
        p.add_argument("--stale-hours", type=float, default=2.0)
        p.add_argument("--poll", type=int, default=60, help="seconds between progress lines")

    p = sub.add_parser("make-masks", help="generate all masks and their coverage features"); common(p)
    p = sub.add_parser("run", help="run the full grid on this machine's GPUs"); runopts(p)
    p = sub.add_parser("pilot", help="5 CelebA images, every condition, in-domain prior"); runopts(p)
    p = sub.add_parser("status", help="progress, timings and projected GPU-hours"); common(p)
    p.add_argument("--pilot", action="store_true")
    p = sub.add_parser("analyze", help="statistics, figures and REPORT.md"); common(p)
    p.add_argument("--pilot", action="store_true")
    p = sub.add_parser("smoke-test", help="CPU end-to-end test with a tiny random model")
    p.add_argument("--out", default=None)
    p.add_argument("--keep", action="store_true", help="keep the smoke-test output folder")

    a = ap.parse_args(argv)
    fn = {"make-masks": cmd_make_masks, "run": cmd_run, "pilot": cmd_pilot, "status": cmd_status,
          "analyze": cmd_analyze, "smoke-test": cmd_smoke_test}[a.cmd]
    return fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
