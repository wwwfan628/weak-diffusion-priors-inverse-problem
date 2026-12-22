"""Tests for claim clean-up after an interrupted run and for the H3 per-image check."""

import json
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part3.analysis import h3_per_image  # noqa: E402
from part3.tasks import Layout, clear_dead_claims  # noqa: E402


def _claim(layout, name, host, pid):
    p = layout.claims / f"{name}.claim"
    p.write_text(json.dumps({"worker": "w", "host": host, "pid": pid, "time": 0}))
    return p


def test_only_dead_local_claims_are_cleared(tmp_path, monkeypatch):
    layout = Layout(tmp_path)
    layout.make_dirs()
    host = socket.gethostname()
    live = _claim(layout, "live", host, 111)
    dead = _claim(layout, "dead", host, 222)
    other = _claim(layout, "other", host + "-x", 222)
    monkeypatch.setattr("part3.tasks._is_live_worker", lambda pid: pid == 111)
    assert clear_dead_claims(layout) == 1
    assert live.exists() and other.exists() and not dead.exists()


def test_non_worker_pid_is_not_live():
    from part3.tasks import _is_live_worker
    assert not _is_live_worker(os.getpid())  # this is pytest, not a worker


def _grid(slope, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(50):
        own = rng.normal(slope, 0.5)  # each image has its own mismatch slope
        for rt in ("r0.2500", "r0.1111"):
            for k, D in enumerate([1.2, 1.3, 3, 11, 42, 13, 37]):
                for mm in (False, True):
                    rows.append({"method": "ours", "dataset": "celeba", "index": i, "ratio_tag": rt,
                                 "family": str(k), "mismatch": mm, "D_mean": D,
                                 "main_psnr": 25 - 2 * np.log(D) + mm * own * np.log(D) + rng.normal(0, .3)})
    return pd.DataFrame(rows)


def test_h3_per_image_detects_a_real_effect():
    assert "agrees with H3" in h3_per_image(_grid(-0.8))


def test_h3_per_image_mostly_ignores_no_effect():
    hits = sum("agrees with H3" in h3_per_image(_grid(0.0, s)) for s in range(40))
    assert hits <= 5  # one-sided rate should be about 2.5%
