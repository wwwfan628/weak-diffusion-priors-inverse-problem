"""Unit tests for the mask generators (CPU, < 10 s).  Run:  python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from part3.masks import (coverage_features, load_mask, make_mask, n_observed,  # noqa: E402
                         parse_family, save_mask)

FAMILIES = ["random", "lattice", "blob2", "blob8", "blob32", "stripes", "border"]
RATIOS = [0.25, 0.111111, 0.3, 0.05]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("ratio", RATIOS)
def test_exact_count(family, ratio):
    m = make_mask(family, ratio, index=3, seed=42)
    assert m.dtype == bool and m.shape == (256, 256)
    assert m.sum() == n_observed(ratio, 256, 256)


@pytest.mark.parametrize("family", FAMILIES)
def test_deterministic_and_varies_by_image(family):
    a = make_mask(family, 0.25, 0, 42)
    b = make_mask(family, 0.25, 0, 42)
    c = make_mask(family, 0.25, 1, 42)
    assert np.array_equal(a, b)
    if family != "border":  # the border mask is the same ring for every image by design
        assert not np.array_equal(a, c)


def test_lattice_is_a_grid():
    m = make_mask("lattice", 0.25, 0, 42)
    # stride 2 grid has exactly 128*128 = 16384 = k points, so the mask IS the grid
    ys, xs = np.nonzero(m)
    assert len(set(ys % 2)) == 1 and len(set(xs % 2)) == 1


def test_border_is_one_central_hole():
    m = make_mask("border", 0.25, 0, 42)
    assert not m[128, 128] and m[0, 0] and m[255, 255]


def test_clustering_increases_hole_size():
    d = [coverage_features(make_mask(f, 0.25, 0, 42))["D_mean"]
         for f in ["random", "blob2", "blob8", "blob32"]]
    assert d == sorted(d), d


def test_save_load_roundtrip(tmp_path):
    m = make_mask("blob8", 0.111111, 5, 42)
    save_mask(tmp_path / "m.npz", m)
    assert np.array_equal(load_mask(tmp_path / "m.npz"), m)


def test_parse_family():
    assert parse_family("blob8") == ("blob", 8.0)
    with pytest.raises(ValueError):
        parse_family("blocks")
