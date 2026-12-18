"""Unit tests that do not require the Zenodo dump."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from lunar_xview.coords import load_map_coordinates, scoring_penalty
from lunar_xview.submit import validate_submission, write_submission
from lunar_xview.tiling import build_tile_index, iter_tile_windows, nearest_tile_id


def test_train_pixel_centre_roundtrip():
    coords = load_map_coordinates("train")
    # Official: x = -3990 + 5*(u+0.5), y = 9855 - 5*(v+0.5)
    x, y = coords.pixel_to_metric(0, 0)
    assert x == pytest.approx(-3990 + 2.5)
    assert y == pytest.approx(9855 - 2.5)
    u, v = coords.metric_to_pixel(x, y)
    assert u == pytest.approx(0.0)
    assert v == pytest.approx(0.0)


def test_test_transform_differs():
    train = load_map_coordinates("train")
    test = load_map_coordinates("test")
    assert (train.x0, train.y0) != (test.x0, test.y0)
    x, y = test.pixel_to_metric(10, 20)
    assert x == pytest.approx(-5310 + 5 * 10.5)
    assert y == pytest.approx(26980 - 5 * 20.5)


def test_scoring_gates():
    d = np.array([0.0, 5.0, 50.0, 100.0, 200.0])
    p = scoring_penalty(d)
    assert p[0] == 0.0
    assert p[1] == 0.0
    assert 0.0 < p[2] < 1.0
    assert p[3] == 1.0
    assert p[4] == 1.0


def test_tiling_covers_edges():
    windows = iter_tile_windows(height=1000, width=1000, tile_size=256, stride=128)
    assert windows[0] == (0, 0, 256, 256)
    assert any(w[2] == 1000 and w[3] == 1000 for w in windows)


def test_nearest_tile(tmp_path: Path):
    coords = load_map_coordinates("train", width=512, height=512)
    tiles = build_tile_index((512, 512), coords, tile_size=256, stride=256)
    # Point at first tile centre should map to tile 0
    tid = nearest_tile_id(tiles, tiles[0].cx, tiles[0].cy)
    assert tid == 0


def test_submission_writer(tmp_path: Path):
    preds = {
        "00001.png": {"x": 1.5, "y": -2.0},
        "00002.png": {"x": 10, "y": 20},
    }
    out = write_submission(preds, tmp_path / "sub.json", expected_ids=["00001.png", "00002.png"])
    obj = json.loads(out.read_text())
    validate_submission(obj)
    assert set(obj) == {"00001.png", "00002.png"}
