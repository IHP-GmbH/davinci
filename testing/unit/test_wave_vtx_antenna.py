# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""``antenna_check`` merges only the violating nets' metal.

The verdict reads per-net totals; the metal is merged per net through the
compiled per-net merge with the verdict as its net mask
(``port/p5/geometry.cpp`` ``net_geometry_of``), never for the whole layer.
On a via layer of millions of images the whole-layer merge held several GiB
per rule to report a handful of nets.

Covered: the masked merge equals the whole merge restricted to the flagged
nets (rings, their order and nets, totals) at int32 and int64; the
hierarchical antenna case against its stored KLayout 0.30.9 answers on both
the flat and the deep stack, with no unmasked per-net merge on the deep
stack; and a tenfold scaling guard for a few violating nets among many.
"""

from time import perf_counter

import numpy as np
import pytest

import _cmdantenna as ca
from davinci import _kernel as core
from davinci.settings import settings

ORACLE = ca.load("antenna_hier")


def _scene(nets, per_net, dtype, seed=7):
    """Overlapping boxes, ``per_net`` a net, as ``(x, y, sizes, net)`` columns in a shuffled row order."""
    rng = np.random.default_rng(seed)
    n = nets * per_net
    owner = rng.permutation(np.repeat(np.arange(nets, dtype=np.int64), per_net))
    x0 = (owner % 100) * 1000 + rng.integers(0, 400, n)
    y0 = (owner // 100) * 1000 + rng.integers(0, 400, n)
    w, h = rng.integers(50, 500, n), rng.integers(50, 500, n)
    x = np.stack([x0, x0 + w, x0 + w, x0], axis=1).ravel().astype(dtype)
    y = np.stack([y0, y0, y0 + h, y0 + h], axis=1).ravel().astype(dtype)
    return x, y, np.full(n, 4, dtype=np.int64), owner


def _rings(stream):
    """A ring stream as a list of point tuples."""
    x, y, sizes = (np.asarray(c) for c in stream)
    out, at = [], 0
    for size in sizes.tolist():
        out.append(tuple(zip(x[at:at + size].tolist(), y[at:at + size].tolist())))
        at += size
    return out


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("flags", ["none", "some", "all"])
def test_masked_merge_equals_the_whole_merge_restricted(dtype, flags):
    """Flagged nets keep exactly their rings, order and totals; the rest are not merged."""
    nets = 60
    x, y, sizes, net = _scene(nets, 5, dtype)
    wanted = {"none": np.zeros(nets, bool), "all": np.ones(nets, bool),
              "some": np.arange(nets) % 7 == 3}[flags]
    whole = core.port_p5_net_geometry(x, y, sizes, net, nets, True)
    part = core.port_p5_net_geometry(x, y, sizes, net, nets, True, wanted=wanted)
    keep = wanted[np.asarray(whole[1])]
    expected = [r for r, k in zip(_rings(whole[0]), keep) if k]
    assert _rings(part[0]) == expected
    assert np.asarray(part[1]).tolist() == np.asarray(whole[1])[keep].tolist()
    np.testing.assert_array_equal(np.asarray(part[2]), np.where(wanted, np.asarray(whole[2]), 0))
    np.testing.assert_array_equal(np.asarray(part[3]), np.where(wanted, np.asarray(whole[3]), 0))


def test_masked_merge_refuses_a_mask_of_the_wrong_length():
    """One flag a net, or a ValueError."""
    x, y, sizes, net = _scene(4, 2, np.int64)
    with pytest.raises(ValueError, match="one flag a net"):
        core.port_p5_net_geometry(x, y, sizes, net, 4, wanted=np.ones(3, bool))


@pytest.fixture(scope="module")
def opened(tmp_path_factory):
    """The hierarchical antenna case, written as GDS and read once."""
    root = tmp_path_factory.mktemp("vtxant")
    return ca.receivers(ORACLE, ca.opened(ORACLE, str(root), "gds"))


@pytest.fixture(params=[0.0, 0.99], ids=["flat", "deep"])
def case(request, opened, monkeypatch):
    """The layers on a fresh stack under one flatten threshold, recording every per-net merge."""
    calls = []
    merge = core.port_p5_net_geometry

    def recorded(*args, **kwargs):
        calls.append(kwargs.get("wanted") is not None)
        return merge(*args, **kwargs)

    monkeypatch.setattr(core, "port_p5_net_geometry", recorded)
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = request.param
    try:
        found = ca.restacked(ORACLE, opened)
        found["merges"], found["deep"] = calls, request.param > 0.5
        yield found
    finally:
        settings.flat_ratio_force_flattening = was


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_answers_equal_klayout_and_the_deep_stack_merges_only_violators(case, record):
    """Every stored KLayout 0.30.9 answer, flat and deep; the deep stack never merges a whole layer."""
    del case["merges"][:]
    got = ca.replay(record, case)
    assert ca.agree(got, record), record["category"]
    if case["deep"]:
        assert all(case["merges"]), "a per-net merge without the verdict mask ran on the deep stack"


def _one_violator(nets):
    """Time the masked merge of one flagged net among ``nets`` single-box nets (best of three)."""
    x, y, sizes, net = _scene(nets, 1, np.int64, seed=nets)
    wanted = np.zeros(nets, bool)
    wanted[nets // 2] = True
    best = float("inf")
    for _ in range(3):
        start = perf_counter()
        got = core.port_p5_net_geometry(x, y, sizes, net, nets, False, wanted=wanted)
        best = min(best, perf_counter() - start)
    assert len(np.asarray(got[1])) == 1
    return best


def test_a_few_violators_scale_with_the_layer_not_with_merges():
    """Ten times the nets with one violator costs at most forty times the time."""
    small, large = _one_violator(20000), _one_violator(200000)
    assert large < 40 * max(small, 2e-3)
