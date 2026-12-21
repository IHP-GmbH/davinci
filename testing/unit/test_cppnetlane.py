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
"""The net extraction's joins on the device lane answer the CPU kernel's nets.

``_kernel.net_components(..., lane_min_rings=n)`` uploads the stack to
the device lane and runs each declared join there
(``src/kernel/checks/lane/lane.hpp``, ``NetSession``): the ring pairs
that share a point are found on the device, the pairs too costly for it
and the query rings whose box spans too much of the grid are left to the
CPU kernel's own exact code, and the unions stay on the host. The labels
are canonical (dense, in the order of each net's smallest ring), so this
module holds the two to each other ROW FOR ROW, on seeded scenes of

* rectangles on a chain of layers (touching, overlapping, corner-to-corner,
  one inside another without touching);
* sloped triangles and regular polygons (non-Manhattan edges);
* rings of 200+ vertices (pairs the device leaves undecided), and one ring
  spanning a dense layer's whole grid (a query the host searches);
* empty rings and empty layers, int64 columns inside the device's window,
  and a stack past it (which the device declines: the CPU answers).

The lane is set up allowing a CPU OpenCL device, so a machine without a
GPU but with an OpenCL implementation runs the very kernels a GPU runs,
and the module asserts that the device answered the joins
(``device_joins``, ``_kernel.lane_counters``). On a machine with no
OpenCL device at all the same calls run on the CPU alone, and the module
shows the option is inert there.
"""

import numpy as np
import pytest

from davinci import _cppgpu, _kernel, cppnets
from davinci.settings import settings

#: Host bytes the device's transfers may pin: far more than these scenes need.
BUDGET = 1 << 30

#: The lane is set up on a real device here, so a CPU run (--device=cpu) DESELECTS this module
#: (conftest: the gpu marker) and never touches the card; unitsgpu-full (--device=gpu) runs it.
pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True, scope="module")
def _lane():
    """The lane on any OpenCL device, a CPU one included: the kernels are under test."""
    _kernel.lane_configure(allow_cpu_device=True)


def test_the_kernels_build_where_a_device_exists():
    """With any OpenCL device the lane must set up: a kernel that does not build is a failure here,
    not a quiet fall back to the CPU (which every other test would take for a machine without one)."""
    ready, reason = _kernel.lane_configure(allow_cpu_device=True)
    assert ready or "did not build" not in reason, reason[:400]


def _rect(x0, y0, x1, y1):
    """One counter-clockwise rectangle ring as x and y lists."""
    return [x0, x1, x1, x0], [y0, y0, y1, y1]


def _polygon(cx, cy, r, n, phase=0.0):
    """A regular n-gon around (cx, cy), radius r, vertices rounded to integers."""
    t = phase + 2 * np.pi * np.arange(n) / n
    return list(np.rint(cx + r * np.cos(t)).astype(np.int64)), list(np.rint(cy + r * np.sin(t)).astype(np.int64))


def _stream(rings, dtype=np.int32):
    """``(x, y, sizes)`` of a list of (xs, ys) rings."""
    xs = [v for x, _ in rings for v in x]
    ys = [v for _, y in rings for v in y]
    sizes = [len(x) for x, _ in rings]
    return (np.asarray(xs, dtype=dtype), np.asarray(ys, dtype=dtype), np.asarray(sizes, dtype=np.int64))


def _random_rects(rng, n, span, lo, hi):
    """n random rectangles of side lo..hi inside [0, span)^2."""
    out = []
    for _ in range(n):                                # loop-ok: scene building
        w, h = rng.integers(lo, hi, size=2)
        x0, y0 = rng.integers(0, span - hi, size=2)
        out.append(_rect(int(x0), int(y0), int(x0 + w), int(y0 + h)))
    return out


def _same_nets(streams, pairs, expect_device=True):
    """Run the stack on the CPU and through the lane; the labels must be equal row for row.

    Returns
    -------
    dict
        The lane call's statistics.
    """
    cpu, cs = _kernel.net_components(streams, pairs, 4)
    dev, ds = _kernel.net_components(streams, pairs, 4, lane_min_rings=1, lane_budget=BUDGET,
                                     lane_min_join_rings=0)
    assert np.array_equal(cpu, dev)
    assert cs["nets"] == ds["nets"]
    assert cs["device_joins"] == 0
    if expect_device and _kernel.lane_ready():
        assert ds["device_joins"] > 0
    else:
        assert ds["device_joins"] == 0
    return ds


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_rectangles_on_a_chain_of_layers(seed):
    """Metal - via - metal style stacks: every kind of rectangle contact."""
    rng = np.random.default_rng(seed)
    metal1 = _random_rects(rng, 600, 20000, 50, 900)
    vias = _random_rects(rng, 900, 20000, 20, 60)
    metal2 = _random_rects(rng, 500, 20000, 50, 1200)
    streams = [_stream(metal1), _stream(vias), _stream(metal2)]
    ds = _same_nets(streams, [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2)])
    if _kernel.lane_ready():
        assert ds["device_joins"] == 5


def test_contacts_that_only_touch_or_only_contain():
    """A corner on a corner, an edge on an edge, a vertex on an edge, and a ring inside another."""
    a = [_rect(0, 0, 100, 100), _rect(300, 0, 400, 100), _rect(600, 0, 700, 100), _rect(900, 0, 1200, 300)]
    b = [_rect(100, 100, 200, 200),                  # corner on corner
         _rect(400, 20, 500, 80),                     # edge on edge
         _rect(650, 100, 680, 150),                   # edge on an edge, inside its span
         _rect(1000, 100, 1100, 200),                 # wholly inside, no edge touching
         _rect(2000, 2000, 2100, 2100)]               # alone
    c = [([1500, 1600, 1550], [0, 0, 80])]            # a triangle touching nothing
    streams = [_stream(a), _stream(b), _stream(c)]
    _same_nets(streams, [(0, 1), (1, 2), (0, 2)])
    cpu, _ = _kernel.net_components(streams, [(0, 1)], 1)
    # the four of a each joined to its b partner, the lone b and the triangle apart
    assert len(set(cpu[:4].tolist())) == 4 and set(cpu[:4].tolist()) == set(cpu[4:8].tolist())


@pytest.mark.parametrize("seed", [5, 6])
def test_sloped_rings(seed):
    """Triangles and regular polygons at random angles: crossings off the axes."""
    rng = np.random.default_rng(seed)
    rings = []
    for _ in range(700):                              # loop-ok: scene building
        cx, cy = rng.integers(0, 30000, size=2)
        rings.append(_polygon(int(cx), int(cy), int(rng.integers(30, 400)), int(rng.integers(3, 9)),
                              float(rng.random())))
    other = []
    for _ in range(500):                              # loop-ok: scene building
        x, y = rng.integers(0, 30000, size=2)
        dx, dy = rng.integers(-500, 500, size=2)
        ex, ey = rng.integers(-500, 500, size=2)
        other.append(([int(x), int(x + dx), int(x + ex)], [int(y), int(y + dy), int(y + ey)]))
    _same_nets([_stream(rings), _stream(other)], [(0, 0), (1, 1), (0, 1)])


def test_rings_past_32_vertices_are_tested_through_their_bands():
    """Rings of 240 vertices: the device reads their edge bands (the CPU kernel's index) and decides
    every pair itself."""
    rng = np.random.default_rng(7)
    big = [_polygon(int(cx), int(cy), 900, 240, 0.1) for cx, cy in rng.integers(0, 12000, size=(40, 2))]
    small = _random_rects(rng, 400, 13000, 40, 300)
    before = _kernel.lane_counters()["net_undecided"]
    _same_nets([_stream(big), _stream(small)], [(0, 0), (1, 1), (0, 1)])
    assert _kernel.lane_counters()["net_undecided"] == before


def test_large_ring_pairs_are_left_to_the_host():
    """Two rings of 1,100+ vertices: their exact test passes the device's bound and the host decides it."""
    rng = np.random.default_rng(13)
    big = [_polygon(int(cx), int(cy), 6000, 1100, 0.2) for cx, cy in rng.integers(0, 30000, size=(14, 2))]
    small = _random_rects(rng, 300, 36000, 40, 300)
    before = _kernel.lane_counters()["net_undecided"]
    _same_nets([_stream(big), _stream(small)], [(0, 0), (1, 1), (0, 1)])
    if _kernel.lane_ready():
        assert _kernel.lane_counters()["net_undecided"] > before


def test_a_ring_over_the_whole_grid_is_searched_by_the_host():
    """One query ring whose box meets thousands of the tree side's cells."""
    rng = np.random.default_rng(8)
    tree = _random_rects(rng, 2000, 200000, 5, 12)     # the smaller layer: the grid's side
    query = _random_rects(rng, 3000, 200000, 5, 12)
    query.append(([0, 200000, 200000, 0, 0, 199990, 199990, 0],
                  [0, 0, 200000, 200000, 199990, 199990, 10, 10]))  # a frame around everything
    before = _kernel.lane_counters()["net_host_queries"]
    _same_nets([_stream(query), _stream(tree)], [(0, 1), (0, 0), (1, 1)])
    if _kernel.lane_ready():
        assert _kernel.lane_counters()["net_host_queries"] > before


def test_empty_rings_and_layers():
    """A size-0 ring meets nothing; an empty layer joins nothing."""
    a = _stream([_rect(0, 0, 10, 10), _rect(5, 5, 20, 20)])
    empty_ring = (np.asarray([0, 10, 10, 0, 30, 40, 40], dtype=np.int32),
                  np.asarray([0, 0, 10, 10, 30, 30, 40], dtype=np.int32),
                  np.asarray([4, 0, 3], dtype=np.int64))
    empty_layer = (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64))
    _same_nets([a, empty_ring, empty_layer], [(0, 1), (1, 2), (0, 0), (1, 1), (2, 2)])


def test_int64_columns_inside_the_window():
    """Wide columns whose values fit the device's +-2^29 window run on the device."""
    rng = np.random.default_rng(9)
    base = (1 << 29) - 30000
    rects = [_rect(base + x0, -base + y0, base + x1, -base + y1)
             for (x0, y0, x1, y1) in [(int(a), int(b), int(a) + 300, int(b) + 200)
                                      for a, b in rng.integers(0, 20000, size=(400, 2))]]
    _same_nets([_stream(rects, np.int64), _stream(rects[::3], np.int64)], [(0, 1), (0, 0), (1, 1)])


def test_a_stack_past_the_window_stays_on_the_cpu():
    """A coordinate at 2^30 is outside the device's exact window: the CPU answers every join."""
    rects = [_rect(0, 0, 100, 100), _rect(50, 50, 1 << 30, 200), _rect(300, 300, 400, 400)]
    _same_nets([_stream(rects, np.int64)], [(0, 0)], expect_device=False)


@pytest.mark.parametrize("group", [1, 3, 64, 256])
def test_work_group_sizes_change_nothing(group, monkeypatch):
    """The kernels answer the same in groups of one, odd groups and large ones."""
    monkeypatch.setenv("DAVINCI_LANE_WORK_GROUP", str(group))
    rng = np.random.default_rng(10)
    streams = [_stream(_random_rects(rng, 500, 15000, 30, 600)), _stream(_random_rects(rng, 700, 15000, 20, 80))]
    _same_nets(streams, [(0, 0), (1, 1), (0, 1)])


def test_small_joins_run_on_the_host_beside_device_joins():
    """With the default join threshold the large joins run on the device and the small ones here."""
    rng = np.random.default_rng(12)
    metal = _stream(_random_rects(rng, 9000, 60000, 40, 700))
    vias = _stream(_random_rects(rng, 9000, 60000, 20, 60))
    pads = _stream(_random_rects(rng, 300, 60000, 300, 2000))
    streams, pairs = [metal, vias, pads], [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2)]
    cpu, _ = _kernel.net_components(streams, pairs, 4)
    dev, ds = _kernel.net_components(streams, pairs, 4, lane_min_rings=1, lane_budget=BUDGET)
    assert np.array_equal(cpu, dev)
    # a join's size is its two sides' rings (a self join: twice its layer's): 16,384 or more go to
    # the device -- (0, 0), (1, 1), (0, 1) here; (0, 2) and (2, 2) stay on the host
    rings = [int(s[2].shape[0]) for s in streams]
    large = sum(1 for a, b in pairs if rings[a] + rings[b] >= 16384)
    assert 0 < large < len(pairs)
    assert ds["device_joins"] == (large if _kernel.lane_ready() else 0)


def test_without_a_threshold_the_device_is_not_asked():
    """``lane_min_rings=0`` (the default), or a stack below it, never reaches the lane."""
    streams = [_stream([_rect(0, 0, 10, 10), _rect(10, 10, 20, 20)])]
    before = _kernel.lane_counters()["net_joins"]
    _labels, stats = _kernel.net_components(streams, [(0, 0)], 1)
    _labels, small = _kernel.net_components(streams, [(0, 0)], 1, lane_min_rings=3, lane_budget=BUDGET)
    assert stats["device_joins"] == small["device_joins"] == 0
    assert _kernel.lane_counters()["net_joins"] == before


class TestTheRequest:
    """``_cppgpu.nets_request``: which extractions a run sends to the device."""

    @pytest.fixture(autouse=True)
    def _gpu_path(self, monkeypatch):
        """These tests name the GPU path: a CPU session runs with the switch "off"."""
        monkeypatch.setattr(settings, "gpu", "on")

    def test_a_cpu_run_never_asks(self, monkeypatch):
        monkeypatch.setattr(settings, "device", "cpu")
        assert _cppgpu.nets_request(10 ** 7) == (0, 0)

    @pytest.mark.parametrize("device", ["gpu", "auto"])
    def test_the_switch_off_never_asks(self, monkeypatch, device):
        """``gpu = "off"`` keeps the extraction on the host, whatever the device word."""
        monkeypatch.setattr(settings, "device", device)
        monkeypatch.setattr(settings, "gpu", "off")
        monkeypatch.setenv("DAVINCI_GPU_NETS_MIN_RINGS", "1")
        assert _cppgpu.nets_request(10 ** 7) == (0, 0)

    def test_a_gpu_run_asks_from_the_threshold(self, monkeypatch):
        monkeypatch.setattr(settings, "device", "gpu")
        monkeypatch.setenv("DAVINCI_GPU_NETS_MIN_RINGS", "100")
        assert _cppgpu.nets_request(99) == (0, 0)
        budget, min_rings = _cppgpu.nets_request(100)
        if _cppgpu.lane_ready():
            assert budget >= 32 << 20 and min_rings == 100
        else:
            assert (budget, min_rings) == (0, 0)

    def test_the_environment_turns_it_off_or_is_checked(self, monkeypatch):
        monkeypatch.setattr(settings, "device", "gpu")
        monkeypatch.setenv("DAVINCI_GPU_NETS_MIN_RINGS", "none")
        assert _cppgpu.nets_min_rings() is None
        assert _cppgpu.nets_request(10 ** 7) == (0, 0)
        monkeypatch.setenv("DAVINCI_GPU_NETS_MIN_RINGS", "many")
        with pytest.raises(ValueError, match="non-negative count"):
            _cppgpu.nets_min_rings()
        monkeypatch.delenv("DAVINCI_GPU_NETS_MIN_RINGS")
        assert _cppgpu.nets_min_rings() == _cppgpu.GPU_NETS_MIN_RINGS

    def test_the_route_call_runs_on_the_device_on_a_gpu_run(self, monkeypatch):
        """``cppnets._net_components`` passes the request on; the labels do not change."""
        rng = np.random.default_rng(11)
        # large enough that its cross join passes the device's join threshold (16,384 rings)
        streams = [_stream(_random_rects(rng, 9000, 60000, 30, 500)), _stream(_random_rects(rng, 9000, 60000, 20, 90))]
        links = [(0, 0), (1, 1), (0, 1)]
        cpu, _ = cppnets._net_components(streams, links, 2)  # pylint: disable=protected-access
        monkeypatch.setattr(settings, "device", "gpu")
        monkeypatch.setenv("DAVINCI_GPU_NETS_MIN_RINGS", "1")
        dev, stats = cppnets._net_components(streams, links, 2)  # pylint: disable=protected-access
        assert np.array_equal(cpu, dev)
        assert (stats["device_joins"] > 0) == _cppgpu.lane_ready()


@pytest.fixture(scope="session", autouse=True)
def no_rejected_device_answers():
    """A real fixture disagreement must remain visible even after CPU recovery."""
    yield
    from davinci import _kernel
    assert _kernel.lane_counters()["rejected_answers"] == 0
