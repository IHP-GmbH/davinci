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
"""The engine's one math interface, routed by machine (``src/kernel/machine/math.hpp``).

Every operation has ONE meaning on every backend. These tests hold the
routed answers to references written here in numpy or plain Python --
including the cases where the meaning is easy to get wrong: sums that
wrap past 2**63 (modulo 2**64, whatever the order), a component named by
its smallest vertex, coordinates whose products pass int64, windows that
do not fit, a float product that is not provably exact (refused).

Then the backends a machine has: on a machine with an OpenCL device on
its cores (the server and CI run one), the router builds an OpenCL
backend for it too, and its calibration -- which compares every form
bit for bit with the CPU backend -- must call every form exact. The
distance checks' OpenCL lane remains diagnostic until it can bind to an
exact physical device and API view in the budget.
"""

import json

import numpy as np
import pytest

from davinci import _kernel, machine

MASK = (1 << 64) - 1


def _signed(value):
    """A Python integer taken modulo 2**64 as a signed int64."""
    value &= MASK
    return value - (1 << 64) if value >> 63 else value


@pytest.fixture(scope="module")
def profile_text():
    """This machine's profile (accelerators on, nothing cached or calibrated)."""
    text, _ = _kernel.machine_probe(cache_mode="skip")
    return text


@pytest.fixture(scope="module")
def cpu_router(profile_text):
    """A router with the GPU off: the CPU backend supplies every operation."""
    return _kernel.machine_math_router(profile_text, gpu="off", max_threads=4, scale=1 / 64)


def test_sort_scan_reduce(cpu_router):
    """Sort; scans and sums that wrap modulo 2**64; min and max; empty inputs."""
    rng = np.random.default_rng(7)
    values = rng.integers(-(1 << 63), (1 << 63) - 1, size=200_003, dtype=np.int64)
    ordered, _ = cpu_router.sort_keys(values)
    assert np.array_equal(ordered, np.sort(values))
    scan, _ = cpu_router.exclusive_scan(values)
    with np.errstate(over="ignore"):
        expected = np.concatenate(([0], np.cumsum(values)[:-1])).astype(np.int64)
    assert np.array_equal(scan, expected)
    total = _signed(sum(int(v) for v in values))
    assert cpu_router.reduce(values, "sum")[0] == total
    assert cpu_router.reduce(values, "min")[0] == int(values.min())
    assert cpu_router.reduce(values, "max")[0] == int(values.max())
    empty = np.zeros(0, dtype=np.int64)
    assert cpu_router.sort_keys(empty)[0].size == 0
    assert cpu_router.exclusive_scan(empty)[0].size == 0
    assert cpu_router.reduce(empty, "sum")[0] == 0
    assert cpu_router.reduce(empty, "min")[0] == (1 << 63) - 1
    assert cpu_router.reduce(empty, "max")[0] == -(1 << 63)


def test_segmented_sum(cpu_router):
    """Per-row sums over a CSR incidence: empty rows, repeated columns, wrap-around."""
    rng = np.random.default_rng(11)
    lengths = rng.integers(0, 6, size=5_000)
    lengths[::97] = 0
    lengths[3] = 4_000
    row_start = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    x = rng.integers(-(1 << 62), 1 << 62, size=777, dtype=np.int64)
    x[5] = (1 << 63) - 1
    column = rng.integers(0, x.size, size=int(row_start[-1]), dtype=np.uint32)
    column[:50] = 5  # the largest value, many times: the row's sum wraps
    y, _ = cpu_router.segmented_sum(row_start, column, x)
    expected = [_signed(sum(int(x[c]) for c in column[row_start[r]:row_start[r + 1]]))
                for r in range(lengths.size)]
    assert y.tolist() == expected
    with pytest.raises(ValueError):
        cpu_router.segmented_sum(np.array([0, 2]), np.array([0, 9], dtype=np.uint32), x[:3])


def _components(vertices, pairs):
    """Reference labels: smallest vertex per component, by repeated relaxation."""
    labels = list(range(vertices))
    changed = True
    while changed:
        changed = False
        for a, b in pairs:
            low = min(labels[a], labels[b])
            if labels[a] != low or labels[b] != low:
                labels[a] = labels[b] = low
                changed = True
    return labels


def test_connected_components(cpu_router):
    """Labels are each component's smallest vertex: chains, self-loops,
    duplicates, isolated vertices."""
    rng = np.random.default_rng(3)
    vertices = 3_000
    pairs = rng.integers(0, vertices, size=(2_200, 2), dtype=np.uint32)
    chain = np.stack([np.arange(2_000, 2_999), np.arange(2_001, 3_000)], axis=1)[::-1]
    pairs = np.concatenate([pairs, chain.astype(np.uint32), [[17, 17], [5, 9], [9, 5], [5, 9]]]).astype(np.uint32)
    labels, _ = cpu_router.connected_components(vertices, pairs)
    assert labels.tolist() == _components(vertices, pairs.tolist())
    alone, _ = cpu_router.connected_components(4, np.zeros((0, 2), dtype=np.uint32))
    assert alone.tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        cpu_router.connected_components(4, np.array([[0, 4]], dtype=np.uint32))


def test_window_sum_2d(cpu_router):
    """Window sums against a brute-force numpy sum, every shape case."""
    rng = np.random.default_rng(5)
    grid = rng.integers(-(1 << 40), 1 << 40, size=(37, 53), dtype=np.int64)
    for window, step in [((8, 8), (4, 4)), ((1, 1), (1, 1)), ((5, 3), (7, 9)), ((37, 53), (1, 1)), ((2, 60), (1, 1))]:
        sums, _ = cpu_router.window_sum_2d(grid, window, step)
        rows = (grid.shape[0] - window[0]) // step[0] + 1 if grid.shape[0] >= window[0] else 0
        cols = (grid.shape[1] - window[1]) // step[1] + 1 if grid.shape[1] >= window[1] else 0
        assert sums.shape == (rows, cols)
        for i in range(rows):
            for j in range(cols):
                r, c = i * step[0], j * step[1]
                assert sums[i, j] == grid[r:r + window[0], c:c + window[1]].sum()


def test_orientation_signs(cpu_router):
    """Exact signs, also where the products pass int64 (coordinates at +-2**31)."""
    rng = np.random.default_rng(9)
    big = (1 << 31) - 1
    segments = rng.integers(-(1 << 31), big, size=(10_000, 4), dtype=np.int64)
    points = rng.integers(-(1 << 31), big, size=(10_000, 2), dtype=np.int64)
    segments[:3] = [[-(1 << 31), -(1 << 31), big, big], [0, 0, 10, 0], [0, 0, 10, 0]]
    points[:3] = [[big, -(1 << 31)], [5, 0], [5, -1]]
    signs, _ = cpu_router.orientation_signs(segments.astype(np.int32), points.astype(np.int32))
    expected = []
    for (ax, ay, bx, by), (px, py) in zip(segments.tolist(), points.tolist()):
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        expected.append((cross > 0) - (cross < 0))
    assert signs.tolist() == expected
    assert signs[1] == 0 and signs[2] == -1


def test_dense_gemm_only_when_exact(cpu_router):
    """An integer product inside 2**53 is answered exactly; anything else is refused."""
    rng = np.random.default_rng(13)
    a = rng.integers(-1000, 1000, size=(33, 70)).astype(np.float64)
    b = rng.integers(-1000, 1000, size=(70, 21)).astype(np.float64)
    product, _ = cpu_router.dense_gemm(a, b)
    assert np.array_equal(product, (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float64))
    assert cpu_router.dense_gemm(a + 0.5, b)[0] is None
    huge = np.full((2, 2), float(1 << 30))
    assert cpu_router.dense_gemm(huge, huge * 8)[0] is None  # 2**30 * 2**33 * 2 = 2**64 > 2**53


def test_every_calibrated_form_is_exact(profile_text):
    """Every backend this machine offers -- an OpenCL device on its cores
    included, and a BLAS library when one opens -- matches the CPU backend
    bit for bit on the calibration inputs."""
    router = _kernel.machine_math_router(profile_text, max_threads=4, scale=1 / 64, include_cpu_devices=True)
    costs = json.loads(router.costs())
    ops = {"sort_keys", "exclusive_scan", "reduce", "segmented_sum", "connected_components", "window_sum_2d",
           "orientation_signs", "dense_gemm", "arg_sort"}
    assert {c["op"] for c in costs if c["backend"] == "cpu"} == ops
    for cost in costs:
        if cost["measured"]:
            assert cost["exact"], cost
            assert cost["fixed_s"] >= 0 and cost["per_item_s"] >= 0
    # an OpenCL backend, when the machine has a device, offers its six operations
    opencl = {c["op"] for c in costs if c["backend"].startswith("opencl:") and c["measured"]}
    assert opencl in (set(), ops - {"sort_keys", "dense_gemm", "arg_sort"})


CALIBRATE_ON_EVERY_THREAD = """
import json, sys
from davinci import _kernel
text, _ = _kernel.machine_probe(cache_mode="skip")
router = _kernel.machine_math_router(text, gpu="off", scale=1 / 64, blas_libraries=[], graphblas_libraries=[])
print(json.dumps(json.loads(router.costs())))
"""


def test_calibration_helper_holds_a_team_of_every_thread():
    """The calibration helper runs the CPU backend on the run's whole thread
    budget (every hardware thread, OpenMP's own defaults untouched -- as a
    deck run starts): the helper's ceiling must hold that team's stacks, so
    every CPU form is measured and exact (a team that cannot start used to
    leave the router with almost no forms)."""
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMP_", "OPENBLAS_", "MKL_"))}
    done = subprocess.run([sys.executable, "-c", CALIBRATE_ON_EVERY_THREAD], env=env, capture_output=True,
                          text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "Thread creation failed" not in done.stderr
    costs = json.loads(done.stdout.strip().splitlines()[-1])
    cpu = {c["op"] for c in costs if c["backend"] == "cpu" and c["measured"] and c["exact"]}
    assert cpu == {"sort_keys", "exclusive_scan", "reduce", "segmented_sum", "connected_components",
                   "window_sum_2d", "orientation_signs", "dense_gemm", "arg_sort"}, costs


def test_costs_are_cached(profile_text, tmp_path):
    """A second router reads the costs file the first one wrote, unchanged;
    a file that misses a form is measured again."""
    path = tmp_path / "forms.json"
    first = json.loads(_kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                                   cache_path=str(path)).costs())
    assert path.exists()
    second = json.loads(_kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                                    cache_path=str(path)).costs())
    assert second == first
    path.write_text(json.dumps([c for c in first if c["op"] != "reduce"]))
    third = json.loads(_kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                                   cache_path=str(path)).costs())
    assert any(c["op"] == "reduce" for c in third)


def test_host_blas_runs_isolated_and_the_cpu_keeps_its_form(profile_text):
    """A host matrix library is a backend only in its isolated helper (its
    worker count set to the call's grant, its storage under the helper's
    ceiling); without a call grant it declines and the CPU answers. The CPU
    form stays measured and exact either way."""
    libraries = machine.bundled_blas()
    router = _kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                         blas_libraries=libraries + ["libblas.so.3"])
    costs = json.loads(router.costs())
    blas = [c for c in costs if c["backend"].startswith("blas:") and c["small_items"]]
    assert all(c["op"] == "dense_gemm" and c["exact"] for c in blas if c["measured"]), blas
    dense, = [c for c in costs if c["op"] == "dense_gemm" and c["backend"] == "cpu"]
    assert dense["measured"] and dense["exact"], dense
    a = np.arange(12, dtype=np.float64).reshape(3, 4) - 6
    b = np.arange(8, dtype=np.float64).reshape(4, 2) - 4
    product, backend = router.dense_gemm(a, b)
    assert backend == "cpu"  # no call grant: a library helper cannot be admitted
    assert np.array_equal(product, (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float64))
    forms, _ = router.forms(lane=False)
    form, = [f for f in json.loads(forms) if f["op"] == "math.dense_gemm" and f["backend"] == "cpu"]
    assert form["name"] == "cpu" and form["exact"] and form["measured"]
    for library in [f for f in json.loads(forms) if f["op"] == "math.dense_gemm" and f["backend"] != "cpu"]:
        assert library["name"] == "blas.math" and library["device_key"] == "host"


def test_npu_interface(profile_text, tmp_path):
    """NPU runtimes are detected by library file (one entry per runtime,
    present or not, never an error); the window-sum proofs accept exactly
    the inputs whose low-precision arithmetic cannot round."""
    runtimes = {r["runtime"]: r for r in json.loads(_kernel.machine_npu_runtimes(profile_text))}
    assert set(runtimes) == {"openvino", "level_zero_graph", "xrt", "qnn", "coreml"}
    assert not runtimes["coreml"]["present"]
    for runtime in runtimes.values():
        assert runtime["present"] == bool(runtime["library"]) and runtime["reason"]
    (tmp_path / "libxrt_coreutil.so.2.19.0").write_bytes(b"")  # a file is enough: nothing is loaded
    found = {r["runtime"]: r for r in json.loads(_kernel.machine_npu_runtimes(profile_text, [str(tmp_path)]))}
    assert found["xrt"]["present"] and found["xrt"]["library"].endswith("libxrt_coreutil.so.2.19.0")
    assert found["xrt"]["reason"] in ("no AMD NPU on this machine", "no matching NPU in accel class",
                                      "the engine has no NPU form built yet")
    ones = np.ones((100, 100), dtype=np.int64)
    assert _kernel.npu_window_sum_exact(ones, (32, 32), (16, 16)) == (True, True)   # sums 1024 <= 2048
    assert _kernel.npu_window_sum_exact(ones, (64, 64), (16, 16)) == (False, True)  # 4096 > 2048
    assert _kernel.npu_window_sum_exact(ones * 200, (2, 2), (1, 1)) == (True, False)  # 800 ok; 200 > 127
    assert _kernel.npu_window_sum_exact(-ones, (2, 2), (1, 1)) == (False, False)


def test_forms_and_the_lane(profile_text):
    """The planner's registry: a CPU form for every math op and for the
    distance checks. The lane needs an exact device binding before use."""
    # 037a3323 stopped certifying a lane without its exact budget identity.
    router = _kernel.machine_math_router(profile_text, max_threads=4, scale=1 / 64, include_cpu_devices=True)
    forms_text, lane_text = router.forms(lane=True, allow_cpu_lane=True, scale=1 / 8)
    forms = json.loads(forms_text)
    lane = json.loads(lane_text)
    names = {(f["op"], f["name"]) for f in forms}
    assert ("math.segmented_sum", "cpu") in names
    assert ("space", "cpu") in names and ("space", "opencl.lane") in names
    assert not lane["measured"] and not lane["exact"]
    assert lane["note"] == "lane calibration requires a budget-bound physical identity and API view"
    lane_forms = [f for f in forms if f["name"] == "opencl.lane"]
    assert {f["op"] for f in lane_forms} == {"space", "isolated"}
    for form in lane_forms:
        assert not form["exact"] and not form["measured"]
        assert form["device_key"] == "" and form["device_index"] == -1
        assert form["note"] == lane["note"]


def test_costs_are_cached_without_a_library(profile_text, tmp_path):
    """A library backend that cannot be made is noted once, whether the costs are measured or read
    back from the cache file (a machine without the sparse-graph library, as the CI server)."""
    path = tmp_path / "forms.json"
    missing = ["libdavinci-no-such-graph-library.so"]
    first = json.loads(_kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                                   cache_path=str(path),
                                                   graphblas_libraries=missing).costs())
    second = json.loads(_kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                                    cache_path=str(path),
                                                    graphblas_libraries=missing).costs())
    assert second == first
    notes = [c for c in second if c["backend"] == "graphblas" and not c["measured"]]
    assert len(notes) == 1
