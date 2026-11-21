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
"""Optional libraries as math backends (``src/kernel/machine/library_backend.hpp``).

A sparse-graph library (SuiteSparse:GraphBLAS) answers SegmentedSum and
ConnectedComponents, a host BLAS (numpy's bundled one, or the system's)
and a device matrix library (CLBlast) answer DenseGemm, each when it is
installed; they are opened at run time, never linked, and every call runs
in an isolated helper. These tests hold its
answers BIT FOR BIT to the CPU backend's on the inputs where the meaning
is easy to get wrong (sums that wrap modulo 2**64, repeated columns,
empty rows, components named by their smallest vertex on chains whose
labels must travel the whole length), and check both machines: with the
library installed the backend exists, is calibrated exact and is named
in the run log; without it (or with a library name that does not open)
the backend is not made, the log says why, and every call is answered by
the CPU.
"""

import ctypes.util
import json

import numpy as np
import pytest

from davinci import _kernel, machine

GRAPH_LIBRARY_PRESENT = ctypes.util.find_library("graphblas") is not None


@pytest.fixture(scope="module")
def profile_text():
    """This machine's profile (nothing cached or calibrated)."""
    text, _ = _kernel.machine_probe(cache_mode="skip")
    return text


@pytest.fixture(scope="module")
def library_router(profile_text):
    """GPU off, no BLAS, the default sparse-graph candidates, a 1 GiB call grant."""
    return _kernel.machine_math_router(profile_text, gpu="off", max_threads=4, scale=1 / 64,
                                       blas_libraries=[], call_grant_gb=1.0)


def _graph_backend(router):
    """The sparse-graph backend's id in this router, or None."""
    for line in router.log_lines().splitlines():
        if line.startswith("[MATH] backend=graphblas:"):
            return line.split()[1].split("=", 1)[1]
    return None


def test_backend_exists_exactly_when_the_library_does(library_router):
    """The backend is made on a machine with the library and not made (with
    a reason in the log) on one without it."""
    backend = _graph_backend(library_router)
    assert (backend is not None) == GRAPH_LIBRARY_PRESENT, library_router.log_lines()
    if backend is None:
        assert "[MATH] not_made backend=graphblas" in library_router.log_lines()


def test_absent_library_is_not_made_and_the_cpu_answers(profile_text):
    """A library name that does not open: no backend, the reason in the
    log, and the routed operations answered by the CPU."""
    router = _kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                         blas_libraries=[], call_grant_gb=1.0,
                                         graphblas_libraries=["libgraphblas-absent.so.1"])
    lines = router.log_lines()
    assert _graph_backend(router) is None
    assert "[MATH] not_made backend=graphblas" in lines and "libgraphblas-absent.so.1" in lines
    assert "cannot open shared object file" in lines  # the loader's own reason, from the helper
    labels, ran = router.connected_components(4, np.array([[3, 1]], dtype=np.uint32))
    assert labels.tolist() == [0, 1, 2, 1] and ran == "cpu"
    pinned, why = router.connected_components(4, np.array([[3, 1]], dtype=np.uint32),
                                              backend="graphblas:libgraphblas-absent.so.1")
    assert pinned is None and "no backend" in why
    # No candidates at all: nothing is tried, nothing is noted.
    quiet = _kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                        blas_libraries=[], graphblas_libraries=[])
    assert "graphblas" not in quiet.log_lines()


def test_a_cached_router_with_an_absent_library_repeats_no_note(profile_text, tmp_path):
    """The costs file holds the writing run's notes; a run reading it adds its
    own not-made notes once, so both runs report the same costs."""
    path = tmp_path / "forms.json"
    options = dict(gpu="off", max_threads=2, scale=1 / 64, cache_path=str(path),
                   blas_libraries=["libopenblas-absent.so.0"], graphblas_libraries=["libgraphblas-absent.so.1"])
    first = json.loads(_kernel.machine_math_router(profile_text, **options).costs())
    second = json.loads(_kernel.machine_math_router(profile_text, **options).costs())
    assert second == first
    assert sum(c["note"].startswith("backend not made") for c in second) == 2


def _graphs(rng):
    """Graphs whose smallest-vertex labels are easy to get wrong."""
    yield "random", 3_000, rng.integers(0, 3_000, size=(2_200, 2), dtype=np.uint32)
    descending = np.stack([np.arange(1, 50_000), np.arange(0, 49_999)], axis=1)[::-1]
    yield "descending chain", 50_000, descending.astype(np.uint32)
    ascending = np.stack([np.arange(0, 49_999), np.arange(1, 50_000)], axis=1)
    yield "ascending chain", 50_000, ascending.astype(np.uint32)
    star = np.stack([np.full(9_999, 9_999), np.arange(0, 9_999)], axis=1)
    yield "star on the largest vertex", 10_000, star.astype(np.uint32)
    odd = rng.permutation(40_000).astype(np.uint32)
    yield "permuted path", 40_000, np.stack([odd[:-1], odd[1:]], axis=1)
    yield "self loops, duplicates, isolated", 12, np.array([[5, 9], [9, 5], [5, 9], [7, 7], [11, 3]], dtype=np.uint32)
    yield "no edges", 6, np.zeros((0, 2), dtype=np.uint32)
    dense = rng.integers(0, 200_000, size=(300_000, 2), dtype=np.uint32)
    yield "large random", 200_000, dense


def test_components_match_the_cpu_bit_for_bit(library_router):
    """Every graph: the library's labels equal the CPU backend's exactly."""
    backend = _graph_backend(library_router)
    if backend is None:
        assert not GRAPH_LIBRARY_PRESENT
        return
    rng = np.random.default_rng(23)
    for name, vertices, pairs in _graphs(rng):
        expected, _ = library_router.connected_components(vertices, pairs, backend="cpu")
        labels, ran = library_router.connected_components(vertices, pairs, backend=backend)
        assert labels is not None, (name, ran)
        assert ran == backend
        assert labels.dtype == np.uint32 and np.array_equal(labels, expected), name


def test_components_scale_with_a_long_chain(library_router):
    """A descending chain ten times longer still converges inside the helper
    deadline (hooking with shortcutting takes logarithmically many rounds;
    plain label propagation would take one round per vertex and time out)."""
    backend = _graph_backend(library_router)
    if backend is None:
        assert not GRAPH_LIBRARY_PRESENT
        return
    for vertices in (40_000, 400_000):
        chain = np.stack([np.arange(1, vertices), np.arange(0, vertices - 1)], axis=1)[::-1].astype(np.uint32)
        labels, ran = library_router.connected_components(vertices, chain, backend=backend)
        assert labels is not None, ran
        assert not labels.any()


def test_segmented_sums_match_the_cpu_bit_for_bit(library_router):
    """Empty rows, repeated columns, sums that wrap, an x wider than the
    columns used, a single huge row."""
    backend = _graph_backend(library_router)
    if backend is None:
        assert not GRAPH_LIBRARY_PRESENT
        return
    rng = np.random.default_rng(29)
    lengths = rng.integers(0, 6, size=5_000)
    lengths[::97] = 0
    lengths[3] = 4_000
    lengths[-1] = 0
    row_start = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    x = rng.integers(-(1 << 62), 1 << 62, size=777, dtype=np.int64)
    x[5] = (1 << 63) - 1
    x[6] = -(1 << 63)
    column = rng.integers(0, 700, size=int(row_start[-1]), dtype=np.uint32)
    column[:50] = 5
    column[50:90] = 6
    cases = [(row_start, column, x),
             (np.array([0, 0, 0], dtype=np.int64), np.zeros(0, dtype=np.uint32), x[:4]),
             (np.array([0, 3], dtype=np.int64), np.array([2, 2, 2], dtype=np.uint32), x[:3])]
    for starts, columns, values in cases:
        expected, _ = library_router.segmented_sum(starts, columns, values, backend="cpu")
        sums, ran = library_router.segmented_sum(starts, columns, values, backend=backend)
        assert sums is not None, ran
        assert np.array_equal(sums, expected)


def test_a_call_without_a_host_grant_declines(profile_text):
    """With no call grant the library helper cannot be admitted: the pinned
    call declines with the reason and the routed call is the CPU's."""
    router = _kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                         blas_libraries=[])
    backend = _graph_backend(router)
    if backend is None:
        assert not GRAPH_LIBRARY_PRESENT
        return
    pairs = np.array([[0, 1], [2, 1]], dtype=np.uint32)
    labels, why = router.connected_components(3, pairs, backend=backend)
    assert labels is None and "allowance" in why
    labels, ran = router.connected_components(3, pairs)
    assert labels.tolist() == [0, 0, 0] and ran == "cpu"


def test_library_forms_are_calibrated_exact_and_logged(library_router):
    """The library's two forms are measured against the CPU and exact; the
    run log names the backend and, per operation, the choice and every
    candidate's estimate."""
    lines = library_router.log_lines().splitlines()
    assert lines[0].startswith("[MATH] backend=cpu api=host")
    ops = [line for line in lines if line.startswith("[MATH] op=")]
    assert len(ops) == 9 and all(" chosen=" in line and " cpu=" in line for line in ops)
    backend = _graph_backend(library_router)
    if backend is None:
        assert not GRAPH_LIBRARY_PRESENT
        return
    costs = [c for c in json.loads(library_router.costs()) if c["backend"] == backend]
    assert {c["op"] for c in costs} == {"segmented_sum", "connected_components"}
    for cost in costs:
        assert cost["measured"] and cost["exact"], cost
    for op in ("segmented_sum", "connected_components"):
        line, = [line for line in ops if line.startswith("[MATH] op=" + op + " ")]
        assert " " + backend + "=" in line
    forms, _ = library_router.forms(lane=False)
    names = {(f["op"], f["name"]) for f in json.loads(forms) if f["backend"] == backend}
    assert names == {("math.segmented_sum", "graphblas.math"), ("math.connected_components", "graphblas.math")}


# ---------------------------------------------------------------- dense-matrix libraries

SYSTEM_BLAS_PRESENT = ctypes.util.find_library("openblas") is not None
MATRIX_LIBRARY_PRESENT = ctypes.util.find_library("clblast") is not None


def _backend_with(router, prefix):
    """The id of the first backend whose id starts with `prefix`, or None."""
    for line in router.log_lines().splitlines():
        if line.startswith("[MATH] backend=" + prefix):
            return line.split()[1].split("=", 1)[1]
    return None


def _products(rng):
    """Integer matrices inside the exact range, of awkward shapes."""
    yield rng.integers(-1000, 1000, size=(33, 70)), rng.integers(-1000, 1000, size=(70, 21))
    yield rng.integers(-3, 4, size=(1, 300)), rng.integers(-3, 4, size=(300, 1))
    yield rng.integers(-3, 4, size=(300, 1)), rng.integers(-3, 4, size=(1, 300))
    yield rng.integers(-(1 << 20), 1 << 20, size=(64, 128)), rng.integers(-(1 << 20), 1 << 20, size=(128, 96))
    # max|a| * max|b| * k just below 2**53: every partial sum stays an exact integer
    k = 512
    bound = int((2 ** 53 / k) ** 0.5) - 1
    yield np.full((5, k), bound), np.full((k, 7), -bound)
    yield rng.integers(-50, 50, size=(257, 129)), rng.integers(-50, 50, size=(129, 255))


def _check_products(router, backend):
    """Every product on `backend` equals the CPU's bit for bit; inexact inputs decline."""
    rng = np.random.default_rng(31)
    for a, b in _products(rng):
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        expected, _ = router.dense_gemm(a, b, backend="cpu")
        product, ran = router.dense_gemm(a, b, backend=backend)
        assert product is not None, ran
        assert ran == backend
        assert product.tobytes() == expected.tobytes()
        assert np.array_equal(expected, (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float64))
    refused, why = router.dense_gemm(np.full((2, 2), 0.5), np.ones((2, 2)), backend=backend)
    assert refused is None and "exact" in why


def test_bundled_blas_backend(profile_text):
    """numpy's bundled BLAS (64-bit integers) is a backend wherever numpy
    ships it: made, calibrated exact, logged, and bit for bit with the CPU."""
    bundled = machine.bundled_blas()
    router = _kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                         blas_libraries=bundled, graphblas_libraries=[], call_grant_gb=1.0)
    backend = _backend_with(router, "blas:")
    assert (backend is not None) == bool(bundled), router.log_lines()
    if backend is None:
        return
    assert backend == "blas:" + bundled[0]
    _check_products(router, backend)
    cost, = [c for c in json.loads(router.costs()) if c["backend"] == backend]
    assert cost["op"] == "dense_gemm" and cost["measured"] and cost["exact"], cost
    line, = [line for line in router.log_lines().splitlines() if line.startswith("[MATH] op=dense_gemm ")]
    assert " " + backend + "=" in line


def test_system_blas_backend(profile_text):
    """The system OpenBLAS (32-bit integers) is a backend when installed."""
    router = _kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                         blas_libraries=["libopenblas.so.0"], graphblas_libraries=[],
                                         call_grant_gb=1.0)
    backend = _backend_with(router, "blas:")
    assert (backend is not None) == SYSTEM_BLAS_PRESENT, router.log_lines()
    if backend is not None:
        _check_products(router, backend)


def test_absent_blas_is_not_made_and_the_cpu_answers(profile_text):
    """A BLAS name that does not open: not made, the reason logged, the CPU answers."""
    router = _kernel.machine_math_router(profile_text, gpu="off", max_threads=2, scale=1 / 64,
                                         blas_libraries=["libopenblas-absent.so.0"], graphblas_libraries=[],
                                         call_grant_gb=1.0)
    assert _backend_with(router, "blas:") is None
    assert "[MATH] not_made backend=blas" in router.log_lines()
    assert "cannot open shared object file" in router.log_lines()
    a = np.arange(12, dtype=np.float64).reshape(3, 4) - 6
    b = np.arange(8, dtype=np.float64).reshape(4, 2) - 4
    product, ran = router.dense_gemm(a, b)
    assert ran == "cpu" and np.array_equal(product, (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float64))


def test_device_matrix_library(profile_text):
    """CLBlast on an OpenCL device (one on the host's cores here): made only
    when the library is installed; when made, exact and bit for bit."""
    router = _kernel.machine_math_router(profile_text, max_threads=2, scale=1 / 64, include_cpu_devices=True,
                                         blas_libraries=[], graphblas_libraries=[], call_grant_gb=1.0)
    backend = _backend_with(router, "clblast:")
    if not MATRIX_LIBRARY_PRESENT:
        assert backend is None
        return
    if backend is None:  # no OpenCL device with double precision on this machine
        return
    _check_products(router, backend)
    costs = [c for c in json.loads(router.costs()) if c["backend"] == backend and c["small_items"]]
    assert costs and all(c["exact"] for c in costs if c["measured"]), costs
