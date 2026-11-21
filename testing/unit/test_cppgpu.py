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
"""The C++ route's distance checks on the device (``davinci._cppgpu``).

WHAT A MACHINE WITHOUT A GPU CAN SHOW, and this module shows it:

* the device path's ANSWER: with the choice forced, every routed distance
  form of ``test_cpproute_distance`` answers through
  ``_cppgpu.device_pairs`` the C++ kernels' pairs, pair for pair -- the
  self-pool forms through the C++ kernels' OpenCL device lane where the
  machine has an OpenCL device (the module allows a CPU one, so a machine
  without a GPU runs the lane's kernels on its cores), every other form,
  and every form on a machine without one, through the C++ kernels
  themselves, counted as a fallback;
* the CHOICE: only a run that asks for the gpu and can reach one, and
  only from ``settings.gpu_distance_min_edges`` edges up, both operands
  counted;
* the SETTINGS: ``DAVINCI_DEVICE`` as the device's default, the
  threshold's validation.

That the kernel really runs on the device for a large check is
``testing/gpu/test_device_distance.py``'s subject.
"""

import pytest

import test_cpproute_distance as dist

from davinci import _cppgpu, _kernel, cpproute
from davinci.settings import GPU_DISTANCE_MIN_EDGES, Settings, settings


@pytest.fixture(scope="module", autouse=True)
def _lane_on_any_device():
    """The lane set up on any OpenCL device, a CPU one included.

    Yields
    ------
    None
        Nothing.
    """
    _kernel.lane_configure(allow_cpu_device=True)
    yield


@pytest.fixture(autouse=True)
def _restored():
    """The session's device and threshold put back after each test.

    Yields
    ------
    None
        Nothing.
    """
    before = (settings.device, settings.gpu_distance_min_edges)
    yield
    settings.device, settings.gpu_distance_min_edges = before


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The distance scenes of ``test_cpproute_distance``, written once.

    Returns
    -------
    str
        The file's path.
    """
    return dist.write_scene(str(tmp_path_factory.mktemp("cppgpu") / "scene.gds"))


def _box(x1, y1, x2, y2):
    """A box as a closed ring's corners.

    Returns
    -------
    list
        Four ``(x, y)`` corners.
    """
    return [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]


def _write_gds(path, layers):
    """Write ``{layer: [ring, ...]}`` on datatype 0 of one cell, as GDS.

    Returns
    -------
    str
        The path written.
    """
    import _gdsgen as g
    import _layoutgen

    body = b"".join(g.boundary(layer, 0, ring)
                    for layer, rings in layers.items()      # loop-ok: fixture
                    for ring in rings)                      # loop-ok: fixture
    return _layoutgen.write(path, g.library(g.structure("TOP", body)))


def _write_oasis(path, layers):
    """Write ``{layer: [ring, ...]}`` on datatype 0 of one cell, as OASIS.

    Returns
    -------
    str
        The path written.
    """
    import _oasisgen as oas

    body = oas.cell(name="TOP") + b"".join(
        oas.polygon(layer, 0, ring)
        for layer, rings in layers.items()                  # loop-ok: fixture
        for ring in rings)                                  # loop-ok: fixture
    with open(path, "wb") as out:
        out.write(oas.assemble(body))
    return path


def _far_layers(x):
    """Layers 1-3 of a small scene whose every coordinate lies near ``x``.

    Two boxes 500 dbu apart on layer 1, a box enclosing the first by
    50 dbu (less than 0.1 um) on layer 2, a larger box on layer 3: the
    enclosure and the overlap forms find pairs.

    Returns
    -------
    dict
        ``{layer: [ring, ...]}``.
    """
    return {1: [_box(x, 0, x + 1000, 1000), _box(x + 1500, 0, x + 2500, 1000)],
            2: [_box(x - 50, -50, x + 1050, 1050)],
            3: [_box(x, 0, x + 5000, 5000)]}


@pytest.fixture(scope="module")
def far_scenes(tmp_path_factory):
    """Scenes past the device kernel's +-2**29 window, written once.

    Returns
    -------
    dict
        ``{name: path}``: ``past_window_int32`` (GDS at x = 6e8 dbu, an
        int32 run) and ``int64_width`` (OASIS at x = 3e9 dbu, an int64
        run).
    """
    folder = tmp_path_factory.mktemp("cppgpu_far")
    return {
        "past_window_int32": _write_gds(str(folder / "past_window.gds"),
                                        _far_layers(600_000_000)),
        "int64_width": _write_oasis(str(folder / "int64_width.oas"),
                                    _far_layers(3_000_000_000))}


def _route_rows(path, call, forced, monkeypatch):
    """One call on the C++ route, its pair kernel chosen or not.

    Parameters
    ----------
    path : str
        The scene.
    call : callable
        ``call(a, b, ring) -> Layer``.
    forced : bool
        Whether the device path is taken whatever the size.
    monkeypatch : pytest.MonkeyPatch
        Forces the choice.

    Returns
    -------
    tuple
        ``(rows, device calls it made)``.
    """
    monkeypatch.setattr(_cppgpu, "wants_device", lambda mine, theirs, pool="self": forced)
    before = sum(_cppgpu.device_counts().values())
    rows = dist._rows(call(*dist._reads(path)))
    return rows, sum(_cppgpu.device_counts().values()) - before


#: The routed forms the device path serves: the polygon receivers. An edge
#: receiver's ``width`` is answered by the C++ kernels on the host -- every
#: edge a body of its own (``CppChecksMixin._cpp_edge_width``) -- and so is
#: its two-layer check against an edge partner (``edges-*``: both sides read
#: as merged edges, ``CppChecksMixin._cpp_edge_two_layer``); neither asks for
#: the device, forced or not (``TestAnEdgeReceiverStaysOnTheHost``).
_HOST_ONLY = ("edge-receiver", "edges-")
_ON_DEVICE = [c for c in dist._ANSWERED if not c[0].startswith(_HOST_ONLY)]
_EDGE_RECEIVERS = [c for c in dist._ANSWERED if c[0].startswith(_HOST_ONLY)]


class TestTheDevicePathAnswers:
    """The device path's pairs are the C++ kernels' pairs."""

    @pytest.mark.parametrize("case", _ON_DEVICE, ids=lambda c: c[0])
    def test_the_pairs_are_the_kernels(self, scene, case, monkeypatch):
        fell_back = sum(_cppgpu.fallback_counts().values())
        on_device, taken = _route_rows(scene, case[1], True, monkeypatch)
        fell_back = sum(_cppgpu.fallback_counts().values()) - fell_back
        in_cpp, not_taken = _route_rows(scene, case[1], False, monkeypatch)
        # ASKED ONCE: answered by the lane, or counted as a fallback
        assert taken + fell_back == 1 and not_taken == 0
        assert on_device == in_cpp, (
            f"{case[0]}: {len(on_device)} device pairs against "
            f"{len(in_cpp)} C++ pairs")

    def test_the_lane_takes_a_space_check(self, scene, monkeypatch):
        """Where the machine has the lane, a self-pool check is its answer."""
        rows, taken = _route_rows(scene, lambda a, b, r: a.space(0.5),
                                  True, monkeypatch)
        assert taken == int(_cppgpu.lane_ready())
        assert len(rows) > 0

    def test_the_scene_fires(self, scene, monkeypatch):
        """The differential means something only where pairs are found."""
        rows, _taken = _route_rows(scene, lambda a, b, r: a.space(0.5),
                                   True, monkeypatch)
        assert len(rows) > 0

    @pytest.mark.parametrize("whole", [False, True])
    @pytest.mark.parametrize("read_back_failure", [False, True])
    def test_rectangle_filter_removes_device_rows(self, tmp_path, monkeypatch,
                                                  whole, read_back_failure):
        """A self-pool waiver filters lane rows and CPU fallback rows."""
        path = _write_gds(str(tmp_path / "rect_space.gds"), {
            1: [_box(0, 0, 1000, 1000), _box(1500, 0, 2500, 1000)]})

        def plain(a, b, r):
            return a.space(0.6, whole_edges=whole)

        def filtered(a, b, r):
            return a.space(0.6, whole_edges=whole, rect_filter="one_side_allowed")

        baseline, _ = _route_rows(path, plain, False, monkeypatch)
        want, _ = _route_rows(path, filtered, False, monkeypatch)
        assert baseline and not want
        monkeypatch.setenv("DAVINCI_LANE_FAIL_READ_BACK", str(int(read_back_failure)))
        before = sum(_cppgpu.fallback_counts().values())
        got, taken = _route_rows(path, filtered, True, monkeypatch)
        assert got == want
        # Native lane admission keeps whole-edge shielding on the CPU:
        # markers can reach beyond a hollow subject's near-edge pool.
        assert taken == int(_cppgpu.lane_ready() and not whole and not read_back_failure)
        assert taken + sum(_cppgpu.fallback_counts().values()) - before == 1

    def test_the_answer_is_the_routes_kind(self, scene, monkeypatch):
        monkeypatch.setattr(_cppgpu, "wants_device", lambda mine, theirs, pool="self": True)
        a, b, _ring = dist._reads(scene)
        got = a.separation(b, 0.3)
        assert got.lay_type == "edge_pair"
        # a host column: numpy, whose `device` is the string "cpu"
        device = got.edge_pair_array.a_x1.device
        assert getattr(device, "type", device) == "cpu"
        # the run's width
        assert str(got.edge_pair_array.a_x1.dtype).split(".")[-1] == str(a.x.dtype).split(".")[-1]
        assert not bool(got.edge_pair_array.symmetric.any())
        assert bool(a.width(0.5).edge_pair_array.symmetric.all())


class TestAnEdgeReceiverStaysOnTheHost:
    """An edge receiver's width is the C++ kernels' answer, even forced."""

    def test_there_are_edge_receivers(self):
        assert len(_EDGE_RECEIVERS) >= 6

    @pytest.mark.parametrize("case", _EDGE_RECEIVERS, ids=lambda c: c[0])
    def test_the_device_is_never_asked(self, scene, case, monkeypatch):
        in_cpp, _taken = _route_rows(scene, case[1], False, monkeypatch)
        before = sum(_cppgpu.fallback_counts().values())
        forced, taken = _route_rows(scene, case[1], True, monkeypatch)
        assert taken == 0 and forced == in_cpp
        assert sum(_cppgpu.fallback_counts().values()) == before


class TestTheDeviceIsBounded:
    """A device that cannot hold a check costs nothing but the C++ answer."""

    def test_over_the_budget_is_answered_in_cpp(self, scene, monkeypatch):
        """A check the device budget cannot hold: the C++ kernels' answer."""
        call = lambda a, b, r: a.space(0.5)  # noqa: E731
        want, _taken = _route_rows(scene, call, False, monkeypatch)
        monkeypatch.setattr(_cppgpu, "_budget_bytes", lambda: 1)
        before = sum(_cppgpu.fallback_counts().values())
        got, taken = _route_rows(scene, call, True, monkeypatch)
        assert got == want and taken == 0 and len(got) > 0
        assert sum(_cppgpu.fallback_counts().values()) == before + 1

    @pytest.mark.parametrize("scene_name", ["past_window_int32", "int64_width"])
    @pytest.mark.parametrize("case", _ON_DEVICE, ids=lambda c: c[0])
    def test_past_the_window_is_answered_in_cpp(self, far_scenes, scene_name,
                                                case, monkeypatch):
        """Past +-2**29 the device kernel is not exact; the C++ kernels are."""
        path = far_scenes[scene_name]
        want, _taken = _route_rows(path, case[1], False, monkeypatch)
        before = sum(_cppgpu.fallback_counts().values())
        got, taken = _route_rows(path, case[1], True, monkeypatch)
        assert got == want and taken == 0
        assert sum(_cppgpu.fallback_counts().values()) == before + 1

    @pytest.mark.parametrize("scene_name", ["past_window_int32", "int64_width"])
    def test_the_far_scenes_fire(self, far_scenes, scene_name, monkeypatch):
        """The fallback means something only where the C++ kernels find pairs."""
        rows, _taken = _route_rows(far_scenes[scene_name],
                                   lambda a, b, r: a.enclosed(b, 0.1), False,
                                   monkeypatch)
        assert len(rows) > 0


class _Region:
    """A stand-in region that only counts vertices."""

    def __init__(self, vertices):
        """Keep the count.

        Parameters
        ----------
        vertices : int
            What :meth:`vertex_count` answers.
        """
        self.vertices = vertices

    def vertex_count(self):
        """The count given.

        Returns
        -------
        int
            The vertices.
        """
        return self.vertices


class TestTheChoice:
    """Which runs and which sizes take the device path."""

    def test_never_on_a_cpu_run(self):
        settings.device = "cpu"
        settings.gpu_distance_min_edges = 0
        assert not _cppgpu.wants_device(_Region(10 ** 9), None)

    def test_never_without_a_device(self, monkeypatch):
        settings.device = "gpu"
        settings.gpu_distance_min_edges = 0
        monkeypatch.setattr(_cppgpu, "lane_ready", lambda op=None: False)
        assert not _cppgpu.wants_device(_Region(10 ** 9), None)

    @pytest.mark.parametrize("mine,theirs,taken", [
        (999, None, False), (1000, None, True),
        (600, 399, False), (600, 400, True)])
    def test_from_the_threshold_up(self, monkeypatch, mine, theirs, taken):
        settings.device = "gpu"
        settings.gpu_distance_min_edges = 1000
        monkeypatch.setattr(_cppgpu, "lane_ready", lambda op=None: True)
        other = None if theirs is None else _Region(theirs)
        assert _cppgpu.wants_device(_Region(mine), other) is taken

    def test_none_keeps_every_check_on_the_host(self, monkeypatch):
        settings.device = "gpu"
        settings.gpu_distance_min_edges = None
        monkeypatch.setattr(_cppgpu, "lane_ready", lambda op=None: True)
        assert not _cppgpu.wants_device(_Region(10 ** 9), None)

    def test_a_cpu_run_never_loads_the_lane(self, monkeypatch):
        """A CPU run decides before the OpenCL library is even asked for."""
        settings.device = "cpu"
        settings.gpu_distance_min_edges = 0

        def refused(op=None):
            raise AssertionError("the lane was asked on a CPU run")

        monkeypatch.setattr(_cppgpu, "lane_ready", refused)
        assert not _cppgpu.wants_device(_Region(10 ** 9), None)

    @pytest.mark.parametrize("theirs,pool", [(400, "two_layer"), (None, "intra")])
    def test_a_check_the_lane_does_not_take_never_opens_it(self, monkeypatch, theirs, pool):
        """A large two-layer or own-polygon check is asked without the device set up.

        ``device_pairs`` then counts it as answered on the host, and the
        process never pays the OpenCL start-up for it.
        """
        settings.device = "gpu"
        settings.gpu_distance_min_edges = 1000

        def refused(op=None):
            raise AssertionError("the lane was set up for a check it does not take")

        monkeypatch.setattr(_cppgpu, "lane_ready", refused)
        other = None if theirs is None else _Region(theirs)
        assert _cppgpu.wants_device(_Region(600 if theirs else 1000), other, pool)

    def test_the_count_is_the_regions_edges(self, scene):
        settings.device = "cpu"
        a = dist._reads(scene)[0]
        region = cpproute.region_of(a)
        # THE EDGES THE C++ KERNELS COLLECT, holes included (the scene's
        # framed plate holds one): a merged ring repeats no vertex, so its
        # vertices are its edges
        assert int(region.holes().count()) > 0
        assert region.vertex_count() == region.kernel_edge_count() > 0


class TestTheSettings:
    """``DAVINCI_DEVICE`` and ``gpu_distance_min_edges``."""

    @pytest.mark.parametrize("word", ["cpu", "gpu", "auto", "GPU"])
    def test_the_device_default_is_read(self, monkeypatch, word):
        monkeypatch.setenv("DAVINCI_DEVICE", word)
        assert Settings().device == word.lower()

    def test_the_device_default_is_the_cpu(self, monkeypatch):
        monkeypatch.delenv("DAVINCI_DEVICE", raising=False)
        assert Settings().device == "cpu"

    def test_the_backends_word_is_refused(self, monkeypatch):
        monkeypatch.setenv("DAVINCI_DEVICE", "cuda")
        with pytest.raises(ValueError, match="settings.device"):
            Settings()

    def test_the_threshold_default(self, monkeypatch):
        monkeypatch.delenv("DAVINCI_GPU_DISTANCE_MIN_EDGES", raising=False)
        assert Settings().gpu_distance_min_edges == GPU_DISTANCE_MIN_EDGES

    @pytest.mark.parametrize("word,value", [("5000", 5000), ("0", 0), (" none ", None),
                                            ("NONE", None), ("", GPU_DISTANCE_MIN_EDGES)])
    def test_the_threshold_is_read_from_the_environment(self, monkeypatch, word, value):
        monkeypatch.setenv("DAVINCI_GPU_DISTANCE_MIN_EDGES", word)
        assert Settings().gpu_distance_min_edges == value

    @pytest.mark.parametrize("word", ["-1", "1.5", "many"])
    def test_a_bad_threshold_in_the_environment_is_refused(self, monkeypatch, word):
        monkeypatch.setenv("DAVINCI_GPU_DISTANCE_MIN_EDGES", word)
        with pytest.raises(ValueError, match="DAVINCI_GPU_DISTANCE_MIN_EDGES"):
            Settings()

    @pytest.mark.parametrize("value", [0, 1, 1 << 30, None])
    def test_the_threshold_takes(self, value):
        own = Settings()
        own.gpu_distance_min_edges = value
        assert own.gpu_distance_min_edges == value

    def test_the_threshold_takes_a_numpy_integer(self):
        import numpy as np

        own = Settings()
        own.gpu_distance_min_edges = np.int64(1000)
        assert own.gpu_distance_min_edges == 1000
        assert type(own.gpu_distance_min_edges) is int

    @pytest.mark.parametrize("device,level", [("gpu", "WARNING"), ("cpu", "DEBUG")])
    def test_a_lane_without_a_device_says_so_once(self, monkeypatch, caplog, device, level):
        """No usable OpenCL device: a GPU run is warned once, with the reason."""
        settings.device = device
        monkeypatch.setattr(_cppgpu, "_ASKED", [])
        monkeypatch.setattr(_kernel, "lane_configure", lambda allow, **kwargs: (False, "no OpenCL device"))
        monkeypatch.setattr(_kernel, "lane_ready", lambda op=None: False)
        with caplog.at_level("DEBUG", logger="davinci"):
            assert not _cppgpu.lane_ready()
            assert not _cppgpu.lane_ready()
        said = [r for r in caplog.records
                if "device lane is off" in r.message and "no OpenCL device" in r.message]
        assert [r.levelname for r in said] == [level]

    def test_a_forked_child_asks_the_lane_again(self, monkeypatch):
        """The guard is per process: a child (another pid in the guard) configures afresh, its parent once."""
        import os

        calls = []
        monkeypatch.setattr(_kernel, "lane_configure",
                            lambda allow, **kwargs: calls.append(kwargs) or (False, "no OpenCL device"))
        monkeypatch.setattr(_kernel, "lane_ready", lambda op=None: False)
        monkeypatch.setattr(_kernel, "lane_choice", lambda: "space: cpu\nnets: cpu\n")
        monkeypatch.setattr(_cppgpu, "_ASKED", [os.getpid() + 1])  # what a forked child inherits
        _cppgpu.lane_ready()
        _cppgpu.lane_ready()
        assert len(calls) == 1 and _cppgpu._ASKED == [os.getpid()]

    def test_the_lane_is_measured_at_the_works_thread_team(self, monkeypatch):
        """Calibration gets the thread team the process's work runs on, not the run's ceiling."""
        seen = []
        monkeypatch.setattr(_kernel, "lane_configure",
                            lambda allow, **kwargs: seen.append(kwargs["threads"]) or (False, "no OpenCL device"))
        monkeypatch.setattr(_kernel, "lane_ready", lambda op=None: False)
        monkeypatch.setattr(_kernel, "lane_choice", lambda: "space: cpu\nnets: cpu\n")
        monkeypatch.setattr(settings, "threads", 1)
        monkeypatch.setattr(_cppgpu, "_ASKED", [])
        settings.max_threads = 12
        try:
            _cppgpu.lane_ready()
        finally:
            settings.max_threads = None
        assert seen == [1]

    @pytest.mark.parametrize("value", [-1, 1.5, "100", True])
    def test_the_threshold_refuses(self, value):
        own = Settings()
        with pytest.raises(ValueError, match="gpu_distance_min_edges"):
            own.gpu_distance_min_edges = value


@pytest.fixture(scope="session", autouse=True)
def no_rejected_device_answers():
    """A real fixture disagreement must remain visible even after CPU recovery."""
    yield
    from davinci import _kernel
    assert _kernel.lane_counters()["rejected_answers"] == 0


def test_summary_reports_rejected_answers(monkeypatch, capsys):
    """A recovered device defect is explicitly an engine fault in the run summary."""
    counts = dict(_kernel.lane_counters(), rejected_answers=1)
    monkeypatch.setattr(_kernel, "lane_counters", lambda: counts)
    cpproute._summary()
    output = capsys.readouterr().err
    assert "1 rejected answers" in output
    assert "device answer rejection: an engine fault, please report it" in output
