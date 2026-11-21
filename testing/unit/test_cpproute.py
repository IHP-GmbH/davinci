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
"""The C++ route against KLayout 0.30.9.

THE STORED ANSWERS -- the builder corpus
(``data/<command>/klayout_0_30_9.json``) and the pair corpus for
``ongrid`` -- replayed with every routed command answered by the
geometry core, plus what the route itself promises: it is taken, it
is counted, and its answers equal the frozen answers release 1.2.0's
Python bodies gave on the same builds.
"""

import pytest

import _cmdbuilders as cb
import _cmdpairs as cp

from davinci import cpproute
from davinci.settings import settings

# THE ROUTE IS THE HOST: the C++ commands have no device path, so a device
# trace judges every test here by design rather than as a dropped device.
pytestmark = pytest.mark.host


def _matches(request, got, suffix=""):
    """Whether a native answer equals release 1.2.0's frozen answer.

    The answers release 1.2.0's Python bodies gave on the same builds are frozen in
    ``data/frozen/test_cpproute.json`` (see ``_frozen``).
    """
    from _frozen import Frozen

    got, want = Frozen(__file__).expect(request, got, suffix)
    return got == want


def _size_area(layer):
    """A result's row count and area in dbu^2, as plain integers."""
    return [int(layer.size), int(layer.area().value)]


@pytest.fixture(autouse=True)
def _a_cpu_run():
    """Every test on a CPU run, the session's device afterwards.

    Yields
    ------
    None
        Nothing.

    Notes
    -----
    THE ROUTE'S CASES ARE CPU-RUN CASES whatever device the session
    chose; that a GPU run answers them the same, on the host, is
    ``test_cpproute_device.py``'s subject.
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.fixture()
def cpp():
    """The C++ route for one test: the only route, so nothing to set.

    Yields
    ------
    None
        Nothing.
    """
    yield


def _builder(command, tmp_path, container="gds"):
    """One builder fixture's operands, read on the current route.

    Parameters
    ----------
    command : str
        The fixture's directory.
    tmp_path : pathlib.Path
        The test's temporary directory.
    container : str, optional
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    tuple
        ``(variants, a, b)``.
    """
    oracle = cb.load(command)
    layout = cb.opened(oracle, str(tmp_path), container)
    return (oracle["variants"], layout.read_layer(*oracle["a_layer"]),
            layout.read_layer(*oracle["b_layer"]))


def _mirrored(tmp_path):
    """A cell placed twice, the second image MIRRORED, the two overlapping.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the file goes.

    Returns
    -------
    davinci.Layout
        The opened layout: layer 1/0 is two 3 x 1 um boxes overlapping by
        2 x 0.5 um once flattened.
    """
    import _gdsgen as g
    import _layoutgen

    import davinci

    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 1000),
                                                 (3000, 1000), (3000, 0)]))
    top = g.structure("TOP", g.sref("LEAF", 0, 0)
                      + g.sref("LEAF", 1000, 1500, reflect=True))
    path = _layoutgen.write(str(tmp_path / "mirrored.gds"),
                            g.library(leaf + top))
    return davinci.Layout(path)


class TestAgainstKLayout:
    """The builder corpus's stored answers, on the C++ route."""

    @pytest.mark.parametrize("container", cb.CONTAINERS)
    @pytest.mark.parametrize("command,key,op", [
        ("and", "9/0", lambda a, b: a & b),
        ("not", "17/0", lambda a, b: a - b),
        ("or", "18/0", lambda a, b: a | b),
        ("holes", "16/0", lambda a, b: a.holes()),
        ("sized", "21/0", lambda a, b: a.sized(0.5)),
        ("sized", "21/1", lambda a, b: a.sized(-0.3)),
        ("sized", "23/0", lambda a, b: a.sized(0.5, "square_limit")),
        ("sized", "24/0", lambda a, b: a.sized(0.5, "diamond_limit"))])
    def test_the_stored_answer(self, cpp, tmp_path, container, command, key,
                               op):
        variants, a, b = _builder(command, tmp_path, container)
        have, want = cb.agrees(op(a, b), variants[key])
        assert have == want

    @pytest.mark.parametrize("record", cp.answers(cp.load("ongrid")),
                             ids=lambda r: r["category"])
    def test_ongrid(self, cpp, tmp_path, record):
        oracle = cp.load("ongrid")
        layers = cp.receivers(oracle, cp.opened(oracle, str(tmp_path)))
        got = cp.pairs_of(cp.call(record, layers), record["unordered"])
        assert got == record["pairs"]


class TestTheRoute:
    """The route is taken, counted, and falls back where it must."""

    def test_a_read_is_adopted_and_a_command_counted(self, cpp, tmp_path):
        _variants, a, b = _builder("and", tmp_path)
        assert isinstance(a, cpproute.CppLayer)
        before = cpproute.route_counts()["cpp"].get("__and__", 0)
        a & b
        assert cpproute.route_counts()["cpp"]["__and__"] == before + 1

    def test_the_thread_setting_reaches_the_flat_engine(self, cpp, tmp_path):
        from davinci import _kernel

        before = settings.threads
        try:
            settings.threads = 3
            _variants, a, b = _builder("and", tmp_path)
            a & b
            assert _kernel.max_threads() == 3
        finally:
            settings.threads = before

    def test_a_filter_of_a_routed_answer_is_the_1_2_0_answer(self, request, cpp, tmp_path):
        _variants, a, b = _builder("and", tmp_path)
        routed = (a & b).with_area(0, None)
        assert _matches(request, _size_area(routed))

    def test_a_complemented_exact_ratio_is_native(self, request, cpp, tmp_path):
        """The exact complement matches the preserved body without falling back."""
        _variants, a, _b = _builder("and", tmp_path)
        name = "without_area_ratio"
        before = cpproute.route_counts()
        got = a.without_area_ratio(1.5)
        now = cpproute.route_counts()
        assert now["fallback"].get(name, 0) == before["fallback"].get(name, 0)
        assert now["cpp"].get(name, 0) == before["cpp"].get(name, 0) + 1
        assert _matches(request, _size_area(got))

    @pytest.mark.parametrize("call", [
        lambda a, b: a.sized(0.0), lambda a, b: (b & b).sized(0.1),
        lambda a, b: (b & b).sized(-0.1, "diamond_limit"),
        lambda a, b: (b & b).sized(0.2, 0.1)],
        ids=["zero", "rectilinear", "rectilinear_mode", "anisotropic"])
    def test_sizing_routes_and_equals_the_1_2_0_answer(self, request, cpp, tmp_path,
                                                       call):
        # THE ROUTE'S OWN SIZER answers every one of these; on axis-parallel
        # input it and release 1.2.0's sizing are both exact, so the answers
        # are equal outright.
        _variants, a, b = _builder("sized", tmp_path)
        before = cpproute.route_counts()["cpp"].get("sized", 0)
        got = call(a, b)
        assert isinstance(got, cpproute.CppLayer)
        assert cpproute.route_counts()["cpp"]["sized"] == before + 1
        assert _matches(request, _size_area(got))

    @pytest.mark.parametrize("call", [
        lambda a: a.sized(0.5), lambda a: a.sized(-0.2, "octagon_limit"),
        lambda a: a.sized(0.2, 0.1)],
        ids=["sloped", "sloped_mode", "sloped_anisotropic"])
    def test_sloped_sizing_routes(self, cpp, tmp_path, call):
        # The corpus's `a` holds a sloped shape: routed too, and held to
        # KLayout by the sizing suites (test_cmd_sized*, test_flatoracle).
        _variants, a, _b = _builder("sized", tmp_path)
        before = cpproute.route_counts()["cpp"].get("sized", 0)
        assert isinstance(call(a), cpproute.CppLayer)
        assert cpproute.route_counts()["cpp"]["sized"] == before + 1

    @pytest.mark.parametrize("d", [-0.001, 0.1])
    def test_an_empty_receiver_is_sized_to_nothing_on_the_route(self, cpp, tmp_path, d):
        # THE SIZER REFUSES A SHRINK OF NO RINGS (no owners); the route answers
        # the empty layer itself, as release 1.2.0's body did, so a run never
        # hands an empty layer to the command's interface for it (the IHP deck's
        # `digisub_drw.sized(-0.001)` on a design without digisub).
        from davinci._cppfilters import SIZE_REFUSALS

        _variants, _a, b = _builder("sized", tmp_path)
        empty = b - b
        before = cpproute.route_counts()
        refused = sum(SIZE_REFUSALS.values())
        got = empty.sized(d)
        after = cpproute.route_counts()
        assert type(got) is cpproute.CppLayer and got.is_empty()
        assert after["cpp"]["sized"] == before["cpp"].get("sized", 0) + 1
        assert after["fallback"].get("sized", 0) == before["fallback"].get("sized", 0)
        assert sum(SIZE_REFUSALS.values()) == refused

    def test_mixed_signs_are_answered_with_one_sign(self, cpp, tmp_path):
        # (0.5, -0.25) is the reference's (0.5, 0.25): the larger offset's
        # sign (test_cmd_sized_mixed_signs.py), answered here, not refused
        from davinci._cppfilters import SIZE_REFUSALS

        _variants, a, _b = _builder("sized", tmp_path)
        before = cpproute.route_counts()["fallback"].get("sized", 0)
        refused = sum(SIZE_REFUSALS.values())
        got = a.sized(0.5, -0.25)
        assert type(got) is cpproute.CppLayer
        assert cpproute.route_counts()["fallback"].get("sized", 0) == before
        assert sum(SIZE_REFUSALS.values()) == refused
        assert got.area().value == a.sized(0.5, 0.25).area().value

    def test_a_cpp_answer_materialises_to_the_1_2_0_rows(self, request, cpp,
                                                         tmp_path):
        _variants, a, b = _builder("not", tmp_path)
        got = a - b
        assert got.x is not None and int(got.sizes.sum()) == len(got.x)
        assert _matches(request, _size_area(got))

    def test_a_mirrored_image_overlapping_a_plain_one_merges(self, cpp,
                                                             tmp_path):
        # THE BRIDGE ORIENTS EVERY RING: a mirrored placement reverses the
        # ring, and under the non-zero rule an overlap of opposite
        # windings would be cut out of the merge as a false notch.
        a = _mirrored(tmp_path).read_layer(1, 0)
        got = a | a
        assert isinstance(got, cpproute.CppLayer)
        assert got.size == 1
        assert int(got.area().value) == 2 * 3000 * 1000 - 2000 * 500
        assert int(got.sizes.sum()) == 8

    def test_an_empty_operand_is_answered_outright(self, cpp, tmp_path):
        _variants, a, b = _builder("and", tmp_path)
        whole = int((a | a).area().value)
        empty = (a & b) - (a | b)
        assert empty.size == 0
        assert (a & empty).size == 0 and (empty & a).size == 0
        assert (empty - a).size == 0
        for got in (a - empty, a | empty, empty | a, a ^ empty, empty ^ a):
            assert int(got.area().value) == whole

    def test_identical_polygons_pair_off(self, cpp, tmp_path):
        # A POLYGON BOTH OPERANDS HOLD is answered before any clipping:
        # all of it to `and` and `or`, none of it to `not` and `xor`.
        _variants, a, _b = _builder("and", tmp_path)
        merged = a | a
        whole = int(merged.area().value)
        assert (merged - merged).size == 0 and (merged ^ merged).size == 0
        assert int((merged & merged).area().value) == whole
        first = merged.select([0])
        rest = merged - first
        assert rest.size == merged.size - 1
        assert int(rest.area().value) + int(first.area().value) == whole

    def test_edges_and_their_angles(self, request, cpp, tmp_path):
        _variants, a, _b = _builder("and", tmp_path)
        edges = a.to_edges()
        assert edges.lay_type == "edge"
        kept = edges.without_angle(0, True).without_angle(90, True)
        assert _matches(request, int(kept.size))
