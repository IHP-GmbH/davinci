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
"""The C++ route on the run's own device, over a HIERARCHICAL layout.

A GPU RUN KEEPS THE ROUTE: it resolves its device to the host for
everything but the distance checks above their size threshold
(``_runcontext.device_word``), so the route answers exactly as on a CPU
run.

So each routed command kind -- a polygon command, an edge command,
``select``, a materialisation -- runs here on the SESSION's device,
over two cells placed four times (one image mirrored): the route
answers it on every device, with the rows and areas written below.

:class:`TestAGpuRunKeepsTheRoute` shows the rule without a gpu: under
``settings.device = "gpu"`` on a machine with none (CI) a read is
adopted and every CppLayer method answers on the route.
"""

import pytest

import _gdsgen as g
import _layoutgen

import davinci
from davinci import cpproute
from davinci.settings import settings

#: The merged area of layer 1/0: two 3 x 1 um images overlapping by
#: 2 x 0.5 um; dbu^2.
_A_AREA = 2 * 3000 * 1000 - 2000 * 500
#: Layer 1/0 within the first pad: 0.5 x 1 + 1 x 1 - 0.5 x 0.5 um.
_AND_AREA = 500 * 1000 + 1000 * 1000 - 500 * 500


@pytest.fixture()
def cpp():
    """The C++ route for one test, on the session's device: the only route,
    so nothing to set.

    Yields
    ------
    None
        Nothing.
    """
    yield


def _hier(tmp_path, name):
    """Two cells, each placed twice; one image of the first mirrored.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the file goes.
    name : str
        Its stem.

    Returns
    -------
    davinci.Layout
        Layer 1/0: two 3 x 1 um boxes overlapping once flattened (LEAF).
        Layer 2/0: two disjoint 1 x 4 um pads (PAD), the first crossing
        both boxes.
    """
    leaf = g.structure("LEAF", g.boundary(1, 0, [(0, 0), (0, 1000),
                                                 (3000, 1000), (3000, 0)]))
    pad = g.structure("PAD", g.boundary(2, 0, [(0, 0), (0, 4000),
                                               (1000, 4000), (1000, 0)]))
    top = g.structure("TOP", g.sref("LEAF", 0, 0)
                      + g.sref("LEAF", 1000, 1500, reflect=True)
                      + g.sref("PAD", 2500, -1000)
                      + g.sref("PAD", 6000, -1000))
    path = _layoutgen.write(str(tmp_path / f"{name}.gds"),
                            g.library(leaf + pad + top))
    return davinci.Layout(path)


def _routed_calls():
    """Every call the route has answered so far.

    Returns
    -------
    int
        The sum over commands.
    """
    return sum(cpproute.route_counts()["cpp"].values())


def _fallen_calls():
    """Every routed call that fell back so far.

    Returns
    -------
    int
        The sum over commands.
    """
    return sum(cpproute.route_counts()["fallback"].values())


def _routed(tmp_path, call, measure):
    """``call(a, b)`` on the route, measured.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where the layout goes.
    call : callable
        ``(layer 1/0, layer 2/0) -> answer``.
    measure : callable
        ``answer -> comparable value``.

    Returns
    -------
    tuple
        ``(measure of the answer, routed calls the call made)``.
    """
    layout = _hier(tmp_path, "cpp")
    before = _routed_calls()
    got = measure(call(layout.read_layer(1, 0), layout.read_layer(2, 0)))
    return got, _routed_calls() - before


def _count_area(layer):
    """``(rows, area)`` of a polygon layer.

    Returns
    -------
    tuple of int
        Row count and covered area in dbu^2.
    """
    return int(layer.size), int(layer.area().value) if layer.size else 0


class TestEachKindOnTheRunDevice:
    """Each routed command kind, hierarchical, on the session's device."""

    # The covered area is the question; the route's OWN row count is pinned
    # too (the merged pieces), on every device, as the route answers on each.
    @pytest.mark.parametrize("call,route_rows,area", [
        (lambda a, b: a | a, 1, _A_AREA),
        (lambda a, b: a & b, 1, _AND_AREA),
        (lambda a, b: a - b, 2, _A_AREA - _AND_AREA),
        (lambda a, b: (a | b).holes(), 0, 0)],
        ids=["or_self", "and", "not", "or_holes"])
    def test_a_polygon_command(self, cpp, tmp_path, call, route_rows, area):
        got, taken = _routed(tmp_path, call, _count_area)
        assert got[1] == area
        assert got[0] == route_rows
        assert taken > 0

    def test_an_edge_command(self, cpp, tmp_path):
        got, taken = _routed(
            tmp_path, lambda a, b: (a.to_edges(),
                                    a.to_edges().with_angle(0, True)),
            lambda pair: (pair[0].lay_type, int(pair[0].size),
                          pair[1].lay_type.removesuffix("_ref"),
                          int(pair[1].size)))
        assert got == ("edge", 8, "edge", 4)
        assert taken > 0

    def test_select(self, cpp, tmp_path):
        def every_row(a, b):
            union = a | b
            return union.select(list(range(int(union.size))))

        got, taken = _routed(tmp_path, every_row, _count_area)
        whole = _A_AREA + 2 * 4000 * 1000 - _AND_AREA
        assert got[1] == whole
        assert taken > 0

    def test_a_materialisation(self, cpp, tmp_path):
        def rows(layer):
            # THE ROWS THEMSELVES, read: a C++ answer builds its columns
            # here, on the host on every run -- the route computes there.
            return (int(layer.sizes.sum()) == len(layer.x),
                    _count_area(layer)[1])

        got, taken = _routed(tmp_path, lambda a, b: a - b, rows)
        assert got == (True, _A_AREA - _AND_AREA)
        assert taken > 0

    def test_an_edge_pair_materialisation(self, cpp, tmp_path):
        got, taken = _routed(tmp_path, lambda a, b: a.ongrid(0.3),
                             lambda e: (e.lay_type, int(e.size)))
        assert got[0] == "edge_pair" and got[1] > 0
        assert taken > 0


def _route_answers(a, b, hollow, edges):
    """One call of each routed kind, as comparable values.

    Returns
    -------
    dict
        Name to ``(kind, rows, area)`` -- the area for polygon answers.
    """
    calls = {"sized": lambda: a.sized(0.1),
             "__and__": lambda: hollow & b,
             "holes": lambda: hollow.holes(),
             "select": lambda: hollow.select([0]),
             "to_edges": lambda: hollow.to_edges(),
             "with_angle": lambda: edges.with_angle(0, True),
             "interacting": lambda: hollow.interacting(b),
             "space": lambda: hollow.space(0.6)}
    got = {}
    for name, call in calls.items():  # loop-ok: fixed
        out = call()
        area = _count_area(out)[1] if out.lay_type == "polygon" else None
        got[name] = (out.lay_type, int(out.size), area)
    return got


@pytest.mark.host
class TestAGpuRunKeepsTheRoute:
    """The rule itself, on a machine with or without a gpu.

    ``settings.device = "gpu"`` is a word the setting takes without a
    device. On CI, which has none, every command below runs under it.
    """

    @pytest.fixture()
    def device(self):
        """The session's device restored after the test.

        Yields
        ------
        None
            Nothing.
        """
        before = settings.device
        yield
        settings.device = before

    @pytest.mark.parametrize("word", ["cpu", "auto", "gpu"])
    def test_the_route_computes_on_the_host(self, cpp, device, word):
        """Whatever device the run names."""
        from davinci._runcontext import device_word

        settings.device = word
        assert device_word() == "cpu"

    def test_a_read_is_adopted(self, cpp, device, tmp_path):
        settings.device = "gpu"
        layout = _hier(tmp_path, "read")
        read = layout.read_layer(1, 0)
        assert isinstance(read, cpproute.CppLayer)

    def test_every_cpp_layer_method_answers_on_the_route(self, cpp, device,
                                                         tmp_path):
        def answers(word, name):
            settings.device = word
            layout = _hier(tmp_path, name)
            a, b = layout.read_layer(1, 0), layout.read_layer(2, 0)
            hollow, edges = a | a, a.to_edges()
            assert isinstance(hollow, cpproute.CppLayer)
            assert isinstance(edges, cpproute.CppLayer)
            routed, fell = _routed_calls(), _fallen_calls()
            got = _route_answers(a, b, hollow, edges)
            return got, _routed_calls() - routed, _fallen_calls() - fell

        # THE SAME CALLS, THE SAME ROUTE, THE SAME ANSWERS on both words
        on_cpu = answers("cpu", "on_cpu")
        on_gpu = answers("gpu", "on_gpu")
        assert on_gpu == on_cpu
        assert on_gpu[1] > 0
