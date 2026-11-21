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
"""``Layer.merged``: the merge entry point, and the flat fast pass.

A flat design must not pay for hierarchy it does not have. The route is
therefore decided at the entry point, from an answer the READ already
settled -- one cell and no instance reference -- and a flat design goes
straight to the flat union without a hierarchy walk, an interaction map
over placements, or any promotion.

How the fast pass is proven
---------------------------
BY DISPATCH, NEVER BY TIMING. A stopwatch cannot tell "the hierarchy
machinery was skipped" from "the hierarchy machinery was cheap on a
two-polygon fixture", and it would report a green result on the day the
skip stopped happening. So every hierarchical entry point is replaced
with a function that raises, and the merge is then asked for a real
answer: the geometry that comes back is the evidence, because a merge
that had entered any of them could not have returned it.

The fixtures
------------
Hand-built with the suite's own generators, three designs that differ in
exactly one property each:

TOUCHING    one cell, two overlapping squares -- flat, and a merge has
            something to do (two rings in, ONE ring out).
APART       one cell, two squares that miss each other -- flat, and the
            merge must NOT invent a join (two rings in, two out).
MIXED       one cell, an overlapping PAIR and a square away from both:
            the only fixture where a ring that touches nothing and a
            ring that does are merged in the same call (three in, two
            out). That is where the two kernels' opposite conventions
            for a lone ring meet, and where a route that reconciles
            them wrongly still passes TOUCHING and APART.
HIER        two cells and ONE SREF -- the same geometry, placed rather
            than drawn. It stores one row and projects one, so its
            flatness ratio is 1.0 and the router ADMITS it: what it
            needs is a flatten into the top frame, not a refusal.
REUSED      two cells and TEN SREFs of the same child -- one stored row
            projecting to ten, a ratio of 0.1, which the entry point
            must refuse. This is the fixture the refusal is asserted on
            since the router began deciding by ratio (2026-09-02);
            before that HIER was refused too, because the gate asked
            only whether any hierarchy existed.

No layout is committed and none is read from the corpus; all three are
written into the run's temporary directory.
"""

import os

import numpy as np
import pytest

from davinci.layer import Layer
from davinci.layout import Layout

SQUARE = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]


def _shifted(pts, dx):
    """The same ring, moved along x.

    Parameters
    ----------
    pts : list of tuple
        Ring vertices.
    dx : int
        Shift in database units.

    Returns
    -------
    list of tuple
        The moved ring.
    """
    return [(x + dx, y) for x, y in pts]


@pytest.fixture(scope="module")
def designs(tmp_path_factory):
    """The three fixtures, written once into the run's temp directory.

    Parameters
    ----------
    tmp_path_factory : pytest fixture
        Temporary directory factory.

    Returns
    -------
    dict
        ``touching``, ``apart``, ``mixed`` and ``hier`` to their paths.

    Notes
    -----
    BUILT, NOT COMMITTED, and never taken from the corpus: a unit test
    may not reach for a dataset layout, and these are a few hundred
    bytes apiece.
    """
    import _gdsgen
    import _layoutgen

    root = str(tmp_path_factory.mktemp("merge_route"))
    one = _gdsgen.boundary(1, 0, SQUARE)
    over = _gdsgen.boundary(1, 0, _shifted(SQUARE, 500))
    away = _gdsgen.boundary(1, 0, _shifted(SQUARE, 4000))
    child = _gdsgen.structure("CHILD", one)
    top = _gdsgen.structure("TOP", _gdsgen.sref("CHILD", 0, 0))
    reused = _gdsgen.structure(
        "TOP", b"".join(_gdsgen.sref("CHILD", 4000 * i, 0)
                        for i in range(10)))
    files = {
        "touching": _gdsgen.structure("FLAT", one + over),
        "apart": _gdsgen.structure("FLAT", one + away),
        "mixed": _gdsgen.structure("FLAT", one + over + away),
        "hier": child + top,
        "reused": child + reused,
    }
    return {name: _layoutgen.write(os.path.join(root, f"{name}.gds"),
                                   _gdsgen.library(cells))
            for name, cells in files.items()}


@pytest.fixture
def polygons(designs):
    """Open one design and read its polygon layer.

    Parameters
    ----------
    designs : dict
        The built fixtures.

    Returns
    -------
    callable
        ``polygons(name) -> (Layout, Layer)``.

    Notes
    -----
    BOTH are handed back and both are kept: a ``Layer`` views engine
    memory the ``Layout`` owns, so dropping the layout would leave the
    layer pointing at nothing.
    """
    held = []

    def get(name):
        lay = Layout(designs[name])
        src = lay.read_layer(1, 0)
        held.append((lay, src))
        return lay, src

    return get


@pytest.fixture
def no_hier(monkeypatch):
    """Make every hierarchical entry point fatal for this test.

    Parameters
    ----------
    monkeypatch : pytest fixture
        Attribute patcher.

    Notes
    -----
    THIS IS THE ASSERTION, not a convenience. Each name below is a door
    into hierarchy evaluation -- the flatten plan every hier operation
    starts from, the placement-level interaction search, the group
    finder over it, and the merge over those groups. The flat route
    must reach none of them, and a route that did would raise here
    rather than quietly cost a walk.
    """
    def boom(*args, **kwargs):
        raise AssertionError(
            "the flat fast pass entered hierarchy evaluation")

    for name in ("_flatten_plan", "find_polygon_interactions",
                 "find_interaction_groups", "merge_interaction_groups"):
        monkeypatch.setattr(Layer, name, boom)


class TestTheRoute:
    """What the entry point decides, before any geometry is touched."""

    def test_a_flat_design_reads_as_flat(self, polygons):
        """The read settled it; the merge only consults the answer."""
        lay, _ = polygons("touching")
        assert lay.is_flat is True

    @pytest.mark.parametrize("name", ["touching", "apart"])
    def test_the_route_of_a_flat_design_is_flat(self, polygons, no_hier,
                                                name):
        """And deciding it enters nothing hierarchical -- ``no_hier``
        is active while the route is asked for."""
        _, src = polygons(name)
        assert src.merge_route == "flat"

    def test_a_REUSED_cell_routes_deep(self, polygons):
        """The scope decision this used to pin is closed: a reused
        cell is exactly what the deep merge exists for, and the route
        now names it."""
        _, src = polygons("reused")
        assert src.merge_route == "deep"

    def test_a_reused_cell_is_merged_deep(self, polygons):
        """``merged`` takes the deep route and the answer projects to
        the flat merge exactly -- the count is the whole assertion,
        because on this fixture every stored ring is disjoint per
        placement and the projection is the ring count."""
        _, src = polygons("reused")
        got = src.merged()
        assert got._deep_rows                        # noqa: SLF001
        assert got.count() == src.count()

    def test_a_SINGLE_placement_is_admitted_and_flattened(self, polygons):
        """The behaviour the ratio changed, and the reason it changed.

        HIER stores one row and projects one, so it is exactly as flat
        as a flat design -- the old gate refused it anyway, because it
        asked whether hierarchy existed rather than how much of it
        mattered. It now routes flat and merges to the one ring the
        child draws.

        THE FLATTEN STILL HAPPENS, and it must: a ratio of 1.0 says the
        row COUNT is unchanged, not that the coordinates are in the top
        cell's frame. Returning the stored rows here would hand back
        geometry in the child's frame, which is a wrong answer for any
        placement that is not the identity.
        """
        _, src = polygons("hier")
        assert src.flatness_ratio == 1.0
        assert src.merge_route == "flat"
        assert src.as_flat() is not src
        assert src.merged().size == 1


class TestTheFastPass:
    """A real merge, with hierarchy evaluation made fatal."""

    def test_touching_polygons_merge_into_one_ring(self, polygons, no_hier):
        """Two rings in, one out -- the union really ran."""
        _, src = polygons("touching")
        assert src.size == 2
        assert src.merged().size == 1

    def test_polygons_that_miss_stay_two_rings(self, polygons, no_hier):
        """The other half: a merge that joined these would be wrong, and
        a route that returned its input unchanged would pass the test
        above on its own."""
        _, src = polygons("apart")
        assert src.size == 2
        assert src.merged().size == 2

    def test_the_merged_ring_spans_both_inputs(self, polygons, no_hier):
        """Geometry, not just a count: the union of the two squares runs
        from the first one's left edge to the second one's right."""
        _, src = polygons("touching")
        out = src.merged()
        assert int(out.x.min()) == 0 and int(out.x.max()) == 1500
        assert int(out.y.min()) == 0 and int(out.y.max()) == 1000

    def test_the_output_keeps_the_run_coordinate_width(self, polygons,
                                                       no_hier):
        """R9: a merge is not a place where the width changes.

        What R9 governs is the width and the kind, so that is what is
        asserted -- byte width equal to the input's, still integral,
        still signed.
        """
        _, src = polygons("touching")
        out = src.merged()
        for col in ("x", "y"):
            got, want = np.asarray(getattr(out, col)), getattr(src, col)
            assert got.dtype.itemsize == want.dtype.itemsize
            assert np.issubdtype(got.dtype, np.signedinteger)

    def test_a_lone_ring_survives_beside_a_merged_one(self, polygons,
                                                      no_hier):
        """Three rings in, two out -- the pair unions and the ring that
        touches nothing comes through beside it. Neither TOUCHING nor
        APART can catch a wrongly reconciled singleton: one has no lone
        ring and the other has nothing else."""
        _, src = polygons("mixed")
        assert src.size == 3
        assert src.merged().size == 2
