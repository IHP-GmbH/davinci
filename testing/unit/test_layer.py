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
"""The ``Layer`` class: what it holds, and what it refuses to hand over.

A layer is the package's one geometry container. Since the ragged-vertex
change it is also the ONLY one -- a read and a flatten now produce the
same class -- so these tests cover both provenances deliberately:

    read      x, y, sizes are NUMPY views of engine memory
    flatten   x, y, sizes are native columns the layer owns

(the flatten's columns were TORCH tensors until 1.3.1, and a method that
quietly assumed one of the two worked for half the callers and raised
for the other half).

THE GEOMETRY IS HAND-COMPUTED, not sampled. Four polygons whose every
edge length and orthogonality can be read off the coordinates -- a
rectangle, a 6-8-10 triangle, an L and a 45-degree diamond -- so a
failure names a wrong number rather than a differing array. The sampled
corpus is for the kernels; a container's arithmetic should be checkable
by eye.

Lifecycle -- ``forget`` and invalidation -- is in ``test_layer_forget``.
"""

import numpy as np
import pytest

from davinci.arrays import (EdgeArray, EdgePairArray,
                            PolygonArray, TextArray)
from davinci.layer import Layer

# ---------------------------------------------------------------- geometry

# Four polygons, one ragged vertex stream. Ring order, first point NOT
# repeated -- the ring closes implicitly, so a polygon's vertex count IS
# its edge count.
SQUARE = [(0, 0), (10, 0), (10, 5), (0, 5)]
TRIANGLE = [(0, 0), (8, 0), (0, 6)]            # 6-8-10: one sloped edge
LSHAPE = [(0, 0), (6, 0), (6, 2), (2, 2), (2, 4), (0, 4)]
DIAMOND = [(0, 4), (4, 0), (8, 4), (4, 8)]     # every edge at 45 degrees

POLYGONS = [SQUARE, TRIANGLE, LSHAPE, DIAMOND]
SIZES = [4, 3, 6, 4]
OFFSETS = [0, 4, 7, 13, 17]

# A polygon is ortho only when EVERY one of its edges is.
POLY_ORTHO = [True, False, True, False]


def columns(polys=None, dtype=np.int32):
    """The three ragged columns for a list of polygons.

    Parameters
    ----------
    polys : list of list of tuple, optional
        Rings. Defaults to the four module polygons.
    dtype : numpy.dtype, optional
        Coordinate width.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, sizes)``.
    """
    polys = POLYGONS if polys is None else polys
    pts = [p for ring in polys for p in ring]
    x = np.array([p[0] for p in pts], dtype=dtype)
    y = np.array([p[1] for p in pts], dtype=dtype)
    sizes = np.array([len(r) for r in polys], dtype=np.uint32)
    return x, y, sizes


def make(polys=None, dtype=np.int32, with_array=True, layout=None):
    """A polygon layer over the module geometry.

    Parameters
    ----------
    polys : list of list of tuple, optional
        Rings; defaults to the four module polygons.
    dtype : numpy.dtype, optional
        Coordinate width.
    with_array : bool, optional
        Attach a ``PolygonArray``. A flatten does not.
    layout : object, optional
        Pretend owner; None means the layer owns its columns.

    Returns
    -------
    Layer
        ``lay_type="polygon"``.
    """
    x, y, sizes = columns(polys, dtype)
    arr = PolygonArray(np.zeros(sizes.size, dtype=np.uint32),
                       sizes) if with_array else None
    return Layer.from_vertices(7, 0, x, y, sizes,
                               polygon_array=arr, layout=layout)


class Registry:
    """The registry surface a layer needs to be referenced.

    ``select`` and ``to_edges`` both need the layer to have an id, and
    an id comes from a layout's store -- so the tests that reference a
    generated layer hand it one of these instead of a real Layout.
    """

    def __init__(self, dbu=1000):
        """Start one empty per-layout store at a database unit.

        Parameters
        ----------
        dbu : int, optional
            Database units per micron.
        """
        from davinci.store import LayerStore

        self.store = LayerStore()
        self.dbu = dbu

    # THE FLATNESS SURFACE TOO, since 2026-09-02. Every command routes
    # through `Layer.as_flat`, which asks `design_is_flat` -- and that
    # reads `cell_count` and `variant_edges` off whatever object the
    # layer holds as its layout. A stand-in that answered neither made
    # every routed command raise AttributeError. One cell and no
    # instance reference IS what a generated layer's registry is.
    cell_count = 1

    @staticmethod
    def variant_edges():
        """No instance reference, which is what makes this flat.

        Returns
        -------
        dict
            The two edge columns, empty.
        """
        empty = np.empty(0, dtype=np.uint32)
        return {"ref_cell_trans_id": empty,
                "parent_cell_trans_id": empty}


def lay_edges(layer):
    """How many edges a layer's polygons have between them.

    Parameters
    ----------
    layer : Layer
        A polygon layer.

    Returns
    -------
    int
        Edge count -- which is vertex count, since every ring closes.
    """
    return int(layer.sizes.sum())


def listed(col):
    """A column as a plain list.

    Parameters
    ----------
    col : numpy.ndarray
        The column.

    Returns
    -------
    list
        Its values.
    """
    return np.asarray(col).tolist()


# ------------------------------------------------------------ construction


class TestConstruction:
    """``__init__``: the type is the identity, and it is checked."""

    @pytest.mark.parametrize("kind",
                             ["polygon", "edge", "edge_pair", "text"])
    def test_every_declared_type_constructs(self, kind):
        assert Layer(kind, 1, 2).lay_type == kind

    def test_unknown_type_refuses(self):
        with pytest.raises(ValueError, match="lay_type must be one of"):
            Layer("region", 1, 0)

    def test_layer_and_datatype_are_ints(self):
        lay = Layer("polygon", "7", "3")
        assert (lay.layer, lay.datatype) == (7, 3)

    def test_starts_valid(self):
        assert Layer("polygon", 1, 0).valid is True

    def test_layout_is_none_when_unowned(self):
        assert Layer("polygon", 1, 0).layout is None

    def test_type_is_part_of_identity(self):
        """63/0 as geometry and 63/0 as labels are two layers.

        Same numbers, different content -- which is why ``forget``
        takes the type as well and cannot be ambiguous.
        """
        geom, text = Layer("polygon", 63, 0), Layer("text", 63, 0)
        assert geom.lay_type != text.lay_type
        assert (geom.layer, geom.datatype) == (text.layer, text.datatype)


class TestFromVertices:
    """``from_vertices``: the ragged stream, and what it derives."""

    def test_is_a_polygon_layer(self):
        assert make().lay_type == "polygon"

    def test_size_counts_polygons_not_vertices(self):
        lay = make()
        assert lay.size == 4 and len(lay) == 4

    def test_columns_survive(self):
        lay = make()
        assert listed(lay.sizes) == SIZES
        assert len(listed(lay.x)) == 17

    def test_offsets_are_the_exclusive_scan(self):
        assert listed(make().offsets) == OFFSETS

    def test_offsets_close_with_the_total(self):
        lay = make()
        assert int(lay.offsets[-1]) == len(listed(lay.x)) == 17

    def test_offsets_are_int64_per_r5(self):
        """Offsets are an index column, so R5 puts them at int64.

        They are not coordinates and do not follow the coordinate
        width -- an int32 offset column would cap a layer at 2^31
        vertices for no reason.
        """
        assert np.asarray(make().offsets).dtype == np.int64

    def test_polygon_array_may_be_absent(self):
        """A flatten attaches none: a flat polygon belongs to no variant.

        NOTE -- ``from_vertices``' docstring says an absent array is
        "built empty-ish". It is not; the parameter is passed straight
        through and stays None. This pins what the CODE does; if the
        docstring is the intent, the code is what needs changing.
        """
        assert make(with_array=False).polygon_array is None

    def test_empty_layer(self):
        lay = Layer.from_vertices(
            1, 0, np.zeros(0, np.int32), np.zeros(0, np.int32),
            np.zeros(0, np.uint32))
        assert lay.size == 0
        assert listed(lay.offsets) == [0]


# --------------------------------------------------------- polygon facts
#
# WAS `edge_info`, two PER-EDGE columns derived at construction. Removed
# 2026-08-22 -- nothing read them. What is left is the per-POLYGON half
# of the same pass, which `interact` and the hole logic do use.


class TestPolygonFacts:
    """``polygon_array.ortho``: is every edge of this polygon axial."""

    def test_per_polygon_ortho_is_an_and(self):
        """A polygon is ortho only if EVERY edge of it is.

        The reduction counts the non-orthogonal edges per polygon and
        asks for zero, which is a logical AND. The triangle has one
        sloped edge out of three and must come back False.
        """
        assert listed(make().polygon_array.ortho) == POLY_ORTHO

    def test_a_zero_length_edge_counts_as_ortho(self):
        """A repeated vertex has dx == 0 AND dy == 0.

        The predicate is ``(dx == 0) | (dy == 0)``, so a degenerate
        edge is orthogonal. Pinned because it is a real thing in
        foundry data and the alternative -- calling it sloped -- would
        drop whole polygons out of an ortho fast path.
        """
        lay = make([[(0, 0), (4, 0), (4, 0), (4, 4), (0, 4)]])
        assert listed(lay.polygon_array.ortho) == [True]

    def test_without_a_polygon_array_nothing_is_derived(self):
        """The offsets still land; there is just nowhere to put the rest."""
        lay = make(with_array=False)
        assert lay.polygon_array is None
        assert listed(lay.offsets) == OFFSETS

    def test_an_empty_layer_gets_empty_columns(self):
        lay = Layer.from_vertices(
            1, 0, np.zeros(0, np.int32), np.zeros(0, np.int32),
            np.zeros(0, np.uint32),
            polygon_array=PolygonArray(np.zeros(0, np.uint32),
                                       np.zeros(0, np.uint32)))
        assert lay.size == 0
        assert len(lay.polygon_array.ortho) == 0


class TestRingFlag:
    """``polygon_array.ring``: does this outline enclose a hole.

    NEITHER FORMAT HAS A HOLE RECORD. A polygon with one is written as a
    single closed outline with a CUT LINE stitched from the outer
    boundary to the inner, so the loop runs down the cut, around the
    hole the other way, and back up -- visiting one vertex TWICE. That
    repeated vertex is the only marker there is.

    IDENTIFICATION ONLY: nothing is removed, reordered or rewritten, and
    nothing downstream behaves differently for a True.
    """

    # The donut KLayout writes for a 10x10 square with a 4x4 hole: ten
    # points, and (0, 7000) visited at both index 1 and index 6.
    DONUT = [(0, 0), (0, 7000), (3000, 7000), (3000, 3000), (7000, 3000),
             (7000, 7000), (0, 7000), (0, 10000), (10000, 10000),
             (10000, 0)]

    def test_a_plain_polygon_is_not_a_ring(self):
        assert listed(make([SQUARE]).polygon_array.ring) == [False]

    def test_a_donut_is(self):
        assert listed(make([self.DONUT]).polygon_array.ring) == [True]

    def test_the_cut_is_left_exactly_where_it_was(self):
        """Every vertex, in the order the file gave them.

        The flag is a fact ABOUT the outline, not a change to it -- so
        the ten points come back as ten points, the repeat included.
        """
        lay = make([self.DONUT])
        assert int(lay.sizes[0]) == 10
        assert lay.vertices_of(0).tolist() == [list(p) for p in self.DONUT]

    def test_every_edge_is_kept(self):
        """Ten vertices, ten edges. The cut is two of them."""
        assert lay_edges(make([self.DONUT])) == 10

    def test_mixed(self):
        """One flag per polygon, positionally, not one for the layer."""
        lay = make([SQUARE, self.DONUT, TRIANGLE])
        assert listed(lay.polygon_array.ring) == [False, True, False]

    def test_a_repeat_is_found_wherever_it_sits(self):
        """The duplicate is never adjacent -- the reader stripped those.

        So a linear scan cannot see it, and the detection sorts. This
        puts the repeat at the two ends of the ring, which is the case a
        naive neighbour check would also miss.
        """
        wrap = [(0, 0), (10, 0), (10, 10), (5, 5), (0, 10), (0, 0)]
        assert listed(make([wrap]).polygon_array.ring) == [True]

    def test_it_survives_the_empty_layer(self):
        lay = Layer.from_vertices(
            1, 0, np.zeros(0, np.int32), np.zeros(0, np.int32),
            np.zeros(0, np.uint32),
            polygon_array=PolygonArray(np.zeros(0, np.uint32),
                                       np.zeros(0, np.uint32)))
        assert lay.polygon_array.ring is None or \
            lay.polygon_array.ring.size == 0

    def test_absent_until_the_columns_are_built(self):
        arr = PolygonArray(np.zeros(1, np.uint32),
                           np.array([4], np.uint32))
        assert arr.ring is None

    @pytest.mark.host
    def test_ring_is_a_native_host_view(self):
        ring = make([self.DONUT]).polygon_array.ring
        assert isinstance(ring, np.ndarray) and not ring.flags.owndata


# ----------------------------------------------------------------- edges


class TestEdges:
    """``edges()``: built on demand, never stored.

    ROW ``j`` ENDS AT VERTEX ``j``. That is the convention
    ``compute.derive.edge_endpoints`` states once and every implicit
    edge row in the package follows -- so each ring's row 0 is its
    CLOSING edge, arriving at its first vertex from its last.
    """

    def test_shape(self):
        x1, y1, x2, y2 = make().edges()
        assert all(len(c) == 17 for c in (x1, y1, x2, y2))

    def test_first_ring(self):
        """The square's four rows, each ending at the vertex it names."""
        x1, y1, x2, y2 = make().edges()
        assert listed(x1)[:4] == [0, 0, 10, 10]
        assert listed(y1)[:4] == [5, 0, 0, 5]
        assert listed(x2)[:4] == [0, 10, 10, 0]
        assert listed(y2)[:4] == [0, 0, 5, 5]

    def test_closes_each_ring_not_the_stream(self):
        """Row 0 of the triangle comes from the TRIANGLE's last vertex.

        The ring-crossing row is the one a stream-wide shift would get
        wrong, and under this convention it is each ring's FIRST row.
        """
        x1, y1, x2, y2 = make().edges()
        starts = OFFSETS[:-1]
        lasts = [OFFSETS[i + 1] - 1 for i in range(len(SIZES))]
        for ring, (first, last) in enumerate(zip(starts, lasts)):
            here = POLYGONS[ring]
            assert (listed(x1)[first], listed(y1)[first]) == here[-1]
            assert (listed(x2)[first], listed(y2)[first]) == here[0]
            assert (listed(x2)[last], listed(y2)[last]) == here[-1]

    def test_it_is_the_same_row_order_as_to_edges(self):
        """One derivation, so the two cannot drift apart again.

        These used to disagree: ``edges()`` built the SUCCESSOR index
        and ``to_edges`` the predecessor one -- the same edge set
        rotated by one row per ring, so code indexing across them was
        silently off by one row per polygon.
        """
        lay = make(layout=Registry())
        lay._register(lay.layout.store, is_original=True)
        built = lay.raw().to_edges().edge_array   # the rows as drawn
        want = [listed(col) for col in
                (built.x1, built.y1, built.x2, built.y2)]
        assert [listed(col) for col in lay.edges()] == want

    def test_a_reference_gets_only_its_own_rows(self):
        """``to_edges`` took a reference and this refused one."""
        lay = make(layout=Registry())
        lay._register(lay.layout.store, is_original=True)
        ref = lay.select([1])
        x1, y1, x2, y2 = ref.edges()
        assert len(x1) == SIZES[1]
        assert (listed(x1)[0], listed(y1)[0]) == TRIANGLE[-1]
        assert (listed(x2)[0], listed(y2)[0]) == TRIANGLE[0]

    def test_agrees_with_the_polygon_ortho_flag(self):
        """The two derivations must not drift apart.

        ``edges()`` and ``_build_polygon_facts`` pair vertices
        independently -- one through ``edge_endpoints``, the other
        through a stream-wide shift -- and per RING they must produce
        the same edge set whichever row each edge lands on.
        Recomputing orthogonality here from the endpoints is what
        catches one of them being changed without the other.
        """
        lay = make()
        x1, y1, x2, y2 = (np.asarray(c) for c in lay.edges())
        ortho = ((x2 - x1) == 0) | ((y2 - y1) == 0)
        pid = np.repeat(np.arange(len(SIZES)),
                        np.asarray(SIZES, dtype=np.int64))
        want = [bool(ortho[pid == i].all()) for i in range(len(SIZES))]
        assert want == listed(lay.polygon_array.ortho)

    def test_not_stored(self):
        """Nothing on the layer holds an edge table.

        The whole reason for the ragged annotation: storing edges
        writes every interior vertex twice and needs an owner column
        beside them, 24 bytes per edge at int32 against 8 per vertex.
        """
        lay = make()
        lay.edges()
        assert lay._edge_array is None

    def test_refuses_a_non_polygon_layer(self):
        with pytest.raises(TypeError):
            Layer("text", 1, 0).edges()


class TestVerticesOf:
    """``vertices_of``: one polygon's coordinates, sliced for you."""

    def test_each_polygon(self):
        lay = make()
        for i, ring in enumerate(POLYGONS):
            assert lay.vertices_of(i).tolist() == [list(p) for p in ring]

    def test_shape_is_n_by_2(self):
        assert make().vertices_of(2).shape == (6, 2)

    def test_out_of_range(self):
        with pytest.raises(IndexError, match="out of range"):
            make().vertices_of(4)

    def test_negative(self):
        with pytest.raises(IndexError, match="out of range"):
            make().vertices_of(-1)

    def test_refuses_a_non_polygon_layer(self):
        with pytest.raises(TypeError):
            Layer("text", 1, 0).vertices_of(0)


# -------------------------------------------------------- type discipline


class TestTypeDiscipline:
    """Which array a layer will hand over, and which it will not."""

    def test_polygon_array_on_a_polygon_layer(self):
        assert isinstance(make().polygon_array, PolygonArray)

    def test_polygon_has_no_edge_array(self):
        """Polygon boundaries and an owning edge payload stay distinct."""
        with pytest.raises(TypeError, match="is a polygon layer"):
            make().edge_array

    def test_it_points_at_the_thing_that_does_work(self):
        """A polygon layer's own edges come from ``edges()``.

        They are not the same thing and never were: an edge layer is
        produced by an operation, and a check written against edges must
        not silently run on the outlines of polygons.
        """
        with pytest.raises(TypeError):
            make().edge_array
        assert len(make().edges()) == 4

    def test_edge_pair_array_refuses_a_polygon_layer(self):
        """An edge pair is what a two-edge check emits; a polygon layer
        holds none and says so by type."""
        with pytest.raises(TypeError):
            make().edge_pair_array

    @pytest.mark.parametrize("kind,attr", [
        ("polygon", "text_array"),
        ("polygon", "edge_pair_array"),
        ("edge", "polygon_array"),
        ("edge", "text_array"),
        ("edge", "edge_pair_array"),
        ("edge_pair", "polygon_array"),
        ("edge_pair", "edge_array"),
        ("text", "polygon_array"),
        ("text", "edge_pair_array"),
    ])
    def test_mismatched_accessor_refuses(self, kind, attr):
        """Every accessor that hands something over checks the type."""
        with pytest.raises(TypeError):
            getattr(Layer(kind, 1, 0), attr)

    def test_an_edge_pair_owner_hands_over_its_payload(self):
        cols = [np.zeros(3, np.int32) for _ in range(8)]
        arr = EdgePairArray(*cols)
        assert Layer("edge_pair", 1, 0, edge_pair_array=arr).edge_pair_array is arr

    def test_a_bare_edge_pair_owner_with_no_payload_raises(self):
        with pytest.raises(RuntimeError, match="owns no EdgePairArray"):
            Layer("edge_pair", 1, 0).edge_pair_array

    def test_an_edge_owner_hands_over_its_payload(self):
        cols = [np.zeros(3, np.int32) for _ in range(4)]
        arr = EdgeArray(np.zeros(3, np.int64), *cols)
        assert Layer("edge", 1, 0, edge_array=arr).edge_array is arr

    def test_the_message_names_both_types(self):
        with pytest.raises(TypeError, match="'polygon' layer, not 'text'"):
            make().text_array

    @pytest.mark.parametrize("attr", ["x", "y", "sizes", "offsets"])
    def test_vertex_columns_are_polygon_only(self, attr):
        with pytest.raises(TypeError):
            getattr(Layer("text", 1, 0), attr)


class TestFromEdgePairs:
    """The edge-pair twin of ``from_rings`` and ``from_edge_array``."""

    @staticmethod
    def _pairs(n, dtype=np.int32, symmetric=None):
        z = np.arange(n, dtype=dtype) * 100
        return EdgePairArray(z, z, z + 5, z, z, z + 9, z + 5, z + 9,
                             symmetric=symmetric)

    def test_it_registers_an_owner_with_a_fresh_id(self, opened):
        layout = opened("flat")
        src = layout.read_layer(1, 0)
        got = Layer.from_edge_pairs(src, self._pairs(3))
        assert got.lay_type == "edge_pair"
        assert got.size == 3 and len(got) == 3
        assert got.lay_id is not None and got.lay_id != src.lay_id
        assert got.layer == src.layer and got.datatype == src.datatype
        assert got.coord_dtype == src.coord_dtype
        assert not layout.store.base(got.lay_id).is_original

    def test_a_select_over_it_is_an_edge_pair_reference(self, opened):
        layout = opened("flat")
        src = layout.read_layer(1, 0)
        got = Layer.from_edge_pairs(src, self._pairs(4, symmetric=np.array(
            [True, False, True, False])))
        ref = got.select(np.array([1, 3], dtype=np.int64))
        assert ref.lay_type == "edge_pair_ref"
        assert ref.size == 2
        assert ref.coord_dtype == got.coord_dtype
        arr = ref.edge_pair_array
        assert listed(arr.a_x1) == [100, 300]
        assert listed(arr.b_y1) == [109, 309]
        assert listed(arr.symmetric) == [False, False]

    def test_an_edge_source_is_accepted(self, opened):
        layout = opened("flat")
        src = layout.read_layer(1, 0).to_edges()
        assert Layer.from_edge_pairs(src, self._pairs(1)).size == 1

    def test_the_width_must_match(self, opened):
        layout = opened("flat")
        src = layout.read_layer(1, 0)
        with pytest.raises(TypeError, match="coordinate width"):
            Layer.from_edge_pairs(src, self._pairs(2, dtype=np.int64))

    def test_a_source_without_a_layout_is_refused(self):
        with pytest.raises(NotImplementedError, match="layout registry"):
            Layer.from_edge_pairs(make(), self._pairs(2))

    def test_the_wrong_payload_is_refused(self, opened):
        src = opened("flat").read_layer(1, 0)
        with pytest.raises(TypeError, match="EdgePairArray"):
            Layer.from_edge_pairs(src, object())


class TestSize:
    """``size`` counts the layer's OWN content, never its backing store."""

    def test_polygon_counts_polygons(self):
        assert make().size == 4

    def test_edge_counts_edges(self):
        arr = EdgeArray(np.zeros(3, np.int64),
                        *[np.zeros(3, np.int32) for _ in range(4)])
        assert Layer("edge", 1, 0, edge_array=arr).size == 3

    def test_edge_pair_counts_pairs(self):
        cols = [np.zeros(5, np.int32) for _ in range(8)]
        assert Layer("edge_pair", 1, 0,
                     edge_pair_array=EdgePairArray(*cols)).size == 5

    def test_text_counts_labels(self):
        arr = TextArray(np.zeros(2, np.uint32), np.zeros(2, np.int32),
                        np.zeros(2, np.int32), lambda: ["a", "b"])
        assert Layer("text", 1, 0, text_array=arr).size == 2

    def test_len_agrees(self):
        lay = make()
        assert len(lay) == lay.size


class TestCoordDtype:
    """``coord_dtype``: the run's coordinate width, in ONE type system.

    Always a numpy dtype, whatever the columns underneath are spelled
    in. A stored layer's are numpy views of engine memory and a
    GENERATED ``EdgeArray``'s were torch tensors, so this used to answer
    ``dtype('int32')`` for one receiver and ``torch.int32`` for another
    -- one width under two names that compare unequal, while the
    docstring promised numpy.
    """

    def test_int32(self):
        assert make(dtype=np.int32).coord_dtype == np.dtype(np.int32)

    def test_int64(self):
        assert make(dtype=np.int64).coord_dtype == np.dtype(np.int64)

    def test_edge_layer(self):
        cols = [np.zeros(2, np.int32) for _ in range(4)]
        arr = EdgeArray(np.zeros(2, np.int64), *cols)
        lay = Layer("edge", 1, 0, edge_array=arr)
        assert lay.coord_dtype == np.dtype(np.int32)

    def test_a_generated_edge_owner_answers_a_numpy_dtype(self):
        """The exact regression: release 1.2.0's ``torch.int32`` was not ``int32``."""
        lay = make(layout=Registry())
        lay._register(lay.layout.store, is_original=True)
        built = lay.to_edges()
        # the width is a numpy dtype
        assert built.coord_dtype == np.dtype(np.int32)

    def test_repr_carries_type_and_size(self):
        text = repr(make())
        assert "7/0" in text and "polygon" in text and "size=4" in text


# --------------------------------------------------------------- devices


class TestDevicePlacement:
    """Public metadata stays native on the host, whatever the run's device."""

    @pytest.mark.host
    def test_offsets_are_a_native_host_view(self):
        offsets = make().offsets
        assert isinstance(offsets, np.ndarray) and not offsets.flags.owndata

    @pytest.mark.host
    def test_polygon_ortho_is_a_native_host_view(self):
        ortho = make().polygon_array.ortho
        assert isinstance(ortho, np.ndarray) and not ortho.flags.owndata

    @pytest.mark.host
    def test_on_the_cpp_route_a_gpu_run_derives_them_on_the_host(self):
        """``device = "gpu"``: every derived column on the host. Without
        a gpu the same holds, and a column placed on the device would
        raise."""
        from davinci.settings import settings

        before = settings.device
        try:
            settings.device = "gpu"
            lay = make()
            columns = [lay.offsets, lay.polygon_array.ortho, *lay.edges()]
            # a host column is numpy: its `device` is the string "cpu"
            assert {getattr(col.device, "type", col.device)  # loop-ok: columns
                    for col in columns} == {"cpu"}
            assert listed(lay.offsets) == OFFSETS
        finally:
            settings.device = before

    def test_values_do_not_depend_on_the_device(self, dv_device):
        """The gpu is a place to compute, not a different answer."""
        lay = make()
        assert listed(lay.offsets) == OFFSETS
        assert listed(lay.polygon_array.ortho) == POLY_ORTHO


# ----------------------------------------------------------- the columns


class TestPolygonArray:
    """The per-polygon table. The geometry is NOT in it."""

    def test_size_and_len(self):
        arr = PolygonArray(np.zeros(3, np.uint32),
                           np.array([4, 5, 6], np.uint32))
        assert arr.size == 3 and len(arr) == 3

    def test_ortho_starts_absent(self):
        arr = PolygonArray(np.zeros(1, np.uint32),
                           np.array([4], np.uint32))
        assert arr.ortho is None
        assert arr.ring is None
        assert "derived=no" in repr(arr)

    def test_repr_reports_ortho_once_filled(self):
        """Pending until a consumer reads the facts, filled after; the
        repr itself never forces the pass."""
        lay = make()
        arr = lay.polygon_array
        assert "derived=pending" in repr(arr)
        assert arr.ortho is not None
        assert "derived=yes" in repr(arr)

    def test_facts_of_a_dropped_layer_refuse(self):
        """A layer viewing a layout's memory: the facts come from the
        live layer; asked after it is gone they refuse rather than read
        vertices nobody owns."""
        import gc

        arr = make(layout=Registry()).polygon_array
        gc.collect()
        with pytest.raises(RuntimeError, match="gone or was forgotten"):
            arr.ortho

    def test_facts_of_a_dropped_owning_layer_stay(self):
        """A layer that owns its columns hands them to the deferral: the
        facts stay readable after the layer object is gone (a store
        record is filled through such a throwaway layer)."""
        import gc

        live = make(layout=Registry())
        arr = make().polygon_array
        gc.collect()
        assert arr.ortho.tolist() == live.polygon_array.ortho.tolist()
        assert arr.ring.tolist() == live.polygon_array.ring.tolist()

    def test_a_layer_over_an_array_keeps_its_own_deferral(self):
        """A layer built over an owning layer's polygon array (what a
        store record hands out) does not replace the self-contained
        deferral with one that dies with the new layer."""
        import gc

        arr = make().polygon_array
        x, y, sizes = columns(None, np.int32)
        Layer.from_vertices(7, 0, x, y, sizes, polygon_array=arr,
                            layout=Registry())
        gc.collect()
        assert arr.ortho is not None and arr.ring is not None

    def test_filled_by_the_layer_not_the_read(self):
        """``ortho`` is derived, so it appears when the layer is built."""
        assert make().polygon_array.ortho is not None


class TestEdgeArray:
    """The edge columns of an edge layer."""

    def test_size_and_dtype(self):
        cols = [np.zeros(6, np.int64) for _ in range(4)]
        arr = EdgeArray(np.zeros(6, np.int64), *cols)
        assert arr.size == 6 and len(arr) == 6
        assert arr.dtype == np.dtype(np.int64)

    def test_it_carries_polygon_provenance(self):
        cols = [np.zeros(2, np.int32) for _ in range(4)]
        arr = EdgeArray(np.arange(2, dtype=np.int64), *cols)
        assert arr.poly_id.tolist() == [0, 1]
        assert EdgeArray.__slots__[0] == "poly_id"


class TestEdgePairArray:
    """Eight columns, and their order means something."""

    def build(self, n=3):
        """An edge-pair array of ``n`` rows.

        Parameters
        ----------
        n : int, optional
            Rows.

        Returns
        -------
        EdgePairArray
            The array.
        """
        cols = [np.arange(n, dtype=np.int32) for _ in range(8)]
        return EdgePairArray(*cols)

    def test_size_and_dtype(self):
        arr = self.build()
        assert arr.size == 3 and len(arr) == 3
        assert arr.dtype == np.dtype(np.int32)

    def test_it_carries_no_cell_and_a_symmetric_flag(self):
        """An edge finds its cell through its polygon; a pair's two edges
        may come from different polygons and the pair can outlive both,
        so there is nothing to look through. The command surface is
        flat, so the report attributes every pair to the top cell. The
        ninth slot is the per-pair symmetric flag the reference carries.
        """
        assert "cell_trans_id" not in EdgePairArray.__slots__
        assert len(EdgePairArray.__slots__) == 9
        assert EdgePairArray.__slots__[-1] == "symmetric"
        assert self.build().symmetric is None

    def test_a_and_b_are_separate(self):
        """Order within a pair is meaningful for a directional check."""
        arr = self.build()
        assert arr.a_x1 is not arr.b_x1


class TestTextArray:
    """Labels: the one array whose payload is not numbers."""

    def build(self):
        """A two-label array whose string builder counts its calls.

        Returns
        -------
        tuple
            ``(TextArray, calls)`` where ``calls`` is a one-element
            list the builder appends to.
        """
        calls = []

        def strings():
            calls.append(1)
            return ["VDD", "VSS"]

        arr = TextArray(np.zeros(2, np.uint32), np.array([1, 2], np.int32),
                        np.array([3, 4], np.int32), strings)
        return arr, calls

    def test_size(self):
        arr, _ = self.build()
        assert arr.size == 2 and len(arr) == 2

    def test_strings_are_built_on_first_access(self):
        arr, calls = self.build()
        assert calls == []
        assert arr.text == ["VDD", "VSS"]
        assert calls == [1]

    def test_and_cached(self):
        """Read the coordinates and nothing is copied; ask for the
        strings and you pay once, deliberately."""
        arr, calls = self.build()
        arr.text, arr.text
        assert calls == [1]

    def test_coordinates_are_plain_columns(self):
        arr, _ = self.build()
        assert arr.x.tolist() == [1, 2]
        assert arr.dtype == np.dtype(np.int32)


# ------------------------------------------------------- command refusals


class TestCommandRefusals:
    """``flatten`` is polygon-only, and says so.

    Only the refusal is unit-tested here: it needs a real layout and a
    built engine, so its behaviour belongs to the gates.

    ``merged`` used to sit beside it, was removed with the merge, and
    has come back as the flat entry point -- the different design the
    old ruling was waiting for. What it DOES is proven in
    ``test_merge_route.py``; what survives here is the reversal.
    """

    def test_merged_is_back_as_the_flat_entry_point(self):
        """The absence ruling is SUPERSEDED, and says which way.

        It read ``assert not hasattr(Layer, "merged")`` and was right
        for exactly as long as it held: no deprecation stub, because
        what would come back was a different design. It is here now --
        a route table over ``merge_route``, not the hierarchical merge
        that was removed -- so the assertion is INVERTED rather than
        deleted, and a reader of this file learns the name returned on
        purpose instead of finding a ruling that quietly vanished.
        """
        assert callable(getattr(Layer, "merged", None))

    @pytest.mark.parametrize("kind", ["edge", "edge_pair", "text"])
    def test_flatten_refuses(self, kind):
        with pytest.raises(TypeError, match="flatten.. needs a polygon"):
            Layer(kind, 1, 0).flatten()

    def test_no_command_takes_a_device(self):
        """The device is a SETTING, so neither call accepts one.

        A per-call override is how a run ends up half on one device:
        one call is given it and the rest of the pipeline never sees
        it. The route reads the device once and its slab size is
        auto-sized rather than passed, for the same reason.

        IT USED TO ASSERT AN EMPTY PARAMETER LIST, which was a PROXY
        for the ruling and not the ruling: it held only while ``merged``
        had no arguments at all to take. It has one now -- the
        reference's own ``merged(overlap_count)``, a variant the
        campaign owed -- so the assertion says what it always meant,
        and names the one parameter that is allowed so a second one
        cannot arrive unnoticed.
        """
        import inspect

        allowed = {"flatten": ["self"], "merged": ["self", "overlap_count"]}
        for name, params in allowed.items():          # loop-ok: fixed
            got = inspect.signature(getattr(Layer, name)).parameters
            assert list(got) == params
            assert not {"device", "row_budget", "slab"} & set(got)


class TestMultiplicity:
    """``multiplicity``: how often each cell reaches the flat projection.

    MOVED HERE FROM THE MERGE, and the move is the point. It is a fact
    about the DESIGN's placements -- not about a layer's geometry and
    not about any operation -- so two layers of one layout have the same
    vector, and a STORED layer can answer it exactly as well as a merged
    one. It was only ever available on the merged one.

    The totals it enables are the hier-equals-flat gate, and they are
    trustworthy precisely because nothing is flattened: a bug in the
    flattener cannot make them agree with themselves.
    """

    def test_it_is_polygon_only(self):
        with pytest.raises(TypeError):
            Layer("text", 1, 0).multiplicity

    def test_a_forgotten_layer_refuses(self):
        lay = make()
        lay._invalidate()
        with pytest.raises(RuntimeError, match="has been forgotten"):
            lay.multiplicity

    def test_the_cache_is_cleared_by_invalidation(self):
        """A stale vector would outlive the tables it describes."""
        lay = make()
        lay._multiplicity = "sentinel"
        lay._invalidate()
        assert lay._multiplicity is None

    def test_a_layer_with_no_columns_answers_for_itself(self):
        """A flattened layer IS its own flat projection.

        It has no per-polygon cell attribution and needs none: its
        multiplicity is one everywhere by construction, so the count is
        its own row count and the area is its own area.

        THIS USED TO REFUSE, as a category error. The flatness router
        (2026-09-02) made the question routine rather than exotic --
        every command asks it now -- and a refusal for the ONE case
        where the answer is free was the wrong ruling.
        """
        lay = make(with_array=False)
        count, area2 = lay.multiplicity_totals()
        assert count == lay.size
        assert lay.flatness_ratio == 1.0

    def test_a_layer_with_no_columns_over_a_HIERARCHY_still_refuses(self):
        """Guessing is worse than refusing.

        Rows with no cell attribution that view a layout which does
        carry hierarchy could be anywhere in the tree, and ``size``
        would be a plausible wrong answer.
        """
        from davinci import flatness

        lay = make(with_array=False, layout=object())
        with pytest.raises(TypeError, match="already flat"):
            flatness._cell_per_row(lay)

    def test_the_calculation_is_importable_on_its_own(self):
        """``flat_multiplicity`` is a function of a PLAN, nothing more.

        Kept separable so the level pass can be tested and reasoned
        about without a layout in the picture.
        """
        from davinci.layer import flat_multiplicity

        assert callable(flat_multiplicity)

    def test_it_is_the_only_owner(self):
        """One implementation, not two.

        It was moved off the merge because two implementations of a
        weighting that has to agree exactly is how the two answers drift
        apart. The merge has since been removed entirely, so the layer
        is now the only place it could live -- which is what this
        asserts, rather than trusting that to stay true.
        """
        from davinci import layer as L

        assert callable(L.flat_multiplicity)
        assert callable(Layer.multiplicity_totals)


@pytest.mark.parametrize("fixture", ["hier", "oas_every_record", "oasis"])
class TestFlattenAgreesWithTheOracle:
    """The hier-equals-flat gate, run against the flattener itself.

    ``multiplicity_totals`` says what the flat projection WOULD hold --
    polygons and doubled area -- by weighting each stored ring by how
    often its cell appears. It touches no vertex and expands no lattice,
    so it cannot be wrong in the same direction as ``flatten``: one
    counts placements, the other moves points, and a bug in either shows
    up as a disagreement here.

    That independence is what makes this the right test for the
    expansion having moved to ``compute``. The oracle stayed in the
    layer; only the kernel that produces the geometry changed hands.

    Every fixture here has BOTH a single placement and an AREF, so the
    lattice path -- whose sites are index arithmetic rather than stored
    rows -- is covered rather than assumed.
    """

    @staticmethod
    def _layer(opened, fixture):
        """The first polygon layer of a fixture that has any geometry.

        Parameters
        ----------
        opened : callable
            The layout-opening fixture.
        fixture : str
            Which layout.

        Returns
        -------
        Layer
            A polygon layer with at least one polygon.

        Notes
        -----
        PROBED, not enumerated: a ``Layout`` does not publish its layer
        list, and hard-coding one per fixture would silently stop
        testing anything the day a generator moved its geometry.
        """
        lay = opened(fixture)
        for number in range(17):                # loop-ok: fixed
            got = lay.read_layer(number, 0)
            if got.size:
                return got
            lay._forget(number, 0, "polygon")
        raise AssertionError(
            f"{fixture!r} has no polygon geometry on layers 0-16 -- this "
            f"probe is how the class finds its subject, so an empty "
            f"fixture is a broken fixture, not a test to leave out")

    def test_the_count_is_what_the_oracle_predicted(self, opened, fixture):
        """Rings out of the flattener, against rings counted arithmetically."""
        src = self._layer(opened, fixture)
        want, _ = src.multiplicity_totals()
        assert src.flatten().size == want

    def test_every_ring_kept_all_of_its_vertices(self, opened, fixture):
        """Total vertices out, against the same weighting, exactly.

        A transform is a bijection on a ring's vertices whatever it
        does to their positions, so this holds under rotation, mirror
        and magnification alike -- which makes it the strongest
        statement about the ragged bookkeeping that can be made without
        reimplementing the flattener to check it.

        AREA IS NOT CHECKED HERE, and the reason is a real gap rather
        than an oversight: ``multiplicity_totals`` weights each stored
        ring by how OFTEN its cell appears and never by the MAGNIFICATION
        of the placements it appears through, so on a layout with a
        magnified placement its doubled area is simply wrong -- on the
        ``hier`` fixture, by the 4x of one mag-2 copy. The count above is
        unaffected; magnification changes a copy's size, not that there
        is one.
        """
        src = self._layer(opened, fixture)
        variant = np.asarray(src.polygon_array.cell_trans_id).astype(np.int64)
        cell_of = np.asarray(
            src.layout.cell_trans_columns()["cell"]).astype(np.int64)
        weight = np.asarray(src.multiplicity)[cell_of[variant]]
        want = int((weight * np.asarray(src.sizes).astype(np.int64)).sum())
        assert int(np.asarray(src.flatten().sizes).sum()) == want
