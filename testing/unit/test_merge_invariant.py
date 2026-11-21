# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""THE INVARIANT: who merges what, and who does not.

    every command reads its receiver's MERGED polygons  +  a GENERATING
    command hands back its rows AS PRODUCED, merged by the next command

This is the reference's ``merged_semantics``, measured on KLayout 0.30.9
against the case below: ``edges`` of a plain read are the boundaries of
its merged polygons (30 here, where the rows as drawn have 34), a
selection names merged rows, ``area`` is the merged area, and the
output of ``extents``, ``extended`` or ``extended_in`` is one row per
input row, unmerged (``is_merged`` false on the reference), folded by
whatever reads it next. Four exceptions, each one a test here because
each is the kind of rule a later tidy-up quietly reverses:

* **a READ is never merged.** ``size`` and ``row_vertices`` are the
  file's own rows, and ``raw()`` is a view that every command reads AS
  DRAWN -- the reference's ``raw`` mode. Merging happens once per layer,
  in ``merged()``, which every command reads through and which hands
  back the same owner each time.
* **a SELECTION creates no geometry**: it names merged rows, and on a
  raw view the rows as drawn. Whatever comes out was in the rows going
  in.
* **EDGE OUTPUT is never merged**, whatever category the command is in.
  ``merged()`` on an edge receiver is the only route to the winding
  form, and it is a winding: coincident antiparallel edges CANCEL.
* **``join`` concatenates**, and its rows overlap until the next command
  merges them.

WHY THE CASE IS BUILT THE WAY IT IS. A free "already merged" is an
ABSENCE, not an answer -- the first probe in this campaign ran on a case
where no command's output overlapped itself and read "already" for
almost everything. So every shape here exists to make one question have
content: the stack OVERLAPS so a read has something to merge, the ell
and the square in its notch have BOUNDING BOXES that overlap while
sharing no point, and the abutting bars give the edge merge two
coincident antiparallel edges to cancel.
"""


import pytest

import _gdsgen
import _layoutgen
import davinci

A, B, E, T, P = (55, 0), (56, 0), (57, 0), (58, 0), (59, 0)


def _box(x0, y0, x1, y1):
    """A four-vertex axis-parallel ring."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _ell(x, y, arm, thick):
    """An L, whose notch is where the square goes."""
    return [(x, y), (x + arm, y), (x + arm, y + thick),
            (x + thick, y + thick), (x + thick, y + arm), (x, y + arm)]


def _rings():
    """The receiver's rings, one group per question."""
    return [
        _box(0, 0, 4000, 4000),          # stack: three that OVERLAP, so
        _box(2000, 2000, 6000, 6000),    # a read has something to merge
        _box(4000, 4000, 8000, 8000),
        _ell(20000, 0, 8000, 2000),      # bbox pair: the boxes overlap
        _box(23000, 3000, 27000, 7000),  # while the shapes never touch
        _box(40000, 0, 42000, 2000),     # abutting: one shared edge, so
        _box(42000, 0, 44000, 2000),     # the edge merge has a cancel
        _box(60000, 0, 61000, 1000),     # the control, far from all of it
    ]


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """The invariant case, written once and opened per test.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        The session's temporary directory maker.

    Returns
    -------
    str
        Path to the written GDS.
    """
    body = b"".join(_gdsgen.boundary(A[0], A[1], r) for r in _rings())
    body += _gdsgen.boundary(B[0], B[1], _box(1000, 1000, 7000, 7000))
    body += _gdsgen.boundary(E[0], E[1], _box(40000, 0, 44000, 2000))
    # The abutting PAIR on its own layer, so the winding cancel can be
    # counted exactly rather than inferred out of a busier shape.
    body += _gdsgen.boundary(P[0], P[1], _box(80000, 0, 82000, 2000))
    body += _gdsgen.boundary(P[0], P[1], _box(82000, 0, 84000, 2000))
    body += _gdsgen.text(T[0], T[1], 1000, 1000, "L1")
    body += _gdsgen.text(T[0], T[1], 1000, 1000, "L2")
    out = str(tmp_path_factory.mktemp("invariant") / "case.gds")
    _layoutgen.write(out, _gdsgen.library(_gdsgen.structure("INV", body)))
    return out


@pytest.fixture
def layout(case):
    """One open layout per test, so every read is the first."""
    return davinci.Layout(case)


def _rows(layer):
    """One polygon layer as a sorted, comparable ring list."""
    x, y, sizes, _ = layer.row_vertices()
    out, at = [], 0
    for n in sizes.tolist():                       # loop-ok: rows
        out.append(tuple((int(x[at + i]), int(y[at + i]))
                         for i in range(n)))
        at += n
    return sorted(out)


class TestAReadIsNotMerged:
    """The input-side exception, and the load-bearing one."""

    def test_read_layer_hands_back_the_file_s_own_rows(self, layout):
        a = layout.read_layer(*A)
        assert a.size == len(_rings())

    def test_and_merging_it_is_a_different_layer(self, layout):
        # If these were equal the test would prove nothing, so the case
        # carries three OVERLAPPING squares for exactly this line.
        a = layout.read_layer(*A)
        assert a.merged().size < a.size

    def test_read_labels_hands_back_every_label(self, layout):
        # Two labels at the SAME point. A read that deduplicated or
        # merged would hand back one.
        assert layout.read_labels(*T).size == 2

    def test_a_second_read_is_refused_not_quietly_shared(self, layout):
        layout.read_layer(*A)
        with pytest.raises(RuntimeError):
            layout.read_layer(*A)


class TestASelectionNamesTheMergedRows:
    """A select creates no geometry: it names the rows the command read."""

    def test_on_a_plain_read_the_rows_are_the_merged_polygons(self, layout):
        a = layout.read_layer(*A)
        got = a.with_area(0.0, None)
        assert got.size == a.merged().size < a.size
        assert _rows(got) == _rows(a.merged())

    def test_on_a_raw_view_the_rows_come_back_as_drawn(self, layout):
        # The reference's raw mode: every row alone -- and a merge of
        # that selection DIFFERS, which is the proof the rows overlap.
        a = layout.read_layer(*A).raw()
        got = a.with_area(0.0, None)
        assert got.size == a.size
        assert _rows(got) == _rows(a)
        assert got.merged().size < got.size

    def test_on_a_merged_receiver_the_subset_is_merged(self, layout):
        # The other half: give it merged rows and the subset is merged,
        # with nothing materialised to make that true.
        a = layout.read_layer(*A).merged()
        got = a.with_area(0.0, None)
        assert got.merged().size == got.size

    def test_a_select_stays_a_reference(self, layout):
        a = layout.read_layer(*A)
        assert a.with_area(0.0, None).lay_type.endswith("_ref")


class TestAGeneratingCommandHandsBackItsRowsAsProduced:
    """One row per input row, unmerged -- the reference's own output."""

    def test_extents_is_one_box_per_merged_row_unmerged(self, layout):
        # Measured on the reference: 5 boxes, `is_merged` false. The
        # stack is one polygon and one box; the ell and the square in
        # its notch share no point, so they are two rows whose BOXES
        # overlap -- and they come back as two, folded to one ring of
        # eight only by the next merge.
        a = layout.read_layer(*A)
        got = a.extents()
        assert got.size == 5 < a.size
        assert got.merged().size == 4

    def test_sized_unions_its_own_answer(self, layout):
        # The reference hands back 5 sized rows, `is_merged` false -- the
        # ell and the square in its notch, sized towards each other,
        # touch -- and merges them on the next command. This engine's
        # sizing unions its offset rings on the way out, so the same
        # four polygons come back at once, and a merge changes nothing.
        a = layout.read_layer(*A)
        got = a.sized(0.5)
        assert got.size == 4
        assert got.merged().size == 4

    @pytest.mark.parametrize("call", [
        lambda e: e.extended(0.0, 0.0, 0.5, 0.5),
        lambda e: e.extended_in(0.5),
    ])
    def test_an_edge_receiver_with_a_polygon_answer_is_one_row_per_edge(
            self, layout, call):
        # The four quads of a box's four edges overlap at its corners
        # and come back as four (measured: one per edge, unmerged);
        # the merge that folds them into one ring is the next command's.
        e = layout.read_layer(*E).to_edges()
        got = call(e)
        assert got.size == e.size == 4
        assert got.merged().size == 1


class TestTheOutputSideExceptions:
    """`join` concatenates, and no edge answer is ever merged."""

    def test_join_is_concatenation_and_stays_unmerged(self, layout):
        a, b = layout.read_layer(*A), layout.read_layer(*B)
        joined = a.join(b)
        assert joined.size == a.size + b.size
        assert joined.merged().size < joined.size

    def test_edges_are_the_merged_polygons_boundaries(self, layout):
        # The two abutting bars share a wall, written twice and running
        # opposite ways. A plain read's `to_edges` is the boundary of
        # its MERGED polygons -- the wall is already gone, 30 edges as
        # the reference measures -- and the edge merge finds nothing
        # left to cancel. The raw view keeps every edge the rows wrote,
        # 34, and its winding merge cancels the wall: 30 again.
        a = layout.read_layer(*A)
        e = a.to_edges()
        assert e.size == 30 and e.merged().size == 30
        raw = a.raw().to_edges()
        assert raw.size == 34 and raw.merged().size == 30

    def test_edge_join_is_not_merged_either(self, layout):
        e = layout.read_layer(*E).to_edges()
        f = layout.read_layer(*B).to_edges()
        assert e.join(f).size == e.size + f.size


class TestMergedTakesAnEdgeReceiver:
    """The only route to the winding form, now that nothing else is."""

    def test_it_returns_an_owning_edge_layer(self, layout):
        got = layout.read_layer(*A).to_edges().merged()
        assert got.lay_type == "edge"
        assert got.size > 0

    def test_antiparallel_coincident_edges_CANCEL(self, layout):
        # Two abutting squares, eight edges, and the merge answers FOUR
        # -- the boundary of one 4x2 rectangle. Two things happen and
        # the count needs both: the shared wall is two coincident edges
        # running OPPOSITE ways and the winding cancels them, and the
        # two collinear halves of the top and of the bottom JOIN into
        # one edge each. That second half is why `with_length(5.0)`
        # selects neither of two abutting 5-micron edges.
        p = layout.read_layer(*P)
        e = p.raw().to_edges()
        assert e.size == 8
        assert e.merged().size == 4
        # and the plain read's edges are the merged rectangle's already
        assert p.to_edges().size == 4

    def test_it_is_idempotent(self, layout):
        once = layout.read_layer(*A).to_edges().merged()
        assert once.merged().size == once.size

    def test_a_polygon_merge_is_idempotent_too(self, layout):
        once = layout.read_layer(*A).merged()
        assert once.merged().size == once.size
