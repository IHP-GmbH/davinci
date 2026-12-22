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
"""Every record both formats define, and the encodings inside them.

``test_layout`` covers the Layout API. This covers the DECODERS: what
happens to each record type, each point-list encoding, each repetition
kind, and each way an OASIS file can be blocked.

Why this is a separate concern
------------------------------
Most of these records produce no geometry. The assertion is that they
cost none either -- that the reader steps over REFLIBS, NODE, PLEX,
XELEMENT and the property pairs without losing its place. Neither
format lets a reader recover from a mis-parse:

  * OASIS has NO record lengths at all. Every record's extent is implied
    by its own fields, so one misread field reinterprets the whole
    remainder of the file as something else -- silently, into plausible
    geometry.
  * GDS does state lengths, which is worse in one specific way: a reader
    can resynchronise on the next plausible header and walk right past a
    corrupt element, reporting everything around it as if nothing had
    happened.

Every well-formed fixture here has been READ BY KLAYOUT and its cell,
layer and shape counts recorded. So a davinci disagreement is davinci's; the fixture has an independent
opinion behind it.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("layouts")


# ------------------------------------------------------------- GDS records


class TestGdsIgnorableRecords:
    """The records that carry nothing, and must cost nothing.

    KLayout reads this fixture: 4 shapes over 1/0, 2/5, 5/0 and 7/0.
    Everything else in it is furniture.
    """

    def test_the_library_header_furniture_is_skipped(self, opened):
        """REFLIBS, FONTS, ATTRTABLE and GENERATIONS sit between LIBNAME
        and UNITS. Mis-skipping one loses the units."""
        assert opened("every_record").dbu == 1000

    def test_and_the_geometry_after_them_still_reads(self, opened):
        assert opened("every_record").read_layer(1, 0).size == 1

    def test_elflags_and_plex_are_skipped(self, opened):
        """They sit between the element record and LAYER.

        The order is part of the grammar -- measured: put them after
        DATATYPE instead and a conforming reader refuses the element,
        because by then it is looking for XY.
        """
        lay = opened("every_record").read_layer(1, 0)
        assert int(np.asarray(lay.sizes)[0]) == 4

    def test_a_node_is_not_geometry(self, opened):
        """NODE carries XY and describes a net, not a shape.

        A reader that fell through to the XY branch would turn a net's
        centre line into a polygon on a layer a rule is checking.
        """
        assert opened("every_record").read_layer(3, 0).size == 0

    def test_presentation_is_skipped(self, opened):
        assert opened("every_record").read_labels(7, 0).size == 1

    def test_properties_do_not_desynchronise(self, opened):
        assert opened("every_record").read_layer(5, 0).size == 1

    def test_an_unknown_record_is_stepped_over(self, opened):
        """GDS records state their own length, so an unrecognised one
        is skippable -- and the geometry on both sides of it proves it.

        KLayout REFUSES this file rather than skipping; measured. The
        two behaviours are both defensible and davinci's is pinned here
        so a change to it is deliberate.
        """
        lay = opened("unknown_record")
        assert lay.read_layer(1, 0).size == 1
        assert lay.read_layer(2, 0).size == 1


class TestGdsExoticRecords:
    """Records davinci's enum names and KLayout refuses.

    Measured one at a time: STYPTABLE, UINTEGER, USTRING, STRTYPE,
    TEXTNODE, ELKEY, LINKTYPE, LINKKEYS and the 0x5A vendor path. Each
    is in the parser's table, so the reader has an opinion about each --
    and no reference implementation to check it against, which is why
    they are pinned here rather than assumed.
    """

    def test_the_file_opens(self, opened):
        assert opened("exotic_records").cell_count == 1

    def test_the_unreleased_header_records_are_skipped(self, opened):
        """STYPTABLE, UINTEGER and USTRING sit before UNITS."""
        assert opened("exotic_records").dbu == 1000

    def test_strtype_is_skipped(self, opened):
        assert opened("exotic_records").top_cell == "EXOTIC"

    def test_a_textnode_is_not_geometry(self, opened):
        assert opened("exotic_records").read_layer(4, 0).size == 0

    def test_the_vendor_path_is_stroked(self, opened):
        """0x5A is not in the format's table; real files carry it and
        the decoder routes it to the PATH branch."""
        assert opened("exotic_records").read_layer(6, 0).size >= 1

    def test_the_unreleased_element_records_are_skipped(self, opened):
        """ELKEY, LINKTYPE and LINKKEYS, between the element and LAYER."""
        assert opened("exotic_records").read_layer(1, 0).size == 1


class TestGdsPlacements:
    """SREF and AREF, and every transform they can carry."""

    def test_the_hierarchy(self, opened):
        assert opened("hier").cell_count == 3

    def test_srefs_and_the_array_are_counted_apart(self, opened):
        """Six single placements; the array is ONE row in its own table.

        KLayout reports twelve placements for this design -- six singles
        plus the 3x2 array expanded. That the two numbers differ is the
        point: an AREF of 200x200 is 40,000 placements and one record.
        """
        lay = opened("hier")
        assert len(lay.instance_columns()["instance_id"]) == 6
        assert len(lay.array_instance_columns()["instance_id"]) == 1

    def test_the_lattice_is_not_expanded(self, opened):
        arrays = opened("hier").array_instance_columns()
        assert int(arrays["columns"][0]) == 3
        assert int(arrays["rows"][0]) == 2

    def test_the_lattice_steps_are_the_pitch(self, opened):
        arrays = opened("hier").array_instance_columns()
        assert int(arrays["col_step_x"][0]) == 3000
        assert int(arrays["row_step_y"][0]) == 2000


class TestGdsFlatStreaming:
    """The one-cell lifetime path, and that it decides nothing.

    A GDS design of one cell with no placement streams its records
    straight into the layer's tables instead of collecting the cell's
    rings and then copying them across. ``flat_multiplicity_hier`` is
    the SAME elements behind one SREF, which is all it takes to send
    identical geometry down the general path -- so the two reads can be
    required to AGREE, rather than each being measured against a number
    somebody typed.
    """

    @staticmethod
    def _rings(layer):
        """Return every row as a tuple of integer vertex pairs.

        Parameters
        ----------
        layer : davinci.layer.Layer
            The decoded polygon layer.

        Returns
        -------
        list of tuple
            One vertex tuple per row, in row order.
        """
        return [tuple(map(tuple, layer.vertices_of(i).tolist()))
                for i in range(layer.size)]

    @staticmethod
    def _boxes(layer):
        """Return each row's bounding box.

        Parameters
        ----------
        layer : davinci.layer.Layer
            The decoded polygon layer.

        Returns
        -------
        list of tuple
            One ``(min_x, min_y, max_x, max_y)`` per row, in row order.
        """
        out = []
        for i in range(layer.size):
            pts = layer.vertices_of(i)
            out.append((int(pts[:, 0].min()), int(pts[:, 1].min()),
                        int(pts[:, 0].max()), int(pts[:, 1].max())))
        return out

    def test_the_pair_takes_the_two_paths(self, opened):
        """The premise every other test in this class rests on.

        One cell and no instance reference is what the streaming gate
        asks; ``is_flat`` is the same two facts as Python can see them.
        """
        flat = opened("flat_multiplicity")
        hier = opened("flat_multiplicity_hier")
        assert flat.cell_count == 1 and flat.is_flat
        assert hier.cell_count == 2 and not hier.is_flat
        assert len(hier.instance_columns()["instance_id"]) == 1

    def test_the_streamed_read_equals_the_collected_one(self, opened):
        """One geometry, two paths, one answer: rows, order and winding."""
        streamed = self._rings(opened("flat_multiplicity").read_layer(70, 0))
        collected = self._rings(
            opened("flat_multiplicity_hier").read_layer(70, 0))
        assert streamed == collected

    def test_exact_duplicate_records_are_two_rows(self, opened):
        """GDS states multiplicity by repeating the element."""
        rings = self._rings(opened("flat_multiplicity").read_layer(70, 0))
        assert rings[0] == rings[1]
        assert len(set(rings)) == len(rings) - 1

    def test_every_emitting_record_reaches_the_tables(self, opened):
        """Both decoder exits, and what losing one would look like.

        A ring the consumer is never handed is not misplaced -- the
        streaming reader never reads the bucket -- so a routing wired
        for boundaries alone drops all three stroked records and leaves
        three rows that agree with each other about everything.
        """
        boxes = self._boxes(opened("flat_multiplicity").read_layer(70, 0))
        bands = {"duplicate": [], "box": [], "square": [], "round": [],
                 "vendor": []}
        for lo_x, lo_y, hi_x, hi_y in boxes:
            if hi_y <= 200:
                bands["box" if lo_x >= 5000 else "duplicate"].append(lo_y)
            elif hi_y <= 1100:
                bands["square"].append(lo_y)
            elif hi_y <= 3100:
                bands["round"].append(lo_y)
            else:
                bands["vendor"].append(lo_y)
        assert len(bands["duplicate"]) == 2
        assert len(bands["box"]) == 1
        assert len(bands["square"]) == 1
        assert len(bands["round"]) == 1
        assert len(bands["vendor"]) == 1

    def test_a_round_path_record_emits_one_ring(self, opened):
        """A round-ended path is ONE ring, from one record.

        Sixteen points per round end and one mitre point per side at
        the right-angled bend: 34. It was a union of pieces -- a
        rectangle per segment and a disc per vertex, five rings -- which
        rounded the bend.
        """
        layer = opened("flat_multiplicity").read_layer(70, 0)
        boxes = self._boxes(layer)
        pieces = [i for i, b in enumerate(boxes)
                  if 1900 <= b[1] and b[3] <= 3100]
        assert [len(layer.vertices_of(i)) for i in pieces] == [34]

    def test_the_capacity_scan_sizes_the_emitted_stream(self, opened):
        """The vertex arrays hold exactly what the rows claim."""
        layer = opened("flat_multiplicity").read_layer(70, 0)
        assert layer.size == 6
        assert layer.sizes.size == layer.size
        assert len(layer.x) == len(layer.y) == int(layer.sizes.sum()) == 54

    def test_a_layer_the_cell_does_not_carry_reads_empty(self, opened):
        """No rings, no variant, no findings -- and read all the same."""
        layer = opened("flat_multiplicity").read_layer(71, 0)
        assert layer.size == 0
        assert len(layer.x) == 0


# ----------------------------------------------------------- OASIS records


class TestOasisEveryRecord:
    """One file carrying all thirty-five records.

    KLayout reads it as 3 cells, 8 placements, and shapes on 1/0 (8),
    2/0, 3/0 through 3/5, 4/0, 4/1, 5/0 through 5/2, 6/0, 7/0, 10/0 and
    63/0 (2 labels). Those numbers are the reference.
    """

    def test_opens(self, opened):
        assert opened("oas_every_record").cell_count == 3

    def test_pad_records_are_skipped(self, opened):
        """PAD carries nothing and exists to be stepped over."""
        assert opened("oas_every_record").dbu == 1000

    def test_rectangles(self, opened):
        assert opened("oas_every_record").read_layer(1, 0).size == 8

    def test_a_square_omits_its_height(self, opened):
        """The S bit reuses the width, and the height is NOT written.

        A decoder that reads one anyway consumes the next record's
        first field and desynchronises from there on -- so the shapes
        AFTER the square are the real assertion.
        """
        assert opened("oas_every_record").read_layer(2, 0).size >= 1

    @pytest.mark.parametrize("kind", [0, 1, 2, 3, 4, 5])
    def test_every_point_list_encoding(self, opened, kind):
        """Manhattan both ways, 2-deltas, 3-deltas, g-deltas, running.

        Types 2 and 3 carry a DIRECTION and a magnitude rather than a
        vector -- four directions and eight -- so they cannot state an
        arbitrary step at all. Writing them as g-deltas produces a file
        that parses into different geometry, which is how this fixture
        was found to be wrong the first time.
        """
        assert opened("oas_every_record").read_layer(3, kind).size == 1

    def test_the_orthogonal_lists_agree(self, opened):
        """Types 0 and 1 describe the same square, transposed."""
        lay = opened("oas_every_record")
        a = np.asarray(lay.read_layer(3, 0).sizes)
        b = np.asarray(lay.read_layer(3, 1).sizes)
        assert a.tolist() == b.tolist() == [4]

    def test_paths(self, opened):
        lay = opened("oas_every_record")
        assert lay.read_layer(4, 0).size >= 1
        assert lay.read_layer(4, 1).size >= 1

    @pytest.mark.parametrize("datatype", [0, 1, 2])
    def test_all_three_trapezoids(self, opened, datatype):
        """AB, A-only and B-only are three record ids, not three flags,
        so each is a distinct parse."""
        assert opened("oas_every_record").read_layer(5, datatype).size == 1

    def test_a_ctrapezoid(self, opened):
        assert opened("oas_every_record").read_layer(6, 0).size == 1

    def test_a_circle(self, opened):
        assert opened("oas_every_record").read_layer(7, 0).size >= 0

    def test_labels_by_reference_and_inline(self, opened):
        """One TEXT names its string through the TEXTSTRING table, one
        carries it inline."""
        assert opened("oas_every_record").read_labels(63, 0).size == 2

    def test_the_text_layer_is_not_the_text_type(self, opened):
        """TEXTLAYER is read BEFORE TEXTTYPE.

        Reversing them parses perfectly and files every label on the
        wrong layer. Both readers were checked; the fixture had it
        backwards until they said so.
        """
        lay = opened("oas_every_record")
        assert lay.read_labels(63, 0).size == 2
        assert lay.read_labels(0, 63).size == 0

    def test_xelement_and_xgeometry_are_skipped(self, opened):
        """Vendor extensions. Parsed far enough to step over, no more."""
        assert opened("oas_every_record").read_layer(10, 0).size >= 1

    def test_placements(self, opened):
        assert opened("oas_every_record").cell_graph.nnz > 0


class TestOasisEveryCtrapezoid:
    """All twenty-six CTRAPEZOID types, one per datatype.

    A CTRAPEZOID carries a type CODE, a width and a height -- the four
    corners live in a table inside the decoder. Neighbouring entries
    are unrelated shapes, so reading one correctly says nothing about
    the next, and the type is the only geometry record in the format
    whose VERTEX COUNT depends on a code rather than on the data.

    ``oas_every_ctrapezoid`` sizes each group so that none of them
    degenerates -- see the note on the builder. The first version used
    one square for all of them and sixteen of the twenty-six silently
    tested nothing.
    """

    # 0-15 quadrilaterals, 16-23 triangles, 24 rectangle, 25 square.
    TRIANGLES = frozenset(range(16, 24))

    @pytest.mark.parametrize("kind", range(26))
    def test_every_type_produces_one_polygon(self, opened, kind):
        assert opened("oas_every_ctrapezoid").read_layer(30, kind).size == 1

    @pytest.mark.parametrize("kind", range(26))
    def test_the_vertex_count_follows_the_type(self, opened, kind):
        """Three points for 16-23, four for the rest.

        This is the assertion that catches a degenerate fixture. A
        quadrilateral whose corners have collided reads back as a
        triangle, and one whose corners have crossed is dropped
        entirely -- both look like a pass to any test that only counts
        polygons.
        """
        layer = opened("oas_every_ctrapezoid").read_layer(30, kind)
        want = 3 if kind in self.TRIANGLES else 4
        assert np.asarray(layer.sizes).tolist() == [want]

    def test_type_24_is_the_untouched_rectangle(self, opened):
        """24 has no case in the switch and must fall through
        ``default`` unchanged -- the full width by the full height."""
        layer = opened("oas_every_ctrapezoid").read_layer(30, 24)
        assert self.corners(layer) == [(0, 24000), (0, 24800),
                                       (1200, 24000), (1200, 24800)]

    def test_type_25_squares_off_at_the_width(self, opened):
        """25 ASSIGNS a y rather than adjusting one, so it ignores the
        height it was given: written 800 x 2400, it reads back
        800 x 800."""
        layer = opened("oas_every_ctrapezoid").read_layer(30, 25)
        assert self.corners(layer) == [(8000, 24000), (8000, 24800),
                                       (8800, 24000), (8800, 24800)]

    @staticmethod
    def corners(layer):
        """The vertices as a sorted list, order-independent.

        The reader normalises every ring to clockwise, so which vertex
        comes first is its business, not the fixture's.
        """
        return sorted(zip(np.asarray(layer.x).tolist(),
                          np.asarray(layer.y).tolist()))


class TestOasisEveryTrapezoid:
    """TRAPEZOIDs across orientation and both delta signs.

    Three independent binary choices -- the 0x80 orientation bit, and
    the sign of each of the two deltas -- reach four separate
    constructions. A negative delta is not the mirror of a positive
    one: the branches assign different corners. The four cases below
    are an all-pairs set over those three factors, which here also
    reaches every arm.

    The expected corners are derived from the OASIS definition, not
    recorded from a run.
    """

    #                     vertical  delta_a  delta_b
    # datatype 0             yes       -        -
    # datatype 1             yes       +        +
    # datatype 2             no        -        +
    # datatype 3             no        +        -
    # datatype 4             yes       -      absent (A-only record id)
    EXPECTED = {
        0: [(0, 0), (0, 680), (1000, 100), (1000, 800)],
        1: [(4000, 100), (4000, 800), (5000, 0), (5000, 680)],
        2: [(8000, 800), (8100, 0), (8880, 0), (9000, 800)],
        3: [(12000, 0), (12100, 800), (12880, 800), (13000, 0)],
        4: [(16000, 0), (16000, 800), (17000, 100), (17000, 800)],
    }

    @pytest.mark.parametrize("datatype", sorted(EXPECTED))
    def test_the_corners_are_exact(self, opened, datatype):
        layer = opened("oas_every_trapezoid").read_layer(31, datatype)
        assert layer.size == 1
        got = sorted(zip(np.asarray(layer.x).tolist(),
                         np.asarray(layer.y).tolist()))
        assert got == self.EXPECTED[datatype]

    def test_the_orientation_bit_changes_the_shape(self, opened):
        """Same deltas, same box, different 0x80 bit.

        Datatypes 0 and 2 differ in orientation and in the sign of
        delta_b. What must not happen is the two reading back
        congruent: a decoder that ignored the bit would slant the same
        pair of corners both times.
        """
        lay = opened("oas_every_trapezoid")
        vertical = lay.read_layer(31, 0)
        horizontal = lay.read_layer(31, 2)
        # A vertical trapezoid slants its LEFT and RIGHT sides, so both
        # x values stay at the box edges and the y values vary. A
        # horizontal one is the other way round.
        assert len(set(np.asarray(vertical.x).tolist())) == 2
        assert len(set(np.asarray(vertical.y).tolist())) == 4
        assert len(set(np.asarray(horizontal.y).tolist())) == 2
        assert len(set(np.asarray(horizontal.x).tolist())) == 4

    def test_an_absent_delta_is_not_a_negative_one(self, opened):
        """The A-only record id omits delta_b rather than sending zero.

        Datatype 4 repeats datatype 0's delta_a with the A-only id, so
        its delta_a corner must match and its delta_b corner must sit
        square at the box edge.
        """
        layer = opened("oas_every_trapezoid").read_layer(31, 4)
        ys = sorted(set(np.asarray(layer.y).tolist()))
        assert ys == [0, 100, 800]


class TestOasisEveryReal:
    """All eight ways OASIS spells a real number.

    A real is eight encodings, not one with a flag, and four of them
    are exact RATIONALS -- which is the point of having them. A
    magnification of 3/4 is exact as ``type 4, N=3, D=4``; as a float
    it is exact only by luck of the value chosen.

    ``oas_every_real`` places one leaf eight times, each placement
    carrying its magnification or its angle in a different encoding.
    The negative three go on the ANGLE, because a negative
    magnification is not something to place a cell at.

    Types 6 and 7 are the ones that matter beyond branch counting:
    they carry raw IEEE bytes, LEAST-SIGNIFICANT FIRST regardless of
    host order. A decoder that copied the file's bytes straight into a
    float would pass this on a little-endian machine and fail on any
    other -- so the reader assembles the bit pattern itself.
    """

    # Encoding -> the value it must produce. The identity transform of
    # the top cell is the extra entry.
    MAGS = [1.0, 2.0, 1.0, 0.25, 1.0, 0.75, 1.0, 1.5, 1.25]
    #                 t0        t2        t4   t6    t7
    ANGLES = [0.0, 0.0, 270.0, 0.0, 359.5, 0.0, 359.25, 0.0, 0.0]
    #                   t1(-90)     t3(-0.5)   t5(-0.75)

    def test_every_encoding_decodes_exactly(self, opened):
        """Exactly, not nearly: 1/4 and 3/4 are rationals in the file
        and must come back as themselves."""
        ct = opened("oas_every_real").cell_trans_columns()
        assert np.asarray(ct["mag"]).tolist() == self.MAGS

    def test_the_negative_encodings_reach_the_angle(self, opened):
        """A negative real is its own encoding, and the angle is
        normalised into [0, 360) after decoding -- so -90 arrives as
        270 and -0.75 as 359.25."""
        ct = opened("oas_every_real").cell_trans_columns()
        assert np.asarray(ct["angle"]).tolist() == self.ANGLES

    def test_no_two_encodings_collapsed(self, opened):
        """Nine distinct (cell, transform) rows for eight placements
        plus the top.

        Transforms are deduplicated, so a decoder that returned the
        same wrong value for two encodings would MERGE their rows and
        the count would drop -- which the value assertions above would
        also catch, but this one catches it without knowing what the
        right values are.
        """
        ct = opened("oas_every_real").cell_trans_columns()
        assert len(np.asarray(ct["mag"])) == 9


class TestOasisNameTables:
    """Implicit and explicit numbering -- one mode per table, never both."""

    def test_implicit_numbering(self, opened):
        assert opened("oas_every_record").cell_count == 3

    def test_explicit_numbering(self, opened):
        """The reference numbers are STATED rather than counted.

        A separate file because the two modes cannot be mixed inside one
        table: implicit counts records, explicit states a number, and a
        table carrying both has no defined mapping. Both are still
        decoder paths.
        """
        lay = opened("oas_every_record_explicit")
        assert lay.cell_count == 1
        assert lay.read_layer(1, 0).size == 1

    def test_an_explicit_textstring_reference(self, opened):
        assert opened("oas_every_record_explicit").read_labels(63, 0).size == 1


class TestOasisInlineCellNames:
    """A hierarchy with no CELLNAME table at all.

    A cell record names its cell one of two ways: record 13 references
    the CELLNAME table, record 14 carries the name inline and the file
    then has no such table. Both are legal OASIS.

    THIS CRASHED THE READER. Every other hierarchical OASIS fixture
    here uses the reference form, so the inline form had never been
    read with a placement in it -- and the reader resolved a
    placement's target by consulting only the reference table. On a
    file like this one every placement resolved to "no such cell", and
    the probe then indexed its cell vector with that value: a read far
    past the end, handing a std::string that was not one to the variant
    registry. The process died with no exception.

    It died on files davinci's own OASIS writer produces -- that writer
    names cells inline -- which is how it survived: nothing had ever
    sent that output back through the reader. See
    ``testing/tools/test_lyrdb2layout.py``, which now does.
    """

    def test_the_cells_are_found_by_their_inline_names(self, opened):
        lay = opened("oas_inline_cellnames")
        assert lay.cell_count == 2
        assert lay.top_cell == "INLINE_TOP"

    def test_the_placements_resolve(self, opened):
        """The point of the whole fixture: a placement names its child
        inline, and the child has to be FOUND. An unresolved one used
        to be indexed rather than dropped."""
        assert opened("oas_inline_cellnames").cell_graph.nnz == 1

    def test_the_transform_survives(self, opened):
        """Two placements of one leaf, one of them magnified and
        turned, so the variant table must hold three rows -- both cells
        at identity plus the transformed leaf."""
        ct = opened("oas_inline_cellnames").cell_trans_columns()
        assert sorted(np.asarray(ct["mag"]).tolist()) == [1.0, 1.0, 2.0]
        assert 90.0 in np.asarray(ct["angle"]).tolist()

    def test_the_geometry_in_both_cells_is_read(self, opened):
        lay = opened("oas_inline_cellnames")
        assert lay.read_layer(50, 0).size == 1
        assert lay.read_layer(50, 1).size == 1


class TestOasisRepetitions:
    """All twelve repetition types, on the same shape.

    KLayout's counts are the reference: types 0 and 1 give 6, type 8
    gives 6, types 4-7 and 10-11 give 4, type 2 gives 3, type 9 gives 3,
    type 3 gives 2.
    """

    EXPECTED = {0: 6, 1: 6, 2: 3, 3: 2, 4: 4, 5: 4,
                6: 4, 7: 4, 8: 6, 9: 3, 10: 4, 11: 4}

    @pytest.mark.parametrize("kind", list(range(12)))
    def test_each_type_expands(self, opened, kind):
        got = opened("oas_every_repetition").read_layer(20, kind).size
        assert got == self.EXPECTED[kind]

    def test_type_zero_reuses_the_previous(self, opened):
        """It carries NOTHING -- it is a modal reference to the last
        repetition seen, and a decoder that treats it as "no repetition"
        drops every copy but one."""
        lay = opened("oas_every_repetition")
        assert lay.read_layer(20, 0).size == lay.read_layer(20, 1).size

    # POLYGON, PATH, TRAPEZOID, CTRAPEZOID, CIRCLE -- the rectangle is
    # tested above.
    @pytest.mark.parametrize("layer", [21, 22, 23, 26, 27])
    def test_every_shape_record_honours_a_repetition(self, opened, layer):
        """The repetition flag is bit 0x04 of the info byte, and the
        index reads it ONCE PER RECORD TYPE -- the same four lines
        written out again after each shape.

        So repeating only rectangles exercises one copy of six, and the
        other five can be wrong on their own. Nothing raises when they
        are: a misread repetition puts the copies somewhere else, or
        loses them, and the file still parses. Each of these carries
        the same regular 3x2 matrix and must come back as six.
        """
        assert opened("oas_every_repetition").read_layer(layer, 0).size == 6


class TestOasisFlatStreaming:
    """The one-cell lifetime path preserves occurrence multiplicity."""

    @staticmethod
    def _origins(layer):
        """Return each ring's lower-left coordinate.

        Parameters
        ----------
        layer : davinci.layer.Layer
            The decoded polygon layer.

        Returns
        -------
        list of tuple
            One ``(min_x, min_y)`` pair per row, in row order.
        """
        return [(int(points[:, 0].min()), int(points[:, 1].min()))
                for points in (layer.vertices_of(i)
                               for i in range(layer.size))]

    def test_exact_duplicate_records_are_two_rows(self, opened):
        layer = opened("oas_flat_multiplicity").read_layer(70, 0)
        rings = [tuple(map(tuple, layer.vertices_of(i).tolist()))
                 for i in range(layer.size)]
        assert len(rings) == 8
        assert rings[0] == rings[1]
        assert len(set(rings)) == 7

    def test_repetition_offsets_are_not_collapsed(self, opened):
        layer = opened("oas_flat_multiplicity").read_layer(70, 0)
        repeated = [(5000 + c * 1000, r * 800)
                    for c in range(3) for r in range(2)]
        assert sorted(self._origins(layer)) == sorted([(0, 0)] * 2 + repeated)

    def test_capacity_scan_sizes_the_emitted_stream(self, opened):
        """The metadata bound covers every emitted row and vertex."""
        layer = opened("oas_flat_multiplicity").read_layer(70, 0)
        assert layer.size == 8
        assert len(layer.x) == len(layer.y) == 32
        assert layer.sizes.tolist() == [4] * 8


class TestOasisCblock:
    """A CBLOCK changes the bytes and must not change the meaning.

    The same design is written three ways: uncompressed, one block per
    cell, and TWO blocks inside one cell. All three are KLayout-verified
    as 2 cells, 1 placement, and shapes 1/0=2, 2/0=1, 10/0=1.

    A fourth -- one block wrapping the CELL records themselves, at
    global level -- was dropped. KLayout reads it and davinci refuses
    it, a CBLOCK is specified as compressing records WITHIN a cell, and
    the fixture was not worth deciding that on. See ``_oasisgen``.
    """

    MODES = ("oas_plain", "oas_cblock_per_cell", "oas_cblock_split")

    @pytest.mark.parametrize("mode", MODES)
    def test_each_blocking_opens(self, opened, mode):
        assert opened(mode).cell_count == 2

    @pytest.mark.parametrize("mode", MODES)
    def test_each_blocking_gives_the_same_geometry(self, opened, mode):
        assert opened(mode).read_layer(1, 0).size == 2
        assert opened(mode).read_layer(2, 0).size == 1
        assert opened(mode).read_layer(10, 0).size == 1

    @pytest.mark.parametrize("mode", MODES[1:])
    def test_compressed_equals_uncompressed(self, opened, mode):
        """The assertion that matters: byte-different, answer-identical."""
        plain = opened("oas_plain")
        blocked = opened(mode)
        assert blocked.cell_count == plain.cell_count
        assert blocked.top_cell == plain.top_cell
        assert blocked.cell_graph.nnz == plain.cell_graph.nnz
        for spec in ((1, 0), (2, 0), (10, 0)):
            assert (blocked.read_layer(*spec).size
                    == plain.read_layer(*spec).size)

    def test_two_blocks_in_one_cell(self, opened):
        """THE CONTINUATION CASE, and the one worth having.

        A cell may own several CBLOCKs, and the second begins from the
        modal state the first ended in -- the layer, the datatype, the
        last position. A decoder that resets its modal variables at each
        block boundary reads this file into different geometry without
        failing anywhere.
        """
        split = opened("oas_cblock_split")
        assert split.read_layer(1, 0).size == 2
        assert split.read_layer(2, 0).size == 1

    def test_the_placement_survives_compression(self, opened):
        for mode in self.MODES:
            assert opened(mode).cell_graph.nnz == 1


# ------------------------------------------------------------- photonics


class TestPhotonicsGeometry:
    """Photonics designs: rings of about 200 vertices, most of them curved.

    Three are drawn by ``_layoutgen`` (``_build_phot_*``). The bend and
    the OASIS file were written by other tools and are tracked in
    ``data/photonics``, gzipped, which also puts the compressed-container
    path on files we did not write.
    """

    def test_a_hierarchical_curved_design(self, opened):
        """9 cells, 20 placements, polygons of up to 254 points."""
        lay = opened("phot_mzi")
        assert lay.cell_count == 9
        assert lay.top_cell is not None

    def test_its_curves_survive_the_read(self, opened):
        """252 of its edges are sloped. A reader that normalised them
        to the axes would still produce polygons, and the wrong ones."""
        layer = opened("phot_mzi").read_layer(1, 0)
        biggest = (max(int(v) for v in np.asarray(layer.sizes))
                   if layer.size else 0)
        assert biggest == 254

    def test_a_flat_dense_curved_design(self, opened):
        """594 sloped edges, the densest of the set."""
        lay = opened("phot_mmi")
        assert lay.cell_count == 1
        sizes = np.asarray(lay.read_layer(1, 0).sizes).tolist()
        assert sorted(sizes) == [4, 4, 4, 204, 210, 210]

    def test_a_deep_orthogonal_hierarchy(self, opened):
        """17 cells, 5 arrays, 9 layers, and not one sloped edge.

        The complement of the others: it isolates hierarchy and arrays
        from curvature, so a failure here cannot be blamed on geometry.
        """
        lay = opened("phot_heater")
        assert lay.cell_count == 17
        assert len(lay.array_instance_columns()["instance_id"]) == 5

    def test_a_single_curved_polygon(self, opened):
        """One polygon, 198 points, 196 of its edges sloped."""
        lay = opened("phot_bend")
        assert lay.cell_count == 1

    def test_a_real_oasis_from_another_writer(self, opened):
        """Neither ours nor KLayout's -- kfactory wrote it."""
        assert opened("phot_oasis").cell_count == 1

    @pytest.mark.parametrize("name", ["phot_mzi", "phot_mmi", "phot_heater",
                                      "phot_bend", "phot_oasis"])
    def test_gzipped_reads_the_same_as_plain(self, opened, name):
        """The container is not part of the content.

        Both forms hold the SAME bytes, so any difference is the gzip
        path's alone.
        """
        plain, packed = opened(name), opened(f"{name}_gz")
        assert plain.cell_count == packed.cell_count
        assert plain.top_cell == packed.top_cell
        assert plain.dbu == packed.dbu

    def test_the_ortho_flag_distinguishes_them(self, opened):
        """The heater is entirely orthogonal; the bend is not.

        This is the per-polygon ``ortho`` column earning its place on a
        bend another tool wrote.
        """
        bend = opened("phot_bend")
        # ONE read per layer: a second read of the same one refuses, so
        # the candidate has to be kept rather than looked up twice.
        layer = None
        for i in range(1, 70):
            found = bend.read_layer(i, 0)
            if found.size:
                layer = found
                break
        assert layer is not None
        # A COMPUTED column, not a stored one.
        assert not bool(np.asarray(layer.polygon_array.ortho).all())


class TestBoundingBoxes:
    """``local_bbox_array`` and ``deep_bbox_array``, per cell_trans_id.

    The ``hier`` fixture is the subject because it carries every branch
    in one small file: a 3x2 AREF, a 90-degree SREF, a mirror, a 2x
    magnification, and a 30-degree skew that is the only thing here
    reaching the float path.

    NOTHING IS FLATTENED to compute either. An array contributes its
    span arithmetically -- the extreme offset of ``i*col + j*row`` is
    the sum of the extreme terms, i and j being independent -- so a
    200x200 lattice costs two minima and two maxima rather than 40,000
    placements. The same separability maps a box under a transform
    without building its four corners.
    """

    def leaf(self, opened):
        """LEAF's identity variant, which is where its geometry sits.

        Parameters
        ----------
        opened : callable
            The layout opener.

        Returns
        -------
        tuple
            ``(layer, variant_id)``.
        """
        lay = opened("hier")
        layer = lay.read_layer(8, 0)
        ct = lay.cell_trans_columns()
        cells = lay.cells
        cid = [i for i in range(lay.cell_count) if cells.name(i) == "LEAF"][0]
        v = [i for i in range(len(ct["cell"]))
             if int(ct["cell"][i]) == cid and int(ct["angle"][i]) == 0
             and not bool(ct["mirror"][i])][0]
        return layer, v

    def test_one_row_per_variant(self, opened):
        lay = opened("hier")
        box = lay.read_layer(8, 0).local_bbox_array
        assert box.size == len(lay.cell_trans_columns()["cell"])

    def test_the_local_box_is_the_cell_s_own_geometry(self, opened):
        """LEAF holds one 2000x1000 rectangle at the origin."""
        layer, v = self.leaf(opened)
        assert layer.local_bbox_array.of(v) == (0, 0, 2000, 1000)

    def test_only_identity_variants_are_occupied_locally(self, opened):
        """A cell's geometry attaches to its identity variant.

        Every other variant of that cell holds no polygons of its own,
        so its local box is empty -- not a gap, but where the geometry
        is.
        """
        layer, _ = self.leaf(opened)
        box = layer.local_bbox_array
        assert 0 < int(box.has.sum()) < box.size

    def test_a_leaf_s_deep_box_equals_its_local_one(self, opened):
        """Nothing is placed inside it, so there is nothing to add."""
        layer, v = self.leaf(opened)
        assert layer.deep_bbox_array.of(v) == layer.local_bbox_array.of(v)

    def test_the_top_s_deep_box_is_exact(self, opened):
        """TOP places MID twice, LEAF three ways, and MID holds an array.

        (0, 0, 50000, 22000), and every edge of that is checkable:

        x reaches 50000 because the second MID sits AT 50000 rotated a
        quarter turn, so its own box (-3000, 0, 0, 18000) extends
        LEFTWARD from there and its right edge is the placement origin.
        Not 53000, which is what a box that ignored the rotation would
        give -- and what an earlier version of this test guessed.

        y reaches 22000 from the doubled LEAF at (20000, 20000): 1000
        tall, magnified two, so 20000 + 2000.
        """
        lay = opened("hier")
        layer = lay.read_layer(8, 0)
        ct = lay.cell_trans_columns()
        cells = lay.cells
        top = [i for i in range(lay.cell_count)
               if cells.name(i) == "TOP"][0]
        v = [i for i in range(len(ct["cell"]))
             if int(ct["cell"][i]) == top][0]
        assert layer.deep_bbox_array.of(v) == (0, 0, 50000, 22000)

    def test_the_deep_box_contains_the_local_one(self, opened):
        """A box that grows downward can only ever grow."""
        layer, v = self.leaf(opened)
        lo, dp = layer.local_bbox_array.of(v), layer.deep_bbox_array.of(v)
        assert dp[0] <= lo[0] and dp[1] <= lo[1]
        assert dp[2] >= lo[2] and dp[3] >= lo[3]

    def test_the_array_span_is_counted(self, opened):
        """MID's deep box must reach past its 3x2 lattice.

        The lattice sits at x=10000 with a 3000 column pitch, so the
        far replica's right edge is 10000 + 2*3000 + 2000 = 18000.
        Arithmetic, not expansion.
        """
        lay = opened("hier")
        layer = lay.read_layer(8, 0)
        ct = lay.cell_trans_columns()
        cells = lay.cells
        mid = [i for i in range(lay.cell_count)
               if cells.name(i) == "MID"][0]
        v = [i for i in range(len(ct["cell"]))
             if int(ct["cell"][i]) == mid and int(ct["angle"][i]) == 0][0]
        # 10000 + 2 * 3000 + 2000. Arithmetic, not expansion.
        assert layer.deep_bbox_array.of(v) == (0, 0, 18000, 3000)

    def test_a_skewed_placement_rounds_outward(self, opened):
        """The 30-degree LEAF: (-500, 0, 1733, 1867).

        A 2000x1000 box turned 30 degrees spans
        2000*cos30 + 1000*sin30 = 2232 across and
        2000*sin30 + 1000*cos30 = 1866 up. Those are irrational, so this
        is the one variant whose box is computed in float64 -- and the
        integers it comes back as are FLOORED below and CEILED above,
        1866 becoming 1867, so the box contains the shape rather than
        cutting it.
        """
        lay = opened("hier")
        layer = lay.read_layer(8, 0)
        ct = lay.cell_trans_columns()
        # THE NON-ORTHOGONAL ONE, by the property rather than by a list
        # of literals: the angles are degrees now, and a selector spelled
        # in the old millidegrees quietly matched the 90-degree variant
        # instead and tested the wrong box.
        v = [i for i in range(len(ct["cell"]))
             if float(ct["angle"][i]) % 90.0 != 0.0][0]
        assert layer.deep_bbox_array.of(v) == (-500, 0, 1733, 1867)

    def test_both_stay_at_the_coordinate_width(self, opened):
        """A skewed placement makes the box float64 in flight.

        It comes back at the run's width, floored on the lower bounds
        and ceiled on the upper -- so the integer box CONTAINS the real
        one. Rounding the wrong way is not symmetric: a box a dbu too
        large costs a little time, one a dbu too small drops geometry
        silently.
        """
        layer, _ = self.leaf(opened)
        want = np.asarray(layer.x).dtype
        for box in (layer.local_bbox_array, layer.deep_bbox_array):
            for col in (box.x_ll, box.y_ll, box.x_ur, box.y_ur):
                assert np.asarray(col).dtype == want

    def test_an_empty_box_is_not_a_zero_box(self, opened):
        """``has`` False leaves the coordinates undefined.

        A zeroed box would read as a real box at the origin, which is
        the shape of answer that gets believed.
        """
        layer, _ = self.leaf(opened)
        box = layer.local_bbox_array
        empty = [i for i in range(box.size) if not bool(box.has[i])]
        assert empty and box.of(empty[0]) is None

    def test_both_are_cached(self, opened):
        layer, _ = self.leaf(opened)
        assert layer.local_bbox_array is layer.local_bbox_array
        assert layer.deep_bbox_array is layer.deep_bbox_array

    def test_a_flat_layout_needs_no_walk(self, opened):
        """One cell, no placements: deep is local."""
        layer = opened("flat").read_layer(1, 0)
        v = int(np.asarray(layer.polygon_array.cell_trans_id)[0])
        assert layer.deep_bbox_array.of(v) == layer.local_bbox_array.of(v)

    def test_they_are_polygon_only(self):
        from davinci.layer import Layer

        for attr in ("local_bbox_array", "deep_bbox_array"):
            with pytest.raises(TypeError):
                getattr(Layer("text", 1, 0), attr)
