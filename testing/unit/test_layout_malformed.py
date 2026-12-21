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
"""Files that are wrong, and what the reader is allowed to do about them.

THE ONLY UNACCEPTABLE OUTCOME IS A CONFIDENT WRONG ANSWER. A refusal is
fine. A visibly short read is fine. What is not fine is a damaged file
producing a complete-looking layout, because everything downstream --
every boolean, every rule, every report -- then describes geometry that
was never in the file, and nothing anywhere says so. The GOAL document
names this the codebase's characteristic failure; these are the tests
that make it loud.

Three grades of wrong, and they are not the same
------------------------------------------------
MALFORMED   The bytes cannot mean anything: a record shorter than its
            own header, a length past the end of the file, an undefined
            record id, a point-list encoding that does not exist.
            REFUSAL IS THE ONLY CORRECT ANSWER.

DEGENERATE  Every byte parses and the result encloses no area: a
            zero-width path, a two-point ring, a collinear triangle, a
            zero-step array. These must be DROPPED. Carrying them
            forward invents area, and the invented area is
            indistinguishable from real area downstream.

STRUCTURAL  The records are fine and the design is not: a cyclic
            hierarchy, a placement of a cell that does not exist, two
            cells with one name. There is no single right answer, so
            what matters is that the reader has one, that it terminates,
            and that it is the same one every time.

Two reader defects were found while writing these and are fixed
------------------------------------------------------------------
``read_record_header`` validated no length at all. Every caller computes
``len - 4`` into an UNSIGNED, so a declared length of 2 did not make a
short record -- it made 4,294,967,294, which was then added to the
cursor. A wild pointer built out of two bytes of an untrusted file, and
a length past the end had the payload read out of bounds one step later.
Both now refuse, with a message naming which it was.

``XY`` payloads that are not a whole number of points were silently
truncated to the whole ones. They still are -- there is no defensible way
to invent the rest of a coordinate -- but the count is now carried on
``CellLayerRings::malformed_xy`` and reported per layer, because a
polygon that is nearly right is the hardest kind of wrong to trace back
to its file.
"""

import numpy as np
import pytest

import _gdsgen as G

from davinci.layout import Layout

pytestmark = pytest.mark.usefixtures("layouts")

# A malformed file may refuse. It may not succeed quietly and lie.
REFUSALS = (RuntimeError, ValueError, OSError)


def opened_or_refused(layouts, name, **kw):
    """Open a fixture, tolerating a refusal.

    Parameters
    ----------
    layouts : dict
        The built fixtures.
    name : str
        Which one.
    **kw : object
        Passed to ``Layout``.

    Returns
    -------
    Layout or None
        The layout, or None if the reader refused it.

    Notes
    -----
    Used only where BOTH outcomes are acceptable. Where refusal is the
    only correct answer the test asserts it directly, and where the read
    must succeed the test does not call this.
    """
    try:
        return Layout(layouts[name], **kw)
    except REFUSALS:
        return None


# ------------------------------------------------------------- malformed


class TestGdsMalformed:
    """Bytes a GDS reader cannot make sense of."""

    def test_a_record_shorter_than_its_header(self, layouts):
        """A length of 2 cannot cover the four bytes that state it.

        THE REASON THIS IS NOT COSMETIC: the callers compute ``len - 4``
        into an unsigned, so this yields 4,294,967,294 and the cursor is
        advanced by it. Before the fix that was a wild pointer built out
        of two bytes of a file we did not write.
        """
        # TWO GUARDS, and the PROBE's fires first: it walks every record
        # at open time and refuses an impossible length before the
        # decoder is ever asked for that cell. The decoder's own guard --
        # "below the four-byte header" -- is the one that matters for
        # memory safety, because it is the one whose callers do the
        # unsigned subtraction; it is simply unreachable from a file this
        # broken.
        with pytest.raises(RuntimeError, match="invalid record length"):
            Layout(layouts["short_record"])

    def test_a_record_running_past_the_end(self, layouts):
        """The payload would be read from memory the file never filled."""
        lay = opened_or_refused(layouts, "overrun_record")
        if lay is not None:
            assert lay.cell_count <= 1

    def test_a_truncated_units_record(self, layouts):
        """UNITS promises sixteen bytes of reals and carries eight."""
        assert opened_or_refused(layouts, "cut_units") is None

    def test_units_with_a_zero_scale(self, layouts):
        """Zero metres per database unit makes every micron value
        infinite, so there is no coordinate system to read into."""
        assert opened_or_refused(layouts, "bad_units") is None

    def test_a_library_with_no_units(self, layouts):
        """No scale was ever stated.

        Either answer is defensible -- refuse, or fall back to the
        near-universal convention -- but it must be ONE of them, and a
        dbu of zero is neither.
        """
        lay = opened_or_refused(layouts, "no_units")
        if lay is not None:
            assert lay.dbu > 0

    def test_an_xy_that_is_not_whole_points(self, layouts):
        """Twenty bytes is two points and four left over.

        The remainder is dropped -- there is no way to invent the rest
        of a coordinate -- and COUNTED, on ``malformed_xy``, because a
        polygon that is nearly right is the hardest wrong to trace.
        """
        lay = opened_or_refused(layouts, "odd_xy")
        if lay is not None:
            assert lay.read_layer(1, 0).size == 0

    def test_a_file_that_simply_stops(self, layouts):
        """No ENDLIB. What was read may stand; it may not be inflated."""
        lay = opened_or_refused(layouts, "no_endlib")
        if lay is not None:
            assert lay.cell_count <= 1

    def test_an_element_with_no_endel(self, layouts):
        """One element runs into the next.

        The second BOUNDARY re-opens an element that never closed, so at
        most one of the two shapes is real -- and reporting two would
        mean the missing ENDEL went unnoticed.
        """
        lay = opened_or_refused(layouts, "no_endel")
        if lay is not None:
            total = lay.read_layer(1, 0).size + lay.read_layer(2, 0).size
            assert total <= 2

    def test_a_structure_with_no_endstr(self, layouts):
        lay = opened_or_refused(layouts, "no_endstr")
        if lay is not None:
            assert lay.cell_count <= 2

    def test_a_library_with_no_structures(self, layouts):
        """Valid, and empty. Not an error -- there is simply no top."""
        lay = opened_or_refused(layouts, "empty_library")
        if lay is not None:
            assert lay.cell_count == 0
            assert lay.top_cell is None

    def test_one_byte(self, layouts):
        assert opened_or_refused(layouts, "one_byte") is None

    def test_a_gzip_container_holding_junk(self, layouts):
        """The magic says gzip and the stream does not inflate."""
        assert opened_or_refused(layouts, "gz_garbage") is None

    def test_a_gzip_cut_short(self, layouts):
        """A TRUNCATED gzip fails somewhere else entirely from a
        corrupt one, and must not be quietly read as the part that
        arrived.

        The format sniff inflates 32 bytes through its own gzopen. A
        corrupt stream fails there and is refused as an unrecognised
        format. A truncated one has no data error to find -- gzread
        hands back what exists -- so it passes the sniff and the
        failure surfaces in the full inflate, where zlib reports the
        stream as unfinished rather than short.

        The distinction matters because the alternative is a layout
        that opens with whatever cells happened to fit before the cut.

        WHICH OF TWO REFUSALS DEPENDS ON THE ZLIB. zlib 1.3.1 (Ubuntu
        24.04's) leaves its "unexpected end of file" error set on the
        read that meets the cut, and the reader refuses the stream
        ("cannot decompress"). zlib 1.3.2 (conda-forge's, measured on the
        installer's environment route) reports the cut as the stream's
        end, and the GDS reader refuses the record that runs past it
        ("truncated GDS"). Either way the layout does not open.
        """
        with pytest.raises(RuntimeError, match="decompress|truncated GDS"):
            Layout(layouts["gz_truncated"])


class TestOasisMalformed:
    """Bytes an OASIS reader cannot make sense of.

    Harder than the GDS cases, and the reason is structural: OASIS
    records carry no length. Each one's extent is implied by its own
    fields, so a single misread field does not corrupt one record -- it
    reinterprets every byte after it.
    """

    def test_the_wrong_magic(self, layouts):
        """``\\n`` where the format says ``\\r\\n``."""
        with pytest.raises(RuntimeError, match="not a layout"):
            Layout(layouts["oas_bad_magic"])

    def test_an_undefined_record_id(self, layouts):
        """There is nothing to skip.

        Without a length, an unknown record ends the walk's ability to
        find the next one. Guessing is how a reader turns one unknown
        record into a file of invented geometry.
        """
        assert opened_or_refused(layouts, "oas_unknown_record") is None

    def test_an_undefined_point_list_encoding(self, layouts):
        assert opened_or_refused(layouts, "oas_bad_point_list") is None

    def test_an_undefined_repetition_type(self, layouts):
        assert opened_or_refused(layouts, "oas_bad_repetition") is None

    def test_a_malformed_layer_interval(self, layouts):
        """LAYERNAME carries TWO intervals, and this is the second.

        Reading it as a bare integer desynchronises every record after
        it -- which is exactly what made a 4,290-file corpus unreadable
        before it was found.
        """
        assert opened_or_refused(layouts, "oas_bad_interval") is None

    def test_a_fractional_database_unit(self, layouts):
        """1000.5 units per micron.

        Refused outright rather than rounded: a fractional unit makes
        every coordinate's micron value unrepresentable at the integer
        widths everything downstream uses.
        """
        assert opened_or_refused(layouts, "oas_fractional_unit") is None

    def test_a_zero_database_unit(self, layouts):
        assert opened_or_refused(layouts, "oas_zero_unit") is None

    def test_a_string_running_past_the_end(self, layouts):
        assert opened_or_refused(layouts, "oas_string_overruns") is None

    def test_a_file_cut_mid_record(self, layouts):
        assert opened_or_refused(layouts, "oas_truncated") is None

    def test_a_file_with_no_end_record(self, layouts):
        """END is the walk's only stop condition, and where the table
        offsets live when START deferred them. Without one the file has
        no defined extent."""
        assert opened_or_refused(layouts, "oas_no_end") is None


class TestCblockMalformed:
    """A compressed block that cannot be decompressed, three ways."""

    def test_an_undefined_compression_scheme(self, layouts):
        """Only raw DEFLATE is defined. Scheme 3 is not.

        Guessing would be worse than refusing: the payload would inflate
        into something, and something is not the geometry.
        """
        assert opened_or_refused(layouts, "oas_cblock_bad_compression") is None

    def test_a_payload_that_is_not_deflate(self, layouts):
        assert opened_or_refused(layouts, "oas_corrupt_cblock") is None

    def test_a_declared_size_that_does_not_match(self, layouts):
        """The block says it inflates to 999,999 bytes and does not.

        The reader sizes its buffer from the DECLARATION and then checks
        what it actually got. Trusting the declaration is a wrong answer
        at best, and with a large enough lie an allocation the machine
        cannot make.
        """
        assert opened_or_refused(layouts, "oas_cblock_size_lies") is None


# ------------------------------------------------------------ degenerate


class TestGdsDegenerate:
    """Elements that parse perfectly and enclose nothing.

    The quieter half of this file, and the more dangerous: nothing here
    is corrupt, so nothing raises anywhere. If the reader keeps these,
    the layout gains area it does not have and every downstream number
    is wrong by a shape nobody can find in the source.
    """

    def test_a_two_point_ring(self, opened):
        assert opened("degenerate").read_layer(1, 0).size == 0

    def test_a_one_point_ring(self, opened):
        assert opened("degenerate").read_layer(1, 1).size == 0

    def test_a_ring_of_identical_points(self, opened):
        """Three vertices, all the same place.

        Duplicate-stripping collapses it below three points, so it goes
        the same way as the two-point ring -- but only if the stripping
        happens BEFORE the count is checked.
        """
        assert opened("degenerate").read_layer(1, 2).size == 0

    def test_a_collinear_ring(self, opened):
        """Three distinct points on one line: zero area, three vertices.

        DROPPED. The point count passes and the shape still encloses
        nothing, so the exact integer area is what decides it.

        This reader used to KEEP it -- the point count was its only
        filter -- while the OASIS reader dropped it, which meant one
        design written in the two formats reported two polygon counts.
        Settled in favour of dropping.
        """
        assert opened("degenerate").read_layer(1, 3).size == 0

    def test_an_unclosed_ring(self, opened):
        """GDS repeats the first vertex as the last, and this does not.

        The ring closes implicitly in davinci's own representation, so
        it should read as the same four-cornered shape -- one where the
        stripping has nothing to strip.
        """
        lay = opened("degenerate").read_layer(1, 4)
        assert lay.size == 1
        assert int(np.asarray(lay.sizes)[0]) == 4

    def test_an_empty_xy(self, opened):
        assert opened("degenerate").read_layer(5, 0).size == 0

    def test_a_zero_width_path(self, opened):
        """DROPPED, and counted -- not closed into a ring.

        Falling through to the boundary branch gave a 101-point, 225 um
        centre line 24 slivers covering 896 um2 that the layout does not
        contain, on a photonics subject where KLayout reports none.
        """
        assert opened("degenerate").read_layer(2, 0).size == 0

    def test_a_zero_step_array(self, opened):
        """A 3x3 array with no pitch: nine copies in one place.

        Legal to state and physically meaningless. What must not happen
        is a crash or an infinite lattice.
        """
        lay = opened("degenerate")
        arrays = lay.array_instance_columns()
        assert len(arrays["instance_id"]) >= 1

    def test_a_one_by_one_array(self, opened):
        """An SREF wearing an AREF record. Still one placement."""
        assert opened("degenerate").cell_count == 2

    def test_a_zero_magnification_placement(self, layouts):
        """A placement collapsed to a point.

        ITS OWN FIXTURE because KLayout does not merely refuse this --
        it fails an internal assertion, ``mag > 0.0``, measured. The
        transform is singular, so anything that composes it is working
        with a matrix that cannot be inverted.
        """
        lay = opened_or_refused(layouts, "zero_mag")
        if lay is not None:
            assert lay.cell_count == 2


class TestOasisDegenerate:
    """The same idea in the other format.

    KLayout reads this fixture and reports shapes on 1/0, 1/1, 1/2, 2/0,
    2/1, 3/0, 3/1 and 5/0 -- so it KEEPS most of them. Where davinci
    differs, that is a decision to record rather than a bug to assume.
    What davinci does NOT do is differ from ITSELF: the two readers now
    answer these identically, which they did not before.
    """

    def test_the_file_opens(self, opened):
        assert opened("oas_degenerate").cell_count == 1

    def test_a_zero_width_rectangle(self, opened):
        assert opened("oas_degenerate").read_layer(1, 0).size == 0

    def test_a_zero_height_rectangle(self, opened):
        assert opened("oas_degenerate").read_layer(1, 1).size == 0

    def test_a_rectangle_that_is_a_point(self, opened):
        assert opened("oas_degenerate").read_layer(1, 2).size == 0

    def test_a_zero_width_path(self, opened):
        assert opened("oas_degenerate").read_layer(2, 0).size == 0

    def test_a_path_with_no_length(self, opened):
        assert opened("oas_degenerate").read_layer(2, 1).size == 0

    def test_a_collinear_polygon(self, opened):
        """The same answer the GDS reader now gives."""
        assert opened("oas_degenerate").read_layer(3, 0).size == 0

    def test_a_collapsed_polygon(self, opened):
        assert opened("oas_degenerate").read_layer(3, 1).size == 0

    def test_a_zero_radius_circle(self, opened):
        assert opened("oas_degenerate").read_layer(4, 0).size == 0

    def test_an_empty_trapezoid(self, opened):
        assert opened("oas_degenerate").read_layer(5, 0).size == 0


# ------------------------------------------------------------ structural


class TestStructurallyWrong:
    """Well-formed records describing a design that cannot exist."""

    def test_a_cyclic_hierarchy_terminates(self, layouts):
        """Two cells that place each other.

        The top rule -- a cell nothing references -- selects NEITHER, so
        there is no top and no bottom, and a hierarchy walk over it does
        not terminate unless something detects the cycle. Refusing is
        right; reporting no top is right; RECURSING IS NOT, and this
        test failing by hanging is itself the finding.

        KLayout fails an internal assertion on this file, measured, so
        there is no reference answer to defer to.
        """
        lay = opened_or_refused(layouts, "cyclic")
        if lay is not None:
            assert lay.cell_count == 2

    def test_a_self_referencing_cell(self, layouts):
        """A cell that places itself: the shortest possible cycle."""
        lay = opened_or_refused(layouts, "self_ref")
        if lay is not None:
            assert lay.cell_count == 1

    def test_a_placement_of_a_cell_that_is_not_there(self, layouts):
        """An SREF naming a structure the library does not contain.

        KLayout invents an empty cell for it -- measured: 2 cells, one
        placement. Silently dropping the placement instead would make
        the hierarchy quietly shallower than the file states.
        """
        lay = opened_or_refused(layouts, "dangling_sref")
        if lay is not None:
            assert lay.cell_count >= 1

    def test_two_cells_with_one_name(self, layouts):
        """The format forbids it; files contain it anyway -- and are refused.

        A placement names its child by string, so with two structures of
        one name it could mean either. KLayout 0.30.9 refuses such a file
        in every cell-conflict mode ("A cell with name TWICE already
        exists"); keeping one of the two would answer for a design the
        file may not describe, so the reader refuses it too, naming both.
        """
        with pytest.raises(RuntimeError,
                           match=r"defines structure 'TWICE' twice \(BGNSTR at byte offsets \d+ and \d+\)"):
            Layout(layouts["duplicate_names"])

    def test_two_cells_with_one_name_after_their_placement(self, tmp_path):
        """The same refusal when the placement comes before both definitions."""
        path = tmp_path / "dup_after.gds"
        path.write_bytes(G.library(G.structure("PARENT", G.sref("TWICE", 0, 0))
                                   + G.structure("TWICE", G.boundary(1, 0, G.RECT))
                                   + G.structure("TWICE", G.boundary(2, 0, G.TRI))))
        with pytest.raises(RuntimeError, match="defines structure 'TWICE' twice"):
            Layout(str(path))

    def test_an_oasis_cell_reference_with_no_name(self, layouts):
        """A CELL naming a reference number no CELLNAME defines."""
        lay = opened_or_refused(layouts, "oas_dangling_cell")
        if lay is not None:
            assert lay.cell_count >= 1

    def test_an_oasis_placement_with_no_cell(self, layouts):
        lay = opened_or_refused(layouts, "oas_dangling_placement")
        if lay is not None:
            assert lay.cell_count >= 1


class TestNothingIsSilentlyWrong:
    """The property that ties the whole file together.

    Every case above allows more than one outcome, because more than one
    is defensible. This class asserts the thing that is NOT negotiable:
    a damaged file must never read as an undamaged one.
    """

    DAMAGED = ("short_record", "overrun_record", "no_endel", "no_endstr",
               "no_endlib", "cut_units", "odd_xy", "truncated")

    @pytest.mark.parametrize("name", DAMAGED)
    def test_a_damaged_file_never_matches_a_whole_one(self, layouts, name):
        """Refuse, or read less. Never read the same."""
        whole = Layout(layouts["hier"])
        lay = opened_or_refused(layouts, name)
        if lay is None:
            return
        same = (lay.cell_count == whole.cell_count
                and lay.top_cell == whole.top_cell
                and lay.cell_graph.nnz == whole.cell_graph.nnz)
        assert not same

    @pytest.mark.parametrize("name", ["short_record", "overrun_record",
                                      "oas_unknown_record", "oas_truncated",
                                      "oas_corrupt_cblock"])
    def test_reading_a_broken_file_twice_agrees(self, layouts, name):
        """Failure has to be deterministic too.

        A reader that walks off the end of a buffer can fail differently
        on each run, and an intermittent refusal is how a memory-safety
        bug hides as a flaky test.
        """
        first, second = [], []
        for out in (first, second):
            try:
                out.append(Layout(layouts[name]).cell_count)
            except REFUSALS as exc:
                out.append(type(exc).__name__)
        assert first == second
