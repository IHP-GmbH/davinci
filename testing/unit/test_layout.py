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
"""``Layout``: opening a file, and everything the open settles.

An open is not a small operation here. It probes the file, decides the
format from its MAGIC rather than its name, reads the units, derives the
coordinate width from the widest coordinate present, collects every
placement record, uniquifies the (cell, transform) pairs, and only then
does the python layer add the cell graph, the hierarchy depth and the
settled top cell. Each of those is a branch that can be wrong on its own.

What is covered, and why each fixture exists
--------------------------------------------
FORMAT   GDS, OASIS, both gzipped, both misnamed, no extension, empty,
         truncated, garbage, absent. The reader sniffs the first bytes
         because a corpus here contains GDS files named ``.oas``; the
         name is a hint and the magic is the fact, and both halves of
         that sentence need a test.

RECORDS  Every element branch the GDS decoder has: BOUNDARY, BOX with a
         BOXTYPE, PATH at four path types, a ZERO-WIDTH path (dropped,
         not closed into a ring), the 0x5A vendor record, a degenerate
         two-point ring, a ring carrying properties, TEXT, SREF, AREF.

UNITS    A library whose user unit is a MILLIMETRE, where taking the
         first UNITS field instead of the metres field makes every
         coordinate a thousand times too small.

WIDTH    A file whose coordinates force int64, so the wide leg of every
         column accessor is exercised rather than assumed.

TOP      One top, several tops (which must REFUSE), an explicit choice,
         and a name that is not there.

No layout is committed; every fixture is built into the run's temporary
directory by ``_layoutgen``.
"""

import os

import numpy as np
import pytest

from davinci.layout import Layout, design_is_flat

pytestmark = pytest.mark.usefixtures("layouts")


# ------------------------------------------------------ format detection


class TestFormatDetection:
    """The magic decides, not the name."""

    def test_plain_gds(self, layouts):
        assert Layout(layouts["hier"]).cell_count == 3

    def test_gzipped_gds(self, layouts):
        """Both formats ship gzipped; the container says nothing."""
        assert Layout(layouts["gds_gz"]).cell_count == 3

    def test_gds_named_oas(self, layouts):
        """A real case: eight tapeout submissions here are shaped so.

        Dispatching on the extension refuses a file every other tool
        reads, so the name is a hint and the first bytes are the fact.
        """
        assert Layout(layouts["gds_named_oas"]).cell_count == 3

    def test_gds_named_sf(self, layouts):
        assert Layout(layouts["gds_named_sf"]).cell_count == 3

    def test_no_extension_at_all(self, layouts):
        """Nothing to claim, so nothing to contradict."""
        assert Layout(layouts["no_extension"]).cell_count == 3

    def test_the_same_file_by_three_names(self, layouts):
        """The answer cannot depend on what the file is called."""
        counts = {Layout(layouts[k]).cell_count
                  for k in ("hier", "gds_named_oas", "no_extension")}
        assert counts == {3}


class TestBadInput:
    """A file that is not a layout, and one that is not there."""

    def test_missing_file(self, layouts):
        """"Cannot open" is not "unrecognised format".

        Saying the wrong one sends the reader looking for the wrong
        problem -- a mistyped directory once reported itself as an
        unrecognised layout.
        """
        with pytest.raises(RuntimeError, match="cannot open layout"):
            Layout(os.path.join(os.path.dirname(layouts["hier"]), "nope.gds"))

    def test_a_directory(self, layouts):
        with pytest.raises(RuntimeError, match="cannot open layout"):
            Layout(os.path.dirname(layouts["hier"]))

    def test_empty_file(self, layouts):
        with pytest.raises(RuntimeError, match="not a layout"):
            Layout(layouts["empty"])

    def test_garbage(self, layouts):
        with pytest.raises(RuntimeError, match="not a layout"):
            Layout(layouts["garbage"])

    def test_garbage_named_gds_says_what_the_name_claimed(self, layouts):
        """The message names both halves of the disagreement."""
        with pytest.raises(RuntimeError, match="name claims GDS"):
            Layout(layouts["garbage"])

    def test_garbage_with_no_claim_omits_the_clause(self, layouts):
        with pytest.raises(RuntimeError) as caught:
            Layout(layouts["garbage_unnamed"])
        assert "name claims" not in str(caught.value)

    def test_gzip_wrapping_nothing(self, layouts):
        """A gzip container the reader cannot see inside of."""
        with pytest.raises(RuntimeError, match="not a layout"):
            Layout(layouts["gz_empty"])

    def test_truncated_does_not_invent_geometry(self, layouts):
        """Half a file must not read as a whole one.

        It may raise or it may report what it managed to read; what it
        may NOT do is return the same answer as the intact file, which
        would mean the truncation went unnoticed.
        """
        try:
            cut = Layout(layouts["truncated"])
        except (RuntimeError, ValueError):
            return
        assert cut.cell_count < Layout(layouts["hier"]).cell_count

    def test_header_only(self, layouts):
        """Valid magic, no content. Detection passes, the read finds
        nothing, and that is not an error."""
        try:
            lay = Layout(layouts["header_only"])
        except (RuntimeError, ValueError):
            return
        assert lay.cell_count == 0
        assert lay.top_cell is None


# ---------------------------------------------------------------- units


class TestUnits:
    """``dbu`` is database units per micron, from the METRES field."""

    def test_the_usual_convention(self, opened):
        assert opened("hier").dbu == 1000

    def test_is_a_positive_int(self, opened):
        """R1: a float dbu puts a float upstream of every coordinate."""
        dbu = opened("hier").dbu
        assert isinstance(dbu, int) and dbu > 0

    def test_a_millimetre_user_unit(self, opened):
        """1e-6 user units against 1e-9 metres.

        Taking ``1 / user_per_db`` gives 1,000,000 and every coordinate
        comes out a thousand times too small. The metres field gives
        the right answer, and a photonics subject in the corpus is
        shaped exactly like this.
        """
        assert opened("mm").dbu == 1000


class TestCoordWidth:
    """One width for the whole run, derived from the widest coordinate."""

    def test_narrow_by_default(self, opened):
        assert opened("hier").coord_width == "int32"

    def test_a_gds_OPENS_int32_always(self, opened):
        """The format decides the width at open, computed from nothing.

        A GDS coordinate IS an int32 -- the record holds four bytes --
        so the open assigns int32 and does not measure to find out.
        """
        assert opened("wide").coord_width == "int32"

    def test_but_a_wide_coordinate_PROMOTES_the_run(self, opened):
        """And the limit is 2^29, not int32's maximum.

        The narrow bound is 536,870,912 -- deliberately far below
        2,147,483,647 -- because a coordinate has to survive being
        multiplied and summed downstream while staying in int32. So
        this fixture's 2,000,000,000 fits an int32 record and does NOT
        fit the run, and reading it widens EVERY table together.

        The promotion happens during the READ, not the open: the open
        never looks at a geometry payload.
        """
        lay = opened("wide")
        assert lay.coord_width == "int32"
        layer = lay.read_layer(11, 0)
        assert lay.coord_width == "int64"
        assert np.asarray(layer.x).dtype == np.int64

    def test_max_abs_coord_is_measured_at_open(self, opened):
        assert opened("wide").max_abs_coord == 2_000_000_000

    def test_the_columns_follow_the_width(self, opened):
        layer = opened("hier").read_layer(10, 0)
        assert np.asarray(layer.x).dtype == np.int32
        assert layer.coord_dtype == np.dtype(np.int32)

    def test_a_narrow_file_stays_narrow(self, opened):
        """Nothing promotes the width defensively -- R9 calls that a
        defect rather than a safety margin."""
        assert np.asarray(
            opened("hier").read_layer(8, 0).x).dtype == np.int32


# ------------------------------------------------------------- top cell


class TestTopCell:
    """Which cell rules the run, settled before anything depends on it."""

    def test_the_single_top(self, opened):
        assert opened("hier").top_cell == "TOP"

    def test_top_cells_lists_them(self, opened):
        assert opened("hier").top_cells == ["TOP"]

    def test_several_tops_refuse(self, layouts):
        """It REFUSES rather than picking one.

        The top decides every downstream answer, so a silent choice
        produces a complete, plausible, WRONG report -- the worst
        failure this engine can have.
        """
        with pytest.raises(RuntimeError, match="top cells"):
            Layout(layouts["two_top"])

    def test_the_refusal_names_them_and_the_fix(self, layouts):
        with pytest.raises(RuntimeError) as caught:
            Layout(layouts["two_top"])
        text = str(caught.value)
        assert "ALPHA" in text and "BETA" in text
        assert 'top_cell="NAME"' in text

    def test_an_explicit_choice_resolves_it(self, layouts):
        assert Layout(layouts["two_top"], top_cell="BETA").top_cell == "BETA"

    def test_either_choice_is_allowed(self, layouts):
        assert Layout(layouts["two_top"], top_cell="ALPHA").top_cell == "ALPHA"

    def test_an_explicit_choice_on_a_single_top_file(self, layouts):
        assert Layout(layouts["hier"], top_cell="MID").top_cell == "MID"

    def test_an_unknown_name_refuses(self, layouts):
        with pytest.raises(ValueError, match="is not a cell of this layout"):
            Layout(layouts["hier"], top_cell="NOSUCHCELL")

    def test_a_top_is_a_cell_nothing_references(self, opened):
        """Derived from the variant edges, so GDS and OASIS share the
        rule rather than each having the format's own notion."""
        lay = opened("hier")
        assert lay.top_cell not in ("LEAF", "MID")


# ---------------------------------------------------------------- cells


class TestCells:
    """The design's cell table, separate from any layer's arrays."""

    def test_count(self, opened):
        assert opened("hier").cell_count == 3

    def test_names(self, opened):
        cells = opened("hier").cells
        names = {cells.name(i) for i in range(opened("hier").cell_count)}
        assert names == {"LEAF", "MID", "TOP"}

    def test_an_empty_cell_is_still_a_cell(self, opened):
        assert opened("empty_cell").cell_count == 2

    def test_local_counts_are_local(self, opened):
        """LEAF's one rectangle is LEAF's, not repeated per placement.

        Local means "in this cell's own coordinate frame". A count that
        included placements would be a flat count wearing a
        hierarchical name.
        """
        lay = opened("hier")
        cells = lay.cells
        idx = [i for i in range(lay.cell_count) if cells.name(i) == "LEAF"][0]
        assert int(cells.local_polygons[idx]) == 1

    def test_totals_sum_the_local_geometry(self, opened):
        polygons, edges = opened("hier").totals()
        assert polygons > 0 and edges >= 3 * polygons

    def test_len_is_the_cell_count(self, opened):
        lay = opened("hier")
        assert len(lay.cells) == lay.cell_count == lay.cells.size

    def test_names_lists_every_cell(self, opened):
        assert sorted(opened("hier").cells.names) == ["LEAF", "MID", "TOP"]

    def test_local_vertices_are_local_too(self, opened):
        """LEAF's rectangle, however often it is placed.

        FIVE, not four: the probe counts vertices AS WRITTEN, and a GDS
        BOUNDARY repeats its first point as its last. The reader strips
        that when it decodes; the probe cannot know to without decoding,
        which is the whole reason opening is cheap. So this is a
        structural size, not a promise about the tables -- and the
        difference is exactly one per ring.

        The word that matters is LOCAL: a count that grew with
        placements would be a flat count wearing a hierarchical name.
        """
        lay = opened("hier")
        cells = lay.cells
        idx = [i for i in range(lay.cell_count) if cells.name(i) == "LEAF"][0]
        assert int(cells.local_vertices[idx]) == 5
        assert int(lay.read_layer(8, 0).sizes[0]) == 4

    def test_with_geometry_is_live_not_historical(self, opened):
        """It reports what the engine HOLDS, not what it once decoded.

        Zero before the read, non-zero after, and zero again once the
        layer is released -- which is what makes it usable as a check
        that a release actually released.
        """
        lay = opened("hier")
        assert lay.cells.with_geometry(8, 0) == 0
        lay.read_layer(8, 0)
        assert lay.cells.with_geometry(8, 0) > 0
        lay._forget(8, 0, "polygon")
        assert lay.cells.with_geometry(8, 0) == 0

    def test_with_labels_is_live_on_the_same_basis(self, opened):
        lay = opened("labels")
        assert lay.cells.with_labels(63, 0) == 0
        lay.read_labels(63, 0)
        assert lay.cells.with_labels(63, 0) == 1

    def test_geometry_and_labels_are_counted_apart(self, opened):
        """63/0 as geometry and 63/0 as labels are two layers."""
        lay = opened("labels")
        lay.read_labels(63, 0)
        assert lay.cells.with_geometry(63, 0) == 0
        assert lay.cells.with_labels(63, 0) == 1

    def test_a_name_out_of_range(self, opened):
        with pytest.raises((IndexError, ValueError)):
            opened("hier").cells.name(999)

    def test_repr_names_the_count(self, opened):
        assert "3" in repr(opened("hier").cells)


# ----------------------------------------------------------- the graphs


class TestCellGraph:
    """A CSR over cells: rows are the CHILD, columns the parent."""

    def test_is_square_over_cells(self, opened):
        lay = opened("hier")
        assert lay.cell_graph.shape == (lay.cell_count, lay.cell_count)

    def test_has_the_edges(self, opened):
        assert opened("hier").cell_graph.nnz > 0

    def test_direction_is_child_to_parent(self, opened):
        """LEAF is referenced BY MID, so the entry is (LEAF, MID)."""
        lay = opened("hier")
        cells = lay.cells
        idx = {cells.name(i): i for i in range(lay.cell_count)}
        graph = lay.cell_graph.toarray()
        assert graph[idx["LEAF"], idx["MID"]] > 0
        assert graph[idx["MID"], idx["LEAF"]] == 0

    def test_the_top_references_nothing_upward(self, opened):
        lay = opened("hier")
        cells = lay.cells
        idx = {cells.name(i): i for i in range(lay.cell_count)}
        assert lay.cell_graph.toarray()[idx["TOP"]].sum() == 0

    def test_the_data_is_int64(self, opened):
        """csr_matrix SUMS duplicates, and several variant pairs can map
        to one cell pair. A uint8 count reaching a multiple of 256 would
        erase a real edge -- caught once on 45d6 and basilisk."""
        assert opened("hier").cell_graph.dtype == np.int64

    def test_a_flat_layout_has_no_edges(self, opened):
        assert opened("flat").cell_graph.nnz == 0


class TestHierDepth:
    """Shallowest BFS level of every cell, from the chosen top."""

    def test_one_entry_per_cell(self, opened):
        lay = opened("hier")
        assert lay.hier_depth.shape == (lay.cell_count,)

    def test_is_uint8(self, opened):
        assert opened("hier").hier_depth.dtype == np.uint8

    def test_the_top_is_zero(self, opened):
        lay = opened("hier")
        cells = lay.cells
        idx = {cells.name(i): i for i in range(lay.cell_count)}
        assert int(lay.hier_depth[idx["TOP"]]) == 0

    def test_depth_increases_downward(self, opened):
        """TOP -> MID -> LEAF, and LEAF is also placed directly by TOP.

        The depth is the SHALLOWEST level, so LEAF is 1 and not 2 --
        the shortcut placement wins.
        """
        lay = opened("hier")
        cells = lay.cells
        idx = {cells.name(i): i for i in range(lay.cell_count)}
        assert int(lay.hier_depth[idx["MID"]]) == 1
        assert int(lay.hier_depth[idx["LEAF"]]) == 1

    def test_a_flat_layout_is_all_zero(self, opened):
        assert int(opened("flat").hier_depth.sum()) == 0

    def test_follows_an_explicit_top(self, layouts):
        """Choosing MID as the top re-levels everything below it."""
        lay = Layout(layouts["hier"], top_cell="MID")
        cells = lay.cells
        idx = {cells.name(i): i for i in range(lay.cell_count)}
        assert int(lay.hier_depth[idx["MID"]]) == 0
        assert int(lay.hier_depth[idx["LEAF"]]) == 1


class TestIsFlat:
    """One cell and no instance reference, decided at read.

    The predicate is an AND and both halves have a fixture of their own:
    ``two_top`` is two cells that reference nothing, ``self_ref`` is one
    cell that places itself. A test that only ever saw designs where the
    two conditions coincide would pass on either half alone.

    The KLayout-written designs are used where they are the clearest,
    but BOTH sides are also asserted on hand-written fixtures present in
    every checkout: ``paths``/``mm``/``wide``/``every_record`` are one
    structure apiece, and ``degenerate`` is two with AREFs between them.
    """

    @pytest.mark.parametrize("name", ["flat", "paths", "mm", "wide",
                                      "every_record"])
    def test_a_single_cell_design_is_flat(self, opened, name):
        assert opened(name).is_flat is True

    @pytest.mark.parametrize("name", ["hier", "nest", "sibs",
                                      "degenerate"])
    def test_a_design_with_placements_is_not_flat(self, opened, name):
        assert opened(name).is_flat is False

    def test_it_is_a_plain_bool(self, opened):
        """Not a numpy bool: a count is an index species, and what the
        predicate returns is python's own truth value."""
        assert type(opened("flat").is_flat) is bool

    def test_two_cells_referencing_nothing_are_not_flat(self, layouts):
        """The cell half of the AND, alone: no edge in the design.

        Refusing this one would mean the predicate was really only
        asking about instance references.
        """
        lay = Layout(layouts["two_top"], top_cell="ALPHA")
        assert lay.cell_count == 2 and lay.cell_graph.nnz == 0
        assert lay.is_flat is False

    def test_one_cell_that_places_itself_is_refused(self, layouts):
        """The reference half of the AND is UNREACHABLE, and this is why.

        A design with one cell and a real placement can only be a cell
        that places ITSELF, which makes it its own ancestor: the probe
        then finds no top-level structure and refuses the file. So the
        predicate is never asked the question, and the reason is a
        property of the reader rather than of the predicate.

        WRITTEN AS A SKIP UNTIL 2026-09-04. It opened the file in a
        `try` and skipped on the exception, so the suite recorded no
        answer either way -- and a reader that started ACCEPTING a
        self-referencing design, or refusing it with a different error,
        would have gone unnoticed in a summary that said "skipped".
        `dangling_sref` is the near miss: its placement names a
        structure that is not there, davinci drops it, and the design
        reads back as one cell with an EMPTY graph -- flat, correctly,
        and not this case.
        """
        with pytest.raises(RuntimeError, match="no top-level structure"):
            Layout(layouts["self_ref"])

    @pytest.mark.parametrize("name", ["flat", "paths", "hier",
                                      "degenerate"])
    def test_the_predicate_answers_on_the_core_object(self, opened, name):
        """It takes the CORE layout, not the wrapper.

        That is the whole reason it is a module function: a Layer holds
        the core object, so a predicate reachable only from the wrapper
        would be unreachable where the fast pass needs it.
        """
        lay = opened(name)
        assert design_is_flat(lay.core) is lay.is_flat

    @pytest.mark.parametrize("name", ["flat", "hier"])
    def test_the_predicate_answers_on_the_wrapper_too(self, opened, name):
        """Everything not defined on Layout forwards to the core, so the
        same call works on either object."""
        lay = opened(name)
        assert design_is_flat(lay) is lay.is_flat

    @pytest.mark.parametrize("name", ["flat", "paths", "mm", "wide",
                                      "every_record", "hier", "nest",
                                      "sibs", "degenerate"])
    def test_it_agrees_with_the_cell_graph(self, opened, name):
        """The same fact by an independent route.

        ``cell_graph`` maps the variant edges through the variant table
        into a CSR over cells; the predicate reads their count directly.
        Two derivations, one answer.
        """
        lay = opened(name)
        assert lay.is_flat == (lay.cell_count == 1
                               and lay.cell_graph.nnz == 0)

    def test_it_does_not_depend_on_the_chosen_top(self, layouts):
        """A top choice re-levels the hierarchy; it does not remove it."""
        assert Layout(layouts["hier"], top_cell="MID").is_flat is False


# ------------------------------------------------------- the placements


class TestInstances:
    """The as-is placement tables, one row per record in the file."""

    def test_single_placements_are_present(self, opened):
        """Six SREFs: five in TOP, one in MID. The AREF is not among
        them -- it has its own table."""
        cols = opened("hier").instance_columns()
        assert len(cols["instance_id"]) == 6

    def test_the_columns_are_equal_length(self, opened):
        cols = opened("hier").instance_columns()
        sizes = {len(v) for v in cols.values()}
        assert len(sizes) == 1

    def test_a_flat_layout_has_none(self, opened):
        assert len(opened("flat").instance_columns()["instance_id"]) == 0

    def test_arefs_stay_lattices(self, opened):
        """An AREF is ONE row, not ``cols * rows`` of them.

        A 200x200 array is 40,000 placements and one record; expanding
        it into a table at read time is how a reader runs out of memory
        on a file KLayout opens instantly.
        """
        arrays = opened("hier").array_instance_columns()
        assert len(arrays["instance_id"]) == 1

    def test_the_lattice_shape(self, opened):
        arrays = opened("hier").array_instance_columns()
        assert int(arrays["columns"][0]) == 3
        assert int(arrays["rows"][0]) == 2

    def test_the_lattice_steps_are_the_pitch(self, opened):
        """AREF XY gives the FULL span; the step is the span over the
        count, and reading it as the last placement puts every replica
        one pitch short."""
        arrays = opened("hier").array_instance_columns()
        assert int(arrays["col_step_x"][0]) == 3000
        assert int(arrays["row_step_y"][0]) == 2000


class TestVariants:
    """Uniquified (cell, transform) pairs, and the edges between them."""

    def test_cell_trans_columns_exist(self, opened):
        assert len(opened("hier").cell_trans_columns()["cell"]) > 0

    def test_one_variant_per_distinct_transform(self, opened):
        """LEAF is placed identity, reflected, magnified and rotated,
        so it cannot be one variant."""
        lay = opened("hier")
        ct = lay.cell_trans_columns()
        cells = lay.cells
        idx = {cells.name(i): i for i in range(lay.cell_count)}
        assert int((np.asarray(ct["cell"]) == idx["LEAF"]).sum()) > 1

    def test_variant_edges_are_deduplicated(self, opened):
        """Hundreds of entries, never the row tables -- basilisk is
        8.38 M rows and 595 edges."""
        edges = opened("hier").variant_edges()
        assert len(edges["ref_cell_trans_id"]) \
            == len(edges["parent_cell_trans_id"])

    def test_the_variant_matrix_covers_every_variant(self, opened):
        """``ortho``, ``q`` and ``m`` are per VARIANT, one row each."""
        lay = opened("hier")
        rows = len(lay.cell_trans_columns()["cell"])
        matrix = lay.variant_matrix
        assert all(len(matrix[k]) == rows for k in ("ortho", "q", "m"))

    def test_a_non_orthogonal_placement_is_marked(self, opened):
        """The 30-degree SREF.

        Orthogonal angles are ASSIGNED from (q, m) and never
        calculated; anything else goes through the transform's one
        authorised float. A layout with no such placement exercises
        only half the code.
        """
        matrix = opened("hier").variant_matrix
        assert int((~np.asarray(matrix["ortho"])).sum()) >= 1
        assert matrix["nvid"].size >= 1

    def test_the_float_columns_are_compact(self, opened):
        """One entry per NON-orthogonal row, aligned to ``nvid``.

        Not one per variant. The float columns exist only for the rows
        that need them, which is what keeps an ordinary layout from
        allocating them at all.
        """
        matrix = opened("hier").variant_matrix
        n = matrix["nvid"].size
        assert all(matrix[k].size == n for k in ("a", "b", "c", "d"))

    def test_an_orthogonal_layout_allocates_no_floats(self, opened):
        """The entire population of both PDK corpora is this case.

        Every quarter-turn placement is exact integer algebra, so a
        layout without a skewed one must produce EMPTY float columns --
        not zeros, none.
        """
        matrix = opened("flat").variant_matrix
        assert matrix["nvid"].size == 0
        assert all(matrix[k].size == 0 for k in ("a", "b", "c", "d"))

    def test_the_quarter_turn_is_recorded_exactly(self, opened):
        """The 90-degree SREF lands as ``q == 1``, with no float."""
        matrix = opened("hier").variant_matrix
        quarters = np.asarray(matrix["q"])[np.asarray(matrix["ortho"])]
        assert 1 in quarters.tolist()

    def test_the_reflection_is_recorded(self, opened):
        assert bool(np.asarray(opened("hier").variant_matrix["m"]).any())


# ------------------------------------------- the GDS element branches


class TestBoundaryDecode:
    """BOUNDARY: the plain case, and the two things done to it."""

    def test_both_rings_are_read(self, opened):
        assert opened("flat").read_layer(1, 0).size == 2

    def test_the_repeated_first_vertex_is_stripped(self, opened):
        """GDS repeats the first point as the last.

        Left in place it becomes a zero-length closing edge, and a
        rectangle reports five edges instead of four.
        """
        lay = opened("flat").read_layer(1, 0)
        assert sorted(np.asarray(lay.sizes).tolist()) == [3, 4]

    def test_the_coordinates_survive(self, opened):
        lay = opened("flat").read_layer(1, 0)
        found = {tuple(map(tuple, lay.vertices_of(i).tolist()))
                 for i in range(lay.size)}
        widths = {max(p[0] for p in ring) for ring in found}
        assert widths == {2000, 3000}

    def test_winding_is_normalised(self, opened):
        """Every ring comes back clockwise, whatever the file said.

        A reader that passed winding through would make every
        downstream area sign depend on how the file was written.
        """
        lay = opened("flat").read_layer(1, 0)
        for i in range(lay.size):
            pts = lay.vertices_of(i)
            twice = sum(pts[j][0] * pts[(j + 1) % len(pts)][1]
                        - pts[(j + 1) % len(pts)][0] * pts[j][1]
                        for j in range(len(pts)))
            assert twice <= 0

    def test_a_ring_with_properties_is_still_read(self, opened):
        """Properties are skipped, not parsed.

        A decoder that mis-skips a PROPATTR/PROPVALUE pair
        desynchronises every record after it, so the assertion that
        matters is that the ring around them survives intact.
        """
        lay = opened("every_record").read_layer(5, 0)
        assert lay.size == 1
        assert int(np.asarray(lay.sizes)[0]) == 3

    def test_a_degenerate_ring_is_dropped(self, opened):
        """Two points are not a polygon."""
        assert opened("degenerate").read_layer(1, 0).size == 0


class TestBoxDecode:
    """BOX carries BOXTYPE where BOUNDARY carries DATATYPE."""

    def test_found_on_its_boxtype(self, opened):
        """A reader that only handled DATATYPE would file every box on
        datatype 0, where nothing is looking for it."""
        assert opened("every_record").read_layer(2, 5).size == 1

    def test_not_on_datatype_zero(self, opened):
        assert opened("every_record").read_layer(2, 0).size == 0

    def test_it_is_a_four_sided_ring(self, opened):
        lay = opened("every_record").read_layer(2, 5)
        assert int(np.asarray(lay.sizes)[0]) == 4


class TestPathDecode:
    """PATH is stroked into polygons -- or dropped, when it has no width."""

    @pytest.mark.parametrize("datatype", [0, 1, 2, 4])
    def test_every_path_type_produces_geometry(self, opened, datatype):
        """Flush, round, half-width square, and custom extensions."""
        assert opened("paths").read_layer(1, datatype).size >= 1

    def test_a_stroked_path_has_area(self, opened):
        lay = opened("paths").read_layer(1, 0)
        pts = lay.vertices_of(0)
        assert len(pts) >= 3

    def test_extended_ends_differ_from_flush_ends(self, opened):
        """PATHTYPE is not decoration.

        A flush end stops at the centre line's last point; a square end
        runs half a width past it. Same centre line, different
        geometry -- and a reader that ignored PATHTYPE would return the
        same answer for both.
        """
        flush = opened("paths").read_layer(1, 0)
        square = opened("paths").read_layer(1, 2)
        assert _extent(flush) != _extent(square)

    def test_a_zero_width_path_is_dropped(self, opened):
        """NOT closed into a ring.

        Falling through to the boundary branch gave a 101-point,
        225 um centre line 24 slivers of area the layout does not have,
        on a photonics subject where KLayout reports none.
        """
        assert opened("paths").read_layer(2, 0).size == 0

    def test_a_negative_width_is_dropped_too(self, opened):
        """``std::abs`` is applied to WIDTH, so a negative width is a
        positive one -- but a path of no LENGTH still encloses nothing."""
        assert opened("paths").read_layer(2, 1).size >= 1
        assert opened("paths").read_layer(3, 0).size == 0

    @pytest.mark.parametrize("datatype", [0, 1])
    def test_a_turn_sharper_than_a_right_angle_is_cut(self, opened,
                                                      datatype):
        """Past 90 degrees the mitre point runs away from the corner, so
        the outer side is CUT SQUARE instead of mitred.

        That is a second construction, not a clamp, and it shows in the
        vertex count: the mitre contributes ONE point to the outer side
        and the cut contributes TWO. Six vertices for the right-angled
        path, seven for these.

        Datatypes 0 and 1 are mirror images -- the cut goes on the outer
        side, and which side that is comes from the sign of the turn.
        """
        acute = opened("paths").read_layer(4, datatype)
        right = opened("paths").read_layer(1, 0)
        assert np.asarray(right.sizes).tolist() == [6]
        assert np.asarray(acute.sizes).tolist() == [7]

    def test_a_hairpin_too_short_to_meet_loops_its_inner_side(self, opened):
        """The near-hairpin's inner sides would meet 11 um behind a 5 um
        path, so they do not meet at all: the inner side runs out to the
        first offset, through the centre-line vertex and out to the
        second. Cut outer side (two) plus that loop (three) plus two per
        end: nine, KLayout 0.30.9's count for this path
        (``test_layout_round_paths``, ``2/3``)."""
        hairpin = opened("paths").read_layer(4, 2)
        assert np.asarray(hairpin.sizes).tolist() == [9]

    def test_a_round_path_is_one_ring_with_round_ends(self, opened):
        """A round path is ONE ring, its bends those of a square path.

        Sixteen points per round end and the acute bend's three -- a cut
        outer side and a mitred inner one -- in a single ring: 35, the
        count KLayout 0.30.9 reads (``test_layout_round_paths``, ``1/1``).
        It was a rectangle per segment and a disc per vertex, which
        rounded the bend.
        """
        sizes = np.asarray(opened("paths").read_layer(4, 3).sizes).tolist()
        assert sizes == [35]

    def test_the_vendor_record_is_read_as_a_path(self, opened):
        """0x5A is not in the format's table. Real files carry it, and
        KLayout refuses them -- measured -- so this is davinci-only."""
        assert opened("exotic_records").read_layer(6, 0).size >= 1


def _extent(layer):
    """The bounding span of every vertex in a layer.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    tuple
        ``(min_x, max_x, min_y, max_y)``.
    """
    x = np.asarray(layer.x)
    y = np.asarray(layer.y)
    return int(x.min()), int(x.max()), int(y.min()), int(y.max())


class TestReadLayer:
    """Reading a layer, and reading one that is not there."""

    def test_a_read_returns_a_polygon_layer(self, opened):
        assert opened("hier").read_layer(10, 0).lay_type == "polygon"

    def test_the_layer_knows_its_numbers(self, opened):
        lay = opened("hier").read_layer(10, 0)
        assert (lay.layer, lay.datatype) == (10, 0)

    def test_the_layer_holds_its_layout(self, opened):
        lay = opened("hier")
        assert lay.read_layer(10, 0).layout is lay.core

    def test_a_layer_that_is_not_there_is_empty(self, opened):
        """Absent is not an error; it is a layer with nothing on it."""
        assert opened("hier").read_layer(199, 3).size == 0

    def test_the_datatype_is_part_of_the_key(self, opened):
        assert opened("paths").read_layer(1, 0).size >= 1
        assert opened("paths").read_layer(1, 9).size == 0

    def test_a_read_is_a_read(self, opened):
        """Decoding one layer populates THAT layer and nothing else."""
        lay = opened("hier")
        lay.read_layer(10, 0)
        assert lay._cells_with_geometry(10, 0) > 0
        assert lay._cells_with_geometry(9, 0) == 0

    def test_reading_twice_REFUSES(self, opened):
        """A second read is a mistake, not a cache hit.

        It used to return the tables it already had, which reads as a
        kindness and is not one: the caller believes they hold a fresh
        layer, the arrays are the SAME arrays, and forgetting through
        either handle invalidates both. Two handles onto one buffer is
        the shape of a use-after-free; the fix is to not hand out the
        second.
        """
        lay = opened("hier")
        lay.read_layer(10, 0)
        with pytest.raises(RuntimeError, match="already been read"):
            lay.read_layer(10, 0)

    def test_the_refusal_says_to_reuse_the_first_read(self, opened):
        lay = opened("hier")
        lay.read_layer(10, 0)
        with pytest.raises(RuntimeError, match="still valid.*reuse it"):
            lay.read_layer(10, 0)

    def test_releasing_makes_it_readable_again(self, opened):
        """THE RELEASE IS THE WAY BACK, and it is now the engine's.

        It destroys the layer's tables outright, so the next read builds
        them fresh -- and the second layer is a genuinely separate
        handle rather than an alias of the first.

        The public ``Layer.forget()`` does not release a read (the
        2026-08-26 ruling), so the C++ message tells the caller to reuse
        the first read rather than forget it. The capability is the
        layout's primitive, and this is it.
        """
        lay = opened("hier")
        n = lay.read_layer(10, 0).size
        lay._forget(10, 0, "polygon")
        again = lay.read_layer(10, 0)
        assert again.valid is True and again.size == n

    def test_a_different_layer_is_unaffected(self, opened):
        """The refusal is per layer, not per layout."""
        lay = opened("hier")
        lay.read_layer(10, 0)
        assert lay.read_layer(9, 0).size > 0

    def test_geometry_and_labels_do_not_collide(self, opened):
        """63/0 as geometry and 63/0 as labels are two layers.

        Reading one must not make the other look already-read -- they
        have two ids and two sets of tables.
        """
        lay = opened("labels")
        lay.read_layer(63, 0)
        assert lay.read_labels(63, 0).size == 2


class TestLabels:
    """TEXT records, read as their own layer."""

    def test_labels_are_read(self, opened):
        assert opened("labels").read_labels(63, 0).size == 2

    def test_the_strings(self, opened):
        arr = opened("labels").read_labels(63, 0).text_array
        assert arr.text == ["VDD", "VSS"]

    def test_positions(self, opened):
        arr = opened("labels").read_labels(63, 0).text_array
        assert np.asarray(arr.x).tolist() == [500, 900]

    def test_a_text_layer_is_a_text_layer(self, opened):
        assert opened("labels").read_labels(63, 0).lay_type == "text"

    def test_the_texttype_is_part_of_the_key(self, opened):
        assert opened("labels").read_labels(64, 2).size == 1
        assert opened("labels").read_labels(64, 0).size == 0

    def test_geometry_and_labels_on_one_number_are_two_layers(self, opened):
        """They shared one set of tables once, and forgetting the
        geometry destroyed the labels."""
        lay = opened("labels")
        assert lay.read_layer(63, 0).size == 1
        assert lay.read_labels(63, 0).size == 2

    @pytest.mark.parametrize("name", ["labels", "oasis_labels"])
    def test_label_layers_lists_what_was_read(self, opened, name):
        """Both containers. Discovery on an OASIS cell that carries no
        label once ran the GDS record walker over OASIS bytes inside a
        parallel region, and the throw was a SIGABRT, not a failure."""
        lay = opened(name)
        lay.read_labels(63, 0)
        assert (63, 0) in [tuple(p) for p in lay.label_layers]

    @pytest.mark.parametrize("name", ["labels", "oasis_labels"])
    def test_label_layers_lists_every_label_layer_before_a_read(
            self, opened, name):
        """Discovery is an open-time fact, not a side effect of a read:
        one design, two decoders, the same two label layers."""
        keys = {tuple(p) for p in opened(name).label_layers}
        assert keys == {(63, 0), (64, 2)}

    def test_cells_with_labels_tracks_the_read(self, opened):
        lay = opened("labels")
        assert lay._cells_with_labels(63, 0) == 0
        lay.read_labels(63, 0)
        assert lay._cells_with_labels(63, 0) == 1


# ---------------------------------------------------------------- OASIS


class TestOasis:
    """The other format, through the same public surface.

    The fixtures are CONVERTED from the GDS ones by KLayout, so these
    tests are an equivalence check as much as a decode check: the same
    design read through two decoders must give one answer. Skipped when
    KLayout is unavailable.
    """

    def test_opens(self, opened):
        assert opened("oas_every_record").cell_count == 3

    def test_gzipped(self, opened):
        assert opened("oas_gz").cell_count == 2

    def test_named_like_a_gds(self, opened):
        assert opened("oas_named_gds").cell_count == 2

    def test_the_same_cells_as_the_gds(self, opened):
        gds, oas = opened("hier"), opened("oasis")
        names = {gds.cells.name(i) for i in range(gds.cell_count)}
        assert names == {oas.cells.name(i) for i in range(oas.cell_count)}

    def test_the_same_top(self, opened):
        assert opened("oasis").top_cell == opened("hier").top_cell

    def test_the_same_dbu(self, opened):
        assert opened("oasis").dbu == opened("hier").dbu

    def test_the_same_geometry_counts(self, opened):
        """One design, two decoders, one answer."""
        for spec in ((8, 0), (9, 0), (10, 0)):
            assert opened("oasis").read_layer(*spec).size \
                == opened("hier").read_layer(*spec).size

    def test_the_same_placement_total(self, opened):
        """OASIS states placements differently -- repetitions rather
        than SREF/AREF -- so the row counts need not match, but the
        hierarchy they describe must."""
        assert opened("oasis").cell_graph.nnz == opened("hier").cell_graph.nnz

    def test_a_truncated_oasis(self, opened, layouts):
        try:
            cut = Layout(layouts["oas_truncated"])
        except (RuntimeError, ValueError):
            return
        assert cut.cell_count < 3


# ------------------------------------------------------- the python half


class TestForwarding:
    """Everything not defined on the wrapper is the core layout's."""

    def test_a_core_property_comes_through(self, opened, layouts):
        assert opened("hier").path == layouts["hier"]

    def test_a_core_method_comes_through(self, opened):
        assert callable(opened("hier").totals)

    def test_the_wrapper_keeps_its_own(self, opened):
        """``top_cell`` is settled here, not forwarded.

        The core has one too, and it answers a different question --
        the first of the file's tops, with no choice made.
        """
        lay = opened("hier")
        assert lay.top_cell == "TOP"
        assert "top_cell" in vars(lay)

    def test_an_unknown_attribute_still_raises(self, opened):
        with pytest.raises(AttributeError):
            opened("hier").no_such_attribute

    def test_the_core_is_reachable(self, opened):
        assert opened("hier").core is not None


class TestRepr:
    """One line naming what was opened and how big it is."""

    def test_carries_the_path_and_the_top(self, opened):
        text = repr(opened("hier"))
        assert "hier.gds" in text and "TOP" in text

    def test_carries_both_sizes(self, opened):
        text = repr(opened("hier"))
        assert "cells=3" in text and "edges=" in text


class TestOpenIsIdempotent:
    """Opening the same file twice gives two independent layouts."""

    def test_two_opens_agree(self, layouts):
        a, b = Layout(layouts["hier"]), Layout(layouts["hier"])
        assert a.cell_count == b.cell_count
        assert a.top_cell == b.top_cell

    def test_they_do_not_share_tables(self, layouts):
        """A read on one must not populate the other."""
        a, b = Layout(layouts["hier"]), Layout(layouts["hier"])
        a.read_layer(10, 0)
        assert b._cells_with_geometry(10, 0) == 0

    def test_a_release_on_one_leaves_the_other(self, layouts):
        a, b = Layout(layouts["hier"]), Layout(layouts["hier"])
        a.read_layer(10, 0)
        second = b.read_layer(10, 0)
        a._forget(10, 0, "polygon")
        assert second.valid is True and second.size > 0


class TestTopCellScopesTheRead:
    """`top_cell=` must scope the READ, not just name the top.

    Regression, reported from a real deck 2026-09-03. `Layout(path,
    top_cell=X)` validated X, recorded it and derived `hier_depth` from
    it -- and then handed `read_layer` straight to the core, which
    decodes every cell's shapes on the layer whatever the top was. On a
    single-top design that is the same answer, which is why it went
    unnoticed; on a file whose other tops are SIBLINGS of the chosen one
    it silently answered for the whole file.

    The IHP deck's unit-test convention packs one cell per rule into one
    GDS with ~38 top cells, so a rule opening it with
    `top_cell="DEN.BND.1"` counted the WHOLE FILE's polygons and could
    never be right. Upstream KLayout scopes correctly through
    `source($input, $topcell)`, which is what settled it as an engine
    defect rather than a deck one.
    """

    def test_each_top_sees_only_its_own_rows(self, layouts):
        """The whole point: 1 and 2, never 3."""
        path = layouts["two_top_same"]
        assert Layout(path, top_cell="ALPHA").read_layer(1, 0).size == 1
        assert Layout(path, top_cell="BETA").read_layer(1, 0).size == 2

    def test_the_read_is_still_an_owning_polygon_layer(self, layouts):
        """A scoped read returns a `polygon`, not a `polygon_ref`.

        Selecting the rows would answer the COUNT correctly and still be
        wrong to hand back: twelve methods -- multiplicity, the flatten
        plan, the bbox walks -- take an owning layer and refuse a
        reference, so a read that returned one would trade a wrong
        number for a wrong type.
        """
        got = Layout(layouts["two_top_same"], top_cell="BETA").read_layer(1, 0)
        assert got.lay_type == "polygon"
        assert got.is_ref is False
        # REGISTERED, so anything derived from it can find its owner
        # rather than falling back to the unscoped original.
        assert got.lay_id is not None

    def test_a_single_top_layout_is_untouched(self, opened):
        """The ordinary case must not pay for, or be changed by, this."""
        got = opened("hier").read_layer(10, 0)
        assert got.lay_type == "polygon"
        assert got.is_ref is False
        assert got.size > 0

    def test_scoping_survives_into_a_derived_edge_report(self, layouts,
                                                         tmp_path):
        """The scoped layer keeps an identity its edges can resolve."""
        from davinci.report import report as declare

        layout = Layout(layouts["two_top_same"], top_cell="BETA")
        layer = layout.read_layer(1, 0)
        rep = declare(str(tmp_path / "scoped.lyrdb"), layout)
        assert rep.add_output(layer.to_edges(), category="E") == 8

    @pytest.mark.parametrize("name, top", [("two_top_same", "ALPHA"),
                                           ("two_top_same", "BETA"),
                                           ("hier", "MID")])
    def test_the_decoder_reads_the_chosen_subtree_alone(self, layouts,
                                                        name, top):
        """The scope is applied while decoding, not after.

        A cell the chosen top does not reach is never decoded: the core's
        own record holds the subtree's rows alone, and they are the rows
        the read-then-drop scoping gave, cell for cell and vertex for
        vertex. (A GF180 sub-cell run decoded the whole 20 MB chip, layer
        by layer, before dropping the foreign cells.)
        """
        scoped = Layout(layouts[name], top_cell=top)
        unscoped = Layout(layouts[name], top_cell=top)
        unscoped.core.set_read_scope(None)
        for lay, dt in scoped.core.layers:  # loop-ok: the file's layers
            got = scoped.read_layer(lay, dt)
            want = unscoped.read_layer(lay, dt)
            assert _cell_rows(scoped, got) == _cell_rows(unscoped, want)
            assert _stored_rows(scoped, lay, dt) == got.size
        if name == "two_top_same":
            assert _stored_rows(unscoped, 1, 0) == 3, "the old read decoded both tops"

    def test_a_scope_must_name_every_cell(self, layouts):
        """One flag a cell, or the scope is refused."""
        layout = Layout(layouts["two_top_same"], top_cell="BETA")
        with pytest.raises(ValueError, match="flags for"):
            layout.core.set_read_scope(np.ones(1, dtype=bool))


def _on_host(column):
    """A column as an int64 numpy array."""
    return np.asarray(column, dtype=np.int64)


def _cell_rows(layout, layer):
    """A read's rows as sorted ``(cell id, xs, ys)`` tuples."""
    x, y, sizes, _offsets = layer.row_vertices()
    x, y, sizes = _on_host(x), _on_host(y), _on_host(sizes)
    cells = np.asarray(layout.core.cell_trans_columns()["cell"])[
        _on_host(layer.polygon_array.cell_trans_id)]
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    return sorted((int(c), tuple(x[s:s + n].tolist()), tuple(y[s:s + n].tolist()))
                  for c, s, n in zip(cells.tolist(), starts.tolist(), sizes.tolist()))  # loop-ok: fixture


def _stored_rows(layout, lay, dt):
    """How many rows the core's own record of a read layer holds."""
    store = layout.core.store
    return int(np.asarray(store.base(store.id_of(lay, dt, "polygon")).sizes).size)


class TestChipExtent:
    """`extent` -- the whole design's box, whatever layer it sits on.

    Added 2026-09-03 for a gap reported from the GF180 deck. Upstream
    KLayout spells this `extent` and chip-area rules are written
    `CHIP = extent.sized(0.0)`; with no equivalent here, the deck's
    `_chip_extent()` could only union the layers it NAMED. On the
    density testcases the true die boundary sits on an annotation layer
    no rule mentions, so CHIP collapsed toward the one drawn rectangle
    and every density ratio came out inflated.
    """

    def test_it_bounds_a_layer_no_rule_would_name(self, layouts):
        """The whole point: not the drawn shape, the whole design."""
        layout = Layout(layouts["chip_extent"])
        # A union over the layer a deck WOULD name bounds only this.
        assert layout.read_layer(1, 0).bbox.coords_dbu == (0, 0, 1000, 1000)
        # The design is really this much bigger, on 235/0.
        assert layout.extent.coords_dbu == (-5000, -5000, 9000, 7000)

    def test_it_stays_scoped_to_the_chosen_top_after_a_read(self, layouts):
        """The core read holds every cell's rows. Bounding an already
        read layer from those columns answered for the whole file --
        on a forty-top testbench file, one cell's chip extent came out
        as the largest cell's once any layer had been read."""
        layout = Layout(layouts["two_top_same"], top_cell="BETA")
        assert layout.extent.coords_dbu == (500, 0, 800, 100)
        assert layout.read_layer(1, 0).size == 2
        assert layout.extent.coords_dbu == (500, 0, 800, 100)
        other = Layout(layouts["two_top_same"], top_cell="ALPHA")
        other.read_layer(1, 0)
        assert other.extent.coords_dbu == (0, 0, 100, 100)

    # KLayout 0.30.9's top-cell bbox of the `placed_extent` fixture, dbu.
    PLACED_EXTENT = (6500, 500, 9300, 4300)

    def test_it_bounds_where_the_cells_are_placed_after_a_read(
            self, layouts):
        """A layer read earlier is bounded where its rows are PLACED.

        The density deck runs after the main deck in one process, so
        every layer is already read when it asks for the extent. The
        stored rows of a hierarchical design sit in their cells' own
        frames: bounding those coordinates gave a box reaching back to
        each cell's own origin, and every density window shifted with
        it (a 13 x 5 mm test chip: 6.9 mm of empty windows, a global
        density of 12.1 % where the layout holds 29.0 %).
        """
        layout = Layout(layouts["placed_extent"])
        assert layout.extent.coords_dbu == self.PLACED_EXTENT
        assert layout.read_layer(1, 0).bbox.coords_dbu == self.PLACED_EXTENT
        assert layout.extent.coords_dbu == self.PLACED_EXTENT
        assert layout.read_layer(2, 0).bbox.coords_dbu == (
            7000, 1000, 9050, 4000)
        assert layout.extent.coords_dbu == self.PLACED_EXTENT

    def test_a_partly_read_design_is_bounded_like_an_unread_one(
            self, layouts):
        """Only 2/0 read: the read layer and the unread 1/0 both bounded
        where they sit, and the read handle left valid."""
        layout = Layout(layouts["placed_extent"])
        held = layout.read_layer(2, 0)
        assert layout.extent.coords_dbu == self.PLACED_EXTENT
        assert held.valid is True
        assert held.bbox.coords_dbu == (7000, 1000, 9050, 4000)

    def test_it_reports_microns_like_every_other_threshold(self, layouts):
        extent = Layout(layouts["chip_extent"]).extent
        assert extent.empty is False
        # EXACT, not a float: a dimension is an integer in dbu and its
        # scale, and `microns` is a Fraction rather than a division.
        assert extent.width.value == 14000
        assert extent.height.value == 12000
        assert extent.width.microns == 14
        assert extent.height.microns == 12

    def test_bounding_does_not_leave_the_design_resident(self, layouts):
        """A layer read only to bound the design is handed back.

        Otherwise asking a cheap question would quietly materialize
        every layer in the file.
        """
        layout = Layout(layouts["chip_extent"])
        layout.extent
        assert layout.core.store.id_of(235, 0, "polygon") is None

    def test_a_layer_already_read_survives_being_bounded(self, layouts):
        """Reading one twice RAISES, so the extent must not re-read it."""
        layout = Layout(layouts["chip_extent"])
        held = layout.read_layer(1, 0)
        assert layout.extent.coords_dbu == (-5000, -5000, 9000, 7000)
        # Still live, still usable, not forgotten out from under us.
        assert held.valid is True
        assert held.size == 1

    def test_the_layers_it_unions_are_the_ones_present(self, layouts):
        assert Layout(layouts["chip_extent"]).layers == [(1, 0), (235, 0)]

    # KLayout 0.30.9's top-cell bbox of the `labelled_extent` fixture's TOP.
    LABELLED_EXTENT = (-200, 1000, 1000, 1300)

    def test_it_counts_the_labels_where_they_are_placed(self, layouts):
        """A text widens the box by its point, as KLayout's cell box does.

        On the GF180 IO corner cell the cell-name labels sit at the
        origin, 65 um outside the drawn frame: a box of the polygons
        alone was 84,004 um2 where KLayout's is 125,428 um2, so the
        metal2 coverage came out above 30 % and M2.4 never fired.
        """
        layout = Layout(layouts["labelled_extent"], top_cell="TOP")
        assert layout.read_layer(1, 0).bbox.coords_dbu == (900, 1000,
                                                           1000, 1100)
        assert layout.extent.coords_dbu == self.LABELLED_EXTENT

    def test_labels_read_before_are_bounded_and_kept(self, layouts):
        """A label layer already read is bounded from its record, not
        read again, and stays usable; one read only to bound the design
        is handed back."""
        layout = Layout(layouts["labelled_extent"], top_cell="TOP")
        held = layout.read_labels(5, 0)
        assert layout.extent.coords_dbu == self.LABELLED_EXTENT
        assert held.valid is True
        assert layout.core.store.id_of(63, 63, "text") is None


class TestExtentFromCellBoxes:
    """The extent carried up the placements from per-cell boxes.

    On a design whose placements are all quarter turns at unit
    magnification no layer is read: each cell's box over all its layers
    comes from one walk of the file and is placed up to the top. It must
    answer exactly what reading every layer answers.
    """

    # Quarter turns, mirrors, lattices, nesting, siblings, two tops, an
    # OASIS file; `skew` (a rotation off the quarter turn) and
    # `frac_mag` (magnified) take the reading route.
    NAMES = ("hier", "flat", "placed_extent", "chip_extent", "sibs",
             "sibsdeep", "skiplev", "edgemix", "mirrorall", "twins",
             "lifted", "deepnets", "clip", "promo", "promo2",
             "empty_cell", "oasis", "nest", "skew", "frac_mag")

    @staticmethod
    def read_route(path, monkeypatch, **kw):
        """The extent by reading every layer, the route kept as oracle."""
        with monkeypatch.context() as patch:
            patch.setattr(Layout, "_extent_from_cell_boxes",
                          lambda self: False)
            return Layout(path, **kw).extent.coords_dbu

    def test_it_answers_what_reading_every_layer_answers(
            self, layouts, monkeypatch):
        quick = 0
        for name in self.NAMES:                      # loop-ok: fixtures
            if name not in layouts:
                continue
            layout = Layout(layouts[name])
            took = layout._extent_from_cell_boxes()  # noqa: SLF001
            quick += took is not False
            assert layout.extent.coords_dbu == self.read_route(
                layouts[name], monkeypatch), name
        assert quick >= 12

    def test_a_turn_off_the_quarter_or_a_magnification_reads(
            self, layouts):
        for name in ("skew", "frac_mag"):            # loop-ok: fixed
            assert Layout(layouts[name])._extent_from_cell_boxes() \
                is False, name                       # noqa: SLF001

    def test_the_chosen_top_scopes_it(self, layouts, monkeypatch):
        for name, top in (("two_top_same", "ALPHA"),  # loop-ok: fixed
                          ("two_top_same", "BETA"),
                          ("twintop", "WTOP"), ("twintop", "DEADTOP")):
            layout = Layout(layouts[name], top_cell=top)
            assert layout._extent_from_cell_boxes() is not False
            assert layout.extent.coords_dbu == self.read_route(
                layouts[name], monkeypatch, top_cell=top), (name, top)

    def test_nothing_is_read_and_no_variant_is_made(self, layouts):
        layout = Layout(layouts["placed_extent"])
        variants = len(layout.core.cell_trans_columns()["cell"])
        assert layout.extent.coords_dbu == \
            TestChipExtent.PLACED_EXTENT
        assert len(layout.core.cell_trans_columns()["cell"]) == variants
        for lay, dt in layout.core.layers:           # loop-ok: layers
            assert layout.core.store.id_of(lay, dt, "polygon") is None

    def test_a_global_transform_reads(self, layouts):
        layout = Layout(layouts["placed_extent"])
        layout.global_transform(rotation=90)
        assert layout._extent_from_cell_boxes() is False

    # KLayout 0.30.9's top-cell bboxes, dbu: `labelled_extent` (GDS and
    # its OASIS copy) under both of its tops, and `label_only_cell`.
    LABELLED = (("labelled_extent", "TOP", TestChipExtent.LABELLED_EXTENT),
                ("labelled_extent", "OTHER", (-5000, -5000, 5100, 5100)),
                ("oasis_labelled_extent", "TOP",
                 TestChipExtent.LABELLED_EXTENT),
                ("oasis_labelled_extent", "OTHER",
                 (-5000, -5000, 5100, 5100)),
                ("label_only_cell", "TOP", (0, -30, 2490, 820)))

    def test_texts_count_as_their_points_without_a_read(self, layouts):
        """A cell's box counts its texts, each as its point.

        The quarter-turn route bounded geometry alone, so a label outside
        the drawn frame -- the GF180 IO corner cell's cell-name texts, 65
        um off it -- was lost again on every quarter-turn design, and
        with it the die area every density ratio divides by. A cell that
        holds only texts must still reach the top through its placements.
        """
        for name, top, want in self.LABELLED:        # loop-ok: fixed
            layout = Layout(layouts[name], top_cell=top)
            assert layout._extent_from_cell_boxes() == want, (  # noqa: SLF001
                name, top)
            assert layout.extent.coords_dbu == want, (name, top)
            for lay, texttype in layout.core.label_layers:  # loop-ok: few
                assert layout.core.store.id_of(lay, texttype, "text") \
                    is None, (name, lay, texttype)

    def test_texts_under_a_turn_off_the_quarter_are_bounded(self, layouts):
        """The reading route flattens a label layer placed at 30 degrees.

        Its one-vertex rows once carried one offset per text where the
        flatten reads one more (the end of the last ring) and refused the
        layer; a photonics framework design with such placements raised
        instead of answering its extent. KLayout 0.30.9's box is
        (0,0;866,500) dbu.
        """
        layout = Layout(layouts["labelled_skew"])
        assert layout._extent_from_cell_boxes() is False  # noqa: SLF001
        assert layout.extent.coords_dbu == (0, 0, 866, 500)

    def test_texts_agree_with_the_reading_route(self, layouts, monkeypatch):
        for name, top, want in self.LABELLED:        # loop-ok: fixed
            assert self.read_route(layouts[name], monkeypatch,
                                   top_cell=top) == want, (name, top)

    # KLayout 0.30.9's cell bboxes of the `skew_sub_tops` sub cells, dbu.
    SKEW_SUB_TOPS = (("PIN", (-40, 0, 1000, 400)),
                     ("BLK", (-40, 0, 1001, 401)))

    def test_a_sub_top_off_the_quarter_bounds_its_own_subtree(self, layouts):
        """A sub-top's extent keeps only the rows its subtree places.

        The core reads every cell's texts whatever the chosen top; on the
        reading route they went to the projection unscoped, and a row of
        a cell the chosen top never reaches -- the top's own text here --
        made it refuse: the sub-top extent RAISED on any design with a
        placement off the quarter turn. Read fresh, after the label layer
        was read and after the geometry layer was read.
        """
        for top, want in self.SKEW_SUB_TOPS:         # loop-ok: fixed
            fresh = Layout(layouts["skew_sub_tops"], top_cell=top)
            assert fresh._extent_from_cell_boxes() is False  # noqa: SLF001
            assert fresh.extent.coords_dbu == want, top
            labelled = Layout(layouts["skew_sub_tops"], top_cell=top)
            held = labelled.read_labels(5, 0)
            assert labelled.extent.coords_dbu == want, top
            assert held.valid is True
            drawn = Layout(layouts["skew_sub_tops"], top_cell=top)
            drawn.read_layer(1, 0)
            assert drawn.extent.coords_dbu == want, top

    # The box of every placed vertex and text point of `labelled_extent`'s
    # TOP mapped by each transform, from KLayout 0.30.9's ICplxTrans over
    # its recursive shape walk, dbu.
    MAPPED = (({"dx": 10.0}, (9800, 1000, 11000, 1300)),
              ({"rotation": 90}, (-1300, -200, -1000, 1000)),
              ({"mirror": True, "dy": -2.5}, (-200, -3800, 1000, -3500)),
              ({"rotation": 30}, (-698, 809, 366, 1601)),
              ({"rotation": 30, "magnification": 1.5},
               (-1047, 1214, 549, 2401)))

    def test_a_global_transform_maps_the_texts_too(self, layouts):
        """Under a global transform every point is mapped, texts included.

        The reading route unioned mapped geometry with texts read raw,
        so `dx=10` gave (-300,..) where the mapped design starts at
        (9700,..). A quarter turn at unit magnification maps the box's
        corners; any other transform maps each placed point.
        """
        for spec, want in self.MAPPED:               # loop-ok: fixed
            layout = Layout(layouts["labelled_extent"], top_cell="TOP")
            layout.global_transform(**spec)
            assert layout.extent.coords_dbu == want, spec
        layout = Layout(layouts["skew_sub_tops"], top_cell="PIN")
        layout.global_transform(dx=10)
        assert layout.extent.coords_dbu == (9960, 0, 11000, 400)


class TestChosenTopRootsTheFlatten:
    """A multi-top layout flattens to the top the OPEN settled on.

    Added 2026-09-04 from the PDK regressions. `_levelize` derived the
    flatten's root from the cell graph -- the cell nothing references --
    and demanded exactly one, so every command routed through
    `as_flat` refused a multi-top file. Every PDK testbench GDS is
    multi-top on purpose, one top cell per rule sub-case: the IHP
    density subject carries 37 of them and 40 of its rule runs died
    here, on layers the read had just scoped correctly.

    `two_top_same` is the fixture that can tell right from lucky: both
    tops carry 1/0, ALPHA with one box and BETA with two, so an answer
    that ignored the choice would be 3 and unmistakably wrong.
    """

    def test_a_reduction_answers_for_the_chosen_top(self, layouts):
        """`area` routes through `as_flat` and used to raise here."""
        if "two_top_same" not in layouts:
            pytest.skip("fixture two_top_same unavailable (KLayout missing?)")
        alpha = Layout(layouts["two_top_same"], top_cell="ALPHA")
        beta = Layout(layouts["two_top_same"], top_cell="BETA")
        # 100x100 dbu against two of the same: not 3 boxes' worth.
        assert alpha.read_layer(1, 0).area().value == 10000
        assert beta.read_layer(1, 0).area().value == 20000

    def test_a_bbox_answers_for_the_chosen_top(self, layouts):
        if "two_top_same" not in layouts:
            pytest.skip("fixture two_top_same unavailable (KLayout missing?)")
        alpha = Layout(layouts["two_top_same"], top_cell="ALPHA")
        beta = Layout(layouts["two_top_same"], top_cell="BETA")
        assert alpha.read_layer(1, 0).bbox.coords_dbu == (0, 0, 100, 100)
        assert beta.read_layer(1, 0).bbox.coords_dbu == (500, 0, 800, 100)

    def test_the_choice_is_recorded_where_the_plan_can_see_it(self, layouts):
        """A Layer reaches its layout as the CORE, not as the wrapper.

        So the choice has to live there or the plan cannot read it.
        """
        if "two_top_same" not in layouts:
            pytest.skip("fixture two_top_same unavailable (KLayout missing?)")
        layout = Layout(layouts["two_top_same"], top_cell="BETA")
        assert layout.core.chosen_top_cells == layout._top_ids
        assert len(layout.core.chosen_top_cells) == 1

    def test_a_single_top_file_records_the_one_it_derived(self, layouts):
        """No `top_cell=` given still settles a top, and says which."""
        layout = Layout(layouts["flat"])
        assert layout.core.chosen_top_cells == layout._top_ids
        assert layout.read_layer(1, 0).area().value > 0

    def test_nothing_chosen_leaves_the_graph_to_answer(self, layouts):
        """A layout opened straight through the core has no choice."""
        from davinci._core import Layout as CoreLayout

        assert CoreLayout(layouts["hier"]).chosen_top_cells is None

    def test_a_cell_id_outside_the_layout_is_refused(self, layouts):
        if "two_top_same" not in layouts:
            pytest.skip("fixture two_top_same unavailable (KLayout missing?)")
        layout = Layout(layouts["two_top_same"], top_cell="BETA")
        with pytest.raises(ValueError, match="not a cell of this layout"):
            layout.core.chosen_top_cells = [10_000]

    def test_several_chosen_cells_cannot_root_a_flatten(self, layouts):
        """A choice of two top cells is refused; an arbitrary pick is not made.

        A file defining one structure name twice no longer opens (the
        reader refuses it, as KLayout 0.30.9 does), so two chosen cells
        reach the flatten only through the core's own setter.
        """
        if "two_top_same" not in layouts:
            pytest.skip("fixture two_top_same unavailable (KLayout missing?)")
        alpha = Layout(layouts["two_top_same"], top_cell="ALPHA")._top_ids
        layout = Layout(layouts["two_top_same"], top_cell="BETA")
        layout.core.chosen_top_cells = [*alpha, *layout._top_ids]
        with pytest.raises(RuntimeError, match="cannot root one flatten"):
            layout.read_layer(1, 0).area()


class TestBoxToPolygonSet:
    """`Box.to_polygon_set()` -- the one step from a box back to geometry.

    Added 2026-09-04. Upstream KLayout's `extent` IS a Region and decks
    open with `CHIP = extent.sized(0.0)`; here `extent` and `bbox` both
    answer a `Box`, which is the right answer for `width`, `height`,
    `area` and above all for EMPTINESS -- and left the decks' whole
    density tables with no way to treat a chip boundary as
    geometry.
    """

    def test_the_extent_becomes_a_rectangle_of_the_same_size(self, layouts):
        if "chip_extent" not in layouts:
            pytest.skip("fixture chip_extent unavailable (KLayout missing?)")
        box = Layout(layouts["chip_extent"]).extent
        chip = box.to_polygon_set()
        assert chip.size == 1
        # 14000 x 12000 dbu, which is the box's own area exactly.
        assert chip.area().value == box.area.value == 168_000_000

    def test_the_deck_spelling_runs_end_to_end(self, layouts):
        """`extent.sized(0.0)` is how every upstream deck opens."""
        if "chip_extent" not in layouts:
            pytest.skip("fixture chip_extent unavailable (KLayout missing?)")
        chip = Layout(layouts["chip_extent"]).extent.to_polygon_set()
        assert chip.sized(0.0).area().value == 168_000_000

    def test_a_layer_bbox_converts_too(self, layouts):
        """`chip_bbox.to_polygon_set()` is the decks' other spelling."""
        if "chip_extent" not in layouts:
            pytest.skip("fixture chip_extent unavailable (KLayout missing?)")
        layer = Layout(layouts["chip_extent"]).read_layer(1, 0)
        got = layer.bbox.to_polygon_set()
        assert got.size == 1
        assert got.bbox.coords_dbu == (0, 0, 1000, 1000)
        # The IDENTITY is the layer's own -- a box of a layer is about
        # that layer -- and it is a new registered layer, not the input.
        assert (got.layer, got.datatype) == (1, 0)
        assert got.lay_id != layer.lay_id

    def test_an_empty_box_gives_an_empty_layer(self, layouts):
        """NOT the point rectangle at the origin, which is a real answer."""
        layer = Layout(layouts["flat"]).read_layer(1, 0)
        empty = layer.select(_no_rows()).bbox
        assert empty.empty is True
        got = empty.to_polygon_set()
        assert got.size == 0 and got.bbox.empty is True

    def test_a_box_with_no_source_refuses(self):
        """It has nowhere to register, and says so."""
        from davinci.results import Box

        with pytest.raises(NotImplementedError, match="no source layout"):
            Box((0, 0, 10, 10), 1000, 32).to_polygon_set()

    def test_the_rectangle_winds_the_way_a_read_one_does(self, layouts):
        """Material to the RIGHT, or per-vertex commands disagree."""
        if "chip_extent" not in layouts:
            pytest.skip("fixture chip_extent unavailable (KLayout missing?)")
        chip = Layout(layouts["chip_extent"]).extent.to_polygon_set()
        # Four convex corners, which is what a correctly wound
        # rectangle has and a reversed one has none of.
        assert chip.corners(-90).size == 4


def _no_rows():
    """An empty row selection.

    Returns
    -------
    numpy.ndarray
        int64, no elements.
    """
    return np.zeros(0, dtype=np.int64)
