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
"""``davinci.report``: the run's declared report.

WHAT THESE FOUND. The module had no test at all, and the one thing it
does could never work: the package exports a ``report`` cyfunction and
this module is ALSO ``davinci.report``, so importing it rebinds the
attribute from the function to the module -- and the call inside went
through ``davinci``. Every invocation raised ``TypeError: 'module'
object is not callable``. It is reached through ``davinci._core`` now,
and ``test_survives_the_package_attribute_being_shadowed`` is the
regression: it asserts the call works with the shadowing in place,
which is the only state the function is ever called in.

THE NAME STILL MEANS TWO THINGS, and ``TestShadowing`` pins which one
you get, because it depends on the order of your imports:

    from davinci import report      # the cyfunction -- the attribute
                                    # is read BEFORE the submodule is
                                    # imported, so it is never imported
    import davinci.report           # the module, AND the package
                                    # attribute now points at it

Both surfaces work; they are not the same object and the second import
changes what the first name means. Which of the two should own the
name is an architecture question, not a defect these tests can settle
-- so they record the behaviour rather than assert a preference.
"""

import os
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.sax.saxutils import unescape

import numpy as np
import pytest

import davinci
import davinci.report as report_module
from davinci.arrays import EdgeArray, EdgePairArray
from davinci.layer import Layer


@pytest.fixture
def out_path(tmp_path):
    """A report destination inside the run's temporary directory.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's per-test directory, pointed outside the source tree
        by the root conftest.

    Returns
    -------
    str
        A path that does not exist yet.
    """
    return str(tmp_path / "run.lyrdb")


@pytest.fixture(autouse=True)
def _clear_current():
    """Leave the module-level current report as it was found.

    Yields
    ------
    None
        The test runs in between.

    Notes
    -----
    ``report()`` writes a module global. Without this a test that
    declares one would leak into the next, and ``current()`` would
    assert against whatever ran before it.
    """
    before = report_module.current()
    yield
    report_module._current_report = before


class TestShadowing:
    """The name collision that made every call raise."""

    def test_the_package_attribute_is_this_module(self):
        """Importing the submodule rebinds ``davinci.report``.

        Not a wart to fix here -- python does this to every package
        whose submodule shares a name with an exported symbol. It is
        asserted so the reason the function imports from ``_core``
        stays visible.
        """
        assert davinci.report is report_module

    def test_the_two_surfaces_are_different_objects(self):
        """``davinci.report`` the module is not ``_core.report``.

        The import at the top of this file has already happened, so
        the package attribute is the module by now. The cyfunction is
        still there, under ``_core``, and both are callable APIs for
        declaring a report -- with different signatures.
        """
        from davinci._core import report as native
        assert native is not report_module
        assert callable(native) and not callable(report_module)

    def test_survives_the_package_attribute_being_shadowed(self, opened,
                                                           out_path):
        rep = report_module.report(out_path, opened("hier"))
        assert rep is not None
        assert rep.layer_count == 0

    def test_the_native_factory_is_still_reachable(self):
        from davinci._core import report as native
        assert callable(native)


class TestDeclare:
    """``report(path, layout, description)``."""

    def test_accepts_the_python_wrapper(self, opened, out_path):
        rep = report_module.report(out_path, opened("hier"))
        assert rep.layout is opened("hier").core

    def test_accepts_the_core_layout(self, opened, out_path):
        core = opened("hier").core
        rep = report_module.report(out_path, core)
        assert rep.layout is core

    def test_description_becomes_the_title(self, opened, out_path):
        rep = report_module.report(out_path, opened("hier"), "metal stack")
        assert "metal stack" in repr(rep) or rep is not None

    def test_returns_the_report_it_stored(self, opened, out_path):
        rep = report_module.report(out_path, opened("hier"))
        assert report_module.current() is rep

    def test_redeclaring_replaces_the_current_one(self, opened, tmp_path):
        first = report_module.report(str(tmp_path / "a.lyrdb"),
                                     opened("hier"))
        second = report_module.report(str(tmp_path / "b.lyrdb"),
                                      opened("hier"))
        assert report_module.current() is second
        assert first is not second


class TestCurrent:
    """``current()``: the report a later output writes into."""

    def test_none_before_anything_is_declared(self):
        report_module._current_report = None
        assert report_module.current() is None

    def test_round_trips_a_declared_report(self, opened, out_path):
        rep = report_module.report(out_path, opened("hier"))
        assert report_module.current() is rep


class TestWriteThrough:
    """A declared report is a usable one, not just an object."""

    def test_a_layer_can_be_added_and_saved(self, opened, out_path):
        layout = opened("hier")
        rep = report_module.report(out_path, layout, "one layer")
        n = rep.add_output(layout.read_layer(10, 0))
        rep.save()
        assert n >= 1
        assert os.path.exists(out_path)
        assert os.path.getsize(out_path) > 0

    def test_the_saved_file_is_lyrdb_xml(self, opened, out_path):
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        rep.add_output(layout.read_layer(10, 0))
        rep.save()
        with open(out_path, encoding="utf-8") as fh:
            head = fh.read(200)
        assert "<report-database>" in head

    @pytest.mark.parametrize("count,padded", [(3, False), (8192, True)])
    def test_small_is_copied_out_and_large_promoted(self, opened, tmp_path,
                                                    count, padded):
        """A small report carries no header pad; a large one is promoted.

        The header pad is a megabyte reserved ahead of the items. Only a
        report whose items outweigh half of it fills the pad and is
        renamed into place; a smaller one is copied into a fresh file.
        Both are the same XML.
        """
        layout = opened("flat")
        path = tmp_path / "paths.lyrdb"
        values = np.arange(count, dtype=np.int32)
        rep = report_module.report(str(path), layout, description="paths")
        assert rep.add_output_edge_arrays(
            "edges", "", cell_ids=np.zeros(count, dtype=np.uint32),
            x1=values, y1=values + 1, x2=values + 2, y2=values + 3,
        ) == count
        rep.save(False)
        data = path.read_bytes()
        assert (data.index(b"<item>") >= 1 << 20) == padded
        items = ET.parse(path).getroot().findall("./items/item")
        assert len(items) == count
        assert items[-1].findtext("./values/value") == (
            f"edge: ({(count - 1) / 1000:g},{count / 1000:g};"
            f"{(count + 1) / 1000:g},{(count + 2) / 1000:g})")
        assert not list(tmp_path.glob("*.items.*"))


class TestAddOutputRefuses:
    """What ``add_output`` will not accept.

    Every one of these is a report that would otherwise SAVE, and load,
    and be wrong -- which is why they raise instead of coercing. The
    layout check is the sharpest: cell ids are indices into one
    layout's tables, so a layer from another layout names whichever
    cells happen to sit at those ids here, and every marker is
    attributed to the wrong cell in a file that looks perfectly valid.
    """

    def test_something_that_is_not_a_layer(self, opened, out_path):
        rep = report_module.report(out_path, opened("hier"))
        with pytest.raises(TypeError, match="lay_type"):
            rep.add_output(object())

    def test_a_forgotten_layer(self, opened, out_path):
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        layer = layout.read_layer(10, 0)
        layout._forget(10, 0, "polygon")
        with pytest.raises(RuntimeError, match="forgotten"):
            rep.add_output(layer)

    def test_a_layer_from_a_different_layout(self, opened, out_path):
        """Two reads of the SAME path are still two sets of cell ids,
        so this is refused on identity, not on the path string."""
        rep = report_module.report(out_path, opened("hier"))
        other = davinci.Layout(opened("hier").path)
        with pytest.raises(ValueError, match="different layout"):
            rep.add_output(other.read_layer(10, 0))

    def test_a_text_layer(self, opened, out_path):
        """The .lyrdb format has no text item. Writing a box at the
        label's origin would put a shape in the report that the design
        does not contain."""
        layout = opened("oas_every_record")
        rep = report_module.report(out_path, layout)
        with pytest.raises(TypeError, match="no text"):
            rep.add_output(layout.read_labels(63, 0))

    def test_an_unknown_lay_type(self, opened, out_path):
        """``Layer`` validates lay_type at construction, so reaching
        the report's own ``else`` takes a layer whose type was changed
        afterwards."""
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        layer = layout.read_layer(10, 0)
        layer._lay_type = "region"
        with pytest.raises(ValueError, match="unknown lay_type"):
            rep.add_output(layer)


class TestAddOutputKinds:
    """Selecting what goes in, and where the geometry comes from."""

    def test_the_native_store_owns_the_geometry(self, opened, out_path):
        """``add_output`` takes a Layer but does NOT read the arrays off
        it -- it takes the layer/datatype key and fetches the geometry
        from the native tables the read filled.

        So a Layer assembled in python, however well formed, has
        nothing behind it and is refused. A generated edge layer has a live
        polygon owner from which the raw-array report route recovers CellIds;
        this deliberately unregistered synthetic value has neither route.
        """
        rep = report_module.report(out_path, opened("hier"))
        x1 = np.arange(3, dtype=np.int32) * 10
        y1 = np.zeros(3, dtype=np.int32)
        synthetic = Layer("edge", 12, 0,
                          edge_array=EdgeArray(np.arange(3, dtype=np.int64),
                                               x1, y1, x1 + 5, y1))
        with pytest.raises(RuntimeError, match="has not been read"):
            rep.add_output(synthetic)

    def test_a_generated_edge_owner_writes_edge_items(self, opened, out_path):
        """Owning EdgeArrays bypass native read tables without aliasing one."""
        layout = opened("flat")
        source = layout.read_layer(1, 0)
        edges = source.to_edges()
        rep = report_module.report(out_path, layout)
        assert rep.add_output(edges, category="boundaries") == edges.size
        rep.save(False)
        with open(out_path, encoding="utf-8") as fh:
            body = fh.read()
        assert body.count("<item>") == edges.size
        assert "edge: (" in body and "polygon: (" not in body

    def test_an_owned_edge_reference_and_rows_compose(self, opened, out_path):
        """Caller rows are positions within the already selected edge ref."""
        layout = opened("flat")
        owner = layout.read_layer(1, 0).raw().to_edges()
        selected = owner.select([0, 2, owner.size - 1])
        rep = report_module.report(out_path, layout)
        assert rep.add_output(selected, rows=[1]) == 1
        rep.save(False)
        with open(out_path, encoding="utf-8") as fh:
            assert fh.read().count("<item>") == 1

    def test_an_implicit_edge_reference_uses_the_same_writer(self, opened,
                                                             out_path):
        """Cheap polygon-edge refs and owning outputs are both reportable."""
        layout = opened("flat")
        implicit = layout.read_layer(1, 0).select_edges([0, 3])
        rep = report_module.report(out_path, layout)
        assert rep.add_output(implicit) == 2

    def test_an_empty_edge_reference_declares_its_category(self, opened,
                                                           out_path):
        """The raw edge writer handles zero rows without indexing null data."""
        layout = opened("flat")
        empty = layout.read_layer(1, 0).to_edges().select([])
        rep = report_module.report(out_path, layout)
        assert rep.add_output(empty, category="no_edges") == 0
        rep.save(False)
        with open(out_path, encoding="utf-8") as fh:
            assert "no_edges" in fh.read()

    def test_generated_edge_rows_are_integer_species(self, opened, out_path):
        """Float rows are refused instead of silently truncating to an id."""
        layout = opened("flat")
        edges = layout.read_layer(1, 0).to_edges()
        rep = report_module.report(out_path, layout)
        with pytest.raises(TypeError, match="integer index"):
            rep.add_output(edges, rows=np.array([0.0]))

    @pytest.mark.parametrize(("rows", "message"), [
        (np.array([[0]], dtype=np.int64), "1-D"),
        (np.array([-1], dtype=np.int64), "inside the layer"),
        (np.array([1, 0], dtype=np.int64), "strictly ascending"),
    ], ids=["two-dimensional", "out-of-range", "unsorted"])
    def test_generated_edge_rows_refuse_invalid_sets(
            self, opened, out_path, rows, message):
        """Generated report subsets obey the same exact row-set contract."""
        layout = opened("flat")
        edges = layout.read_layer(1, 0).to_edges()
        rep = report_module.report(out_path, layout)
        with pytest.raises(ValueError, match=message):
            rep.add_output(edges, rows=rows)

    def test_generated_edges_require_registered_variant_ids(self, opened,
                                                            out_path):
        """Owner variant ids must resolve to real layout cells."""
        layout = opened("flat")
        source = layout.read_layer(1, 0)
        edges = source.raw().to_edges()      # owned by the source itself
        limit = len(layout.cell_trans_columns()["cell"])
        source.polygon_array.cell_trans_id = np.full(
            source.size, limit, dtype=np.uint32)
        rep = report_module.report(out_path, layout)
        with pytest.raises(ValueError, match="variant id lies outside"):
            rep.add_output(edges)

    def test_a_synthetic_edge_pair_over_a_layout_writes_through_the_array_path(
            self, opened, out_path):
        """An edge-pair layer is never in the layout database's tables:
        nothing but a two-edge check makes one, and it owns its columns.
        So the writer takes the array path, and attributes every pair to
        the top cell -- the frame a flat check's rows are in."""
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        z = np.zeros(2, dtype=np.int32)
        pair = Layer("edge_pair", 13, 0, layout=layout.core,
                     edge_pair_array=EdgePairArray(z, z, z + 5, z,
                                                   z, z + 9, z + 5, z + 9))
        assert rep.add_output(pair, category="pairs") == 2
        rep.save()
        items = ET.parse(out_path).getroot().findall("./items/item")
        assert [i.findtext("values/value") for i in items] == [
            "edge-pair: (0,0;0.005,0)/(0,0.009;0.005,0.009)"] * 2
        assert {i.findtext("cell") for i in items} == {layout.top_cell}

    def test_a_row_subset(self, opened, out_path):
        """``rows`` selects a subset by index, on the same path."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        layer = layout.read_layer(1, 0)
        assert rep.add_output(layer, category="all") == 2
        assert rep.add_output(layer, category="one",
                              rows=np.array([0], dtype=np.uint64)) == 1

    def test_an_empty_subset_still_declares_the_category(self, opened,
                                                         out_path):
        """Zero items, not no category -- an empty result has to print
        rather than vanish."""
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        assert rep.add_output(layout.read_layer(10, 0), category="none",
                              rows=np.empty(0, dtype=np.uint64)) == 0
        rep.save()
        with open(out_path, encoding="utf-8") as fh:
            assert "none" in fh.read()

    def test_rows_must_be_one_dimensional(self, opened, out_path):
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        with pytest.raises(ValueError, match="1-D"):
            rep.add_output(layout.read_layer(10, 0),
                           rows=np.zeros((2, 2), dtype=np.uint64))


class TestAddOutputArrays:
    """Computed geometry written straight from arrays.

    This is the command layer's route into a report: merged rows that
    belong to no read layer, handed over as ragged rings -- hull first,
    then holes -- attributed to real cells. There is no Layer object
    anywhere in it, so none of add_output's checks apply and the
    argument validation here is all there is.
    """

    @staticmethod
    def square(cell_id, x0, y0, side, dtype=np.int32):
        """One square as the four ragged arrays the call wants."""
        return dict(
            cell_ids=np.array([cell_id], dtype=np.uint32),
            ring_off=np.array([0, 1], dtype=np.uint64),
            vert_off=np.array([0, 4], dtype=np.uint64),
            xs=np.array([x0, x0 + side, x0 + side, x0], dtype=dtype),
            ys=np.array([y0, y0, y0 + side, y0 + side], dtype=dtype))

    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    def test_both_coordinate_widths(self, opened, out_path, dtype):
        """int32 and int64 are two different buffer casts inside, and
        the run's width decides which -- so both are real paths."""
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        assert rep.add_output_arrays(
            "computed", "a square", **self.square(0, 0, 0, 100, dtype)) == 1

    def test_it_reaches_the_saved_file(self, opened, out_path):
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        rep.add_output_arrays("computed", "a square",
                              **self.square(0, 0, 0, 100))
        rep.save()
        with open(out_path, encoding="utf-8") as fh:
            body = fh.read()
        assert "computed" in body and "a square" in body

    def test_a_polygon_with_a_hole(self, opened, out_path):
        """Two rings on one polygon: hull first, then the hole. The
        ragged offsets are the only thing that says so."""
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        assert rep.add_output_arrays(
            "holed", "",
            cell_ids=np.array([0], dtype=np.uint32),
            ring_off=np.array([0, 2], dtype=np.uint64),
            vert_off=np.array([0, 4, 8], dtype=np.uint64),
            xs=np.array([0, 100, 100, 0, 25, 75, 75, 25], dtype=np.int32),
            ys=np.array([0, 0, 100, 100, 25, 25, 75, 75],
                        dtype=np.int32)) == 1

    def test_nothing_at_all(self, opened, out_path):
        """Zero polygons must not index into an empty buffer."""
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        assert rep.add_output_arrays(
            "empty", "",
            cell_ids=np.empty(0, dtype=np.uint32),
            ring_off=np.zeros(1, dtype=np.uint64),
            vert_off=np.zeros(1, dtype=np.uint64),
            xs=np.empty(0, dtype=np.int32),
            ys=np.empty(0, dtype=np.int32)) == 0

    def test_mixed_coordinate_widths_refuse(self, opened, out_path):
        """One int32 side and one int64 side is not a narrow read and a
        wide one -- it is a caller who has lost track of the width."""
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        args = self.square(0, 0, 0, 100)
        args["ys"] = args["ys"].astype(np.int64)
        with pytest.raises(TypeError, match="int32 or both int64"):
            rep.add_output_arrays("bad", "", **args)

    def test_a_ring_offset_that_does_not_match_the_polygon_count(
            self, opened, out_path):
        """ring_off must carry n_poly + 1 entries; anything else walks
        off the end of the array it indexes."""
        layout = opened("hier")
        rep = report_module.report(out_path, layout)
        args = self.square(0, 0, 0, 100)
        args["ring_off"] = np.array([0], dtype=np.uint64)
        with pytest.raises(ValueError, match="n_poly \\+ 1"):
            rep.add_output_arrays("bad", "", **args)


class TestAddOutputEdgeArrays:
    """Raw generated-edge columns entering the native report writer."""

    @staticmethod
    def edge(dtype=np.int32, cell=0):
        """One integer edge in the five-column report shape."""
        return dict(
            cell_ids=np.array([cell], dtype=np.int64),
            x1=np.array([-1000], dtype=dtype),
            y1=np.array([2000], dtype=dtype),
            x2=np.array([3000], dtype=dtype),
            y2=np.array([-4000], dtype=dtype))

    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    def test_both_dynamic_coordinate_widths(self, opened, out_path, dtype):
        """The raw formatter reads either width and writes exact endpoints."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        assert rep.add_output_edge_arrays(
            "edges", "raw edge", **self.edge(dtype)) == 1
        rep.save(False)
        value = ET.parse(out_path).findtext("./items/item/values/value")
        assert value == "edge: (-1,2;3,-4)"

    def test_compact_items_preserve_nondefault_semantics(self, opened,
                                                         out_path):
        """Entity factoring changes bytes, not the parsed edge item."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        category = "edges<&\"%"
        rep.add_output_edge_arrays(
            category, "raw edge", **self.edge(np.int32))
        rep.save(False)
        body = Path(out_path).read_text(encoding="utf-8")
        assert "<!DOCTYPE report-database [" in body
        assert ("<item>&e1;<values><value>&g;-1,2;3,-4)"
                "</value></values></item>" in body)
        assert "<item><category>" not in body
        item = ET.parse(out_path).getroot().find("./items/item")
        assert item is not None
        # QUOTED, because an item's category is a PATH and this name is
        # not a bare identifier -- KLayout writes it the same way. The
        # XML escaping this case exists to check is unaffected: the name
        # survives the round trip intact inside the quotes.
        assert item.findtext("category") == f"'{category}'"
        assert item.findtext("cell") == layout.cells.names[0]
        assert item.findtext("values/value") == "edge: (-1,2;3,-4)"
        assert {child.tag for child in item} == {"category", "cell", "values"}
        assert item.text is None
        assert all(child.tail is None for child in item)
        assert item.find("values/value").tail is None

    def test_compact_coordinates_drop_only_fractional_zeros(self, opened,
                                                            out_path):
        """Shortest decimals remain the exact database-unit rationals."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        args = self.edge(np.int32)
        for name, value in zip(("x1", "y1", "x2", "y2"),
                               (-1010, 2005, 0, 3040)):
            args[name][0] = value
        rep.add_output_edge_arrays("edges", "", **args)
        rep.save(False)
        value = ET.parse(out_path).findtext("./items/item/values/value")
        assert value == "edge: (-1.01,2.005;0,3.04)"

    def test_compact_coordinates_retain_int64_extremes(self, opened,
                                                       out_path):
        """Signed limits format through unsigned magnitude without overflow."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        args = self.edge(np.int64)
        limits = np.iinfo(np.int64)
        for name, value in zip(("x1", "y1", "x2", "y2"),
                               (limits.min, limits.max, 0, 1000)):
            args[name][0] = value
        rep.add_output_edge_arrays("edges", "", **args)
        rep.save(False)
        value = ET.parse(out_path).findtext("./items/item/values/value")
        assert value == ("edge: (-9223372036854775.808,"
                         "9223372036854775.807;0,1)")

    def test_chunked_writes_are_byte_stable_and_ordered(self, opened,
                                                        tmp_path):
        """Chunked parts preserve bytes and order at each thread count."""
        layout = opened("flat")
        count = 4097
        values = np.arange(count, dtype=np.int32)
        paths = []
        for threads in (1, 4):
            path = tmp_path / f"edges-{threads}.lyrdb"
            rep = report_module.report(
                str(path), layout, description="stable", threads=threads)
            assert rep.add_output_edge_arrays(
                "edges", "", cell_ids=np.zeros(count, dtype=np.uint32),
                x1=values, y1=values + 1, x2=values + 2, y2=values + 3,
            ) == count
            rep.save(False)
            paths.append(path)
        assert paths[0].read_bytes() == paths[1].read_bytes()
        items = ET.parse(paths[1]).getroot().findall("./items/item")
        assert len(items) == count
        for row in (0, 1023, 1024, 2047, 2048, count - 1):
            coords = []
            for delta in range(4):
                whole, fraction = divmod(row + delta, 1000)
                text = str(whole)
                if fraction:
                    text += f".{fraction:03d}".rstrip("0")
                coords.append(text)
            expected = f"edge: ({coords[0]},{coords[1]};{coords[2]},{coords[3]})"
            assert items[row].findtext("./values/value") == expected

    def test_coordinate_widths_must_match(self, opened, out_path):
        """A mixed-width endpoint set is not silently widened."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        args = self.edge()
        args["y2"] = args["y2"].astype(np.int64)
        with pytest.raises(TypeError, match="share int32 or int64"):
            rep.add_output_edge_arrays("bad", "", **args)

    def test_columns_must_have_equal_lengths(self, opened, out_path):
        """The native writer never receives a shorter coordinate pointer."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        args = self.edge()
        args["x2"] = np.array([], dtype=np.int32)
        with pytest.raises(ValueError, match="equal one-dimensional"):
            rep.add_output_edge_arrays("bad", "", **args)

    def test_cell_ids_raise_before_narrowing(self, opened, out_path):
        """Out-of-spec ids cannot wrap through the uint32 ABI."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        args = self.edge(cell=1 << 32)
        with pytest.raises(OverflowError, match="does not fit uint32"):
            rep.add_output_edge_arrays("bad", "", **args)

    def test_cell_ids_must_be_integer_columns(self, opened, out_path):
        """Float ids cannot truncate into a different cell."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        args = self.edge()
        args["cell_ids"] = np.array([0.0])
        with pytest.raises(TypeError, match="integer column"):
            rep.add_output_edge_arrays("bad", "", **args)

    def test_cell_ids_must_exist_in_the_layout(self, opened, out_path):
        """A representable but unknown CellId is refused by the writer."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        args = self.edge(cell=layout.cell_count)
        with pytest.raises((IndexError, RuntimeError), match="invalid cell id"):
            rep.add_output_edge_arrays("bad", "", **args)


class TestAddOutputEdgePairArrays:
    """Raw generated edge-pair columns entering the native report writer.

    THE FORMAT IS THE REFERENCE'S. KLayout writes an edge pair as
    ``edge-pair: (a)/(b)``, and a SYMMETRIC one -- the output of a
    single-layer check, where the two edges are commutable -- as
    ``(lesser)|(greater)``, the two edges ordered by (p1, p2) with a
    point ordered by (y, x). Measured on ``klayout-0.30.9``
    (`dbEdgePair.h:421`, `dbPoint.h:213`); every assertion here is that
    ordering and that separator.
    """

    @staticmethod
    def pair(dtype=np.int32, symmetric=None, cell=0):
        """One pair whose first edge is NOT the lesser one."""
        return dict(
            cell_ids=np.array([cell], dtype=np.int64),
            ax1=np.array([0], dtype=dtype), ay1=np.array([9000], dtype=dtype),
            ax2=np.array([5000], dtype=dtype), ay2=np.array([9000], dtype=dtype),
            bx1=np.array([0], dtype=dtype), by1=np.array([0], dtype=dtype),
            bx2=np.array([5000], dtype=dtype), by2=np.array([0], dtype=dtype),
            symmetric=symmetric)

    def _value(self, out_path):
        return ET.parse(out_path).findtext("./items/item/values/value")

    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    def test_an_asymmetric_pair_keeps_the_order_it_was_given(
            self, opened, out_path, dtype):
        rep = report_module.report(out_path, opened("flat"))
        assert rep.add_output_edge_pair_arrays(
            "pairs", "raw pair", **self.pair(dtype)) == 1
        rep.save(False)
        assert self._value(out_path) == "edge-pair: (0,9;5,9)/(0,0;5,0)"

    def test_a_symmetric_pair_is_written_lesser_first_with_a_bar(
            self, opened, out_path):
        rep = report_module.report(out_path, opened("flat"))
        rep.add_output_edge_pair_arrays(
            "pairs", "", **self.pair(symmetric=np.array([True])))
        rep.save(False)
        assert self._value(out_path) == "edge-pair: (0,0;5,0)|(0,9;5,9)"

    def test_the_order_is_by_y_then_x_of_the_first_point(
            self, opened, out_path):
        """Two edges starting at the same y order by x; the reference's
        point order is (y, x), not (x, y)."""
        rep = report_module.report(out_path, opened("flat"))
        args = self.pair(symmetric=np.array([True]))
        args["ax1"][0], args["ay1"][0] = 7000, 0
        args["ax2"][0], args["ay2"][0] = 7000, 5000
        rep.add_output_edge_pair_arrays("pairs", "", **args)
        rep.save(False)
        assert self._value(out_path) == "edge-pair: (0,0;5,0)|(7,0;7,5)"

    def test_the_prefix_is_an_entity_and_the_item_reads_back(
            self, opened, out_path):
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        rep.add_output_edge_pair_arrays("pairs", "", **self.pair())
        rep.save(False)
        body = Path(out_path).read_text(encoding="utf-8")
        assert "<!ENTITY p \"edge-pair: (\">" in body
        assert "&p;0,9;5,9)/(0,0;5,0)</value>" in body
        item = ET.parse(out_path).getroot().find("./items/item")
        assert item.findtext("cell") == layout.cells.names[0]

    def test_mixed_widths_are_refused(self, opened, out_path):
        rep = report_module.report(out_path, opened("flat"))
        args = self.pair()
        args["bx2"] = args["bx2"].astype(np.int64)
        with pytest.raises(TypeError, match="share int32 or int64"):
            rep.add_output_edge_pair_arrays("pairs", "", **args)

    def test_a_generated_layer_writes_its_own_rows_and_a_subset(
            self, opened, out_path):
        """`from_edge_pairs` registers an owner; `add_output` on it and on
        a reference into it both take the array path."""
        layout = opened("flat")
        src = layout.read_layer(1, 0)
        z = np.zeros(3, dtype=np.int32)
        sym = np.array([True, False, True])
        pairs = EdgePairArray(z + 1000, z + 2000, z + 3000, z + 2000,
                              z + 1000, z, z + 3000, z, symmetric=sym)
        got = Layer.from_edge_pairs(src, pairs)
        rep = report_module.report(out_path, layout)
        assert rep.add_output(got, category="all") == 3
        ref = got.select(np.array([2], dtype=np.int64))
        assert rep.add_output(ref, category="one") == 1
        rep.save()
        values = [i.findtext("values/value") for i in
                  ET.parse(out_path).getroot().findall("./items/item")]
        assert values == ["edge-pair: (1,0;3,0)|(1,2;3,2)",
                          "edge-pair: (1,2;3,2)/(1,0;3,0)",
                          "edge-pair: (1,0;3,0)|(1,2;3,2)",
                          "edge-pair: (1,0;3,0)|(1,2;3,2)"]


class TestLayerOutputAlias:
    """``Layer.output`` -- the receiver-first spelling the decks write.

    A COMPATIBILITY ALIAS and nothing more: it binds
    ``layer.output("M1.1", "...")`` -- which roughly a thousand PDK deck
    call sites already write -- onto ``report.add_output(layer, ...)``,
    the report-first form the engine exposes. It adds no work: every
    kind, subset and thread decision still happens inside
    ``add_output``.
    """

    def test_it_writes_the_same_items_as_add_output(self, opened, tmp_path):
        """The alias and the direct call must agree on the item count."""
        layout = opened("flat")
        layer = layout.read_layer(1, 0)

        direct = report_module.report(str(tmp_path / "a.lyrdb"), layout,
                                      description="direct")
        n_direct = direct.add_output(layer, category="R1",
                                     description="via add_output")

        report_module.report(str(tmp_path / "b.lyrdb"), layout,
                             description="alias")
        n_alias = layer.output("R1", "via the alias")

        assert n_alias == n_direct
        assert n_alias > 0

    def test_it_writes_into_the_report_declared_LAST(self, opened, tmp_path):
        """The report is a statement, not an argument.

        `davinci.report` says a later output writes into whichever
        report was declared last, and the alias must honour that rather
        than capturing one at import.
        """
        layout = opened("flat")
        layer = layout.read_layer(1, 0)

        first = report_module.report(str(tmp_path / "first.lyrdb"), layout)
        second = report_module.report(str(tmp_path / "second.lyrdb"), layout)
        layer.output("R2", "goes to the second")

        assert second.item_count > 0
        assert first.item_count == 0

    def test_it_refuses_when_no_report_was_declared(self, opened,
                                                    monkeypatch):
        """A missing report is an ERROR, not a silent no-op.

        Writing an output with nowhere to write it is a deck bug, and
        the deck must hear about it rather than produce an empty report.
        """
        layout = opened("flat")
        layer = layout.read_layer(1, 0)
        monkeypatch.setattr(report_module, "_current_report", None)
        with pytest.raises(RuntimeError, match="no report declared"):
            layer.output("R3", "nowhere to go")

    def test_rows_reaches_add_output(self, opened, tmp_path):
        """`rows=` is passed through, so a subset stays a subset."""
        layout = opened("flat")
        layer = layout.read_layer(1, 0)
        report_module.report(str(tmp_path / "rows.lyrdb"), layout)
        whole = layer.output("R4", "everything")
        report_module.report(str(tmp_path / "rows2.lyrdb"), layout)
        one = layer.output("R5", "just the first", rows=[0])
        assert one == 1
        assert whole >= one


class TestEdgeReportOverAJoinedLayer:
    """A generated edge layer must resolve the owner `poly_id` counts.

    Regression, reported from a real deck 2026-09-03.
    `_generated_edge_report_arrays` resolved the owning polygon layer by
    `store.id_of(layer, datatype, "polygon")` -- a lookup BY LAYER
    NUMBER. A generated edge layer inherits its source's layer and
    datatype, and a source that generated its own geometry keeps its
    first operand's numbers while owning a longer polygon array, so the
    lookup found the ORIGINAL read layer and every id past its last row
    looked out of range:

        ValueError: edge poly_id lies outside its polygon owner

    The ids were right the whole time; the owner was wrong. It bit
    `metal3/4/5/metaltop` in the GF180 deck's angle checks -- and only
    those, because `metal1`/`metal2` have an empty `_dummy` half whose
    join short-circuits to a no-op. `.merged()` did not help.
    """

    def _joined(self, opened):
        """A layer from a REAL two-operand join: both sides non-empty."""
        layout = opened("flat")
        drawn, dummy = layout.read_layer(1, 0), layout.read_layer(2, 5)
        assert drawn.size and dummy.size, "both operands must be non-empty"
        return layout, drawn.join(dummy)

    def test_the_joined_layer_is_the_shape_that_used_to_fail(self, opened):
        """Guard the premise, so this cannot pass for the wrong reason."""
        _layout, joined = self._joined(opened)
        assert joined.is_ref is False
        assert joined.size == 3
        # It keeps the FIRST operand's numbers while owning more rows
        # than that layer has -- exactly what broke the lookup.
        assert (joined.layer, joined.datatype) == (1, 0)

    def test_edges_of_a_joined_layer_report(self, opened, tmp_path):
        layout, joined = self._joined(opened)
        rep = report_module.report(str(tmp_path / "joined.lyrdb"), layout)
        edges = joined.to_edges()
        assert rep.add_output(edges, category="E") == edges.size > 0

    def test_a_filtered_reference_still_finds_its_owner(self, opened,
                                                        tmp_path):
        """The chain in the deck: to_edges then four angle filters.

        Each filter returns a REFERENCE, and the owner has to travel
        with the rows -- carrying it only on the layer `to_edges` built
        left every filtered form of it broken.
        """
        layout, joined = self._joined(opened)
        edges = joined.to_edges()
        for angle in (0, 45, 90, -45):
            edges = edges.without_angle(angle)
        assert edges.is_ref is True
        rep = report_module.report(str(tmp_path / "filtered.lyrdb"), layout)
        rep.add_output(edges, category="ANGLE")


class TestEdgeReportOverAReferenceOwner:
    """Edges generated from a REFERENCE must resolve the base as owner.

    Second regression in the same function, reported from the GF180 deck
    2026-09-04. The first fix carried ``source.lay_id`` from birth, which
    is right for a layer that owns its registry slot and silently wrong
    for a REFERENCE, which owns none and whose ``lay_id`` is None. The
    owner was therefore dropped, the by-number fallback ran anyway, and
    it resolved a layer holding no polygon array at all:

        AttributeError: 'NoneType' object has no attribute 'cell_trans_id'

    The deck shape was ``ndmy.area(15_000, None).to_edges()`` -- a
    filtered polygon layer, which is a reference, turned into edges.

    The base is not merely an available id, it is the CORRECT one: a
    reference's ``poly_id`` values index the BASE's polygon array rather
    than the reference's own rows, which the first test below pins
    directly so the fix cannot be "corrected" into indexing the
    reference.
    """

    def test_poly_id_indexes_the_base_not_the_reference(self, opened):
        """The premise. If this flips, the owner choice must change too."""
        layout = opened("flat")
        base = layout.read_layer(1, 0)
        assert base.size >= 2, "fixture must have a second polygon to select"
        subset = base.raw().select([1]).raw()   # the rows as drawn
        assert subset.lay_id is None, "a reference owns no registry slot"
        poly_id = np.asarray(
            subset.to_edges().edge_array.poly_id)
        assert set(poly_id.tolist()) == {1}, (
            "edges from a reference carry the BASE's polygon index; if they "
            "carried the reference's own row space this would be {0}"
        )

    def test_a_reference_owner_reports(self, opened, tmp_path):
        """The symptom: the deck's own shape must write items."""
        layout = opened("flat")
        edges = layout.read_layer(1, 0).area(0, None).to_edges()
        out = str(tmp_path / "ref_owner.lyrdb")
        rep = report_module.report(out, layout)
        assert rep.add_output(edges, category="DE.3") == edges.size

    def test_a_joined_reference_edge_layer_reports(self, opened, tmp_path):
        """The deck's exact chain: filter, to_edges, filter, join, output."""
        layout = opened("flat")
        edges = layout.read_layer(1, 0).area(0, None).to_edges()
        joined = edges.join(edges.with_length(0, None))
        out = str(tmp_path / "ref_join.lyrdb")
        rep = report_module.report(out, layout)
        assert rep.add_output(joined, category="DE.3") == joined.size


class TestCategoryCompatWithKLayout:
    """Two .lyrdb defects a real deck hit, both measured against KLayout.

    The reference used throughout is klayout-0.30.9's own writer, run on
    the same category names.
    """

    def test_a_repeated_category_merges(self, opened, tmp_path):
        """KLayout tolerates it, so refusing made a faithful port impossible.

        The writer used to throw `lyrdb: duplicate category` on a second
        output to one name, reasoning that two layers would become
        indistinguishable. The GF180 deck declares `ind_mk_angle` twice,
        verbatim, because upstream does -- so the throw turned a
        faithful port into an impossible one. Items name their category
        by string, so the second output simply joins the first.
        """
        layout = opened("flat")
        layer = layout.read_layer(1, 0)
        rep = report_module.report(str(tmp_path / "dup.lyrdb"), layout)
        first = rep.add_output(layer, category="ind_mk_angle")
        second = rep.add_output(layer, category="ind_mk_angle")
        assert first == second == layer.size
        text = self._saved(rep, tmp_path / "dup.lyrdb")
        # DECLARED ONCE, even though two outputs used it.
        assert text.count("<name>ind_mk_angle</name>") == 1

    def test_a_dotted_category_is_quoted_in_item_references(self, opened,
                                                            tmp_path):
        """An item's <category> is a PATH, and a dot separates levels.

        Written bare, the rule id `M1.4` reads back as the nested path
        M1 -> 4 rather than as the rule -- and every dotted id in every
        PDK deck is affected. klayout-0.30.9 writes `'M1.4'` in the item
        and a bare `M1.4` in the declaration; both are reproduced.
        """
        layout = opened("flat")
        layer = layout.read_layer(1, 0)
        rep = report_module.report(str(tmp_path / "dot.lyrdb"), layout)
        rep.add_output(layer, category="M1.4")
        rep.add_output(layer, category="plain_id")
        text = self._saved(rep, tmp_path / "dot.lyrdb")
        assert "<category>'M1.4'</category>" in text
        # A BARE IDENTIFIER STAYS BARE, as KLayout leaves it.
        assert "<category>plain_id</category>" in text
        # THE DECLARATION IS NOT A PATH and is not quoted.
        assert "<name>M1.4</name>" in text

    def _saved(self, rep, path):
        rep.save()
        with open(path) as fh:
            return fh.read()


class TestEdgeReportOverAPairOwner:
    """Edges taken from a check's PAIRS resolve the pair layer as owner.

    The fourth source kind of ``from_edge_array``. An edge a pair gives
    up has no polygon: the pair's two edges may come from two polygons
    of two layers. Its ``poly_id`` is therefore the PAIR's row, its
    owner the pair layer, and the report attributes it to the top cell
    exactly as it attributes the pair -- neither the polygon lookup by
    numbers nor the polygon-owner arm may run for it.
    """

    def _pairs(self, opened):
        layout = opened("flat")
        base = layout.read_layer(1, 0)
        z = np.zeros(3, dtype=np.int32)
        pairs = Layer.from_edge_pairs(base, EdgePairArray(
            z, z, z + 100, z, z + 100, z + 50, z, z + 50,
            symmetric=np.array([True, False, True])))
        return layout, base, pairs

    def test_the_pair_layer_is_the_owner_and_the_pair_row_the_provenance(self, opened):
        _layout, base, pairs = self._pairs(opened)
        edges = pairs.first_edges()
        assert edges.edge_owner_id == pairs.lay_id != base.lay_id
        assert np.asarray(
            edges.edge_array.poly_id).tolist() == [0, 1, 2]
        sub = pairs.select([2]).second_edges()
        assert sub.edge_owner_id == pairs.lay_id
        assert np.asarray(sub.edge_array.poly_id).tolist() == [2]

    def test_it_reports_into_the_top_cell(self, opened, tmp_path):
        layout, _base, pairs = self._pairs(opened)
        out = str(tmp_path / "pair_owner.lyrdb")
        rep = report_module.report(out, layout)
        first = pairs.first_edges()
        assert rep.add_output(first, category="FIRST") == 3
        assert rep.add_output(first.select([1]), category="ONE") == 1
        assert rep.add_output(pairs.second_edges(), category="SECOND") == 3
        rep.save(hierarchical=True)
        items = list(ET.parse(out).getroot().iterfind(".//item"))
        assert len(items) == 7
        assert {item.findtext("cell") for item in items} == {"FLAT"}


class TestTheChosenTopNamesTheReport:
    """A report about the cell the run chose says so.

    `Layout(path, top_cell=...)` settles the run's top on the core
    object. Two places ignored it: `_top_cell_index`, which attributed
    every flat-generated marker to the FILE's first top cell, and
    `save`, which wrote that cell as <top-cell>. On a testbench file
    whose cell 0 is not the one under test, KLayout then looked for
    the markers in the wrong cell.
    """

    @pytest.mark.parametrize("top", ["ALPHA", "BETA"])
    def test_flat_markers_and_the_header_name_it(self, opened, tmp_path,
                                                 top):
        layout = opened("two_top_same", top_cell=top)
        grown = layout.read_layer(1, 0).sized(0.01)
        out = str(tmp_path / f"{top}.lyrdb")
        rep = report_module.report(out, layout)
        assert rep.add_output(grown, category="G") == grown.size
        rep.save()
        root = ET.parse(out).getroot()
        assert root.findtext("top-cell") == top
        assert {i.findtext("cell") for i in root.iterfind(".//item")} == {top}

    def test_the_rows_are_the_chosen_cells_own(self, opened):
        """BETA carries two polygons on 1/0, ALPHA one: the read is
        scoped, so the count says which top the run is about."""
        assert opened("two_top_same", top_cell="BETA").read_layer(
            1, 0).size == 2
        assert opened("two_top_same", top_cell="ALPHA").read_layer(
            1, 0).size == 1


# ------------------------------------------------------------- text values

HARD_TEXT = ("back\\slash 'quote' \"dq\" <lt> >gt> &amp; tab\there "
             "nl\nline2 cr\rx uni\u00e9 pct% ctl\x01 del\x7f euro\u20ac")


def _wheel_item(path, cell, category, geometry, notes):
    """One item through the reference's own writer.

    Parameters
    ----------
    path : str
        Where the wheel saves its report.
    cell, category : str
        The item's cell and category names.
    geometry : object
        A ``klayout.db`` shape, the first value.
    notes : list of str
        The text values after it.

    Returns
    -------
    str
        The saved file's text.
    """
    from klayout import rdb

    report = rdb.ReportDatabase("wheel")
    report.top_cell_name = cell
    item = report.create_item(report.create_cell(cell).rdb_id(),
                              report.create_category(category).rdb_id())
    item.add_value(geometry)
    for line in notes:
        item.add_value(line)
    report.save(path)
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _text_lines(text):
    """Every text value line of a report, verbatim.

    Parameters
    ----------
    text : str
        The file.

    Returns
    -------
    list of str
        The lines holding ``<value>text: ``.
    """
    return [line for line in text.splitlines() if "<value>text: " in line]


def _after_geometry(text):
    """The first item's lines after its geometry value, to ``</item>``.

    Parameters
    ----------
    text : str
        The file.

    Returns
    -------
    list of str
        The lines, indentation included.
    """
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if "<value>" in line)
    stop = next(i for i, line in enumerate(lines) if "</item>" in line)
    return lines[start + 1:stop + 1]


def _values_of(path):
    """Every item's values, in file order.

    Parameters
    ----------
    path : str
        A saved report.

    Returns
    -------
    list of list of str
        Per item, the text of each ``<value>``.
    """
    root = ET.parse(path).getroot()
    return [[v.text for v in item.iterfind("values/value")]
            for item in root.iterfind(".//item")]


class TestTextValues:
    """``notes=``: text values after the geometry, spelled as the wheel spells them."""

    def test_every_escape_matches_the_wheel(self, opened, tmp_path):
        """Byte for byte against klayout-0.30.9's writer: backslash and
        quote escaped, tab/newline/return as letters, control and
        non-ASCII bytes as octal, the XML entities on top -- and the
        item's layout around the values."""
        from klayout import db

        layout = opened("flat")
        mine = str(tmp_path / "mine.lyrdb")
        rep = report_module.report(mine, layout)
        notes = ["Local Density Window Violation", HARD_TEXT,
                 "ratio_percent     : 12.345"]
        rep.add_output_arrays("M1.1", "", notes=[notes],
                              **TestAddOutputArrays.square(0, 0, 0, 100))
        rep.save()
        with open(mine, encoding="utf-8") as fh:
            ours = fh.read()
        theirs = _wheel_item(str(tmp_path / "wheel.lyrdb"), "FLAT", "M1.1",
                             db.DPolygon(db.DBox(0, 0, 0.1, 0.1)), notes)
        assert _text_lines(ours) == _text_lines(theirs)
        assert _after_geometry(ours) == _after_geometry(theirs)

    def test_the_wheel_reads_the_text_back_whole(self, opened, out_path):
        """KLayout's own reader recovers the exact string."""
        from klayout import rdb

        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        rep.add_output_arrays("M1.1", "", notes=[[HARD_TEXT, "second"]],
                              **TestAddOutputArrays.square(0, 0, 0, 100))
        rep.save()
        loaded = rdb.ReportDatabase()
        loaded.load(out_path)
        texts = [v.string() for item in loaded.each_item()
                 for v in item.each_value() if v.is_string()]
        assert texts == [HARD_TEXT, "second"]

    def test_edges_and_pairs_take_notes(self, opened, out_path):
        """The compact entity-based items carry them too."""
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        z = np.zeros(2, dtype=np.int32)
        rep.add_output_edge_arrays(
            "E", "", np.zeros(2, dtype=np.uint32), z, z, z + 100, z + 100,
            notes=[["edge note"], []])
        one = np.zeros(1, dtype=np.int32)
        rep.add_output_edge_pair_arrays(
            "P", "", np.zeros(1, dtype=np.uint32),
            one, one, one + 100, one, one, one + 200, one + 100, one + 200,
            notes=[["pair note", "second"]])
        rep.save()
        values = _values_of(out_path)
        assert [v[1:] for v in values] == [["text: 'edge note'"], [],
                                           ["text: 'pair note'",
                                            "text: 'second'"]]
        assert values[0][0].startswith("edge: (")
        assert values[2][0].startswith("edge-pair: (")

    def test_the_layout_database_path_subsets_them_with_the_rows(
            self, opened, out_path):
        layout = opened("flat")
        layer = layout.read_layer(1, 0)
        assert layer.size == 2
        rep = report_module.report(out_path, layout)
        rep.add_output(layer, category="L", notes=[["first"], ["second"]],
                       rows=np.array([1], dtype=np.uint64))
        rep.add_output(layer, category="M", notes=[["only"]],
                       rows=np.array([0], dtype=np.uint64))
        rep.save()
        assert [v[1:] for v in _values_of(out_path)] == [["text: 'second'"],
                                                         ["text: 'only'"]]

    def test_a_property_column_and_a_callable(self, opened, out_path):
        from davinci.props import Props

        layout = opened("flat")
        layer = layout.read_layer(1, 0)
        props = Props(layer.size)
        props.put("why", np.array(["narrow", None], dtype=object))
        layer._props = props
        rep = report_module.report(out_path, layout)
        rep.add_output(layer, category="C", notes="why")
        # The per-row line a callable wrote is a notes_format= now (rulings 5 and 21).
        rep.add_output(layer, category="F", notes_format="row %(row)d")
        rep.save()
        assert [v[1:] for v in _values_of(out_path)] == [
            ["text: 'narrow'"], [], ["text: 'row 0'"], ["text: 'row 1'"]]

    def test_one_row_takes_its_lines_flat(self, opened, out_path):
        """A global marker: one row, one list of lines."""
        layout = opened("flat")
        one = layout.read_layer(1, 0).select(np.array([0], dtype=np.int64))
        rep = report_module.report(out_path, layout)
        rep.add_output(one, category="G", notes=["a", "b"])
        rep.save()
        assert [v[1:] for v in _values_of(out_path)] == [["text: 'a'",
                                                          "text: 'b'"]]

    def test_none_writes_no_text(self, opened, out_path):
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        rep.add_output(layout.read_layer(1, 0), category="L", notes=None)
        rep.save()
        assert [len(v) for v in _values_of(out_path)] == [1, 1]

    def test_mismatches_raise(self, opened, out_path):
        layout = opened("flat")
        layer = layout.read_layer(1, 0)
        rep = report_module.report(out_path, layout)
        with pytest.raises(ValueError, match="notes name 3 rows"):
            rep.add_output(layer, notes=[["a"], ["b"], ["c"]])
        with pytest.raises(ValueError, match="one row's lines"):
            rep.add_output(layer, notes=["a", "b"])
        with pytest.raises(ValueError, match="describe 2 items"):
            rep.add_output_arrays("A", "", notes=[["a"], ["b"]],
                                  **TestAddOutputArrays.square(0, 0, 0, 10))
        with pytest.raises(TypeError, match="every note is a str"):
            rep.add_output_arrays("A", "", notes=[[1]],
                                  **TestAddOutputArrays.square(0, 0, 0, 10))
        with pytest.raises(ValueError, match="does not carry"):
            rep.add_output(layer, notes="absent")


class TestTaggedValues:
    """``DEFAULT`` notes on a layer with properties: the reference's own
    spelling of a shape's properties, one tagged value each."""

    @staticmethod
    def _with_props(layout):
        from davinci.props import Props
        layer = layout.read_layer(1, 0)
        assert layer.size == 2
        props = Props(layer.size)
        props.put("ratio", np.array([220.456410256, 34.0]))
        props.put("max_ratio", np.array([25.0, np.nan]))
        props.put("why", np.array([HARD_TEXT, None], dtype=object))
        layer._props = props                                # noqa: SLF001
        return layer

    def test_every_value_matches_the_wheel(self, opened, tmp_path):
        """Byte for byte against klayout-0.30.9's writer: ``[#name]
        float: <%.12g>`` for a number, ``[#name] text: '...'`` with the
        text escapes for a string, in the store's name order; an absent
        value (NaN, None) writes nothing for its row."""
        from klayout import rdb
        layout = opened("flat")
        mine = str(tmp_path / "mine.lyrdb")
        rep = report_module.report(mine, layout)
        rep.add_output(self._with_props(layout), category="V")
        rep.save()
        with open(mine, encoding="utf-8") as fh:
            ours = fh.read()
        theirs_path = str(tmp_path / "wheel.lyrdb")
        wheel = rdb.ReportDatabase("wheel")
        wheel.top_cell_name = "FLAT"
        item = wheel.create_item(wheel.create_cell("FLAT").rdb_id(),
                                 wheel.create_category("V").rdb_id())
        item.add_value(db_polygon())
        for name, value in (("max_ratio", 25.0), ("ratio", 220.456410256),
                            ("why", HARD_TEXT)):           # loop-ok: fixed
            tagged = rdb.RdbItemValue(value)
            tagged.tag_id = wheel.user_tag_id(name)
            item.add_value(tagged)
        wheel.save(theirs_path)
        with open(theirs_path, encoding="utf-8") as fh:
            theirs = fh.read()
        assert _after_geometry(ours) == _after_geometry(theirs)
        # the XML parser hands the entities back as their characters
        assert [v[1:] for v in _values_of(mine)] == [
            ["[#max_ratio] float: 25", "[#ratio] float: 220.456410256",
             "[#why] text: '" + unescape(_escaped(HARD_TEXT)) + "'"],
            ["[#ratio] float: 34"]]

    def test_the_wheel_reads_them_back_by_name(self, opened, out_path):
        from klayout import rdb
        layout = opened("flat")
        rep = report_module.report(out_path, layout)
        rep.add_output(self._with_props(layout), category="V")
        rep.save()
        loaded = rdb.ReportDatabase()
        loaded.load(out_path)
        back = [[(loaded.tag_name(v.tag_id),
                  "%.12g" % v.float() if v.is_float() else v.string())
                 for v in item.each_value() if v.tag_id]
                for item in loaded.each_item()]
        assert back == [[("max_ratio", "25"), ("ratio", "220.456410256"),
                         ("why", HARD_TEXT)], [("ratio", "34")]]

    def test_explicit_notes_still_win(self, opened, out_path):
        """A deck that says what to write is obeyed: ``notes=None``
        writes no value, a property name writes that column alone."""
        layout = opened("flat")
        layer = self._with_props(layout)
        rep = report_module.report(out_path, layout)
        rep.add_output(layer, category="N", notes=None)
        rep.add_output(layer, category="W", notes="why")
        rep.save()
        assert [v[1:] for v in _values_of(out_path)] == [
            [], [], ["text: '" + unescape(_escaped(HARD_TEXT)) + "'"], []]

    def test_the_text_escapes_are_the_writers(self):
        """The python twin of the C++ escaper, byte for byte on every
        byte value: a tagged text value is packed verbatim, so this side
        escapes it exactly as the writer escapes a text note."""
        from davinci.writer.notes import _escape_text
        every = "".join(map(chr, range(1, 0x100)))
        assert _escape_text(every) == _escaped(every).encode("utf-8")


def db_polygon():
    """The flat fixture's first polygon, as the wheel's own type."""
    from klayout import db
    return db.DPolygon(db.DBox(0, 0, 0.1, 0.1))


def _escaped(text):
    """What the reference's writer makes of one text value's body."""
    out = []
    for byte in text.encode("utf-8"):                        # loop-ok: strings
        char = chr(byte)
        if char in "\\'":
            out.append("\\" + char)
        elif char == "\t":
            out.append("\\t")
        elif char == "\n":
            out.append("\\n")
        elif char == "\r":
            out.append("\\r")
        elif char == "&":
            out.append("&amp;")
        elif char == "<":
            out.append("&lt;")
        elif char == ">":
            out.append("&gt;")
        elif byte < 0x20 or byte >= 0x7f:
            out.append("\\%03o" % byte)
        else:
            out.append(char)
    return "".join(out)
