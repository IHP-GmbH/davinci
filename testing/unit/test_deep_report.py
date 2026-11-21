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
"""The report over answers that own no registered rows.

THE DEFECT THIS PINS: an EMPTY answer whose owner never registered --
``merged()`` over a reference that kept nothing, on a hierarchical
layout -- reached the report's layout-database arm, which wrote EVERY
stored polygon of the layer's numbers as the rule's items. On the
GF180 deck's ``comp.gds`` that was 445 items for NAT.11, whose answer
is empty. The writer now asks whether the owner is the database's,
not whether some record says "original".
"""

import numpy as np
import pytest


def _items(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read().count("<item>")


@pytest.mark.parametrize("name", ["promo", "skiplev"])
def test_an_empty_merged_reference_writes_no_items(opened, tmp_path, name):
    import davinci.report as report_module

    layout = opened(name)
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    nothing = layer.select(np.zeros(0, dtype=np.int64))
    empty = nothing.merged()
    assert empty.size == 0
    out = str(tmp_path / "empty.lyrdb")
    rep = report_module.report(out, layout, "empty answers")
    assert rep.add_output(nothing, category="ref") == 0
    assert rep.add_output(empty, category="merged") == 0
    assert rep.add_output(nothing.merged().merged(), category="twice") == 0
    rep.save()
    assert _items(out) == 0


def test_a_hand_built_deep_owner_projects_when_reported(opened, tmp_path):
    """The other half of the same test: an UNREGISTERED owner whose
    rows are deep is projected through its placements and written in
    the TOP frame -- the same items a flat-generated twin of the same
    rows writes -- not in its cells' frames."""
    import davinci.report as report_module
    from davinci._native_builders import attributed_owner

    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    picked = layer.select(np.arange(min(3, int(layer.size))))
    hand = attributed_owner(picked, "test")
    assert hand.lay_id is None and hand._deep_rows  # noqa: SLF001
    fl = hand.flatten()
    twin = type(layer).from_rings(layer, fl.x, fl.y,
                                  np.asarray(fl.sizes).astype(np.int64))
    out = str(tmp_path / "hand.lyrdb")
    rep = report_module.report(out, layout, "hand-built")
    n_hand = rep.add_output(hand, category="hand")
    n_twin = rep.add_output(twin, category="twin")
    rep.save()
    assert n_hand == n_twin == twin.size
    assert _items(out) == 2 * n_twin
    assert sorted(_values(out, "hand")) == sorted(_values(out, "twin"))


def _parsed_items(path):
    """Every item as ``(category, cell, value)`` -- through an XML
    parser, because the writer folds repeated category/cell pairs into
    DTD entities that a regex over the text never sees."""
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    out = []
    for item in root.iter("item"):
        cat = (item.findtext("category") or "").replace("'", "")
        cell = item.findtext("cell") or ""
        value = item.findtext("values/value") or ""
        out.append((cat, cell, value))
    return out


def _values(path, category):
    return [v for c, _cell, v in _parsed_items(path) if c == category]


def _cells_of(path, category):
    return [cell for c, cell, _v in _parsed_items(path) if c == category]


@pytest.mark.parametrize("name", ["promo", "skiplev"])
def test_flat_generated_rows_are_the_top_cells(opened, tmp_path, name):
    """A flat command's polygon answer, and the edges taken from one,
    are in the TOP frame; the report attributes them to the top cell,
    never to the cell of variant zero (whose placement would move
    them). A reference over stored rows keeps its per-cell
    attribution, and a deep-generated answer projects to the top."""
    import davinci.report as report_module

    layout = opened(name)
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    fl = layer.flatten()
    twin = type(layer).from_rings(layer, fl.x, fl.y,
                                  np.asarray(fl.sizes).astype(np.int64))
    top = layout.top_cell
    out = str(tmp_path / "attrib.lyrdb")
    rep = report_module.report(out, layout, "attribution")
    n_poly = rep.add_output(twin, category="flatpoly")
    n_edge = rep.add_output(twin.to_edges(), category="flatedge")
    n_sel = rep.add_output(twin.with_area(0.0, None), category="flatsel")
    n_deep = rep.add_output(layer.merged(), category="deep")
    n_ref = rep.add_output(layer.select(np.arange(int(layer.size))),
                           category="stored")
    rep.save()
    # a selection names the MERGED rows, and writes that many
    assert n_poly == twin.size and n_edge > 0 and n_sel == twin.merged().size
    assert n_deep > 0 and n_ref == layer.size
    assert set(_cells_of(out, "flatpoly")) == {top}
    assert set(_cells_of(out, "flatedge")) == {top}
    assert set(_cells_of(out, "flatsel")) == {top}
    assert set(_cells_of(out, "deep")) == {top}
    assert len(set(_cells_of(out, "stored"))) > 1
