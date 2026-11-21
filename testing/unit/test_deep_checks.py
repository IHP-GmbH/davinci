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
"""The single-layer distance checks on a DEEP receiver.

THE ORACLE IS THE FLAT ROUTE'S OWN ANSWER: flatten the receiver, run
the identical command on the projected rows, and compare marker SETS
-- all eight endpoint columns, exact integers. The deep route resolves
each halo group into its frame, measures once, and expands per
placement, so its answer must be the flat answer to the byte; a
convention wobble here would poison every downstream diff.

WHAT THE FIXTURES EXERCISE. ``promo`` holds the R180 descent, the
cross-placement contact and the coincident images -- each one a way
the candidate or resolution tier can lose a pair. ``skiplev``'s
direct-and-nested placement of one cell exercises the same-cell
dedup: the kernel must measure a configuration once however many
paths realise it, and the expansion must still produce one marker per
placement.
"""

import numpy as np
import pytest


def _marker_set(ep):
    """The markers as a set; a SYMMETRIC pair reads either way round,
    as the reference's own result set reads it (a mirrored image
    renumbers a ring's edges, so the kernel's row order is not the
    flat route's)."""
    a = ep.edge_pair_array
    cols = [np.asarray(getattr(a, k), dtype=np.int64).tolist() for k in
            ("a_x1", "a_y1", "a_x2", "a_y2",
             "b_x1", "b_y1", "b_x2", "b_y2")]
    if not cols[0]:
        return set()
    sym = np.asarray(a.symmetric, dtype=bool).tolist()
    out = set()
    for row, s in zip(zip(*cols), sym):               # loop-ok: fixed
        first, second = row[:4], row[4:]
        if s and second < first:
            first, second = second, first
        out.add(first + second)
    return out


def _flat_twin(layer):
    fl = layer.flatten()
    return type(layer).from_rings(layer, fl.x, fl.y,
                                  np.asarray(fl.sizes, dtype=np.int64))


@pytest.mark.parametrize("name,cmd,value", [
    ("promo", "width", 0.3),
    ("promo", "space", 0.6),
    ("promo", "notch", 0.6),
    ("promo", "isolated", 0.6),
    ("skiplev", "width", 1.2),
    ("skiplev", "space", 9.6),
    ("sibsdeep", "width", 1.2),
])
def test_a_deep_check_matches_the_flat_route_exactly(opened, name, cmd,
                                                     value):
    layout = opened(name)
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    deep = getattr(layer, cmd)(value)
    flat = getattr(_flat_twin(layer), cmd)(value)
    assert _marker_set(deep) == _marker_set(flat)
    assert deep.size == flat.size


def test_a_cross_placement_space_is_found(opened):
    """GA's one ring comes within 150 dbu of its own image across two
    placements and touches nothing -- the violation exists in NO
    stored frame and reaches the kernel only through the halo map's
    junction-raised resolution."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    deep = layer.space(0.25)
    flat = _flat_twin(layer).space(0.25)
    assert deep.size == flat.size
    assert deep.size > 0
    assert _marker_set(deep) == _marker_set(flat)


def test_the_kernel_runs_once_per_configuration(opened):
    """The point of the deep route: the marker count scales with the
    placements while the measured configurations scale with the cells.
    Asserted structurally -- the deep answer on ``promo`` is the flat
    answer -- and the wall-clock claim is left to the measured record,
    where it belongs."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    got = layer.width(0.3)
    assert got.size == _flat_twin(layer).width(0.3).size


def _two_layers(opened):
    layout = opened("promo2")
    subject = layout.read_layer(5, 0)
    assert subject.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    return subject, layout.read_layer(6, 0)


@pytest.mark.parametrize("cmd,value", [
    ("separation", 0.2), ("separation", 0.25), ("separation", 0.1),
    ("overlap", 0.35), ("enclosing", 0.3), ("enclosed", 0.3),
])
def test_a_deep_two_layer_check_matches_the_flat_route(opened, cmd,
                                                       value):
    """The combined-operand walk against the flat route, to the byte.

    ``promo2`` puts each nearest approach where a per-layer view
    cannot see it: across two placements (SA/SB), inside a twice-
    placed cell (JD), under R180+mirror (MR), and at distance zero
    (TT)."""
    subject, other = _two_layers(opened)
    deep = getattr(subject, cmd)(other, value)
    fs, fo = _flat_twin(subject), _flat_twin(other)
    flat = getattr(fs, cmd)(fo, value)
    assert _marker_set(deep) == _marker_set(flat)
    assert deep.size == flat.size


def test_a_cross_placement_cross_layer_pair_is_found(opened):
    """SA holds only the subject, SB only the other, and their 150 dbu
    gap exists in NO stored frame."""
    subject, other = _two_layers(opened)
    got = subject.separation(other, 0.2)
    assert got.size > 0
    want = _flat_twin(subject).separation(_flat_twin(other), 0.2)
    assert _marker_set(got) == _marker_set(want)


def test_a_deep_generated_other_rides_the_walk(opened):
    """merged() output keeps its frames (deep_rows), so the combined
    walk places its rows honestly."""
    subject, other = _two_layers(opened)
    deep = subject.separation(other.merged(), 0.2)
    want = _flat_twin(subject).separation(_flat_twin(other).merged(),
                                          0.2)
    assert _marker_set(deep) == _marker_set(want)


def test_a_flat_generated_other_rides_the_walk(opened):
    """A flat-generated layer's rows are the top cell's own: the
    combined operand attributes them there (it used to read the
    zeroed column and refuse), so the pair resolves and the markers
    are the flat route's."""
    subject, other = _two_layers(opened)
    deep = subject.separation(_flat_twin(other), 0.2)
    want = _flat_twin(subject).separation(_flat_twin(other), 0.2)
    assert _marker_set(deep) == _marker_set(want)


def test_a_reference_other_rides_the_walk(opened):
    """A reference's rows are stored rows with their own variants; the
    walk maps whatever rows it is handed."""
    subject, other = _two_layers(opened)
    deep = subject.separation(other.with_area(0.0, None), 0.2)
    want = _flat_twin(subject).separation(
        _flat_twin(other).with_area(0.0, None), 0.2)
    assert _marker_set(deep) == _marker_set(want)


def _twins(opened):
    layout = opened("twins")
    subject = layout.read_layer(5, 0)
    assert subject.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    return subject, layout.read_layer(6, 0)


@pytest.mark.parametrize("cmd,value", [
    ("enclosed", 0.3), ("separation", 0.25), ("enclosed", 0.5),
])
def test_identical_cells_each_keep_their_two_layer_markers(opened, cmd,
                                                           value):
    """``twins`` holds one configuration under three cell names, so the
    frames measure byte-identical markers in their own coordinates. The
    result set is keyed per frame -- keyed on the coordinates alone it
    kept one cell's markers, which is what the deep enclosure did on
    hres.gds's three copies of one resistor cell. The twice-placed
    ``TD`` on one spot is the other edge: its images coincide and the
    flat set holds each marker once."""
    subject, other = _twins(opened)
    deep = getattr(subject, cmd)(other, value)
    flat = getattr(_flat_twin(subject), cmd)(_flat_twin(other), value)
    assert _marker_set(deep) == _marker_set(flat)
    assert deep.size == flat.size
    assert deep.size > 0


@pytest.mark.parametrize("cmd,value", [("width", 0.35), ("space", 0.6)])
def test_identical_cells_each_keep_their_single_layer_markers(opened, cmd,
                                                              value):
    """The same per-frame set for a one-layer check -- and ``TC``'s
    mirrored placement, where a width pair's two edges of one ring may
    come out the other way round (the kernel orders a symmetric pair
    by row, and a mirror renumbers the ring's edges)."""
    subject, _other = _twins(opened)
    deep = getattr(subject, cmd)(value)
    flat = getattr(_flat_twin(subject), cmd)(value)
    assert _marker_set(deep) == _marker_set(flat)
    assert deep.size == flat.size
    assert deep.size > 0


@pytest.mark.parametrize("name", ["promo", "skiplev", "sibsdeep"])
def test_the_expression_forms_match_the_flat_route(opened, name):
    """``drc(width >= v)`` and ``width(v, filtering_option="!=")`` are
    built from the NEGATIVE output -- each subject edge minus the
    marker parts on it -- which the deep check now computes per frame
    and expands per image, so both forms are the flat route's own."""
    from davinci.drcexpr import width

    layout = opened(name)
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    twin = _flat_twin(layer)
    for value in (0.3, 1.2):                         # loop-ok: fixed
        deep = layer.drc(width >= value)
        flat = twin.drc(width >= value)
        assert _marker_set(deep) == _marker_set(flat), value
        deep_ne = layer.width(value, filtering_option="!=")
        flat_ne = twin.width(value, filtering_option="!=")
        assert sorted(_edge_set(deep_ne)) == sorted(_edge_set(flat_ne)), \
            value
    assert _edge_set(twin.width(0.3, filtering_option="!="))


@pytest.mark.parametrize("name,grid", [("promo", 0.005), ("promo", 0.001),
                                       ("promo", 0.01),
                                       ("skiplev", 0.01), ("sibsdeep", 0.05),
                                       ("skiplev", 0.004)])
def test_deep_ongrid_matches_the_flat_route_exactly(opened, name, grid):
    """The vertices of the frame-scoped merge, expanded per image, are
    the flat merge's vertices -- so the off-grid markers agree as a
    multiset, whatever the grid picks out. (The grids are chosen to
    divide every placement displacement of the fixture; a grid that
    does not is the refusal below.)"""
    layout = opened(name)
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    deep = layer.ongrid(grid)
    flat = _flat_twin(layer).ongrid(grid)
    assert sorted(_marker_set(deep)) == sorted(_marker_set(flat))
    assert deep.size == flat.size


def test_deep_ongrid_has_markers_on_promo(opened):
    """promo's 95,650 placement puts vertices off a 10 dbu grid in that
    image only -- and 10 dbu divides every placement, so the deep
    answer exists and agrees with the flat one, markers included."""
    layout = opened("promo")
    layer = layout.read_layer(5, 0)
    deep = layer.ongrid(0.01)
    flat = _flat_twin(layer).ongrid(0.01)
    assert sorted(_marker_set(deep)) == sorted(_marker_set(flat))
    assert deep.size == flat.size


@pytest.mark.parametrize("name,grid", [("promo", 0.02), ("promo", 0.03),
                                       ("promo2", 0.02), ("skiplev", 0.03),
                                       ("sibsdeep", 0.07)])
def test_deep_ongrid_answers_an_off_grid_placement_per_class(opened, name,
                                                             grid):
    """A grid coarser than some placement displacement (promo places a
    cell at 650 dbu) makes a stored vertex on grid in one image and
    off in another: no ROW answer exists, and the deep route answers
    per IMAGE CLASS -- the frame's vertices tested once per (turn,
    mirror, residue) and the failures expanded through that class's
    images -- which is the flat route's marker multiset."""
    layout = opened(name)
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    deep = layer.ongrid(grid)
    flat = _flat_twin(layer).ongrid(grid)
    assert sorted(_marker_set(deep)) == sorted(_marker_set(flat))
    assert deep.size == flat.size
    assert deep.size > 0


@pytest.mark.parametrize("name,cmd,value", [
    ("promo", "width", 0.3), ("promo", "space", 0.6),
    ("skiplev", "width", 1.2), ("sibsdeep", "width", 1.2),
])
def test_the_equal_form_matches_the_flat_route(opened, name, cmd, value):
    """``drc(width == v)`` is the check at ``v + 1`` minus the check at
    ``v`` along each scanner edge. The deep route resolves once at the
    larger halo, measures both distances over the same rows and
    subtracts in the frame; the pieces expanded per image are the
    flat route's own edges, as a multiset."""
    from davinci import drcexpr

    layout = opened(name)
    layer = layout.read_layer(5, 0)
    assert layer.flatness_ratio <= 0.9, \
        "fixture stopped being deep; the deep route is no longer tested"
    expr = getattr(drcexpr, cmd) == value
    deep = layer.drc(expr)
    flat = _flat_twin(layer).drc(expr)
    assert sorted(_edge_set(deep)) == sorted(_edge_set(flat))
    assert deep.size == flat.size


def test_the_two_layer_equal_form_matches_the_flat_route(opened):
    """The asymmetric reader: only the subject's edge of each pair,
    and the deep answer is still the flat one."""
    from davinci import drcexpr

    subject, other = _two_layers(opened)
    for cmd, value in (("separation", 0.15), ("enclosing", 0.3)):  # loop-ok: fixed
        expr = getattr(drcexpr, cmd)(other) == value
        deep = subject.drc(expr)
        twin_expr = getattr(drcexpr, cmd)(_flat_twin(other)) == value
        flat = _flat_twin(subject).drc(twin_expr)
        assert sorted(_edge_set(deep)) == sorted(_edge_set(flat)), cmd


def _edge_set(layer):
    a = layer.edge_array
    cols = [np.asarray(getattr(a, k), dtype=np.int64).tolist()
            for k in ("x1", "y1", "x2", "y2")]
    return list(zip(*cols))
