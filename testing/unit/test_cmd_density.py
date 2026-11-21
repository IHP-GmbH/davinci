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
"""``with_density`` -- the option spellings, and the refusals.

THE ORACLE REPLAY IS ``test_flatoracle_with_density.py``; this is the
half that is about the CALL. The reference spells the scan's options as
MARKERS -- ``tile_size(20.um)``, ``tile_step``, ``tile_boundary`` -- and
the ported decks spell the same options as keywords; both must answer
the same windows, and a scan missing its ``tile_size`` must be refused
rather than given a default nobody chose.
"""

from fractions import Fraction
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import _cmddensity as cx
import davinci.report as report_module

ORACLE = cx.load()


@pytest.fixture(scope="module", params=cx.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module."""
    root = tmp_path_factory.mktemp("g11dr" + request.param)
    return cx.receivers(ORACLE, cx.opened(ORACLE, str(root), request.param))


# ------------------------------------------------------------- the refusals

def test_tile_size_is_required(case):
    with pytest.raises(TypeError, match="needs tile_size"):
        case["a"].with_density(0.0, 1.0)


def test_a_step_larger_than_the_size_is_refused(case):
    with pytest.raises(ValueError, match="leaves gaps"):
        case["a"].with_density(0.0, 1.0, tile_size=4, tile_step=8)


def test_a_non_positive_tile_is_refused(case):
    with pytest.raises(ValueError, match="positive tile_size"):
        case["a"].with_density(0.0, 1.0, tile_size=0)


def test_padding_ignore_needs_a_boundary(case):
    with pytest.raises(TypeError, match="needs tile_boundary"):
        case["a"].with_density(0.0, 1.0, tile_size=4, padding="ignore")


def test_an_unknown_option_is_refused(case):
    with pytest.raises(TypeError, match="unexpected keyword"):
        case["a"].with_density(0.0, 1.0, tile_size=4, tile_shape=3)
    with pytest.raises(TypeError, match="'zero' or 'ignore'"):
        case["a"].with_density(0.0, 1.0, tile_size=4, padding="wrap")


def test_an_edge_receiver_has_no_density(case):
    with pytest.raises(TypeError):
        case["a"].to_edges().with_density(0.0, 1.0, tile_size=4)


def test_the_markers_and_the_keywords_are_one_call(case):
    """The reference spells the options as markers and the ported decks
    spell them as keywords; both must answer the same windows."""
    import davinci

    marked = case["a"].with_density(0.0, 0.25, davinci.tile_size(4),
                                    davinci.tile_origin(0, 0),
                                    davinci.tile_count(5, 5))
    keyed = case["a"].with_density(0.0, 0.25, tile_size=4,
                                   tile_origin=(0, 0), tile_count=(5, 5))
    assert cx.rings_of(marked) == cx.rings_of(keyed)


def test_a_range_pair_is_the_two_bounds(case):
    """`with_density((min, max), ...)` is Python's spelling of the Ruby
    range the reference takes."""
    paired = case["a"].with_density((0.0, 0.25), tile_size=4,
                                    tile_origin=(0, 0), tile_count=(5, 5))
    apart = case["a"].with_density(0.0, 0.25, tile_size=4,
                                   tile_origin=(0, 0), tile_count=(5, 5))
    assert cx.rings_of(paired) == cx.rings_of(apart)


# ------------------------------------------------- what the windows carry

WINDOW = dict(tile_size=4, tile_origin=(0, 0), tile_count=(5, 5))
BANDS = {Fraction(0), Fraction(1, 4), Fraction(9, 16)}
NAMES = ["density_den2", "density_hi_ppm", "density_lo_ppm",
         "density_mode", "density_num2"]


def _ratios(layer):
    """Every window's density as the exact fraction of its window.

    Parameters
    ----------
    layer : Layer
        A density result.

    Returns
    -------
    list of Fraction
        ``num2 / den2`` per window.
    """
    num2 = layer._props.column("density_num2").tolist()
    den2 = layer._props.column("density_den2").tolist()
    return [Fraction(int(n), int(d)) for n, d in zip(num2, den2)]


def _f3(value):
    """``%.3f`` of an exact value, independently of the engine's formatter.

    Parameters
    ----------
    value : Fraction
        Exactly representable in binary, as every value here is.

    Returns
    -------
    str
        Three decimals.
    """
    return f"{float(value):.3f}"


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


def _saved(case, tmp_path, name, layer, **kwargs):
    """Write one density result and read its items back.

    Parameters
    ----------
    case : dict
        The module's receivers.
    tmp_path : pathlib.Path
        Where the report goes.
    name : str
        The file name.
    layer : Layer
        The density result.
    **kwargs
        Forwarded to ``output``.

    Returns
    -------
    list of list of str
        The items' values.
    """
    out = str(tmp_path / name)
    rep = report_module.report(out, case["a"].layout)
    layer.output("R", "density", **kwargs)
    rep.save()
    return _values_of(out)


def test_the_windows_carry_their_measurements(case):
    """Five NUMBER columns, one value per window, the scan's own integers:
    every window of the corpus lies in one band, so its density is one
    of the three fractions and nothing between."""
    got = case["a"].with_density(0.0, 1.0, **WINDOW)
    props = got._props
    assert props.names() == NAMES
    assert got.size == 25
    assert props.column("density_den2").tolist() == [2 * 4000 * 4000] * 25
    assert set(_ratios(got)) <= BANDS
    assert props.column("density_lo_ppm").tolist() == [0] * 25
    assert props.column("density_hi_ppm").tolist() == [1_000_000] * 25
    assert props.column("density_mode").tolist() == [0] * 25


def test_the_integers_are_the_covered_area(case):
    """``density_num2`` is twice the material's area inside the window."""
    got = case["a"].with_density(0.0, 1.0, **WINDOW)
    window = got.select(np.array([7], dtype=np.int64))
    inside = case["a"] & window
    assert int(got._props.column("density_num2")[7]) == \
        2 * int(inside.area().value)


def test_without_density_marks_the_mode_and_keeps_the_bounds(case):
    got = case["a"].without_density(0.25, 1.0, **WINDOW)
    assert got.size > 0
    assert got._props.column("density_mode").tolist() == [1] * got.size
    assert got._props.column("density_lo_ppm").tolist() == \
        [250_000] * got.size


def test_the_measurements_follow_a_selection(case):
    got = case["a"].with_density(0.0, 1.0, **WINDOW)
    sub = got.select(np.array([2, 5, 11], dtype=np.int64))
    assert sub._props.column("density_num2").tolist() == \
        got._props.column("density_num2")[[2, 5, 11]].tolist()


def test_an_empty_scan_still_carries_the_columns(case):
    """A 1x1 grid answers nothing, with the same five names."""
    got = case["a"].with_density(0.0, 1.0, tile_size=40)
    assert got.size == 0
    assert got._props.names() == NAMES


# --------------------------------------------- the block the report writes

def test_a_min_rule_writes_the_reference_decks_block(case, tmp_path):
    """``with_density(0, L)`` is a min rule at L, as the decks spell it:
    eight lines per window, every number from the window's integers."""
    got = case["a"].with_density(0.0, 0.25, **WINDOW)
    items = _saved(case, tmp_path, "min.lyrdb", got)
    assert len(items) == got.size > 0
    assert {len(v) for v in items} == {9}
    ratio = _ratios(got)[0]
    gap = Fraction(1, 4) - ratio
    pts = np.asarray(got.vertices_of(0), dtype=np.int64)
    box = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    x1, y1, x2, y2 = (_f3(Fraction(int(v), 1000)) for v in box)
    assert items[0][1:] == [
        "text: 'Local Density Window Violation'",
        f"text: 'window_bbox_um    : ({x1},{y1}) - ({x2},{y2})'",
        "text: 'window_area_um2   : 16.000'",
        f"text: 'layer_area_um2    : {_f3(ratio * 16)}'",
        f"text: 'ratio_percent     : {_f3(ratio * 100)}'",
        "text: 'limit_percent     : 25.000 (min)'",
        f"text: 'gap_percent       : {_f3(gap * 100)} (below limit)'",
        f"text: 'area_gap_um2      : {_f3(gap * 16)}'",
    ]


def test_a_max_rule_names_the_upper_bound(case, tmp_path):
    """``with_density(L, 1)`` is a max rule at L."""
    got = case["a"].with_density(0.5625, 1.0, **WINDOW)
    items = _saved(case, tmp_path, "max.lyrdb", got)
    assert len(items) == got.size > 0
    assert items[0][6] == "text: 'limit_percent     : 56.250 (max)'"
    assert items[0][7].endswith("(above limit)'")


def test_without_density_names_the_bound_the_window_crossed(case, tmp_path):
    """Below the band's floor: the floor, as a minimum, and the whole
    distance to it as the gap."""
    got = case["a"].without_density(0.25, 1.0, **WINDOW)
    items = _saved(case, tmp_path, "out.lyrdb", got)
    assert len(items) == got.size > 0
    assert {v[6] for v in items} == {"text: 'limit_percent     : 25.000 (min)'"}
    assert {v[7] for v in items} == {
        "text: 'gap_percent       : 25.000 (below limit)'"}


def test_none_writes_the_bare_window(case, tmp_path):
    got = case["a"].with_density(0.0, 0.25, **WINDOW)
    items = _saved(case, tmp_path, "bare.lyrdb", got, notes=None)
    assert {len(v) for v in items} == {1}


def test_a_deck_may_replace_the_block(case, tmp_path):
    got = case["a"].with_density(0.0, 0.25, **WINDOW)
    items = _saved(case, tmp_path, "own.lyrdb", got,
                   notes=lambda row: [f"window {row}"])
    assert [v[1:] for v in items] == [[f"text: 'window {k}'"]
                                      for k in range(got.size)]


def test_the_block_follows_a_selection(case, tmp_path):
    """A deck that filters the windows keeps their numbers."""
    got = case["a"].with_density(0.0, 0.25, **WINDOW)
    sub = got.select(np.array([1, 3], dtype=np.int64))
    whole = _saved(case, tmp_path, "whole.lyrdb", got)
    part = _saved(case, tmp_path, "part.lyrdb", sub)
    assert part == [whole[1], whole[3]]
