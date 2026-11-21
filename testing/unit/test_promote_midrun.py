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
"""A layer read BEFORE a mid-run int64 promotion still answers right after it.

A GDS opens int32; a read that meets a coordinate past the narrow bound
(2**29) widens every table of the run to int64. A layer read earlier holds
zero-copy views of its int32 columns, and so does everything derived from
it -- so the promotion must not free the buffers under them. It used to:
the via read first came back as released heap, ``via & line`` was empty
where KLayout 0.30.9 has a 1 x 1 square, and nothing raised.

Held here against KLayout 0.30.9, on the C++ route, with the hierarchical
driver on and off, on a one-cell design and on the same shapes placed
through a child cell twice:

* ``via & line`` in both read orders, at line pitches ``1 << 18`` (the run
  stays int32), ``1 << 20`` and ``1 << 21`` (it promotes);
* a deck-like sequence -- two layers read, and a gate, a diffusion and a
  sized poly derived, all BEFORE the promoting read -- then booleans with
  the late layer and space checks; ``interacting`` and ``not_interacting``
  with the late layer apart;
* every layer of a case at the run's width afterwards: one made before the
  promotion is widened on its next use, so the commands see one width;
* the pre-promotion columns themselves: unchanged, value for value, after
  the promotion, for a one-square layer and a 20,000-square one.
"""

import klayout.db as kdb
import numpy as np
import pytest

import davinci
from davinci import _cpphier, cpproute

#: The narrow bound: a coordinate past it promotes the run.
NARROW = 1 << 29

#: Line squares: 1,000 unit squares at ``k << shift``.
LINE_SQUARES = 1000


@pytest.fixture(params=[True, False], ids=["driver", "nodriver"])
def driver(request):
    """The hierarchical driver on, then off, for one test.

    Yields
    ------
    bool
        Whether the driver is on.
    """
    was = _cpphier.set_enabled(request.param)
    yield request.param
    _cpphier.set_enabled(was)


def _write(tmp_path, shift, deep, extra=(), fmt="gds"):
    """The test design, written as a GDS.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where it goes.
    shift : int
        Line pitch exponent: square ``k`` sits at ``k << shift``.
    deep : bool
        Put the near shapes in a child cell placed twice (at the origin
        and 20 um right) instead of in the top cell.
    extra : sequence of (layer, box), optional
        Further boxes for the top cell.
    fmt : {"gds", "oas"}, optional
        The container.

    Returns
    -------
    tuple
        ``(path, layout)``: the file and the KLayout layout written.
    """
    ly = kdb.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    near = ly.create_cell("NEAR") if deep else top
    # via 1/0, active 2/0, poly 3/0: near the origin, read BEFORE the line.
    near.shapes(ly.layer(1, 0)).insert(kdb.Box(0, 0, 190, 190))
    for box in ((0, 0, 1000, 500), (1200, 0, 2000, 500), (0, 800, 500, 1300)):
        near.shapes(ly.layer(2, 0)).insert(kdb.Box(*box))
    for box in ((400, -200, 600, 1500), (1500, -200, 1600, 700)):
        near.shapes(ly.layer(3, 0)).insert(kdb.Box(*box))
    if deep:
        for dx in (0, 20000):
            top.insert(kdb.CellInstArray(near.cell_index(), kdb.Trans(dx, 0)))
    # line 4/0: the late layer; at shift 20 and 21 its far squares promote.
    for k in range(LINE_SQUARES):
        top.shapes(ly.layer(4, 0)).insert(
            kdb.Box(k << shift, 0, (k << shift) + 1, 1))
    # and one square on the second gate's corner, for interacting.
    top.shapes(ly.layer(4, 0)).insert(kdb.Box(1500, 0, 1510, 10))
    for layer, box in extra:
        top.shapes(ly.layer(layer, 0)).insert(kdb.Box(*box))
    path = str(tmp_path / f"promote_{shift}_{'deep' if deep else 'flat'}.{fmt}")
    ly.write(path)
    return path, ly


def _reference(ly, layer):
    """KLayout's flat region of one layer of the written design."""
    top = ly.top_cell()
    return kdb.Region(top.begin_shapes_rec(ly.layer(layer, 0)))


def _rows(layer):
    """A polygon layer's merged answer as KLayout polygons, in the top frame.

    Through the flat bridge (``cpproute.region_of``), which flattens a
    layer held in its cells' frames -- a deep read, a hierarchical answer
    -- the same way for every route's answer.
    """
    x, y, sizes = cpproute.region_of(layer).rings()
    x, y = x.tolist(), y.tolist()
    rows, at = [], 0
    for n in sizes.tolist():
        rows.append(kdb.Polygon([kdb.Point(x[i], y[i])
                                 for i in range(at, at + n)]))
        at += n
    return rows


def _held(layer, want, label):
    """The product's merged answer is KLayout's, exactly."""
    got = kdb.Region(_rows(layer)).merged()
    want = want.merged()
    assert (got ^ want).is_empty(), \
        f"{label}: ours {got.count()} polygons {got.area()} dbu^2, " \
        f"KLayout {want.count()} polygons {want.area()} dbu^2"


def _edge(x1, y1, x2, y2):
    """An edge with its ends in a fixed order."""
    return tuple(sorted(((int(x1), int(y1)), (int(x2), int(y2)))))


def _pairs_held(layer, want, label):
    """The product's space markers are KLayout's, as unordered edge pairs."""
    arr = layer.edge_pair_array
    cols = [np.asarray(getattr(arr, name)).tolist() for name in (
        "a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2")]
    got = sorted(tuple(sorted((_edge(*row[:4]), _edge(*row[4:]))))
                 for row in zip(*cols))
    ref = sorted(tuple(sorted((
        _edge(p.first.p1.x, p.first.p1.y, p.first.p2.x, p.first.p2.y),
        _edge(p.second.p1.x, p.second.p1.y, p.second.p2.x, p.second.p2.y))))
        for p in want.each())
    assert got == ref, f"{label}: ours {got}, KLayout {ref}"


def _promotes(shift):
    """Whether the line at this pitch passes the narrow bound."""
    return ((LINE_SQUARES - 1) << shift) + 1 > NARROW


def _all_at_run_width(*layers):
    """Every layer's vertex columns are at its layout's width.

    A layer made before the promotion is brought to int64 on its first
    use after it, so the commands -- on every route -- see one width.
    """
    for layer in layers:
        width = layer.layout.coord_width
        assert layer.coord_dtype == np.dtype(width), \
            f"{layer!r} at {layer.coord_dtype}, run at {width}"
        assert str(layer.x.dtype).endswith(width)
        assert str(layer.y.dtype).endswith(width)


@pytest.mark.parametrize("fmt", ["gds", "oas"])
@pytest.mark.parametrize("deep", [False, True], ids=["flat", "deep"])
@pytest.mark.parametrize("shift", [18, 20, 21])
@pytest.mark.parametrize("via_first", [True, False],
                         ids=["via_first", "line_first"])
def test_via_and_line(tmp_path, driver, fmt, deep, shift, via_first):
    """``via & line`` in either read order is KLayout's square(s).

    A GDS opens int32 and the late read promotes it. The OASIS open
    measures this file's extent and starts int64 when the line passes the
    bound, so the OASIS cases hold the same answers with no promotion.
    """
    path, ly = _write(tmp_path, shift, deep, fmt=fmt)
    ours = davinci.Layout(path)
    if fmt == "gds":
        assert ours.core.coord_width == "int32"
    if via_first:
        via = ours.read_layer(1, 0)
        line = ours.read_layer(4, 0)
    else:
        line = ours.read_layer(4, 0)
        via = ours.read_layer(1, 0)
    assert ours.core.coord_width == ("int64" if _promotes(shift) else "int32")
    label = f"shift {shift} {'via' if via_first else 'line'} first"
    _held(via, _reference(ly, 1), f"{label}: via")
    both = via & line
    _held(both, _reference(ly, 1) & _reference(ly, 4),
          f"{label}: via & line")
    _all_at_run_width(via, line, both)


@pytest.mark.parametrize("deep", [False, True], ids=["flat", "deep"])
@pytest.mark.parametrize("shift", [18, 20])
def test_a_deck_read_and_derived_before_the_promotion(tmp_path, driver,
                                                      deep, shift):
    """Reads and derivations made before the promoting read stay right.

    Active and poly are read, and the gate, the diffusion and a sized poly
    derived from them, before the line read promotes the run; the checks
    after it mix those layers with the line and with each other. (Whether
    a freed buffer is overwritten depends on what the heap hands out next;
    on this design it was not, so the via cases above are the ones that
    fail without the kept buffers.)
    """
    path, ly = _write(tmp_path, shift, deep)
    ours = davinci.Layout(path)
    active, poly = ours.read_layer(2, 0), ours.read_layer(3, 0)
    gate, diff = active & poly, active - poly
    grown = poly.sized(0.05)
    line = ours.read_layer(4, 0)
    assert ours.core.coord_width == ("int64" if _promotes(shift) else "int32")

    k_active, k_poly = _reference(ly, 2), _reference(ly, 3)
    k_line = _reference(ly, 4)
    k_gate, k_diff = k_active & k_poly, k_active - k_poly
    k_grown = k_poly.sized(50)
    label = f"shift {shift}"
    _held(active, k_active, f"{label}: active")
    _held(gate, k_gate, f"{label}: gate")
    _held(diff, k_diff, f"{label}: diff")
    _held(grown, k_grown, f"{label}: poly.sized(0.05)")
    _held(gate & line, k_gate & k_line, f"{label}: gate & line")
    _held(diff | line, k_diff | k_line, f"{label}: diff | line")
    _held(grown - active, k_grown - k_active, f"{label}: grown - active")
    _pairs_held(diff.space(0.25), k_diff.space_check(250),
                f"{label}: diff.space(0.25)")
    _pairs_held(active.space(0.35), k_active.space_check(350),
                f"{label}: active.space(0.35)")
    _all_at_run_width(active, poly, gate, diff, grown, line)


@pytest.mark.parametrize("deep", [False, True], ids=["flat", "deep"])
@pytest.mark.parametrize("shift", [18, 20])
def test_interacting_with_the_late_layer(request, tmp_path, driver, deep,
                                         shift):
    """``interacting`` / ``not_interacting`` of pre-promotion layers.

    The gate (derived) and active (read) are made before the line read
    promotes the run.
    """
    path, ly = _write(tmp_path, shift, deep)
    ours = davinci.Layout(path)
    active, poly = ours.read_layer(2, 0), ours.read_layer(3, 0)
    gate = active & poly
    line = ours.read_layer(4, 0)
    assert ours.core.coord_width == ("int64" if _promotes(shift) else "int32")
    k_active, k_line = _reference(ly, 2), _reference(ly, 4)
    k_gate = k_active & _reference(ly, 3)
    label = f"shift {shift}"
    _held(gate.interacting(line), k_gate.interacting(k_line),
          f"{label}: gate.interacting(line)")
    _held(active.not_interacting(line), k_active.not_interacting(k_line),
          f"{label}: active.not_interacting(line)")
    _all_at_run_width(active, gate, line)


@pytest.mark.parametrize("squares", [1, 20000])
def test_the_columns_read_before_survive_the_promotion(tmp_path, squares):
    """A pre-promotion layer's own columns, value for value, after it.

    One square makes each int32 column 16 bytes, which the next small
    allocation took over (the layer read back as that allocation's
    numbers); 20,000 squares make it 320 KB, whose freed block kept most
    values but had its first eight overwritten by the heap's free-list
    pointers -- a few polygons thrown a billion dbu away. A view taken
    before the promotion stays int32 and right (it views the buffer the
    promotion kept); the layer itself reads back at int64 after it, the
    same values, as does a layer first read after the promotion.
    """
    extra = [(5, (i * 400, 2000, i * 400 + 190, 2190))
             for i in range(squares)]
    path, ly = _write(tmp_path, 20, False, extra)
    ours = davinci.Layout(path)
    early = ours.read_layer(5, 0)
    x_view, y_view = early.x, early.y
    x0, y0 = np.array(x_view, copy=True), np.array(y_view, copy=True)
    ours.read_layer(4, 0)
    assert ours.core.coord_width == "int64"
    assert np.asarray(x_view).dtype == np.int32
    assert np.array_equal(np.asarray(x_view), x0)
    assert np.array_equal(np.asarray(y_view), y0)
    assert np.asarray(early.x).dtype == np.int64
    assert np.array_equal(np.asarray(early.x), x0)
    assert np.array_equal(np.asarray(early.y), y0)
    _held(early, _reference(ly, 5), "early read")
    late = ours.read_layer(1, 0)
    assert np.asarray(late.x).dtype == np.int64
