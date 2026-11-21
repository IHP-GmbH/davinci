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
"""The strip merge glues its seams on every valid ring stream.

The span merge (``Region.from_spans``) cuts a cluster of 32,768 rings or
more into vertical strips, unions each strip, and glues the strips'
polygons back together along the seams. The glue once refused valid
Manhattan input -- overlapping polygons meeting at a seam -- with "the
strip merge's seams left an open boundary", and a join's merged view, which
goes through the span merge, raised from a deck command.

Held here, with the strips' size lowered so that small scenes reach them
(``_kernel._strip_merge_rings``):

- four Manhattan rings whose seams fall where a square abuts another
  ring's spur: KLayout 0.30.9's three polygons, in all three stream forms
  (a settled hull stream as a join's view hands it, plain rows of either
  winding as a read layer's merge does);
- random scenes as a join's view sees them -- merged parts re-joined with
  their holes, and unmerged row sets of mixed winding with a bow tie --
  never raising, exactly KLayout's merge where every edge is Manhattan and
  within a dbu of it elsewhere;
- the view of a join of unmerged rows of mixed winding: KLayout's merge
  (the exact merge of the joined rows, the view before, differed from it
  by thousands of dbu^2 on such scenes);
- the safety net: should the glue ever find an open boundary, that one
  cluster is merged in bands instead, counted
  (``_kernel._strip_merge_fallbacks``), and the answer is still the
  merge -- and the run says so: a WARNING on the ``davinci`` logger at the
  merge, and a line in the C++ route's exit summary.
"""

import logging

import numpy as np
import pytest

import klayout.db as kdb

from davinci import _kernel, cpproute

KEY = 8 << 16

pytestmark = pytest.mark.host

# Four rings, outers written clockwise (the product's winding). With the
# strips' size at 2 the seams fall at the four box centres (x = 2130, 3650,
# 3950, 3980); square D abuts ring A's spur along x = 3980, where two narrow
# strips meet.
_SPUR_RING = [
    (2750, 2340), (2750, 2580), (3140, 2580), (3140, 2330), (3000, 2330), (3000, 2250), (2860, 2250), (2860, 2160),
    (3140, 2160), (3140, 2190), (3240, 2190), (3240, 2320), (3610, 2320), (3610, 2400), (3660, 2400), (3660, 2310),
    (3620, 2310), (3620, 2160), (3730, 2160), (3730, 2340), (3750, 2340), (3750, 2210), (3760, 2210), (3760, 2250),
    (3980, 2250), (3980, 2510), (4010, 2510), (4010, 2250), (4070, 2250), (4070, 2180), (3900, 2180), (3900, 2080),
    (3920, 2080), (3920, 2090), (4140, 2090), (4140, 1910), (4090, 1910), (4090, 1610), (4020, 1610), (4020, 1590),
    (3660, 1590), (3660, 1560), (3680, 1560), (3680, 1270), (3290, 1270), (3290, 1250), (2780, 1250), (2780, 1310),
    (2690, 1310), (2690, 1120), (2880, 1120), (2880, 970), (2630, 970), (2630, 990), (2610, 990), (2610, 1100),
    (2540, 1100), (2540, 1090), (2370, 1090), (2370, 1310), (2200, 1310), (2200, 1270), (2030, 1270), (2030, 1300),
    (1870, 1300), (1870, 1310), (1850, 1310), (1850, 1280), (1800, 1280), (1800, 1160), (830, 1160), (830, 1040),
    (920, 1040), (920, 920), (1370, 920), (1370, 440), (2120, 440), (2120, 420), (1340, 420), (1340, 890),
    (630, 890), (630, 950), (520, 950), (520, 1160), (510, 1160), (510, 2140), (500, 2140), (500, 2180), (320, 2180),
    (320, 2450), (120, 2450), (120, 2870), (300, 2870), (300, 2890), (470, 2890), (470, 3000), (460, 3000),
    (460, 3170), (140, 3170), (140, 3480), (490, 3480), (490, 3510), (500, 3510), (500, 3520), (660, 3520),
    (660, 3460), (510, 3460), (510, 3360), (670, 3360), (670, 3240), (660, 3240), (660, 3020), (640, 3020),
    (640, 3000), (630, 3000), (630, 2930), (610, 2930), (610, 2660), (470, 2660), (470, 2780), (420, 2780),
    (420, 2540), (510, 2540), (510, 2410), (640, 2410), (640, 2350), (610, 2350), (610, 2210), (720, 2210),
    (720, 2590), (750, 2590), (750, 2570), (1100, 2570), (1100, 2440), (900, 2440), (900, 2210), (1720, 2210),
    (1720, 2290), (1960, 2290), (1960, 2160), (2280, 2160), (2280, 2210), (2130, 2210), (2130, 2380), (1860, 2380),
    (1860, 2590), (2270, 2590), (2270, 2750), (2550, 2750), (2550, 2740), (2520, 2740), (2520, 2510), (2460, 2510),
    (2460, 2210), (2350, 2210), (2350, 2160), (2570, 2160), (2570, 2340)]
_HOOK_RING = [(3900, 110), (3530, 110), (3530, 170), (3450, 170), (3450, 210), (3250, 210), (3250, 570), (3590, 570),
              (3590, 310), (3610, 310), (3610, 400), (3670, 400), (3670, 530), (4050, 530), (4050, 390), (3700, 390),
              (3700, 310), (3900, 310)]
_SEAM_RINGS = [_SPUR_RING, _HOOK_RING,
               [(3920, 300), (4040, 300), (4040, 150), (3920, 150)],
               [(3920, 2540), (3980, 2540), (3980, 2470), (3920, 2470)]]


def _columns(rings):
    """The ring stream of ``rings`` as written: x, y and ring sizes (int64)."""
    return (np.array([p[0] for r in rings for p in r], np.int64),
            np.array([p[1] for r in rings for p in r], np.int64),
            np.array([len(r) for r in rings], np.int64))


def _klayout_merge(rings):
    """KLayout 0.30.9's merge of ``rings``, each read as it is wound."""
    raw = kdb.Region()
    for r in rings:  # loop-ok: test oracle
        raw.insert(kdb.SimplePolygon([kdb.Point(x, y) for x, y in r], True))
    return raw.merged()


def _kl_of(region):
    """A KLayout region over a flat-engine region's polygons (keyholes, raw)."""
    x, y, sizes = region.rings()
    out = kdb.Region()
    at = 0
    for n in sizes.tolist():  # loop-ok: test oracle
        out.insert(kdb.SimplePolygon([kdb.Point(int(a), int(b)) for a, b in zip(x[at:at + n], y[at:at + n])], True))
        at += n
    return out


def _beyond_a_dbu(ours, reference):
    """The difference of two KLayout regions that survives an opening by a dbu, both ways."""
    return (ours - reference).sized(-1) + (reference - ours).sized(-1)


@pytest.fixture(name="strips")
def _strips():
    """Every cluster of two rings or more merged in strips, the size restored after."""
    before = _kernel._strip_merge_rings(2)
    yield
    _kernel._strip_merge_rings(before)


def _cut_merge(xs, ys, sizes, clockwise, must_cut=True):
    """The span merge of a stream, asserted to have gone through the strips' glue, not the safety net.

    With ``must_cut`` the stream must have been cut in strips; a sloped
    scene may leave too few seams and go to the bands instead.
    """
    cut, fell_back = _kernel._strip_merges_cut(), _kernel._strip_merge_fallbacks()
    merged = _kernel.Region.from_spans(KEY, xs, ys, sizes, clockwise=clockwise)
    if must_cut:
        assert _kernel._strip_merges_cut() > cut, "the cluster was cut in strips"
    assert _kernel._strip_merge_fallbacks() == fell_back, "the glue closed every seam itself"
    return merged


@pytest.mark.parametrize("form", ["settled hulls", "rows as written", "rows reversed"])
def test_four_rings_meeting_on_a_seam(strips, form):
    """A square abutting a spur along a seam: KLayout's three polygons in every stream form."""
    reference = _klayout_merge(_SEAM_RINGS)
    assert (reference.count(), reference.area()) == (3, 4819100)
    if form == "settled hulls":
        merged = _cut_merge(*_columns(_SEAM_RINGS), clockwise=True)
    elif form == "rows as written":
        merged = _cut_merge(*_columns(_SEAM_RINGS), clockwise=False)
    else:
        merged = _cut_merge(*_columns([r[::-1] for r in _SEAM_RINGS]), clockwise=False)
    assert (merged.count(), merged.area()) == (3, 4819100)
    assert (_kl_of(merged) ^ reference).is_empty()


def _rect(x0, y0, x1, y1):
    """An axis-aligned box as a ring of four vertices (counter-clockwise)."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _octagon(cx, cy, r, c):
    """An octagon of half-width ``r``, its corners cut by ``c``."""
    return [(cx - r + c, cy - r), (cx + r - c, cy - r), (cx + r, cy - r + c), (cx + r, cy + r - c),
            (cx + r - c, cy + r), (cx - r + c, cy + r), (cx - r, cy + r - c), (cx - r, cy - r + c)]


def _random_scene(rnd, sloped):
    """A random cluster on a 10 dbu grid, so edges land on seams and touch at points often.

    Boxes; long bars across many strips; frames (four bars, or one keyhole
    ring) whose holes span many strips; U shapes whose arms are joined only
    by a bar across strips; with ``sloped``, 45-degree octagons and quads of
    arbitrary slope too. About a third of the rings are written clockwise.
    """
    g, size = 10, 4000
    rings = []
    for _ in range(int(rnd.integers(300, 1500))):  # loop-ok: fixture
        x, y = (int(v) * g for v in rnd.integers(0, size // g, 2))
        w, h = (int(v) * g for v in rnd.integers(1, 40, 2))
        rings.append(_rect(x, y, x + w, y + h))
    for _ in range(int(rnd.integers(2, 12))):  # loop-ok: fixture
        y = int(rnd.integers(0, size // g)) * g
        x0 = int(rnd.integers(0, size // g // 4)) * g
        rings.append(_rect(x0, y, x0 + int(rnd.integers(size // 2, size)), y + g * int(rnd.integers(1, 4))))
    for _ in range(int(rnd.integers(1, 6))):  # loop-ok: fixture
        x0, y0 = (int(v) * g for v in rnd.integers(0, size // g // 3, 2))
        x1 = x0 + int(rnd.integers(size // 4, size // 2)) // g * g
        y1 = y0 + int(rnd.integers(200, 1200)) // g * g
        t = g * int(rnd.integers(1, 5))
        if rnd.random() < 0.5:
            rings += [_rect(x0, y0, x1, y0 + t), _rect(x0, y1 - t, x1, y1),
                      _rect(x0, y0, x0 + t, y1), _rect(x1 - t, y0, x1, y1)]
        else:
            rings.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0),
                          (x0 + t, y0 + t), (x0 + t, y1 - t), (x1 - t, y1 - t), (x1 - t, y0 + t), (x0 + t, y0 + t)])
    for _ in range(int(rnd.integers(1, 6))):  # loop-ok: fixture
        x0, y0 = (int(v) * g for v in rnd.integers(0, size // g // 2, 2))
        x1 = x0 + int(rnd.integers(size // 8, size // 2)) // g * g
        rings += [_rect(x0, y0, x0 + 30, y0 + 600), _rect(x1 - 30, y0, x1, y0 + 600), _rect(x0, y0, x1, y0 + 20)]
    if sloped:
        for _ in range(int(rnd.integers(50, 400))):  # loop-ok: fixture
            x, y = (int(v) * g for v in rnd.integers(0, size // g, 2))
            if rnd.random() < 0.5:
                r = int(rnd.integers(3, 15)) * g
                rings.append(_octagon(x, y, r, r // 2 // g * g or g))
            else:
                dx, dy = int(rnd.integers(5, 300)), int(rnd.integers(5, 300))
                w = int(rnd.integers(5, 60))
                rings.append([(x, y), (x + w, y), (x + w + dx, y + dy), (x + dx, y + dy + int(rnd.integers(0, 7)))])
    return [r[::-1] if rnd.random() < 0.3 else r for r in rings]


def _product_stream(rings):
    """The product stream of ``rings``: each reversed (product outers run clockwise)."""
    return _columns([r[::-1] for r in rings])


# A bow tie: a ring crossing itself off the grid (KLayout and the geometry
# core round its crossing within a dbu of each other).
_BOW_TIE = [(1100, 1100), (1900, 1900), (1900, 1100), (1100, 1900)]


def _join_scene(kind, seed):
    """A join's rows as its merged view reads them, and KLayout's merge of the same material.

    ``hole``: the scene's rings split in two interleaved halves, each half
    merged alone (polygons with holes), the two answers joined -- they
    overlap. ``raw``: the halves joined UNMERGED, mixed windings and a bow
    tie among them. Odd seeds add sloped rings.

    Returns
    -------
    tuple
        ``(joined, reference, manhattan)``: the flat-engine join, KLayout's
        merge, and whether every edge is axis-parallel.
    """
    rnd = np.random.default_rng(1000 * seed + (3 if kind == "hole" else 4))
    rings = _random_scene(rnd, sloped=seed % 2 == 1)
    if kind == "raw":
        rings = rings + [_BOW_TIE]
    halves = [_product_stream(rings[0::2]), _product_stream(rings[1::2])]
    if kind == "hole":
        parts = [_kernel.Region.from_spans(KEY, *h) for h in halves]
    else:
        parts = [_kernel.Region.from_rings(KEY, *h, merge=False) for h in halves]
    joined = parts[0].boolean(parts[1], "join")
    return joined, _klayout_merge(rings), kind == "hole" and seed % 2 == 0


# Seeds 0, 4, 14, 16 and 20 of the "hole" kind raised before the glue was
# fixed (overlapping merged polygons meeting at seams).
@pytest.mark.parametrize("kind", ["hole", "raw"])
@pytest.mark.parametrize("seed", list(range(24)))
def test_a_joins_view_is_cut_in_strips_and_glued(strips, kind, seed):
    """Random join views, cut in strips: no raise, KLayout's merge (exact where Manhattan)."""
    joined, reference, manhattan = _join_scene(kind, seed)
    merged = _cut_merge(*joined.hull_and_hole_rings(), clockwise=True, must_cut=seed % 2 == 0)
    ours = _kl_of(merged)
    if manhattan:
        assert (ours ^ reference).is_empty()
        assert merged.count() == reference.count()
        return
    assert _beyond_a_dbu(ours, reference).is_empty()
    # Where sloped edges cross, a merge rounds the crossing and may leave a
    # piece a dbu apart from its neighbour: one polygon more than KLayout
    # on some scenes (15 "hole", 17 "raw") -- the one union of the whole
    # cluster does the same, and the strips give the one union's polygons.
    before = _kernel._strip_merge_rings(1 << 30)
    try:
        whole = _kernel.Region.from_spans(KEY, *joined.hull_and_hole_rings(), clockwise=True)
    finally:
        _kernel._strip_merge_rings(before)
    assert merged.count() == whole.count()
    assert abs(merged.count() - reference.count()) <= 1


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_a_join_of_raw_rows_of_mixed_winding_is_klayouts_merge(seed):
    """The merged view of a join of unmerged rows is KLayout's merge, at the product's strip size.

    The view is the span merge of the join's hull-and-hole rings, each hull
    re-wound; the exact merge of the joined rows as stored (``merged()``,
    the view before) differed from KLayout's merge beyond a dbu on these
    scenes (by 4,444 to 61,512 dbu^2).
    """
    joined, reference, _ = _join_scene("raw", seed)
    view = _kernel.Region.from_spans(KEY, *joined.hull_and_hole_rings(), clockwise=True)
    assert _beyond_a_dbu(_kl_of(view), reference).is_empty()
    assert view.count() == reference.count()


def test_the_safety_net_merges_a_refused_cluster_in_bands(strips):
    """Should the glue ever leave a seam open, that cluster is merged in bands, counted, and right."""
    reference = _klayout_merge(_SEAM_RINGS)
    joined, join_reference, manhattan = _join_scene("hole", 4)
    assert manhattan
    fell_back = _kernel._strip_merge_fallbacks()
    before = _kernel._strip_seam_fault(True)
    try:
        merged = _kernel.Region.from_spans(KEY, *_columns(_SEAM_RINGS), clockwise=True)
        assert _kernel._strip_merge_fallbacks() == fell_back + 1, "the one cluster fell back"
        view = _kernel.Region.from_spans(KEY, *joined.hull_and_hole_rings(), clockwise=True)
        assert _kernel._strip_merge_fallbacks() > fell_back + 1, "every cluster cut fell back"
    finally:
        assert _kernel._strip_seam_fault(before) is True
    assert (_kl_of(merged) ^ reference).is_empty()
    assert merged.count() == reference.count()
    assert (_kl_of(view) ^ join_reference).is_empty()
    assert view.count() == join_reference.count()


def _strip_warnings(caplog):
    """The WARNING records the ``davinci`` logger took about the strip merge."""
    return [r for r in caplog.records
            if r.name == "davinci" and r.levelno == logging.WARNING and "strip merge" in r.getMessage()]


def test_a_cluster_merged_in_bands_is_reported(strips, caplog, capsys):
    """A fallback is not silent: the merge warns, and the C++ route's exit summary names the total."""
    clusters_before, rings_before = _kernel.strip_merge_fallback_counts()
    before = _kernel._strip_seam_fault(True)
    try:
        with caplog.at_level(logging.WARNING, logger="davinci"):
            _kernel.Region.from_spans(KEY, *_columns(_SEAM_RINGS), clockwise=True)
    finally:
        assert _kernel._strip_seam_fault(before) is True
    clusters, rings = _kernel.strip_merge_fallback_counts()
    assert clusters == clusters_before + 1
    assert 2 <= rings - rings_before <= len(_SEAM_RINGS)
    warned = _strip_warnings(caplog)
    assert len(warned) == 1
    message = warned[0].getMessage()
    assert f"1 cluster(s) of {rings - rings_before} rings in all (of a {len(_SEAM_RINGS)}-ring stream)" in message
    assert "merged in bands" in message and "engine fault" in message
    capsys.readouterr()
    cpproute._summary()
    assert (f"davinci.cpproute strip merge fell back to bands: {clusters} cluster(s) ({rings} rings)"
            in capsys.readouterr().err)


def test_a_glued_merge_warns_nothing(strips, caplog):
    """A merge whose strips glue (every input known) logs no warning."""
    with caplog.at_level(logging.WARNING, logger="davinci"):
        _cut_merge(*_columns(_SEAM_RINGS), clockwise=True)
    assert not _strip_warnings(caplog)
