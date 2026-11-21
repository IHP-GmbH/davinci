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
"""Negative path extensions, GDS and OASIS, point for point against KLayout 0.30.9.

THE DEFECT THIS PINS. The GDS reader took the MAGNITUDE of BGNEXTN and
ENDEXTN, so a path with a negative extension came out LONGER by twice
the amount instead of shorter (the OASIS reader kept the sign). Every
case of layer 1 here has at least one negative extension, so each one
fails if the sign is dropped again; test_a_negative_extension_shortens
says the same in one readable assertion.

WHAT A NEGATIVE EXTENSION DOES (measured, and the oracle below): that
end's corners move back along the end segment by the amount and nothing
else changes. Shorter than the end segment, the path is shorter; exactly
the end segment, the end lands on the next vertex; longer, the end runs
on backwards along the same line and the ring folds over the bend; both
ends together longer than a straight path, the ends pass each other and
the path covers the span between them. KLayout keeps every one of these
rings as it is, and so does the reader. A centre line collapsed to one
point keeps its extended ends in both formats (the OASIS reader dropped
it before stroking; oas:1/11 and oas:1/12 pin that).

THE ONE-POINT ROUND CAPS (layer 2, GDS only -- OASIS has no round
paths): a path collapsed to one point with an ODD width spans exactly
the width across; its two corners nearest the side land on .5 dbu, and
which way each one rounds is pinned for widths 3 to 1001.

THE ORACLE (``data/path_extensions/klayout_0_30_9.json``) is the polygon
KLayout 0.30.9 reads for each path in flat mode, unmerged, as a ring
started at its least vertex, keyed ``"<format>:<layer>/<datatype>"``.
The OASIS file carries the even-width cases of layer 1 (OASIS stores the
half width). KLayout keeps a point twice where two construction points
round to the same grid point; the reader does not, so both sides are
compared with consecutive repeats removed (three cases have them).
Cases 17 and 18 fold into two equal lobes, so the ring's signed area is
exactly zero and its orientation says nothing: the order is pinned as the
DRC layer lists it, which is the order these answers come from (KLayout's
raw shape lists the same ring the other way round).
"""

import hashlib
import json
import os

import davinci
import pytest

import _gdsgen as g
import _layoutgen
import _oasisgen as o

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "path_extensions", "klayout_0_30_9.json")

LONG_A = (-267914296, -165580141)
LONG_B = (433494437, 267914296)

#: Layer 1, PATHTYPE 4: datatype -> (centre line, width, begin, end).
EXTENDED = {
    0: ([(0, 0), (4000, 0)], 200, -50, 0),               # into the segment
    1: ([(0, 0), (4000, 0)], 200, -50, -30),
    2: ([(0, 0), (1000, 0), (1000, 3000)], 400, -1000, 0),   # to the vertex
    3: ([(0, 0), (1000, 0), (1000, 3000)], 400, -1500, -200),  # past it
    4: ([(0, 0), (4000, 0)], 300, -3000, -2000),         # ends pass
    5: ([(0, 0), (4000, 0)], 300, -6000, 0),             # past the path
    6: ([(0, 0), (1000, 1000)], 300, -200, -100),        # diagonal
    7: ([(0, 0), (3000, 4000)], 600, -1000, -6000),      # sloped, past
    8: ([(0, 0), (5000, 0)], 201, -77, -100),            # odd width
    9: ([(0, 0), (100, 0), (100, 2000), (3000, 2000)], 400, -300, 0),
    10: ([(0, 0), (5000, 0), (1000, 2000)], 200, -70, -130),  # acute
    11: ([(500, 500)], 400, -100, -100),                 # one point
    12: ([(500, 500)], 400, -400, 100),
    13: ([(0, 0), (0, 0)], 333, -50, -200),              # odd, one point
    14: ([(0, 0), (2000, 700), (4000, -300)], 250, 200, -500),  # mixed
    15: ([LONG_A, (0, 0), LONG_B], 1000, -1000, -2000),  # 3e8 dbu
    16: ([(0, 0), (3000, 0), (3000, 40), (6000, 40)], 120, -4000, -3500),
    # folded into two equal lobes: signed area exactly zero, built order kept
    17: ([(14487, -6459), (14487, -6488), (14544, -6873)], 122, -29, -389),
    18: ([(-44180, -45739), (-44183, -45736), (-44201, -45736)], 915, -4, -18),
}

#: Layer 2, PATHTYPE 1: datatype -> (centre line, width).
ONE_POINT_ROUND = {
    0: ([(0, 0)], 3),
    1: ([(0, 0)], 11),
    2: ([(0, 0)], 201),
    3: ([(0, 0)], 333),
    4: ([(0, 0)], 1001),
    5: ([(12345, -678)], 333),
    6: ([(12345, -678), (12345, -678)], 201),
    7: ([(0, 0)], 1000),
}


def gds_layout():
    """Both layers as one GDS file.

    Returns
    -------
    bytes
        The file.
    """
    body = b"".join(g.path(1, dt, pts, w, path_type=4, bgn=b, end=e)
                    for dt, (pts, w, b, e) in sorted(EXTENDED.items()))
    body += b"".join(g.path(2, dt, pts, w, path_type=1)
                     for dt, (pts, w) in sorted(ONE_POINT_ROUND.items()))
    return g.library(g.structure("TOP", body))


def oasis_layout():
    """Layer 1's even-width cases as one OASIS file.

    An OASIS point list may not be empty (the first point is the
    record's position), so a one-point centre line is written as the
    point twice.

    Returns
    -------
    bytes
        The file.
    """
    body = b"".join(o.path(1, dt, pts if len(pts) > 1 else pts * 2, w // 2,
                           extension=(b, e))
                    for dt, (pts, w, b, e) in sorted(EXTENDED.items())
                    if w % 2 == 0)
    return o.assemble(o.cellname("TOP") + o.cell(ref=0)
                      + o.record(o.XYABSOLUTE) + body)


def layouts():
    """Every layout of the oracle, by format.

    Returns
    -------
    dict
        ``"gds" | "oas" -> bytes``.
    """
    return {"gds": gds_layout(), "oas": oasis_layout()}


#: Every case the oracle answers, as ``"<format>:<layer>/<datatype>"``.
CASES = ([f"gds:1/{dt}" for dt in sorted(EXTENDED)]
         + [f"gds:2/{dt}" for dt in sorted(ONE_POINT_ROUND)]
         + [f"oas:1/{dt}" for dt in sorted(EXTENDED)
            if EXTENDED[dt][1] % 2 == 0])


def without_repeats(rings):
    """Rings with consecutive repeated points removed (round the ring),
    each restarted at its least vertex, sorted.

    Parameters
    ----------
    rings : list of list
        Rings as ``[[x, y], ...]``.

    Returns
    -------
    list
        The rings in that canonical form.
    """
    out = []
    for ring in rings:                                   # loop-ok: args
        pts = [p for i, p in enumerate(ring) if p != ring[i - 1]]
        k = min(range(len(pts)), key=lambda j: pts[j])
        out.append(pts[k:] + pts[:k])
    return sorted(out, key=json.dumps)


def rings_of(layer):
    """The layer's rows as rings in without_repeats' form."""
    return without_repeats(
        [[[int(p[0]), int(p[1])] for p in layer.vertices_of(i)]
         for i in range(layer.size)])                    # loop-ok: args


def _load():
    """The committed oracle."""
    with open(DATA, encoding="utf-8") as fh:
        return json.load(fh)


ORACLE = _load()


@pytest.fixture(scope="module")
def read(tmp_path_factory):
    """Both layouts written and opened once, and every case's layer read
    ONCE -- a layout hands each layer out a single time, and several
    tests here look at the same one.

    Returns
    -------
    dict
        ``case -> rings`` (rings_of's form), for every case in CASES.
    """
    root = str(tmp_path_factory.mktemp("path_extensions"))
    opened = {fmt: davinci.Layout(_layoutgen.write(
        os.path.join(root, f"paths.{fmt}"), blob))
        for fmt, blob in layouts().items()}
    out = {}
    for case in CASES:                                   # loop-ok: args
        fmt, rest = case.split(":")
        layer, dt = (int(v) for v in rest.split("/"))
        out[case] = rings_of(opened[fmt].read_layer(layer, dt))
    return out


def test_the_layouts_are_the_ones_the_oracle_was_made_from():
    for fmt, blob in layouts().items():                  # loop-ok: args
        assert hashlib.sha256(blob).hexdigest() == ORACLE["digest"][fmt]
    assert ORACLE["klayout"] == "0.30.9"
    assert sorted(ORACLE["answers"]) == sorted(CASES)


@pytest.mark.parametrize("case", CASES)
def test_matches_klayout(read, case):
    assert read[case] == without_repeats(ORACLE["answers"][case])


@pytest.mark.parametrize("fmt", ["gds", "oas"])
def test_a_negative_extension_shortens(read, fmt):
    """A 4000 dbu path pulled in by 50 at its start and 30 at its end
    spans x = 50 .. 3970; with the sign dropped it would span -50 .. 4030."""
    ring = read[f"{fmt}:1/1"][0]
    xs = [p[0] for p in ring]
    assert (min(xs), max(xs)) == (50, 3970)


def test_ends_that_pass_each_other_cover_the_span_between_them(read):
    """Begin -3000 and end -2000 on a 4000 dbu path: the start corners
    sit at x = 3000 and the end ones at x = 2000, so the ring is the
    rectangle between them, turned the usual way round."""
    ring = read["gds:1/4"][0]
    assert ring == [[2000, -150], [2000, 150], [3000, 150], [3000, -150]]
    assert ORACLE["answers"]["gds:1/4"] == [ring]


def test_an_odd_one_point_round_cap_spans_exactly_its_width(read):
    """Width 1001 collapsed to one point: across, the cap reaches 500.5
    each way, so its two corners nearest each side round to 500 and 501
    -- never 501 and 501 as the rounded reach gave."""
    ring = read["gds:2/4"][0]
    top = sorted(p[1] for p in ring if p[1] > 450 and abs(p[0]) < 100)
    assert top == [500, 501]
