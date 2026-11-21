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
"""OASIS labels and paths, read as written -- against KLayout 0.30.9.

THE DEFECTS THIS PINS.

1. REPEATED LABELS. A TEXT under a grid repetition (types 1, 2, 3, 8, 9)
   read as NO label at all, and one under an explicit repetition (types 4
   to 7, 10, 11) or reusing the previous one (type 0) lost its own copy:
   only the stored offsets were read, and a grid stores none. A copy at
   a ZERO STEP is read once, as KLayout reads it: a grid dimension whose
   step vector is zero gives one copy, and an explicit copy whose
   displacement from the copy before it is zero is skipped (flattening
   writers emit that for a label drawn twice at one place). Nothing else
   collapses: a list that comes back to a site later, coincident copies of
   a grid with non-zero steps, and two records on one site each stay
   separate labels.
2. INLINE STRINGS AND THE TEXTSTRING TABLE SHARED ONE TABLE. A string a
   TEXT carries inline was appended to the numbered table, so a later
   ``TEXTSTRING "TABLE" 0`` overwrote the inline label (it read "TABLE"),
   and a later implicit TEXTSTRING took the next free slot, not 0, so a
   label citing 0 read the inline string. Valid files, misread.
3. PATH WIDTHS NARROWED TO INT32. A half-width of 2^32 + 1 read 2 units
   wide; 2^30 + 5 vanished. The width is kept at 64 bits now (the run
   promotes to int64 coordinates as for any coordinate past int32), and
   one past what the stroker can hold (+-2^60) is refused, not wrapped.

THE ORACLE (``data/oasis_labels/klayout_0_30_9.json``) is what KLayout
0.30.9 reads from each file of ``_oasislabels`` -- every label as
(x, y, string) per layer, every polygon of the path files -- made from
exactly these bytes (the digests are checked).

WHERE THE ANSWER IS THE FORMAT'S, NOT KLAYOUT'S. KLayout 0.30.9 refuses
``wide_paths`` outright ("Coordinate value overflow": it holds 32-bit
coordinates), so those paths are checked against their exact outline.
And in one sequence KLayout reads a label other than the file says: an
inline string that FOLLOWS a label citing a table entry the file has not
reached yet (KNOWN_KLAYOUT_DIVERGENCE below) -- KLayout gives the cited
string to the inline label too; the format, and this reader, give it its
own inline string. With the table before the cell KLayout agrees
(``table_cite_then_inline``), which places the difference in KLayout's
handling of a forward reference.
"""
import hashlib
import json
import os

import pytest

import davinci

import _layoutgen
import _oasisgen as o
import _oasislabels as L

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                    "oasis_labels", "klayout_0_30_9.json")
with open(DATA, encoding="utf-8") as _fh:
    ORACLE = json.load(_fh)

#: (file, layer) -> the labels the FORMAT gives where KLayout 0.30.9 reads
#: otherwise (see the module notes): each inline "SECOND" follows a label
#: citing string 0 before the table is read, and KLayout reads it "TABLE".
KNOWN_KLAYOUT_DIVERGENCE = {
    ("modal_strings", "12/0"): [[0, 0, "FIRST"], [10, 0, "FIRST"],
                                [20, 0, "SECOND"], [30, 0, "SECOND"]],
    ("forward_cite_then_inline", "12/0"): [[0, 0, "TABLE"],
                                           [10, 0, "SECOND"]],
}

FILES = {**L.LABEL_FILES, **L.PATH_FILES}


def _open(tmp_path, name):
    return davinci.Layout(_layoutgen.write(str(tmp_path / f"{name}.oas"),
                                           FILES[name]()))


def _labels(layout):
    """layer -> sorted [x, y, string], as the oracle stores them."""
    out = {}
    for layer, datatype in layout.core.label_layers:      # loop-ok: args
        text = layout.read_labels(layer, datatype).text_array
        out[f"{layer}/{datatype}"] = sorted(
            [int(x), int(y), s] for x, y, s in zip(text.x, text.y, text.text))
    return out


def _canonical(ring):
    """The ring without consecutive repeated points (KLayout keeps a point
    twice where two construction points coincide; the reader does not),
    started at its least vertex."""
    ring = [p for i, p in enumerate(ring) if p != ring[i - 1]]
    k = min(range(len(ring)), key=lambda j: ring[j])
    return ring[k:] + ring[:k]


def _polygons(layout):
    """layer -> sorted rings, each started at its least vertex."""
    out = {}
    for layer, datatype in layout.core.layers:            # loop-ok: args
        got = layout.read_layer(layer, datatype)
        out[f"{layer}/{datatype}"] = sorted(
            _canonical([[int(p[0]), int(p[1])] for p in got.vertices_of(i)])
            for i in range(got.size))                     # loop-ok: args
    return out


def test_the_files_are_the_ones_the_oracle_was_made_from():
    assert ORACLE["klayout"] == "0.30.9"
    for name, build in FILES.items():                     # loop-ok: args
        assert hashlib.sha256(build()).hexdigest() == ORACLE["digest"][name]


@pytest.mark.parametrize("name", sorted(L.LABEL_FILES))
def test_labels_match_klayout(tmp_path, name):
    expected = dict(ORACLE["answers"][name]["labels"])
    for (file_name, layer), labels in KNOWN_KLAYOUT_DIVERGENCE.items():
        if file_name == name:                             # loop-ok: args
            expected[layer] = labels
    assert _labels(_open(tmp_path, name)) == expected


def test_a_grid_repetition_gives_every_site(tmp_path):
    """A 2 x 2 grid on a label: four labels, the record's own first."""
    blob = o.assemble(o.cell(name="TOP") + o.record(o.XYABSOLUTE)
                      + o.text_record(10, 0, 0, 0, string="VDD",
                                      rep=o.repetition(1, nx=2, ny=2,
                                                       dx=100, dy=100)))
    layout = davinci.Layout(_layoutgen.write(str(tmp_path / "g.oas"), blob))
    assert _labels(layout) == {"10/0": [[0, 0, "VDD"], [0, 100, "VDD"],
                                        [100, 0, "VDD"], [100, 100, "VDD"]]}


def test_only_a_zero_step_copy_is_read_once(tmp_path):
    """A zero displacement in an explicit list puts the next copy on the
    site of the one before it; KLayout reads that copy once, and so does
    the reader. A list that returns to a site later reads it again, and
    two separate records on one site stay two labels."""
    labels = _labels(_open(tmp_path, "coincident_sites"))
    assert labels["10/0"] == [[0, 0, "T10"], [100, 0, "T10"],
                              [200, 0, "T10"]]
    assert labels["13/0"] == [[0, 0, "TWICE"], [0, 0, "TWICE"]]
    labels = _labels(_open(tmp_path, "dup_sites"))
    assert labels["2/0"] == [[0, 0, "BACK"], [0, 0, "BACK"],
                             [100, 0, "BACK"]]


def test_the_klayout_divergence_is_only_where_the_notes_say():
    """KLayout's stored answer differs from the format's exactly at the
    labels KNOWN_KLAYOUT_DIVERGENCE lists, and agrees once the table
    comes first."""
    for (name, layer), labels in KNOWN_KLAYOUT_DIVERGENCE.items():
        stored = ORACLE["answers"][name]["labels"][layer]  # loop-ok: args
        assert stored != labels
        assert [p[:2] for p in stored] == [p[:2] for p in labels]
    assert ORACLE["answers"]["table_cite_then_inline"]["labels"]["12/0"] == \
        [[0, 0, "TABLE"], [10, 0, "SECOND"]]


def test_paths_every_reader_holds_match_klayout(tmp_path):
    assert ORACLE["answers"]["fitting_paths"]["error"] is None
    expected = {layer: sorted(_canonical(r) for r in rings)
                for layer, rings in
                ORACLE["answers"]["fitting_paths"]["polygons"].items()}
    assert _polygons(_open(tmp_path, "fitting_paths")) == expected


def test_wide_paths_keep_their_width(tmp_path):
    """KLayout refuses the file; the outline is exact arithmetic: a flush
    path from (0, 0) to (WIDE_LENGTH, 0), half-width h, is the box
    (0, -h)-(WIDE_LENGTH, h)."""
    assert "overflow" in ORACLE["answers"]["wide_paths"]["error"].lower()
    expected = {f"{layer}/0": [[[0, -h], [0, h], [L.WIDE_LENGTH, h],
                                [L.WIDE_LENGTH, -h]]]
                for layer, h in L.WIDE_HALF_WIDTHS.items()}
    assert _polygons(_open(tmp_path, "wide_paths")) == expected


@pytest.mark.parametrize("half_width,extension", [((1 << 60) + 1, (0, 0)),
                                                  (1000, (1 << 61, 0))])
def test_a_path_past_the_strokers_range_is_refused(
        tmp_path, half_width, extension):
    blob = o.assemble(o.cell(name="TOP") + o.record(o.XYABSOLUTE)
                      + o.path(1, 0, [(0, 0), (1000, 0)], half_width,
                               extension=extension))
    layout = davinci.Layout(_layoutgen.write(str(tmp_path / "p.oas"), blob))
    with pytest.raises(RuntimeError, match="2\\^60"):
        layout.read_layer(1, 0)


def test_a_path_past_the_strokers_range_does_not_stop_the_open(tmp_path):
    """A malformed path on one layer: the file opens and is probed, the
    other layers read, and only a read of that layer is refused.

    The open-time probe counts such a shape as estimated instead of
    stroking it; refusing at open would fail a run whose rules never read
    the layer.
    """
    blob = o.assemble(o.cell(name="TOP") + o.record(o.XYABSOLUTE)
                      + o.path(1, 0, [(0, 0), (1000, 0)], (1 << 60) + 1)
                      + o.path(2, 0, [(0, 0), (1000, 0)], 50))
    layout = davinci.Layout(_layoutgen.write(str(tmp_path / "p.oas"), blob))
    counts = layout.core.probe_counts()
    keys = [int(key) for key in counts["keys"]]
    assert (1 << 16) in keys and (2 << 16) in keys
    assert int(counts["polygons"][keys.index(1 << 16)]) == 1
    assert len(layout.read_layer(2, 0)) == 1
    with pytest.raises(RuntimeError, match="2\\^60"):
        layout.read_layer(1, 0)


def test_a_string_number_past_the_readers_range_is_refused(tmp_path):
    """A TEXT citing string 2^31: refused at open, not read as a label
    with some other string (the number was cut to 32 bits)."""
    blob = o.assemble(o.cell(name="TOP") + o.record(o.XYABSOLUTE)
                      + o.text_record(10, 0, 0, 0, string_ref=1 << 31))
    path = _layoutgen.write(str(tmp_path / "s.oas"), blob)
    with pytest.raises(RuntimeError, match="text string reference number"):
        davinci.Layout(path).read_labels(10, 0)
