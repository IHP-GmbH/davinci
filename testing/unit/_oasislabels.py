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
"""The OASIS files of test_oasis_labels_paths.py, as bytes.

Kept apart from the test so the stored KLayout answers
(``data/oasis_labels/klayout_0_30_9.json``) are produced from exactly
these bytes: the generator that wrote the answers imports this module and
nothing else. Every file is one cell, ``TOP``, so a label's position in
the file is its position in the read.

Nothing here imports davinci.
"""

import _oasisgen as o

#: Path half-widths of ``wide_paths``: layer -> half-width. Layers 1 and 2
#: are the values that were narrowed to int32 (2^32 + 1 read 2 dbu wide,
#: 2^30 + 5 vanished); layer 3 is a control that always fitted.
WIDE_HALF_WIDTHS = {1: (1 << 32) + 1, 2: (1 << 30) + 5, 3: 1 << 20}

#: The length of every ``wide_paths`` centre line, along x from the origin.
WIDE_LENGTH = 1000


def _top(body, head=b"", tail=b""):
    """One file: name records ``head``, cell TOP holding ``body``, then
    name records ``tail`` (a name record ends the cell)."""
    return o.assemble(head + o.cell(name="TOP") + o.record(o.XYABSOLUTE)
                      + body + tail)


def every_repetition_label():
    """A label under each repetition type 1 to 11, one layer per type
    (layer 20 + type), plus: type 0 (reuse the previous repetition) on
    40/0, a label with none on 41/0, and a TEXTSTRING-cited label under a
    2 x 2 grid on 42/0."""
    body = b"".join(
        o.text_record(20 + kind, 0, 1000 * kind, 500, string=f"R{kind}",
                      rep=o.repetition(kind, grid=5))
        for kind in range(1, 12))                         # loop-ok: args
    body += o.text_record(40, 0, 0, 9000, string="REUSE",
                          rep=o.repetition(0))
    body += o.text_record(41, 0, 7, 9, string="PLAIN")
    body += o.text_record(42, 0, -300, -300, string_ref=0,
                          rep=o.repetition(1, nx=2, ny=2, dx=100, dy=100))
    return _top(body, head=o.record(o.TEXTSTRING_E, o.astr("CITED")
                                    + o.uns(0)))


def inline_then_table():
    """An inline label (10/0), a label citing string 0 (11/0), and only
    then the explicit ``TEXTSTRING "TABLE" 0``."""
    body = (o.text_record(10, 0, 0, 0, string="INLINE")
            + o.text_record(11, 0, 5, 5, string_ref=0))
    return _top(body, tail=o.record(o.TEXTSTRING_E, o.astr("TABLE")
                                    + o.uns(0)))


def cite_then_implicit():
    """An inline label (10/0), a label citing string 0 (11/0), then an
    IMPLICIT ``TEXTSTRING "TABLE"`` -- number 0 by the format."""
    body = (o.text_record(10, 0, 0, 0, string="INLINE")
            + o.text_record(11, 0, 5, 5, string_ref=0))
    return _top(body, tail=o.record(o.TEXTSTRING_I, o.astr("TABLE")))


def table_first():
    """The control: the table before the cell, then the same two
    labels."""
    body = (o.text_record(10, 0, 0, 0, string="INLINE")
            + o.text_record(11, 0, 5, 5, string_ref=0))
    return _top(body, head=o.record(o.TEXTSTRING_E, o.astr("TABLE")
                                    + o.uns(0)))


def modal_strings():
    """Labels that carry no string and take the modal one: after an
    inline string (12/0) and after a cited one (13/0), with the table
    after the cell."""
    body = (o.text_record(12, 0, 0, 0, string="FIRST")
            + o.text_record(12, 0, 10, 0)
            + o.text_record(13, 0, 0, 10, string_ref=0)
            + o.text_record(13, 0, 10, 10)
            + o.text_record(12, 0, 20, 0, string="SECOND")
            + o.text_record(12, 0, 30, 0))
    return _top(body, tail=o.record(o.TEXTSTRING_E, o.astr("TABLE")
                                    + o.uns(0)))


def forward_cite_then_inline():
    """A label citing string 0 before the table exists (12/0 at the
    origin), then an inline ``"SECOND"`` (12/0 at x = 10); the table
    after the cell."""
    body = (o.text_record(12, 0, 0, 0, string_ref=0)
            + o.text_record(12, 0, 10, 0, string="SECOND"))
    return _top(body, tail=o.record(o.TEXTSTRING_E, o.astr("TABLE")
                                    + o.uns(0)))


def table_cite_then_inline():
    """forward_cite_then_inline with the table BEFORE the cell."""
    body = (o.text_record(12, 0, 0, 0, string_ref=0)
            + o.text_record(12, 0, 10, 0, string="SECOND"))
    return _top(body, head=o.record(o.TEXTSTRING_E, o.astr("TABLE")
                                    + o.uns(0)))


def _explicit_gdeltas(displacements, grid=None):
    """Repetition type 10 (or 11 with ``grid``): successive packed
    g-delta displacements."""
    kind = 11 if grid else 10
    body = (o.uns(kind) + o.uns(len(displacements) - 1)
            + (o.uns(grid) if grid else b""))
    return body + b"".join(o.gdelta(dx, dy, packed=True)
                           for dx, dy in displacements)  # loop-ok: args


def coincident_sites():
    """Repetitions that name one site twice -- a zero displacement (10/0,
    and 11/0 on the record's own site), a zero spacing (12/0), a grid
    with a zero step (14/0) -- and, for contrast, two separate records on
    one site (13/0)."""
    body = (o.text_record(10, 0, 0, 0, string="T10",
                          rep=_explicit_gdeltas([(100, 0), (0, 0), (100, 0)]))
            + o.text_record(11, 0, 0, 0, string="T11",
                            rep=_explicit_gdeltas([(0, 0), (20, 0), (0, 0),
                                                   (20, 0)], grid=5))
            + o.text_record(12, 0, 0, 0, string="T4",
                            rep=o.uns(4) + o.uns(2) + o.uns(100) + o.uns(0)
                            + o.uns(100))
            + o.text_record(13, 0, 0, 0, string="TWICE")
            + o.text_record(13, 0, 0, 0, string="TWICE")
            + o.text_record(14, 0, 0, 0, string="R1",
                            rep=o.repetition(1, nx=2, ny=2, dx=0, dy=100)))
    return _top(body)


def _vector_grid(columns, rows, v1, v2):
    """Repetition type 8: ``columns`` x ``rows`` copies along the vectors
    ``v1`` (columns) and ``v2`` (rows), each a long-form g-delta."""
    return (o.uns(8) + o.uns(columns - 2) + o.uns(rows - 2)
            + o.gdelta(*v1, packed=False) + o.gdelta(*v2, packed=False))


def dup_sites():
    """Repetitions that come back to a site at a NON-zero step, each on
    the origin: an explicit list revisiting x = 200 (1/0) and the record's
    own site (2/0), a gridded list revisiting the origin (6/0), a 3 x 3
    vector grid with v1 = v2 (5/0, sites (c + r) * 100) -- and, as
    controls, a zero spacing (3/0, type 4) and a zero vector (4/0,
    type 9)."""
    body = (o.text_record(1, 0, 0, 0, string="C",
                          rep=_explicit_gdeltas([(200, 0), (-100, 0),
                                                 (100, 0)]))
            + o.text_record(2, 0, 0, 0, string="BACK",
                            rep=_explicit_gdeltas([(100, 0), (-100, 0)]))
            + o.text_record(3, 0, 0, 0, string="T4",
                            rep=o.repetition(4, offsets=[100, 0]))
            + o.text_record(4, 0, 0, 0, string="V0",
                            rep=o.uns(9) + o.uns(1)
                            + o.gdelta(0, 0, packed=False))
            + o.text_record(5, 0, 0, 0, string="V8",
                            rep=_vector_grid(3, 3, (100, 0), (100, 0)))
            + o.text_record(6, 0, 0, 0, string="G11",
                            rep=_explicit_gdeltas([(4, 0), (-8, 0), (4, 0)],
                                                  grid=25)))
    return _top(body)


def dup_grids():
    """Grid repetitions on the origin: a zero column step (1/0, type 1,
    3 x 2), a zero row step (2/0, 2 x 3), type 8 with v1 = 0 (3/0) or
    v2 = 0 (4/0), type 8 with distinct sites (5/0), type 8 3 x 2 with
    v1 = (100, 0), v2 = (200, 0) (6/0: x = 200 twice), an explicit list
    whose first displacement is zero (7/0), type 3 with a zero spacing
    (8/0), and type 8 3 x 2 with v1 = v2 (9/0: the copy after the last
    of one column falls on the first of the next)."""
    body = (o.text_record(1, 0, 0, 0, string="R1X0",
                          rep=o.repetition(1, nx=3, ny=2, dx=0, dy=100))
            + o.text_record(2, 0, 0, 0, string="R1Y0",
                            rep=o.repetition(1, nx=2, ny=3, dx=100, dy=0))
            + o.text_record(3, 0, 0, 0, string="R8V1Z",
                            rep=_vector_grid(2, 2, (0, 0), (0, 100)))
            + o.text_record(4, 0, 0, 0, string="R8V2Z",
                            rep=_vector_grid(2, 2, (0, 100), (0, 0)))
            + o.text_record(5, 0, 0, 0, string="R8CTL",
                            rep=_vector_grid(2, 2, (100, 0), (200, 0)))
            + o.text_record(6, 0, 0, 0, string="R8K2",
                            rep=_vector_grid(3, 2, (100, 0), (200, 0)))
            + o.text_record(7, 0, 0, 0, string="E0FIRST",
                            rep=_explicit_gdeltas([(0, 0), (100, 0)]))
            + o.text_record(8, 0, 0, 0, string="R3Y0",
                            rep=o.repetition(3, ny=3, dy=0))
            + o.text_record(9, 0, 0, 0, string="R8ADJ",
                            rep=_vector_grid(3, 2, (100, 0), (100, 0))))
    return _top(body)


def wide_paths():
    """Straight flush paths of length WIDE_LENGTH along x from the origin,
    one per layer of WIDE_HALF_WIDTHS."""
    body = b"".join(
        o.path(layer, 0, [(0, 0), (WIDE_LENGTH, 0)], half_width,
               extension=(0, 0))
        for layer, half_width in WIDE_HALF_WIDTHS.items())  # loop-ok: args
    return _top(body)


def fitting_paths():
    """Paths every reader holds in 32 bits: half-widths 2^20 and
    2^29 - 3 flush (layers 3, 4), and 2^20 with extensions 2^21 and -300
    (layer 5) -- the widths the int32 narrowing never touched, so the
    int64 path must read them as before."""
    body = (o.path(3, 0, [(0, 0), (WIDE_LENGTH, 0)], 1 << 20,
                   extension=(0, 0))
            + o.path(4, 0, [(0, 0), (WIDE_LENGTH, 0)], (1 << 29) - 3,
                     extension=(0, 0))
            + o.path(5, 0, [(0, 0), (WIDE_LENGTH, 0), (WIDE_LENGTH, 5000)],
                     1 << 20, extension=(1 << 21, -300)))
    return _top(body)


#: Every file: name -> builder.
LABEL_FILES = {
    "every_repetition_label": every_repetition_label,
    "inline_then_table": inline_then_table,
    "cite_then_implicit": cite_then_implicit,
    "table_first": table_first,
    "modal_strings": modal_strings,
    "forward_cite_then_inline": forward_cite_then_inline,
    "table_cite_then_inline": table_cite_then_inline,
    "coincident_sites": coincident_sites,
    "dup_sites": dup_sites,
    "dup_grids": dup_grids,
}
PATH_FILES = {"wide_paths": wide_paths, "fitting_paths": fitting_paths}
