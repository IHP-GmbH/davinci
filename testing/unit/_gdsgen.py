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
"""A GDSII writer, record by record, for what a normal tool will not emit.

The well-formed designs come from KLayout -- see ``_layoutgen`` -- so
that a disagreement about them is davinci's and not the fixture's. This
module exists for everything KLayout cannot or will not produce:

  * the records it never writes -- NODE, ELFLAGS, PLEX, REFLIBS, FONTS,
    ATTRTABLE, GENERATIONS: library and element furniture a reader must
    skip without losing its place. These stay in ``every_record_gds``,
    which KLayout still reads, so it keeps its value as a reference;
  * the records KLayout REFUSES -- the 0x5A vendor path, STRTYPE,
    TEXTNODE, STYPTABLE, UINTEGER, USTRING, ELKEY, LINKTYPE, LINKKEYS.
    Each was measured individually and each is named by davinci's own
    enum, so they go in ``exotic_records_gds``, which is davinci-only by
    construction;
  * a library whose USER unit is a millimetre, where reading the first
    UNITS field instead of the metres field makes every coordinate a
    thousand times too small;
  * DEGENERATE elements -- a zero-width path, a two-point boundary, a
    collinear ring, a zero-step AREF -- which parse cleanly and describe
    no area, and must therefore be dropped rather than carried forward
    as geometry the layout does not have;
  * MALFORMED files -- a record shorter than its own header, a length
    that overruns the file, a missing ENDEL, a cyclic hierarchy -- where
    the only acceptable outcomes are a refusal or a visibly short read.

A GDS record states its own length, so a bad one is more survivable here
than in OASIS. That makes it MORE important to check, not less: a reader
that resynchronises on the next plausible record header can walk right
past a corrupt element and report the rest as if nothing happened.
"""

import struct

# The full record table, exactly as the parser's enum has it. Every one
# of these appears in at least one fixture below.
HEADER, BGNLIB, LIBNAME, UNITS, ENDLIB = 0x0002, 0x0102, 0x0206, 0x0305, 0x0400
BGNSTR, STRNAME, ENDSTR = 0x0502, 0x0606, 0x0700
BOUNDARY, PATH, SREF, AREF, TEXT = 0x0800, 0x0900, 0x0A00, 0x0B00, 0x0C00
LAYER, DATATYPE, WIDTH, XY, ENDEL = 0x0D02, 0x0E02, 0x0F03, 0x1003, 0x1100
SNAME, COLROW = 0x1206, 0x1302
TEXTNODE, NODE, TEXTTYPE, PRESENTATION = 0x1400, 0x1500, 0x1602, 0x1701
STRING, STRANS, MAG, ANGLE = 0x1906, 0x1A01, 0x1B05, 0x1C05
UINTEGER, USTRING, REFLIBS, FONTS = 0x1D02, 0x1E06, 0x1F06, 0x2006
PATHTYPE, GENERATIONS, ATTRTABLE = 0x2102, 0x2202, 0x2306
STYPTABLE, STRTYPE, ELFLAGS, ELKEY = 0x2406, 0x2502, 0x2601, 0x2703
LINKTYPE, LINKKEYS, NODETYPE = 0x2802, 0x2903, 0x2A02
PROPATTR, PROPVALUE = 0x2B02, 0x2C06
BOX, BOXTYPE, PLEX = 0x2D00, 0x2E02, 0x2F03
BGNEXTN, ENDEXTN = 0x3003, 0x3103

# Not in the format's table. Real files carry it and the decoder treats
# it as a PATH, so a fixture has to carry it too.
VENDOR_PATH = 0x5A00

STAMP = [2026, 8, 22, 0, 0, 0] * 2


def rec(rtype, payload=b""):
    """One record: length, type, payload.

    Parameters
    ----------
    rtype : int
        Packed record id and data type.
    payload : bytes, optional
        Body, padded to an even length.

    Returns
    -------
    bytes
        The record.
    """
    if len(payload) % 2:
        payload += b"\0"
    return struct.pack(">HH", len(payload) + 4, rtype) + payload


def i2(*vals):
    """Pack int16 values.

    Parameters
    ----------
    *vals : int
        The values.

    Returns
    -------
    bytes
        Big-endian int16.
    """
    return struct.pack(f">{len(vals)}h", *vals)


def i4(*vals):
    """Pack int32 values.

    Parameters
    ----------
    *vals : int
        The values.

    Returns
    -------
    bytes
        Big-endian int32.
    """
    return struct.pack(f">{len(vals)}i", *vals)


def real8(value):
    """One GDS 8-byte real: excess-64, base 16.

    Parameters
    ----------
    value : float
        The number.

    Returns
    -------
    bytes
        Its encoding.
    """
    if value == 0:
        return b"\0" * 8
    sign, v, exp = (0x80 if value < 0 else 0), abs(value), 64
    while v >= 1.0:
        v, exp = v / 16.0, exp + 1
    while v < 1.0 / 16.0:
        v, exp = v * 16.0, exp - 1
    mant = int(round(v * (1 << 56)))
    if mant >> 56:
        mant, exp = mant >> 4, exp + 1
    return bytes([sign | exp]) + mant.to_bytes(7, "big")


def _xy(pts):
    """An XY record for a list of points.

    Parameters
    ----------
    pts : list of tuple
        The points.

    Returns
    -------
    bytes
        The record.
    """
    return rec(XY, i4(*[c for p in pts for c in p]))


# ------------------------------------------------------------- elements


def boundary(layer, dtype, pts, close=True, extra=b"", pre=b""):
    """A BOUNDARY element.

    Parameters
    ----------
    layer, dtype : int
        Layer and datatype.
    pts : list of tuple
        Ring vertices, first NOT repeated.
    close : bool, optional
        Repeat the first vertex as the last, as the format requires.
        False builds the unclosed ring some writers emit.
    extra : bytes, optional
        Records between XY and ENDEL -- where PROPATTR/PROPVALUE go.
    pre : bytes, optional
        Records between BOUNDARY and LAYER -- ELFLAGS and PLEX belong
        here and NOWHERE ELSE.

    Returns
    -------
    bytes
        The element.

    Notes
    -----
    THE ORDER IS PART OF THE GRAMMAR: an element is its own record, then
    the optional ELFLAGS and PLEX, then LAYER, DATATYPE and XY. Putting
    ELFLAGS after DATATYPE is not a stylistic difference -- a conforming
    reader is looking for XY by then and refuses the element. Properties
    are the mirror image: they come AFTER XY, never before it. Both
    measured against KLayout, which says "XY record expected" either
    way.
    """
    ring = list(pts) + ([pts[0]] if close else [])
    return (rec(BOUNDARY) + pre + rec(LAYER, i2(layer))
            + rec(DATATYPE, i2(dtype)) + _xy(ring) + extra + rec(ENDEL))


def box(layer, boxtype, pts):
    """A BOX element -- BOXTYPE carries what DATATYPE carries elsewhere.

    Parameters
    ----------
    layer, boxtype : int
        Layer and box type.
    pts : list of tuple
        Corners, first NOT repeated.

    Returns
    -------
    bytes
        The element.
    """
    return (rec(BOX) + rec(LAYER, i2(layer)) + rec(BOXTYPE, i2(boxtype))
            + _xy(list(pts) + [pts[0]]) + rec(ENDEL))


def path(layer, dtype, pts, width, path_type=None, bgn=None, end=None,
         vendor=False):
    """A PATH element, stroked by the reader into polygons.

    Parameters
    ----------
    layer, dtype : int
        Layer and datatype.
    pts : list of tuple
        Centre line.
    width : int
        Path width. ZERO IS A REAL CASE and must not become a ring.
    path_type : int, optional
        0 flush, 1 round, 2 half-width square, 4 custom.
    bgn, end : int, optional
        Custom extensions for path type 4.
    vendor : bool, optional
        Open with the 0x5A record instead of PATH.

    Returns
    -------
    bytes
        The element.
    """
    out = rec(VENDOR_PATH if vendor else PATH)
    out += rec(LAYER, i2(layer)) + rec(DATATYPE, i2(dtype))
    if path_type is not None:
        out += rec(PATHTYPE, i2(path_type))
    out += rec(WIDTH, i4(width))
    if bgn is not None:
        out += rec(BGNEXTN, i4(bgn))
    if end is not None:
        out += rec(ENDEXTN, i4(end))
    return out + _xy(pts) + rec(ENDEL)


def text(layer, ttype, x, y, label, presentation=None):
    """A TEXT element.

    Parameters
    ----------
    layer, ttype : int
        Layer and text type.
    x, y : int
        Position.
    label : str
        The string.
    presentation : int, optional
        A PRESENTATION record, which the reader must skip.

    Returns
    -------
    bytes
        The element.
    """
    out = rec(TEXT) + rec(LAYER, i2(layer)) + rec(TEXTTYPE, i2(ttype))
    if presentation is not None:
        out += rec(PRESENTATION, i2(presentation))
    return out + _xy([(x, y)]) + rec(STRING, label.encode()) + rec(ENDEL)


def node(layer, nodetype, pts):
    """A NODE element -- electrical, carrying no geometry to check.

    Parameters
    ----------
    layer, nodetype : int
        Layer and node type.
    pts : list of tuple
        Its points.

    Returns
    -------
    bytes
        The element.

    Notes
    -----
    Present so a fixture can prove it is SKIPPED. A reader that fell
    through to the XY branch would turn a net's centre line into a
    polygon on a layer a rule is checking.
    """
    return (rec(NODE) + rec(LAYER, i2(layer)) + rec(NODETYPE, i2(nodetype))
            + _xy(pts) + rec(ENDEL))


def textnode(layer, pts):
    """A TEXTNODE element, likewise skipped.

    Parameters
    ----------
    layer : int
        Its layer.
    pts : list of tuple
        Its points.

    Returns
    -------
    bytes
        The element.
    """
    return (rec(TEXTNODE) + rec(LAYER, i2(layer)) + rec(TEXTTYPE, i2(0))
            + _xy(pts) + rec(ENDEL))


def _transform(reflect, mag, angle):
    """The optional STRANS/MAG/ANGLE trio.

    Parameters
    ----------
    reflect : bool
        Mirror about x before rotating.
    mag : float or None
        Magnification.
    angle : float or None
        Rotation in degrees.

    Returns
    -------
    bytes
        The records, or empty.
    """
    if not reflect and mag is None and angle is None:
        return b""
    out = rec(STRANS, i2(-32768 if reflect else 0))
    if mag is not None:
        out += rec(MAG, real8(mag))
    if angle is not None:
        out += rec(ANGLE, real8(angle))
    return out


def sref(name, x, y, reflect=False, mag=None, angle=None, extra=b""):
    """An SREF: one placement of one cell.

    Parameters
    ----------
    name : str
        Referenced cell.
    x, y : int
        Origin.
    reflect : bool, optional
        Mirror about x.
    mag : float, optional
        Magnification.
    angle : float, optional
        Rotation in degrees.
    extra : bytes, optional
        Records to insert before XY.

    Returns
    -------
    bytes
        The element.
    """
    return (rec(SREF) + rec(SNAME, name.encode())
            + _transform(reflect, mag, angle) + extra
            + _xy([(x, y)]) + rec(ENDEL))


def aref(name, x, y, cols, rows, col_step, row_step,
         reflect=False, mag=None, angle=None):
    """An AREF: a whole lattice of placements as ONE record.

    Parameters
    ----------
    name : str
        Referenced cell.
    x, y : int
        Lattice origin.
    cols, rows : int
        Lattice extent.
    col_step, row_step : int
        Pitch along each axis.
    reflect : bool, optional
        Mirror about x.
    mag : float, optional
        Magnification.
    angle : float, optional
        Rotation in degrees.

    Returns
    -------
    bytes
        The element.

    Notes
    -----
    XY is THREE points -- origin, column end-corner, row end-corner --
    and the corners are the FULL span, ``cols * step`` from the origin,
    not the last placement. Reading them as the last placement puts
    every replica one pitch short.
    """
    pts = [(x, y), (x + cols * col_step, y), (x, y + rows * row_step)]
    return (rec(AREF) + rec(SNAME, name.encode())
            + _transform(reflect, mag, angle)
            + rec(COLROW, i2(cols, rows)) + _xy(pts) + rec(ENDEL))


def prop(attr, value):
    """A PROPATTR/PROPVALUE pair.

    Parameters
    ----------
    attr : int
        Attribute number.
    value : str
        Attribute value.

    Returns
    -------
    bytes
        The two records.

    Notes
    -----
    Deliberately not read -- see the workspace rule. What matters is
    that skipping them does not lose the reader's place.
    """
    return rec(PROPATTR, i2(attr)) + rec(PROPVALUE, value.encode())


def ignorable():
    """The two optional element records the grammar allows, in order.

    Returns
    -------
    bytes
        ELFLAGS and PLEX. Belongs in ``boundary``'s ``pre``, before
        LAYER -- see its notes.
    """
    return rec(ELFLAGS, i2(0)) + rec(PLEX, i4(1))


def unreleased_element():
    """ELKEY, LINKTYPE and LINKKEYS: named by the enum, refused by KLayout.

    Returns
    -------
    bytes
        The three records.

    Notes
    -----
    Unreleased GDS features. This parser's enum names them, so the
    reader has an opinion; KLayout has one too and it is "no". They
    therefore live only in the exotic fixture, which is davinci-only by
    construction.
    """
    return rec(ELKEY, i4(7)) + rec(LINKTYPE, i2(0)) + rec(LINKKEYS, i4(0, 0))


def structure(name, body, strtype=False):
    """One structure.

    Parameters
    ----------
    name : str
        Cell name.
    body : bytes
        Its elements.
    strtype : bool, optional
        Emit a STRTYPE record, which the reader must skip.

    Returns
    -------
    bytes
        The structure.
    """
    head = rec(BGNSTR, i2(*STAMP)) + rec(STRNAME, name.encode())
    if strtype:
        head += rec(STRTYPE, i2(0))
    return head + body + rec(ENDSTR)


def library(cells, user_per_db=1e-3, metres_per_db=1e-9, name=b"FIXTURE",
            furniture=False, end_library=True):
    """A whole GDS library.

    Parameters
    ----------
    cells : bytes
        Concatenated structures, children before parents.
    user_per_db : float, optional
        User units per database unit -- NOMINAL.
    metres_per_db : float, optional
        Metres per database unit -- the physical one.
    name : bytes, optional
        Library name.
    furniture : bool, optional
        Include the library-header records nothing reads: REFLIBS,
        FONTS, ATTRTABLE, GENERATIONS, STYPTABLE, UINTEGER, USTRING.
    end_library : bool, optional
        Write ENDLIB. False builds the unterminated file.

    Returns
    -------
    bytes
        The complete file.
    """
    out = rec(HEADER, i2(600)) + rec(BGNLIB, i2(*STAMP))
    out += rec(LIBNAME, name)
    if furniture:
        out += (rec(REFLIBS, b"A" * 45 + b"B" * 45) + rec(FONTS, b"F" * 176)
                + rec(ATTRTABLE, b"attr.tbl") + rec(GENERATIONS, i2(3)))
    if furniture == "exotic":
        # STYPTABLE, UINTEGER and USTRING are in the format's table and in
        # this parser's enum, and KLAYOUT REFUSES ALL THREE -- measured, not
        # assumed. They are kept in their own fixture rather than dropped:
        # the reader names them, so something should prove what it does
        # with them, but a file carrying them cannot also serve as a
        # KLayout-verified reference.
        out += (rec(STYPTABLE, b"styp.tbl") + rec(UINTEGER, i2(0))
                + rec(USTRING, b"ustring"))
    out += rec(UNITS, real8(user_per_db) + real8(metres_per_db))
    return out + cells + (rec(ENDLIB) if end_library else b"")


# ----------------------------------------------------------- the corpus

RECT = [(0, 0), (2000, 0), (2000, 1000), (0, 1000)]
TRI = [(0, 0), (3000, 0), (0, 4000)]


def every_record_gds():
    """One library carrying every GDS record the parser names.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    Most of these produce nothing. The assertion is that they cost
    nothing either -- that a reader steps over REFLIBS, FONTS, NODE,
    TEXTNODE, PLEX, ELFLAGS and the property pairs without losing its
    place, so the geometry AROUND them still reads exactly.

    Layer map: 1/0 a boundary wrapped in every ignorable element
    record; 2/5 a BOX on its BOXTYPE; 3/0 a NODE, which is not
    geometry; 4/0 a TEXTNODE, likewise; 5/0 a boundary with
    properties; 6/0 the vendor path.
    """
    body = (boundary(1, 0, RECT, pre=ignorable())
            + box(2, 5, [(0, 0), (500, 0), (500, 500), (0, 500)])
            + node(3, 0, [(0, 0), (100, 100)])
            + boundary(5, 0, TRI, extra=prop(61, "keep-going"))
            + text(7, 0, 10, 10, "LBL", presentation=0x0005))
    return library(structure("EVERY", body), furniture=True)


def exotic_records_gds():
    """The three header records KLayout will not read, and geometry after.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    STYPTABLE, UINTEGER, USTRING, STRTYPE, TEXTNODE, the unreleased
    element records, and the 0x5A VENDOR PATH. Every one is named by
    this parser's own enum and refused by KLayout -- measured, one at a
    time -- so the reader has an opinion about each whether or not
    anyone has checked what it is, and the geometry after them is how
    that opinion becomes visible.

    Kept apart from ``every_record_gds`` for exactly that reason: that
    file has to stay KLayout-readable to be worth anything as a
    reference, and one of these records would cost it that.
    """
    body = (textnode(4, [(0, 0)])
            + path(6, 0, [(0, 0), (900, 0)], 120, vendor=True)
            + boundary(1, 0, RECT, pre=unreleased_element()))
    return library(structure("EXOTIC", body, strtype=True),
                   furniture="exotic")


def paths_gds():
    """Every path type, and the zero-width path beside them.

    Returns
    -------
    bytes
        The complete file.
    """
    line = [(0, 0), (5000, 0), (5000, 5000)]
    # A turn SHARPER THAN A RIGHT ANGLE, which the 90-degree line above
    # never makes. Past 90 the mitre point runs away from the corner, so
    # the stroker stops mitring and CUTS the outer side square instead --
    # a different construction, reached only when the two edge normals
    # point away from each other, and the only thing that consults the
    # turn's direction. Both an acute left turn and its mirror, because
    # the cut is applied to the OUTER side and which side that is
    # depends on the sign of the turn.
    acute_left = [(0, 0), (5000, 0), (1000, 2000)]
    acute_right = [(0, 0), (5000, 0), (1000, -2000)]
    hairpin = [(0, 0), (5000, 0), (0, 60)]
    body = (path(1, 0, line, 200, path_type=0)
            + path(1, 1, line, 200, path_type=1)
            + path(1, 2, line, 200, path_type=2)
            + path(1, 4, line, 200, path_type=4, bgn=70, end=130)
            + path(2, 0, line, 0)                      # ZERO WIDTH
            + path(2, 1, line, -200)                   # negative width
            + path(3, 0, [(0, 0), (0, 0)], 200)        # no length
            + path(4, 0, acute_left, 200, path_type=0)
            + path(4, 1, acute_right, 200, path_type=0)
            + path(4, 2, hairpin, 200, path_type=0)
            + path(4, 3, acute_left, 200, path_type=1))
    return library(structure("PATHS", body))


def millimetre_gds():
    """A library whose USER unit is a millimetre, not a micron.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    1e-6 user units against 1e-9 metres. Taking ``1 / user`` gives
    1,000,000 and every coordinate lands a thousand times too small; the
    metres field gives the right 1,000. A photonics subject in the
    corpus is shaped exactly like this, which is how it was found.
    """
    return library(structure("MM", boundary(1, 0, RECT)),
                   user_per_db=1e-6, metres_per_db=1e-9)


def wide_gds():
    """Coordinates far enough out to force the int64 run width.

    Returns
    -------
    bytes
        The complete file.
    """
    big = 2_000_000_000
    ring = [(big - 4000, 0), (big, 0), (big, 4000), (big - 4000, 4000)]
    return library(structure("WIDE", boundary(11, 0, ring)))


def flat_multiplicity_gds(hierarchical=False):
    """Both ways one GDS cell can state several rings on one layer.

    Parameters
    ----------
    hierarchical : bool, optional
        Put the same elements in a child cell and place it once from a
        top cell. The geometry is identical; the READ is not, because
        two cells and a placement send it down the general path instead
        of the streaming one.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    GDS has no repetition record, so the multiplicity OASIS states once
    and expands is stated here the only way this format allows: by
    repeating the element. The two rectangles at the origin are
    byte-identical occurrences, not one shape written twice, and a
    reader that collapses them has invented a fact about the layout.

    The round-ended path was built as a union of overlapping pieces,
    one PATH record leaving the decoder five times; it is one ring now,
    its bend mitred, like every other path.

    The stroked paths leave by a DIFFERENT exit than a closed boundary
    does, and which exit a ring takes matters far more to a streaming
    reader than to the collecting one. The collecting reader would
    still find a mis-routed ring sitting in the bucket. The streaming
    reader never looks at the bucket, so a ring not handed to the
    consumer is not misplaced -- it is gone, and the layer reads as a
    smaller layout that nothing complains about.

    BOX is here for the same reason at lower stakes: it shares the
    boundary exit but arrives by another record, and BOXTYPE carries
    the datatype that DATATYPE carries everywhere else. The 0x5A
    vendor path is the third record that strokes.

    Every element is on 70/0, so one read sees all of them, and each
    sits in its own horizontal band so a row can be attributed to the
    record it came from. The pairing is deliberate: this is the GDS
    twin of ``_oasisgen.flat_multiplicity``.
    """
    duplicate = boundary(70, 0, [(0, 0), (400, 0), (400, 200), (0, 200)])
    body = (duplicate + duplicate
            + box(70, 0, [(5000, 0), (5400, 0), (5400, 200), (5000, 200)])
            + path(70, 0, [(0, 1000), (2000, 1000)], 200, path_type=0)
            + path(70, 0, [(0, 2000), (2000, 2000), (2000, 3000)], 200,
                   path_type=1)
            + path(70, 0, [(0, 4000), (2000, 4000)], 200, vendor=True))
    if hierarchical:
        return library(structure("FM_LEAF", body)
                       + structure("FM_TOP", sref("FM_LEAF", 0, 0)))
    return library(structure("FLAT_MULTIPLICITY", body))


# ------------------------------------------------- degenerate, not broken


def degenerate_gds():
    """Elements that PARSE cleanly and describe no area.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    Nothing here is malformed; every record is well-formed and every
    field is in range. That is what makes them the dangerous class: a
    reader that carries them forward invents geometry, and the invented
    geometry looks exactly like real geometry to everything downstream.

        1/0   a two-point ring
        1/1   a one-point ring
        1/2   a ring of identical points
        1/3   three collinear points -- zero area, three vertices
        1/4   a ring that does NOT repeat its first vertex
        2/0   a zero-width path
        3/0   an AREF with a zero step: every replica on top of the last
        3/1   an AREF of 1x1, which is an SREF wearing an array record
        4/0   an SREF magnified by zero
        5/0   an empty XY on a boundary
    """
    body = (boundary(1, 0, [(0, 0), (100, 100)])
            + boundary(1, 1, [(0, 0)])
            + boundary(1, 2, [(5, 5), (5, 5), (5, 5)])
            + boundary(1, 3, [(0, 0), (1000, 0), (2000, 0)])
            + boundary(1, 4, RECT, close=False)
            + path(2, 0, [(0, 0), (1000, 0)], 0)
            + rec(BOUNDARY) + rec(LAYER, i2(5)) + rec(DATATYPE, i2(0))
            + rec(XY, b"") + rec(ENDEL))
    leaf = structure("D_LEAF", boundary(9, 0, RECT))
    top = structure("D_TOP",
                    body
                    + aref("D_LEAF", 0, 0, 3, 3, 0, 0)
                    + aref("D_LEAF", 0, 40000, 1, 1, 1000, 1000))
    return library(leaf + top)


def zero_magnification_gds():
    """An SREF magnified by zero: a placement that occupies no space.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    ITS OWN FIXTURE because KLayout does not merely reject this file --
    it fails an internal assertion on it (``mag > 0.0``), measured here.
    Left in the main degenerate library it would take every other case
    in that file down with it and cost the KLayout cross-check.

    A zero magnification collapses the placed cell to a point. The
    transform is not invertible, so anything that composes it is working
    with a singular matrix.
    """
    return library(structure("Z_LEAF", boundary(9, 0, RECT))
                   + structure("Z_TOP", sref("Z_LEAF", 1000, 0, mag=0.0)))


def cyclic_gds():
    """Two cells that place each other. There is no top and no bottom.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    A hierarchy walk over this does not terminate unless something
    detects the cycle, and the top-cell rule -- "a cell nothing
    references" -- selects NEITHER of them. Both outcomes are worth
    pinning: a refusal is right, and so is an empty top set; silently
    recursing is not.
    """
    return library(structure("PING", boundary(1, 0, RECT)
                             + sref("PONG", 1000, 0))
                   + structure("PONG", boundary(2, 0, RECT)
                               + sref("PING", 2000, 0)))


def self_reference_gds():
    """A cell that places itself.

    Returns
    -------
    bytes
        The complete file.
    """
    return library(structure("OUROBOROS",
                             boundary(1, 0, RECT) + sref("OUROBOROS", 10, 10)))


def dangling_sref_gds():
    """An SREF naming a structure the library does not contain.

    Returns
    -------
    bytes
        The complete file.
    """
    return library(structure("ALONE",
                             boundary(1, 0, RECT) + sref("ABSENT", 100, 100)))


def duplicate_names_gds():
    """Two structures with the same name.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    The format does not permit it and files contain it anyway. Whatever
    the reader does -- merge, keep the first, keep the last -- it must
    be the same thing every time, and a test is how that stays true.
    """
    return library(structure("TWICE", boundary(1, 0, RECT))
                   + structure("TWICE", boundary(2, 0, TRI))
                   + structure("PARENT", sref("TWICE", 0, 0)))


# ------------------------------------------------------------- malformed


def missing_units_gds():
    """A library with no UNITS record at all.

    Returns
    -------
    bytes
        The complete file.
    """
    return (rec(HEADER, i2(600)) + rec(BGNLIB, i2(*STAMP))
            + rec(LIBNAME, b"NOUNITS")
            + structure("ONLY", boundary(1, 0, RECT)) + rec(ENDLIB))


def bad_units_gds():
    """A UNITS record whose metres-per-database-unit is zero.

    Returns
    -------
    bytes
        The complete file.
    """
    return library(structure("ONLY", boundary(1, 0, RECT)),
                   metres_per_db=0.0)


def truncated_units_gds():
    """A UNITS record that promises sixteen bytes and carries eight.

    Returns
    -------
    bytes
        The complete file.
    """
    body = (rec(HEADER, i2(600)) + rec(BGNLIB, i2(*STAMP))
            + rec(LIBNAME, b"CUTUNITS"))
    return (body + struct.pack(">HH", 20, UNITS) + real8(1e-3)
            + structure("ONLY", boundary(1, 0, RECT)) + rec(ENDLIB))


def odd_xy_gds():
    """An XY payload that is not a whole number of coordinate pairs.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    The decoder computes its point count as ``payload / 8``. A payload
    of 20 bytes is two points and four spare, and the spare bytes are
    silently dropped -- so the element decodes into something plausible
    that the file did not state.
    """
    body = (rec(BOUNDARY) + rec(LAYER, i2(1)) + rec(DATATYPE, i2(0))
            + rec(XY, i4(0, 0, 100, 0) + struct.pack(">i", 100))
            + rec(ENDEL))
    return library(structure("ODDXY", body))


def short_record_gds():
    """A record whose declared length is below the four-byte header.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    A length of 2 cannot even cover the header that states it. Trusting
    it moves the cursor BACKWARDS, and a reader without a floor here
    loops forever on one record.
    """
    good = library(structure("ONLY", boundary(1, 0, RECT)))
    return good[:-4] + struct.pack(">HH", 2, ENDLIB) + rec(ENDLIB)


def overrun_record_gds():
    """A record whose declared length runs past the end of the file.

    Returns
    -------
    bytes
        The complete file.
    """
    head = (rec(HEADER, i2(600)) + rec(BGNLIB, i2(*STAMP))
            + rec(LIBNAME, b"OVERRUN")
            + rec(UNITS, real8(1e-3) + real8(1e-9))
            + rec(BGNSTR, i2(*STAMP)) + rec(STRNAME, b"ONLY"))
    return head + struct.pack(">HH", 4096, XY) + i4(0, 0, 10, 0)


def missing_endel_gds():
    """An element that never ends before the next one begins.

    Returns
    -------
    bytes
        The complete file.
    """
    body = (rec(BOUNDARY) + rec(LAYER, i2(1)) + rec(DATATYPE, i2(0))
            + _xy(list(RECT) + [RECT[0]])
            + rec(BOUNDARY) + rec(LAYER, i2(2)) + rec(DATATYPE, i2(0))
            + _xy(list(TRI) + [TRI[0]]) + rec(ENDEL))
    return library(structure("NOENDEL", body))


def missing_endstr_gds():
    """A structure with no ENDSTR before the next BGNSTR.

    Returns
    -------
    bytes
        The complete file.
    """
    first = (rec(BGNSTR, i2(*STAMP)) + rec(STRNAME, b"FIRST")
             + boundary(1, 0, RECT))
    return library(first + structure("SECOND", boundary(2, 0, TRI)))


def no_endlib_gds():
    """A library that simply stops.

    Returns
    -------
    bytes
        The complete file.
    """
    return library(structure("ONLY", boundary(1, 0, RECT)),
                   end_library=False)


def empty_library_gds():
    """A valid header and footer with no structures between them.

    Returns
    -------
    bytes
        The complete file.
    """
    return library(b"")


def unknown_record_gds():
    """A record type the parser's table does not name.

    Returns
    -------
    bytes
        The complete file.

    Notes
    -----
    GDS records carry their own length, so the right answer is to skip
    it and carry on -- which the geometry after it is here to prove.
    """
    body = (boundary(1, 0, RECT) + rec(0x7700, b"\0" * 8)
            + boundary(2, 0, TRI))
    return library(structure("UNKNOWN", body))
