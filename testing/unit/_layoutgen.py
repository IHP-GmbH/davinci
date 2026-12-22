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
"""Assemble every layout fixture the suite reads. Code, not data.

NO SYNTHETIC LAYOUT IS COMMITTED. Layouts do not belong inside
``davinci/`` and a unit suite may not reach for the corpus, so the files
are BUILT into the run's temporary directory. What the repository
carries is this module, the two writers beside it, and two small
layouts in ``data/photonics`` that other projects published.

Where each fixture comes from, and why
--------------------------------------
KLAYOUT writes the well-formed GDS designs. It is the reference
implementation, so a davinci disagreement about one of them is
davinci's; a hand-written file could always be the thing at fault.

``_gdsgen`` writes what KLayout will not: the 0x5A vendor record, NODE,
the library-header furniture, a millimetre user unit, and every
degenerate and malformed case.

``_oasisgen`` writes ALL the OASIS, record by record. Here the reasoning
inverts: a reference writer emits the subset it prefers -- one
point-list encoding, one repetition kind, one CBLOCK layout -- and the
decoder has to survive the whole format. Reaching the CBLOCK
continuation path, or point-list type 5, or repetition type 11, means
writing them.

PHOTONICS is long rings, about two hundred vertices to a polygon and
most of them curved, in hierarchies whose components abut end to end. Three designs are drawn
here (``_build_phot_*``); the two tracked ones were written by other
tools, and are stored gzipped, which also puts the compressed-container
path on files we did not write. Their origin and licence are in NOTICE.

The mangled variants -- renamed, gzipped, truncated, overwritten magic
-- are byte operations and need no format knowledge, so they apply to
whatever they are given.
"""

import gzip
import math
import os
import shutil

import _gdsgen
import _oasisgen

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PHOTONICS = os.path.join(DATA, "photonics")

# The design KLayout builds for us. Three levels, an array, and every
# transform kind including one that is NOT a quarter turn -- orthogonal
# angles take an exact integer path and everything else goes through the
# transform's single authorised float, so a fixture without a skewed
# placement exercises half the code.
#
# THROUGH THE MODULE, NOT THE BINARY. This was a ruby heredoc run by
# `klayout -b -r`, and the binary is an OPTIONAL tool: when it was
# absent every fixture below was absent with it and about a hundred
# tests SKIPPED, in CI as readily as anywhere. `klayout.db` is the same
# reference implementation reached through a wheel that pip installs
# from requirements-test.txt, so the fixtures are now unconditionally
# available and nothing here can skip. Verified byte-for-byte against
# the binary's output on 2026-09-04: the two agree everywhere except
# the BGNLIB/BGNSTR timestamps.


def _build_hier(path):
    """Three levels, an array, and every transform kind.

    Parameters
    ----------
    path : str
        Destination ``.gds``.
    """
    from klayout import db

    ly = db.Layout()
    ly.dbu = 0.001
    leaf = ly.create_cell("LEAF")
    leaf.shapes(ly.layer(8, 0)).insert(db.Box(0, 0, 2000, 1000))
    mid = ly.create_cell("MID")
    mid.shapes(ly.layer(9, 0)).insert(db.Polygon([
        db.Point(0, 0), db.Point(4000, 0), db.Point(4000, 1000),
        db.Point(1000, 1000), db.Point(1000, 3000), db.Point(0, 3000)]))
    mid.insert(db.CellInstArray(leaf.cell_index(), db.Trans(0, 0)))
    mid.insert(db.CellInstArray(
        leaf.cell_index(), db.Trans(10000, 0),
        db.Vector(3000, 0), db.Vector(0, 2000), 3, 2))
    top = ly.create_cell("TOP")
    top.shapes(ly.layer(10, 0)).insert(db.Box(0, 0, 2000, 1000))
    top.shapes(ly.layer(10, 0)).insert(db.Text("TOPLABEL", 100, 100))
    top.insert(db.CellInstArray(mid.cell_index(), db.Trans(0, 0)))
    top.insert(db.CellInstArray(mid.cell_index(),
                                db.Trans(1, False, 50000, 0)))
    top.insert(db.CellInstArray(leaf.cell_index(),
                                db.Trans(0, True, 0, 20000)))
    top.insert(db.CellInstArray(
        leaf.cell_index(), db.ICplxTrans(2.0, 0.0, False, 20000, 20000)))
    top.insert(db.CellInstArray(
        leaf.cell_index(), db.ICplxTrans(1.0, 30.0, False, 40000, 20000)))
    ly.write(path)


def _build_flat(path):
    """One cell, four shape kinds, four layers.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    5/0 IS THE HIERARCHY SUITE'S LAYER, and it is here so that the
    single-cell case can be asked the same question the nested ones
    are: ``nest``, ``sibs``, ``skew`` and ``skiplev`` all carry their
    geometry on 5/0, and
    ``test_hier_merge.test_a_flat_layer_merges_to_the_same_thing_flat_does``
    reads 5/0 of THIS fixture -- which held nothing, so that test had
    skipped every time it had ever run. Two OVERLAPPING boxes, so the
    merge it compares has something to do.
    """
    from klayout import db

    flat = db.Layout()
    flat.dbu = 0.001
    only = flat.create_cell("FLAT")
    only.shapes(flat.layer(1, 0)).insert(db.Box(0, 0, 2000, 1000))
    only.shapes(flat.layer(1, 0)).insert(db.Polygon([
        db.Point(0, 0), db.Point(3000, 0), db.Point(0, 4000)]))
    only.shapes(flat.layer(2, 5)).insert(db.Box(0, 0, 500, 500))
    only.shapes(flat.layer(3, 0)).insert(db.Path(
        [db.Point(0, 0), db.Point(5000, 0), db.Point(5000, 5000)], 200))
    only.shapes(flat.layer(5, 0)).insert(db.Box(0, 0, 1000, 1000))
    only.shapes(flat.layer(5, 0)).insert(db.Box(500, 500, 1500, 1500))
    flat.write(path)


def _build_two_top(path):
    """Two top cells, on layers of their own.

    Parameters
    ----------
    path : str
        Destination ``.gds``.
    """
    from klayout import db

    two = db.Layout()
    two.dbu = 0.001
    two.create_cell("ALPHA").shapes(two.layer(1, 0)).insert(
        db.Box(0, 0, 100, 100))
    two.create_cell("BETA").shapes(two.layer(2, 0)).insert(
        db.Box(0, 0, 200, 200))
    two.write(path)


def _build_two_top_same(path):
    """Two sibling tops sharing ONE layer, with different counts.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    Which ``two_top`` above cannot be: its cells sit on different
    layers, so a read scoped to either one answers correctly by
    accident -- the other cell has nothing on the layer asked for. Here
    both tops carry 1/0, with DIFFERENT counts, so a read that ignores
    the chosen top returns 3 and is unmistakably wrong. ALPHA is 1
    polygon, BETA is 2.
    """
    from klayout import db

    tsame = db.Layout()
    tsame.dbu = 0.001
    tsl = tsame.layer(1, 0)
    tsame.create_cell("ALPHA").shapes(tsl).insert(db.Box(0, 0, 100, 100))
    tsb = tsame.create_cell("BETA")
    tsb.shapes(tsl).insert(db.Box(500, 0, 600, 100))
    tsb.shapes(tsl).insert(db.Box(700, 0, 800, 100))
    tsame.write(path)


def _build_chip_extent(path):
    """Geometry on a layer a deck would never name, beside a drawn one.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    The shape of the chip-extent problem. A union over NAMED layers
    bounds only the small rectangle; the design's real extent is the
    big one on 235/0, which no rule mentions.
    """
    from klayout import db

    ext = db.Layout()
    ext.dbu = 0.001
    extc = ext.create_cell("EXTENT")
    extc.shapes(ext.layer(1, 0)).insert(db.Box(0, 0, 1000, 1000))
    extc.shapes(ext.layer(235, 0)).insert(db.Box(-5000, -5000, 9000, 7000))
    ext.write(path)


def _build_placed_extent(path):
    """A design whose cells' own frames lie far outside where they sit.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    LEAF's shapes straddle its own origin, and TOP places it only far
    from TOP's origin: once plainly, once mirrored (M90), and as a 3 x 2
    array turned R270. The design's extent is therefore nowhere near the
    rows' stored coordinates, which is the shape of a chip whose blocks
    were drawn around their own origin and then placed (a 13 x 5 mm test
    chip had 6.9 mm of nothing left of its extent under that mistake).
    KLayout 0.30.9's top-cell bbox is (6500,500;9300,4300) dbu; 1/0
    alone spans all of it, 2/0 spans (7000,1000;9050,4000).
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    on_1, on_2 = lay.layer(1, 0), lay.layer(2, 0)
    leaf = lay.create_cell("LEAF")
    leaf.shapes(on_1).insert(db.Box(-300, -500, 200, 100))
    leaf.shapes(on_2).insert(db.Box(0, 0, 50, 50))
    top = lay.create_cell("TOP")
    top.shapes(on_2).insert(db.Box(7000, 1000, 7100, 1100))
    top.insert(db.CellInstArray(leaf.cell_index(),
                                db.Trans(db.Trans.R0, 7000, 1000)))
    top.insert(db.CellInstArray(leaf.cell_index(),
                                db.Trans(db.Trans.M90, 9000, 2000)))
    top.insert(db.CellInstArray(leaf.cell_index(),
                                db.Trans(db.Trans.R270, 7000, 3000),
                                db.Vector(1000, 0), db.Vector(0, 1000), 3, 2))
    lay.write(path)


def _build_labelled_extent(path):
    """A design whose labels lie outside every polygon it places.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    LEAF holds one box on 1/0 and, off to its side, one text on 5/0;
    TOP places it turned R90 at (1000,1000) and carries a text of its
    own on 63/63 to the left of everything. A second top, OTHER, holds
    a box and a text far away and places nothing, so a box that counts
    it is not scoped to TOP. Under TOP the polygons span
    (900,1000;1000,1100), LEAF's placed text sits at (950,1300) and
    TOP's at (-200,1050): KLayout 0.30.9's top-cell bbox of TOP is
    (-200,1000;1000,1300) dbu -- a cell's box counts its texts as
    points. The shape of an IO corner cell whose cell-name labels sit
    at the origin, outside its drawn frame.
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    on_1, on_5, on_63 = lay.layer(1, 0), lay.layer(5, 0), lay.layer(63, 63)
    leaf = lay.create_cell("LEAF")
    leaf.shapes(on_1).insert(db.Box(0, 0, 100, 100))
    leaf.shapes(on_5).insert(db.Text("A", db.Trans(300, 50)))
    top = lay.create_cell("TOP")
    top.shapes(on_63).insert(db.Text("TOP", db.Trans(-200, 1050)))
    top.insert(db.CellInstArray(leaf.cell_index(),
                                db.Trans(db.Trans.R90, 1000, 1000)))
    other = lay.create_cell("OTHER")
    other.shapes(on_1).insert(db.Box(5000, 5000, 5100, 5100))
    other.shapes(on_5).insert(db.Text("FAR", db.Trans(-5000, -5000)))
    lay.write(path)


def _build_label_only_cell(path):
    """A cell that carries texts and nothing else, placed as a lattice.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    PIN holds two texts on 5/0 and no geometry at all; TOP holds one box
    on 1/0 at (0,0;100,100) and places PIN mirrored at the y axis (M90)
    at (2000,0) as a 2 x 3 lattice of steps (500,0) and (0,400). M90 maps
    (x, y) to (-x, y), so the texts at (10,20) and (60,-30) land at
    (1990,20) and (1940,-30) in the first replica; the far replica adds
    (500,800). KLayout 0.30.9's top-cell bbox of TOP is
    (0,-30;2490,820) dbu. The box of a cell that holds only labels must
    still reach the top.
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    on_1, on_5 = lay.layer(1, 0), lay.layer(5, 0)
    pin = lay.create_cell("PIN")
    pin.shapes(on_5).insert(db.Text("P", db.Trans(10, 20)))
    pin.shapes(on_5).insert(db.Text("Q", db.Trans(60, -30)))
    top = lay.create_cell("TOP")
    top.shapes(on_1).insert(db.Box(0, 0, 100, 100))
    top.insert(db.CellInstArray(pin.cell_index(),
                                db.Trans(db.Trans.M90, 2000, 0),
                                db.Vector(500, 0), db.Vector(0, 400), 2, 3))
    lay.write(path)


def _build_labelled_skew(path):
    """A text-only cell placed at 30 degrees, beside a drawn box.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    PIN holds one text on 5/0 at (1000,0) and nothing else; TOP holds a
    box on 1/0 at (0,0;100,100) and places PIN rotated 30 degrees at the
    origin, which takes the extent off the per-cell-box route and makes
    the label box flatten its texts: the text lands at (866,500). A
    point's box is the point under any rotation, so KLayout 0.30.9's
    top-cell bbox of TOP is (0,0;866,500) dbu.
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    on_1, on_5 = lay.layer(1, 0), lay.layer(5, 0)
    pin = lay.create_cell("PIN")
    pin.shapes(on_5).insert(db.Text("P", db.Trans(1000, 0)))
    top = lay.create_cell("TOP")
    top.shapes(on_1).insert(db.Box(0, 0, 100, 100))
    top.insert(db.DCellInstArray(pin.cell_index(),
                                 db.DCplxTrans(1.0, 30.0, False, 0.0, 0.0)))
    lay.write(path)


def _build_skew_sub_tops(path):
    """Two sub cells under a top that places them off the quarter turn.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    PIN holds texts on 5/0 at (1000,0) and (-40,400) and nothing else;
    BLK holds 1-dbu boxes on 1/0 at the same two points. TOP holds a box
    on 1/0 at (0,0;100,100) and a text of its own on 5/0 at (-500,-500),
    and places PIN and BLK each rotated 30 degrees at (60000,60000) and
    once more unrotated at (0,3000). The 30-degree placements send the
    extent to the reading route, and TOP's own text is a row outside the
    subtree of either sub cell. KLayout 0.30.9's cell bboxes: PIN
    (-40,0;1000,400), BLK (-40,0;1001,401) dbu.
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    on_1, on_5 = lay.layer(1, 0), lay.layer(5, 0)
    pin = lay.create_cell("PIN")
    pin.shapes(on_5).insert(db.Text("P", db.Trans(1000, 0)))
    pin.shapes(on_5).insert(db.Text("Q", db.Trans(-40, 400)))
    blk = lay.create_cell("BLK")
    blk.shapes(on_1).insert(db.Box(1000, 0, 1001, 1))
    blk.shapes(on_1).insert(db.Box(-40, 400, -39, 401))
    top = lay.create_cell("TOP")
    top.shapes(on_1).insert(db.Box(0, 0, 100, 100))
    top.shapes(on_5).insert(db.Text("T", db.Trans(-500, -500)))
    for sub in (pin, blk):                           # loop-ok: fixtures
        top.insert(db.DCellInstArray(
            sub.cell_index(), db.DCplxTrans(1.0, 30.0, False, 60.0, 60.0)))
        top.insert(db.CellInstArray(sub.cell_index(), db.Trans(0, 3000)))
    lay.write(path)


def _build_labels(path):
    """Texts beside a box, on two layers.

    Parameters
    ----------
    path : str
        Destination ``.gds``.
    """
    from klayout import db

    lab = db.Layout()
    lab.dbu = 0.001
    lc = lab.create_cell("LABELS")
    lc.shapes(lab.layer(63, 0)).insert(db.Box(0, 0, 2000, 1000))
    lc.shapes(lab.layer(63, 0)).insert(db.Text("VDD", 500, 500))
    lc.shapes(lab.layer(63, 0)).insert(db.Text("VSS", 900, 900))
    lc.shapes(lab.layer(64, 2)).insert(db.Text("OTHER", 100, 100))
    lab.write(path)


def _build_empty_cell(path):
    """A placed cell that holds nothing at all.

    Parameters
    ----------
    path : str
        Destination ``.gds``.
    """
    from klayout import db

    hollow = db.Layout()
    hollow.dbu = 0.001
    empty = hollow.create_cell("HOLLOW")
    filled = hollow.create_cell("FILLED")
    filled.shapes(hollow.layer(12, 0)).insert(db.Box(0, 0, 2000, 1000))
    filled.insert(db.CellInstArray(empty.cell_index(), db.Trans(0, 0)))
    hollow.write(path)


def _build_frac_mag(path):
    """A FRACTIONAL magnification, which no other fixture has.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    Everything else places at 1.0 or 2.0, so a magnification stored as
    an integer looks right in all of them -- and until 2026-08-22 the
    flatten plan cast it to int64, which turns 0.5 into 0 and the
    placement into nothing. The numbers here are chosen to be exact: a
    1000x1000 leaf placed at 1.0, at 0.5 and at 0.25 covers
    1,000,000 + 250,000 + 62,500 = 1,312,500 dbu^2, and the weights
    1 + 0.25 + 0.0625 are not integers, so this is also the only
    fixture that takes multiplicity_totals' float branch.
    """
    from klayout import db

    frac = db.Layout()
    frac.dbu = 0.001
    fleaf = frac.create_cell("FLEAF")
    fleaf.shapes(frac.layer(7, 0)).insert(db.Box(0, 0, 1000, 1000))
    ftop = frac.create_cell("FTOP")
    for mag, dx in ((1.0, 0), (0.5, 10000), (0.25, 20000)):
        ftop.insert(db.CellInstArray(
            fleaf.cell_index(), db.ICplxTrans(mag, 0.0, False, dx, 0)))
    frac.write(path)


def _build_nest(path):
    """ONE layer at three levels, which no other fixture has.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    Every design elsewhere puts each cell's geometry on a layer of its
    own, so for any single layer the whole hierarchy is empty except
    one cell -- fine for reading, useless for a walk that exists to
    find geometry meeting geometry ACROSS levels. Everything here is on
    5/0.

    Laid out so the pairs are countable by hand AND reproducible by a
    flat oracle: five interactions, and everything else deliberately
    misses. THE FALSE-PAIR TRAP is the (104500, 500) box: under the
    magnified placement it lands at (2250,250)-(2500,500) in NMID's
    frame, sharing exactly the corner (2500,500) with the
    (2500,500)-(2600,600) box's image under the plain placement. The
    two are 100 mm apart in the design and must NOT pair.
    """
    from klayout import db

    nest = db.Layout()
    nest.dbu = 0.001
    nl = nest.layer(5, 0)
    nleaf = nest.create_cell("NLEAF")
    nleaf.shapes(nl).insert(db.Box(0, 0, 1000, 1000))
    nmid = nest.create_cell("NMID")
    nmid.shapes(nl).insert(db.Box(2000, 0, 3000, 1000))
    # reached from two levels up; then one out of everyone's way; then
    # rotated AND mirrored, so a push into it inverts both; then a 4x3
    # lattice whose bottom ROW alone is crossed by the strip below.
    nmid.insert(db.CellInstArray(nleaf.cell_index(), db.Trans(0, 0)))
    nmid.insert(db.CellInstArray(nleaf.cell_index(), db.Trans(50000, 0)))
    nmid.insert(db.CellInstArray(nleaf.cell_index(),
                                 db.Trans(1, True, 8000, 0)))
    nmid.insert(db.CellInstArray(
        nleaf.cell_index(), db.Trans(20000, 0),
        db.Vector(4000, 0), db.Vector(0, 4000), 4, 3))
    ntop = nest.create_cell("NTOP")
    for box in ((500, 500, 1500, 1500), (90000, 90000, 91000, 91000),
                (2500, 500, 2600, 600), (2900, 900, 3100, 1100),
                (104500, 500, 105000, 1000), (19000, -500, 33500, 500)):
        ntop.shapes(nl).insert(db.Box(*box))
    ntop.insert(db.CellInstArray(nmid.cell_index(), db.Trans(0, 0)))
    # MAGNIFIED, so a push into it needs the inverse magnification
    ntop.insert(db.CellInstArray(
        nmid.cell_index(), db.ICplxTrans(2.0, 0.0, False, 100000, 0)))
    nest.write(path)


def _build_sibs(path):
    """Two siblings that abut, and a third that does not.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    SA and SB touch along x=1000 in the flat projection; neither is an
    ancestor of the other, so nothing is ever PUSHED between them and
    only sibling promotion can find the pair.

    ALL THREE RINGS ARE STORED AT THE SAME COORDINATES --
    (0,0)-(1000,1000) in their own cells' frames -- which is what makes
    this a trap and not just an example. Their real relationship lives
    in STOP's frame, in the placements. SC sits 100 mm away, so a
    comparison that looked at stored boxes instead of placed ones would
    pair it with the other two just as readily.
    """
    from klayout import db

    sib = db.Layout()
    sib.dbu = 0.001
    sl = sib.layer(5, 0)
    stop = None
    made = []
    for name in ("SA", "SB", "SC"):
        cell = sib.create_cell(name)
        cell.shapes(sl).insert(db.Box(0, 0, 1000, 1000))
        made.append(cell)
    stop = sib.create_cell("STOP")
    for cell, dx in zip(made, (0, 1000, 100000)):
        stop.insert(db.CellInstArray(cell.cell_index(), db.Trans(dx, 0)))
    sib.write(path)


def _build_sibsdeep(path):
    """``sibs`` with enough reuse that its layer routes DEEP.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    ``sibs`` places each of its three cells once, so its layer sits at
    flatness 1.0 and every command takes the FLAT route on it: the
    twelve deep tests parametrised over it skipped every time they ran,
    and a skip reads as a pass in a summary line.

    The trap is unchanged. SA and SB abut along x=1000 only in DTOP's
    frame, every ring is stored at the same coordinates, and nothing is
    an ancestor of anything, so only sibling promotion can find the
    pair. The far sibling SC is placed THREE times instead of once --
    translation only, each 100 mm from everything else -- and three
    stored rows over five placed ones is 0.6, under the router's 0.9.
    ``sibs`` itself stays as it is: ``test_lazy_merge`` asserts its three
    rows and its pairs by name.
    """
    from klayout import db

    sib = db.Layout()
    sib.dbu = 0.001
    sl = sib.layer(5, 0)
    made = []
    for name in ("SA", "SB", "SC"):
        cell = sib.create_cell(name)
        cell.shapes(sl).insert(db.Box(0, 0, 1000, 1000))
        made.append(cell)
    top = sib.create_cell("DTOP")
    placed = ((made[0], 0), (made[1], 1000),
              (made[2], 100000), (made[2], 200000), (made[2], 300000))
    for cell, dx in placed:                          # loop-ok: fixed
        top.insert(db.CellInstArray(cell.cell_index(), db.Trans(dx, 0)))
    sib.write(path)


def _build_skew(path):
    """A push through a SKEWED placement.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    30 degrees is the one transform whose inverse is not exact, so the
    polygon arrives rounded and its mapped box is the box of a rotated
    box. The covering polygon is large enough that neither can change
    the answer.
    """
    from klayout import db

    skew = db.Layout()
    skew.dbu = 0.001
    kl = skew.layer(5, 0)
    kleaf = skew.create_cell("KLEAF")
    kleaf.shapes(kl).insert(db.Box(0, 0, 1000, 1000))
    ktop = skew.create_cell("KTOP")
    ktop.shapes(kl).insert(db.Box(9000, 9000, 13000, 13000))
    ktop.shapes(kl).insert(db.Box(90000, 90000, 91000, 91000))
    ktop.insert(db.CellInstArray(
        kleaf.cell_index(),
        db.ICplxTrans(1.0, 30.0, False, 10000, 10000)))
    skew.write(path)


def _build_promo(path):
    """Every way sibling promotion has actually lost a pair, in one file.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    Four traps, each measured as a real loss on ``caravel_1800105a``
    before it was fixed (2026-09-07), plus the coincident-image class
    the same investigation closed. Everything on 5/0; the clusters are
    kilometres apart so each trap answers alone.

    THE ROTATED DESCENT (PLEAF/PNEI). PLEAF's ring sits AWAY from its
    origin and PMID places it R180, so the subtree box in the variant
    table and the ring in the cell's own frame are in different
    quadrants. A descent that intersects a child-frame box with the
    variant-frame box throws the child's real content away and the
    sibling pair with it -- eight pairs went exactly that way on 35/0.

    THE ASYMMETRIC DEPTH (QS against QA>QB>QC, with RA2/RD2 beside
    them). QS bottoms out immediately; the ring it touches is three
    levels down the other side. A mutual prune that reads the far
    side's reach off the CURRENT round alone sees the finished side as
    empty and cuts the deep side's descent. The R pair descends both
    sides in lockstep to keep the round's bound table non-trivial --
    without a live neighbour the prune bails out wholesale and the trap
    would not spring.

    THE CROSS-PLACEMENT PAIR (JC twice). JC's two rings are 200 apart
    in JC's own frame and meet only across the two placements. Their
    dominator is JC itself, so a merge that resolves the group there
    unions a frame in which the contact does not exist -- the pair must
    carry its junction (the top cell) into the resolution.

    THE COINCIDENT IMAGES (ML, AL). ML is placed R180 and R180+mirror
    so its rectangle lands EXACTLY on itself -- the self-image channel
    at delta zero, across two variants of one cell. AL is a lattice
    whose elements abut under a 90-degree rotation, where the offsets
    and the overlap live in the parent's frame and the export works in
    the cell's own.
    """
    from klayout import db

    pro = db.Layout()
    pro.dbu = 0.001
    pl = pro.layer(5, 0)
    pleaf = pro.create_cell("PLEAF")
    pleaf.shapes(pl).insert(db.Box(400, 860, 660, 1120))
    pmid = pro.create_cell("PMID")
    pmid.insert(db.CellInstArray(pleaf.cell_index(),
                                 db.Trans(2, False, 2000, 2000)))
    pnei = pro.create_cell("PNEI")
    pnei.shapes(pl).insert(db.Box(0, 880, 300, 1140))
    jc = pro.create_cell("JC")
    jc.shapes(pl).insert(db.Box(0, 0, 500, 500))
    jc.shapes(pl).insert(db.Box(700, 0, 1200, 500))
    qc = pro.create_cell("QC")
    qc.shapes(pl).insert(db.Box(0, 0, 1000, 1000))
    qb = pro.create_cell("QB")
    qb.insert(db.CellInstArray(qc.cell_index(), db.Trans(0, 0)))
    qa = pro.create_cell("QA")
    qa.insert(db.CellInstArray(qb.cell_index(), db.Trans(0, 0)))
    qs = pro.create_cell("QS")
    qs.shapes(pl).insert(db.Box(0, 0, 1000, 1000))
    re2 = pro.create_cell("RE2")
    re2.shapes(pl).insert(db.Box(0, 0, 1000, 1000))
    rb2 = pro.create_cell("RB2")
    rb2.insert(db.CellInstArray(re2.cell_index(), db.Trans(0, 0)))
    ra2 = pro.create_cell("RA2")
    ra2.insert(db.CellInstArray(rb2.cell_index(), db.Trans(0, 0)))
    rc2 = pro.create_cell("RC2")
    rc2.shapes(pl).insert(db.Box(0, 0, 1000, 1000))
    rd2 = pro.create_cell("RD2")
    rd2.insert(db.CellInstArray(rc2.cell_index(), db.Trans(0, 0)))
    al = pro.create_cell("AL")
    al.shapes(pl).insert(db.Box(0, 0, 1000, 1000))
    ml = pro.create_cell("ML")
    ml.shapes(pl).insert(db.Box(400, 860, 660, 1120))
    ga = pro.create_cell("GA")
    ga.shapes(pl).insert(db.Box(0, 0, 500, 500))
    ptop = pro.create_cell("PTOP")
    ptop.insert(db.CellInstArray(pmid.cell_index(), db.Trans(0, 0)))
    ptop.insert(db.CellInstArray(pnei.cell_index(), db.Trans(1600, 0)))
    ptop.insert(db.CellInstArray(jc.cell_index(), db.Trans(20000, 0)))
    ptop.insert(db.CellInstArray(jc.cell_index(), db.Trans(20500, 0)))
    ptop.insert(db.CellInstArray(qa.cell_index(), db.Trans(5000, 0)))
    ptop.insert(db.CellInstArray(qs.cell_index(), db.Trans(4000, 0)))
    ptop.insert(db.CellInstArray(ra2.cell_index(), db.Trans(40000, 0)))
    ptop.insert(db.CellInstArray(rd2.cell_index(), db.Trans(41000, 0)))
    ptop.insert(db.CellInstArray(
        al.cell_index(), db.ICplxTrans(1.0, 90.0, False, 60000, 0),
        db.Vector(1000, 0), db.Vector(0, 3000), 3, 1))
    ptop.insert(db.CellInstArray(ml.cell_index(),
                                 db.Trans(2, False, 80000, 2000)))
    ptop.insert(db.CellInstArray(ml.cell_index(),
                                 db.Trans(2, True, 80000, 20)))
    # THE NEAR-MISS ACROSS PLACEMENTS: GA's single ring comes within
    # 150 dbu of its own image and touches nothing -- the space
    # violation that exists in NO stored frame and reaches a check
    # only through the halo map's junction-raised resolution.
    ptop.insert(db.CellInstArray(ga.cell_index(), db.Trans(95000, 0)))
    ptop.insert(db.CellInstArray(ga.cell_index(), db.Trans(95650, 0)))
    pro.write(path)


def _build_promo2(path):
    """Cross-LAYER proximity in every place a walk can lose it.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    The two-layer twin of ``promo``: 5/0 is the subject, 6/0 the
    other, and each cluster puts their nearest approach somewhere a
    per-layer view cannot see.

    SA/SB (cross-placement, cross-layer): SA holds only 5/0, SB only
    6/0, and the 150 dbu gap between them exists in NO stored frame --
    only the combined walk's junction resolution can measure it.

    JD (in-frame pair, expanded): one cell holds both layers 200
    apart, placed TWICE -- the kernel must measure the configuration
    once and the expansion must still write one marker per placement.

    MR (rotated): the same in-cell pair under R180+mirror, so the
    resolved-frame measurement only matches the flat answer if the
    lift composes transforms rather than chaining roundings.

    TT (abutting): 5/0 touching 6/0 at an edge, the distance-zero
    corner of the scope.
    """
    from klayout import db

    pro2 = db.Layout()
    pro2.dbu = 0.001
    sub = pro2.layer(5, 0)
    oth = pro2.layer(6, 0)
    sa = pro2.create_cell("SA")
    sa.shapes(sub).insert(db.Box(0, 0, 500, 500))
    sb = pro2.create_cell("SB")
    sb.shapes(oth).insert(db.Box(0, 0, 500, 500))
    jd = pro2.create_cell("JD")
    jd.shapes(sub).insert(db.Box(0, 0, 400, 400))
    jd.shapes(oth).insert(db.Box(600, 0, 1000, 400))
    mr = pro2.create_cell("MR")
    mr.shapes(sub).insert(db.Box(100, 700, 400, 1000))
    mr.shapes(oth).insert(db.Box(560, 700, 900, 1000))
    tt = pro2.create_cell("TT")
    tt.shapes(sub).insert(db.Box(0, 0, 300, 300))
    tt.shapes(oth).insert(db.Box(300, 0, 600, 300))
    # OV (in-cell overlap, twice-placed): the boolean `and` and the
    # overlap checks need shared GROUND, not just proximity -- without
    # it the frame trick and the overlap-2 machinery run on nothing.
    ov = pro2.create_cell("OV")
    ov.shapes(sub).insert(db.Box(0, 0, 500, 500))
    ov.shapes(oth).insert(db.Box(300, 200, 800, 700))
    # OA/OB (cross-placement overlap): the shared ground itself exists
    # in NO stored frame.
    oa = pro2.create_cell("OA")
    oa.shapes(sub).insert(db.Box(0, 0, 500, 500))
    ob = pro2.create_cell("OB")
    ob.shapes(oth).insert(db.Box(0, 0, 500, 500))
    # EN (enclosure, mirrored): the subject sits INSIDE the other with
    # asymmetric margins, so `enclosed` has real geometry and a
    # mirrored placement must keep every margin on its own side.
    en = pro2.create_cell("EN")
    en.shapes(sub).insert(db.Box(200, 150, 500, 450))
    en.shapes(oth).insert(db.Box(0, 0, 800, 600))
    ptop = pro2.create_cell("P2TOP")
    ptop.insert(db.CellInstArray(sa.cell_index(), db.Trans(0, 0)))
    ptop.insert(db.CellInstArray(sb.cell_index(), db.Trans(650, 0)))
    ptop.insert(db.CellInstArray(jd.cell_index(), db.Trans(10000, 0)))
    ptop.insert(db.CellInstArray(jd.cell_index(), db.Trans(10000, 5000)))
    ptop.insert(db.CellInstArray(mr.cell_index(),
                                 db.Trans(2, True, 30000, 0)))
    ptop.insert(db.CellInstArray(mr.cell_index(), db.Trans(40000, 0)))
    ptop.insert(db.CellInstArray(tt.cell_index(), db.Trans(50000, 0)))
    ptop.insert(db.CellInstArray(tt.cell_index(), db.Trans(50000, 2000)))
    ptop.insert(db.CellInstArray(ov.cell_index(), db.Trans(60000, 0)))
    ptop.insert(db.CellInstArray(ov.cell_index(),
                                 db.Trans(2, False, 70000, 0)))
    ptop.insert(db.CellInstArray(oa.cell_index(), db.Trans(80000, 0)))
    ptop.insert(db.CellInstArray(ob.cell_index(), db.Trans(80300, 200)))
    ptop.insert(db.CellInstArray(en.cell_index(), db.Trans(90000, 0)))
    ptop.insert(db.CellInstArray(en.cell_index(),
                                 db.Trans(0, True, 95000, 0)))
    # UC (union coverage): the subject is covered only by the UNION of
    # two abutting argument rows -- inside must answer through the
    # per-frame merge, never through any single stored row (e3's c6).
    uc = pro2.create_cell("UC")
    uc.shapes(sub).insert(db.Box(100, 100, 700, 400))
    uc.shapes(oth).insert(db.Box(0, 0, 400, 500))
    uc.shapes(oth).insert(db.Box(400, 0, 800, 500))
    ptop.insert(db.CellInstArray(uc.cell_index(), db.Trans(100000, 0)))
    ptop.insert(db.CellInstArray(uc.cell_index(),
                                 db.Trans(2, False, 104000, 0)))
    # UD (torn verdict), ON ITS OWN LAYER PAIR 5/1 vs 6/1 so the
    # refusal it exists to provoke cannot poison the 5/0 questions:
    # one stored subject row, two placements, and argument cover over
    # ONE of them only -- the images answer containment differently,
    # so the row-level selection does not exist and the deep route
    # must say so.
    sub1 = pro2.layer(5, 1)
    oth1 = pro2.layer(6, 1)
    ud = pro2.create_cell("UD")
    ud.shapes(sub1).insert(db.Box(0, 0, 400, 400))
    ptop.insert(db.CellInstArray(ud.cell_index(), db.Trans(110000, 0)))
    ptop.insert(db.CellInstArray(ud.cell_index(), db.Trans(114000, 0)))
    ptop.shapes(oth1).insert(db.Box(109900, -100, 110500, 500))
    pro2.write(path)


def _build_skiplev(path):
    """A push that has to WAIT for the level its target is at.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    XLEAF is placed BOTH directly by XTOP and through XMID, so its
    longest path from the top is 2 while the direct placement leaves
    from level 0. A polygon pushed into that direct placement must be
    held until level 2 -- the level XLEAF's own geometry is at -- and a
    walk that handed it to "the next level" would resolve it at level
    1, against a cell that holds nothing, and lose the pair.
    """
    from klayout import db

    skip = db.Layout()
    skip.dbu = 0.001
    xl = skip.layer(5, 0)
    xleaf = skip.create_cell("XLEAF")
    xleaf.shapes(xl).insert(db.Box(0, 0, 1000, 1000))
    xmid = skip.create_cell("XMID")
    xmid.insert(db.CellInstArray(xleaf.cell_index(), db.Trans(0, 0)))
    xtop = skip.create_cell("XTOP")
    xtop.shapes(xl).insert(db.Box(10500, 500, 11500, 1500))
    xtop.insert(db.CellInstArray(xmid.cell_index(), db.Trans(0, 0)))
    xtop.insert(db.CellInstArray(xleaf.cell_index(), db.Trans(10000, 0)))
    skip.write(path)


# Name to builder, in the order they were written by the ruby script
# this replaced.
def _build_twintop(path):
    """A dead sibling top whose subtree SHARES cells with the chosen one.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    THE SHAPE THAT POISONED THE WALK (e4 sweep, 2026-09-08). ``WLEAF``
    is placed by ``WMID`` (under ``WTOP``) and by ``DEADTOP``; so is
    ``WSIDE``. The flat arithmetic was never confused -- a dead
    parent's multiplicity is zero -- but the dominator tier folded the
    dead edges into junctions no lift could step through, and every
    deep route raised "a group member is not reachable from the level
    its group resolves at". The two WLEAF placements under WTOP abut
    across the placement boundary, so the group genuinely resolves
    above its cell and the junction machinery is exercised, not just
    present.
    """
    from klayout import db

    twin = db.Layout()
    twin.dbu = 0.001
    tl = twin.layer(5, 0)
    wleaf = twin.create_cell("WLEAF")
    wleaf.shapes(tl).insert(db.Box(0, 0, 1000, 1000))
    wside = twin.create_cell("WSIDE")
    wside.shapes(tl).insert(db.Box(0, 0, 400, 400))
    wmid = twin.create_cell("WMID")
    wmid.insert(db.CellInstArray(wleaf.cell_index(), db.Trans(0, 0)))
    wmid.insert(db.CellInstArray(wleaf.cell_index(), db.Trans(1000, 0)))
    wtop = twin.create_cell("WTOP")
    wtop.shapes(tl).insert(db.Box(-800, -800, -300, -300))
    wtop.insert(db.CellInstArray(wmid.cell_index(), db.Trans(0, 0)))
    wtop.insert(db.CellInstArray(wmid.cell_index(), db.Trans(0, 3000)))
    wtop.insert(db.CellInstArray(wside.cell_index(), db.Trans(5000, 0)))
    dead = twin.create_cell("DEADTOP")
    dead.shapes(tl).insert(db.Box(0, 0, 300, 300))
    dead.insert(db.CellInstArray(wleaf.cell_index(), db.Trans(9000, 0)))
    dead.insert(db.CellInstArray(wside.cell_index(),
                                 db.Trans(2, False, 12000, 0)))
    twin.write(path)


def _build_edgemix(path):
    """The deep EDGE surface's fixture: every placement class, one tie.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    ``EA`` holds a horizontal bar and a sloped triangle whose deltas
    (997, -501/+503, -496/-503) put no ``centers(0, 0.95)`` endpoint on a half
    dbu; ``ETOP`` places it under every quarter-turn class -- identity,
    R90, R180, mirror -- so the segment commands must round the same
    way in every image, ``with_length`` must not care, and
    ``with_angle(0)`` is genuinely TORN (the identity image's
    horizontals are the R90 image's verticals).

    ``ET`` on 6/0 holds one 500-wide bar: ``500 * 19/40 = 237.5``, the
    exact half whose away-from-zero rounding is not
    translation-equivariant -- the deep tie refusal's stimulus, kept on
    its own layer so the exact commands stay exact on 5/0.
    """
    from klayout import db

    mix = db.Layout()
    mix.dbu = 0.001
    l5 = mix.layer(5, 0)
    l6 = mix.layer(6, 0)
    ea = mix.create_cell("EA")
    ea.shapes(l5).insert(db.Box(0, 0, 1000, 200))
    tri = db.Polygon([db.Point(3000, 0), db.Point(3997, 0),
                      db.Point(3496, 503)])
    ea.shapes(l5).insert(tri)
    et = mix.create_cell("ET")
    et.shapes(l6).insert(db.Box(0, 0, 500, 100))
    top = mix.create_cell("ETOP")
    top.insert(db.CellInstArray(ea.cell_index(), db.Trans(0, 0)))
    top.insert(db.CellInstArray(ea.cell_index(), db.Trans(1, False,
                                                          60000, 0)))
    top.insert(db.CellInstArray(ea.cell_index(), db.Trans(2, False,
                                                          120000, 0)))
    top.insert(db.CellInstArray(ea.cell_index(), db.Trans(0, True,
                                                          180000, 0)))
    top.insert(db.CellInstArray(et.cell_index(), db.Trans(240000, 0)))
    top.insert(db.CellInstArray(et.cell_index(), db.Trans(300000, 0)))
    mix.write(path)


def _build_mirrorall(path):
    """A DEEP design whose leaf is placed ONLY through mirrors.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    ``MA`` holds the edgemix bar and sloped triangle; ``MTOP`` places
    it under a plain mirror, under mirror+R90 and under mirror+R180 --
    every image reverses the traversal of every stored edge, and none
    keeps it. The commands that read an edge's END (an asymmetric
    ``extended``, the anchored segments) answer here without the
    mixed-class refusal edgemix raises, so the swap they apply under a
    mirror is measured against the flat route.
    """
    from klayout import db
    lay = db.Layout()
    lay.dbu = 0.001
    l5 = lay.layer(5, 0)
    ma = lay.create_cell("MA")
    ma.shapes(l5).insert(db.Box(0, 0, 1000, 200))
    ma.shapes(l5).insert(db.Polygon([db.Point(3000, 0), db.Point(3997, 0),
                                     db.Point(3496, 503)]))
    top = lay.create_cell("MTOP")
    top.insert(db.CellInstArray(ma.cell_index(), db.Trans(0, True, 0, 0)))
    top.insert(db.CellInstArray(ma.cell_index(), db.Trans(1, True,
                                                          60000, 0)))
    top.insert(db.CellInstArray(ma.cell_index(), db.Trans(2, True,
                                                          120000, 0)))
    lay.write(path)


def _build_twins(path):
    """Cells with byte-identical contents under different names.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    ``TA``, ``TB`` and ``TC`` hold the same two configurations -- a
    subject box enclosed by an other box with unequal margins, and a
    subject/other pair 200 apart -- under three cell names, placed
    three, two and two times (``TC`` mirrored and turned). Each
    resolution frame measures the same markers in its own
    coordinates, and a result set keyed on those coordinates alone
    keeps ONE cell's, as the deep enclosure once did on hres.gds's
    three copies of one resistor cell. ``TD`` is placed twice ON ONE
    SPOT, so its images coincide: the flat set holds each of its
    markers once, and the deep expansion must too.
    """
    from klayout import db
    lay = db.Layout()
    lay.dbu = 0.001
    sub = lay.layer(5, 0)
    oth = lay.layer(6, 0)
    cells = []
    for name in ("TA", "TB", "TC", "TD"):           # loop-ok: fixed
        c = lay.create_cell(name)
        c.shapes(sub).insert(db.Box(200, 150, 500, 450))
        c.shapes(oth).insert(db.Box(0, 0, 800, 600))
        c.shapes(sub).insert(db.Box(1000, 0, 1400, 400))
        c.shapes(oth).insert(db.Box(1600, 0, 2000, 400))
        cells.append(c)
    ta, tb, tc, td = cells
    top = lay.create_cell("TWTOP")
    top.insert(db.CellInstArray(ta.cell_index(), db.Trans(0, 0)))
    top.insert(db.CellInstArray(ta.cell_index(), db.Trans(0, 5000)))
    top.insert(db.CellInstArray(ta.cell_index(), db.Trans(0, 10000)))
    top.insert(db.CellInstArray(tb.cell_index(), db.Trans(20000, 0)))
    top.insert(db.CellInstArray(tb.cell_index(), db.Trans(20000, 5000)))
    top.insert(db.CellInstArray(tc.cell_index(),
                                db.Trans(0, True, 40000, 0)))
    top.insert(db.CellInstArray(tc.cell_index(),
                                db.Trans(1, False, 40000, 8000)))
    top.insert(db.CellInstArray(td.cell_index(), db.Trans(60000, 0)))
    top.insert(db.CellInstArray(td.cell_index(), db.Trans(60000, 0)))
    lay.write(path)


def _build_lifted(path):
    """Rows that resolve ABOVE a mirroring placement, flush and touching.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    ``LC`` holds two subject boxes on 5/0 and nothing else; ``LTOP``
    places it under a plain mirror, under mirror+R90, under R180 and
    plain, and draws the argument on 6/0 in ITS OWN frame: one box
    enclosing the first subject's image FLUSH along one side, and one
    box TOUCHING the second subject's image along a whole edge. Every
    pair exists in no stored frame, so the subject rows are lifted
    into the top's frame through the placement -- and a lift through a
    mirror reverses a ring's traversal, which the relations that read
    an edge's material side (a flush ``inside``, a touching
    ``outside``) misread until the lifted ring is turned back.
    """
    from klayout import db
    lay = db.Layout()
    lay.dbu = 0.001
    sub = lay.layer(5, 0)
    oth = lay.layer(6, 0)
    lc = lay.create_cell("LC")
    lc.shapes(sub).insert(db.Box(0, 0, 300, 300))
    lc.shapes(sub).insert(db.Box(1000, 0, 1300, 300))
    top = lay.create_cell("LTOP")
    # (transform, flush enclosure box, touching box), each pair written
    # for the image the transform makes: mirror (y -> -y), mirror+R90,
    # R180 and identity.
    places = (
        (db.Trans(0, True, 0, 0),
         db.Box(0, -600, 800, 300), db.Box(1300, -300, 1600, 0)),
        (db.Trans(1, True, 20000, 0),
         db.Box(19700, -300, 20300, 800), db.Box(19700, 1300, 20300, 1600)),
        (db.Trans(2, False, 40000, 0),
         db.Box(39700, -600, 40000, 300), db.Box(38400, -300, 38700, 0)),
        (db.Trans(0, False, 60000, 0),
         db.Box(60000, -300, 60800, 600), db.Box(61300, 0, 61600, 300)),
    )
    for trans, flush, touch in places:               # loop-ok: fixed
        top.insert(db.CellInstArray(lc.cell_index(), trans))
        top.shapes(oth).insert(flush)
        top.shapes(oth).insert(touch)
    lay.write(path)


def _build_edgeskew(path):
    """A DEEP design with one placement off the quarter turn.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    ``skew``'s single placement leaves its layer at ratio 1.0, which
    routes FLAT -- so the off-quarter-turn refusals of the deep edge
    surface had nothing to fire on. Here the leaf is placed twice,
    once at 30 degrees, so the layer routes deep and the refusal is
    reachable.
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    l5 = lay.layer(5, 0)
    leaf = lay.create_cell("SKLEAF")
    leaf.shapes(l5).insert(db.Box(0, 0, 1000, 200))
    top = lay.create_cell("SKTOP")
    top.insert(db.CellInstArray(leaf.cell_index(), db.Trans(0, 0)))
    top.insert(db.CellInstArray(
        leaf.cell_index(), db.ICplxTrans(1.0, 30.0, False, 50000, 0)))
    lay.write(path)


def _build_deepnets(path):
    """The deep net extraction's fixture: every closure channel.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    A vertical stack ``M``(1/0)-``V``(2/0)-``T``(3/0) lives in ``CN``,
    placed TWICE far apart -- so each layer routes deep (ratio 0.5) and
    each image is its own physical net, one stored net per row. ``V``
    bridges ``M`` and ``T`` where they do not themselves touch, so the
    net is closed only THROUGH the declared pair.

    ``SC`` holds ``M`` alone and is placed so its box abuts the stack's
    ``M`` across a placement boundary -- a net closed by a SIBLING
    contact that exists in no single stored frame (the promotion
    channel). ``NC`` on 4/0 is an unconnected layer that merely touches
    ``M`` geometrically: with no ``connect`` naming it, it must stay
    its own net.

    A separate layer pair 7/0 (``UM``) vs 8/0 (``UT``): ``UM`` is one
    stored row placed twice, and ``UT`` covers only ONE of the images
    -- the row's placements answer different nets, the TORN case, kept
    on its own layers so the stack above stays clean.
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    lm, lv, lt = lay.layer(1, 0), lay.layer(2, 0), lay.layer(3, 0)
    lnc = lay.layer(4, 0)
    cn = lay.create_cell("CN")
    cn.shapes(lm).insert(db.Box(0, 0, 400, 100))
    cn.shapes(lv).insert(db.Box(350, 50, 450, 150))
    cn.shapes(lt).insert(db.Box(400, 100, 800, 200))
    cn.shapes(lnc).insert(db.Box(0, 100, 100, 200))
    top = lay.create_cell("NTOP")
    top.insert(db.CellInstArray(cn.cell_index(), db.Trans(0, 0)))
    top.insert(db.CellInstArray(cn.cell_index(), db.Trans(20000, 20000)))

    l7, l8 = lay.layer(7, 0), lay.layer(8, 0)
    um = lay.create_cell("UM")
    um.shapes(l7).insert(db.Box(0, 0, 100, 100))
    top.shapes(l8).insert(db.Box(30050, 30050, 30150, 30150))
    top.insert(db.CellInstArray(um.cell_index(), db.Trans(30000, 30000)))
    top.insert(db.CellInstArray(um.cell_index(), db.Trans(50000, 30000)))
    lay.write(path)


def _build_clip(path):
    """Every place a SUBTRACTIVE boolean's intruder can come from.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    1/0 is the subject, 2/0 the intruder; 3/0 is left EMPTY. For
    ``hier.clip``, whose items are every row placed through every image
    of its cell:

    ARRAY (AREF): BIT holds a subject bar and two intruders -- one inside
    it, one straddling its right edge, so under a 1000-dbu pitch it bites
    the NEXT element's subject (a sibling, across the lattice). ROW adds
    its own rail over the bits' tops (overlapping raw subjects in two
    cells) and its own intruder over bit 1 (context from the parent).

    SKIP LEVEL WITH CHILDREN: LEAFP holds a subject and places VIA; the
    top places LEAFP directly AND through MIDC, so LEAFP sits at level 2
    and its direct image is made two levels before its own placements
    are expanded -- the images of VIA under it were once lost.

    TURNED: BIT under R90, a mirror, R180 and R270 + mirror.

    COVERED BY ITS OWN CELL'S UNION (UNI, placed plain and turned with a
    mirror): a subject box two intruder boxes cover, inside neither; an L
    subject two boxes cover; a box whose four corners intruders hold
    while its middle stays open.

    SHAPES: a donut (hole) crossed by an intruder; an L subject and an L
    intruder; an octagon and a triangle (sloped -- the winding recipe); a
    comb over the sweep's vertex cap (the winding recipe); a subject box
    inside an intruder box; a box inside a subject; boxes that only TOUCH.
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    s1, s2 = lay.layer(1, 0), lay.layer(2, 0)
    lay.layer(3, 0)
    via = lay.create_cell("VIA")
    via.shapes(s2).insert(db.Box(0, 0, 100, 100))
    bit = lay.create_cell("BIT")
    bit.shapes(s1).insert(db.Box(0, 0, 1000, 500))
    bit.shapes(s2).insert(db.Box(100, 100, 200, 200))
    bit.insert(db.CellInstArray(via.cell_index(), db.Trans(950, 200)))
    row = lay.create_cell("ROW")
    row.insert(db.CellInstArray(bit.cell_index(), db.Trans(0, 0),
                                db.Vector(1000, 0), db.Vector(0, 0), 4, 1))
    row.shapes(s1).insert(db.Box(0, 450, 4000, 600))
    row.shapes(s2).insert(db.Box(1500, 400, 1600, 520))
    leafp = lay.create_cell("LEAFP")
    leafp.shapes(s1).insert(db.Box(0, 0, 600, 300))
    leafp.insert(db.CellInstArray(via.cell_index(), db.Trans(250, 100)))
    midc = lay.create_cell("MIDC")
    midc.insert(db.CellInstArray(leafp.cell_index(), db.Trans(0, 0)))
    top = lay.create_cell("CTOP")
    top.insert(db.CellInstArray(row.cell_index(), db.Trans(0, 0)))
    top.insert(db.CellInstArray(row.cell_index(), db.Trans(0, 5000)))
    top.insert(db.CellInstArray(leafp.cell_index(), db.Trans(0, 10000)))
    top.insert(db.CellInstArray(midc.cell_index(), db.Trans(2000, 10000)))
    for k, rot, mir in ((0, 1, False), (1, 0, True), (2, 2, False),
                        (3, 3, True)):               # loop-ok: fixtures
        top.insert(db.CellInstArray(bit.cell_index(),
                                    db.Trans(rot, mir, 8000 + 2000 * k, 0)))
    uni = lay.create_cell("UNI")
    _clip_union_shapes(uni, s1, s2)
    top.insert(db.CellInstArray(uni.cell_index(), db.Trans(40000, 0)))
    top.insert(db.CellInstArray(uni.cell_index(),
                                db.Trans(1, True, 44000, 2000)))
    _clip_shapes(top, s1, s2)
    lay.write(path)


def _clip_union_shapes(cell, s1, s2):
    """The ``clip`` fixture's rows only their own cell's union covers.

    Parameters
    ----------
    cell : klayout.db.Cell
        The cell to fill.
    s1, s2 : int
        Subject and intruder layer indices.
    """
    from klayout import db

    cell.shapes(s1).insert(db.Box(0, 0, 400, 200))
    cell.shapes(s2).insert(db.Box(0, 0, 250, 200))
    cell.shapes(s2).insert(db.Box(200, 0, 400, 200))
    ell = [(0, 300), (400, 300), (400, 500), (200, 500), (200, 700),
           (0, 700)]
    cell.shapes(s1).insert(db.Polygon([db.Point(*p) for p in ell]))
    cell.shapes(s2).insert(db.Box(0, 300, 400, 500))
    cell.shapes(s2).insert(db.Box(0, 450, 200, 700))
    cell.shapes(s1).insert(db.Box(500, 0, 900, 400))
    for x, y in ((500, 0), (800, 0), (500, 300),
                 (800, 300)):                        # loop-ok: fixtures
        cell.shapes(s2).insert(db.Box(x, y, x + 100, y + 100))


def _clip_shapes(top, s1, s2):
    """The ``clip`` fixture's flat shapes, in the top cell.

    Parameters
    ----------
    top : klayout.db.Cell
        The top cell.
    s1, s2 : int
        Subject and intruder layer indices.
    """
    from klayout import db

    donut = db.Polygon(db.Box(20000, 0, 21000, 1000))
    donut.insert_hole(db.Box(20300, 300, 20700, 700))
    top.shapes(s1).insert(donut)
    top.shapes(s2).insert(db.Box(20200, 400, 20800, 600))
    ell = [(22000, 0), (23000, 0), (23000, 400), (22400, 400),
           (22400, 1000), (22000, 1000)]
    top.shapes(s1).insert(db.Polygon([db.Point(*p) for p in ell]))
    top.shapes(s2).insert(db.Box(22300, 300, 22600, 700))
    top.shapes(s1).insert(db.Box(24000, 0, 25000, 1000))
    lint = [(24500, 500), (25200, 500), (25200, 1200), (24900, 1200),
            (24900, 800), (24500, 800)]
    top.shapes(s2).insert(db.Polygon([db.Point(*p) for p in lint]))
    octo = [(26300, 0), (26700, 0), (27000, 300), (27000, 700),
            (26700, 1000), (26300, 1000), (26000, 700), (26000, 300)]
    top.shapes(s1).insert(db.Polygon([db.Point(*p) for p in octo]))
    top.shapes(s2).insert(db.Box(26800, 400, 27200, 600))
    top.shapes(s1).insert(db.Box(28000, 0, 29000, 1000))
    tri = [(28500, 500), (29500, 500), (28500, 1500)]
    top.shapes(s2).insert(db.Polygon([db.Point(*p) for p in tri]))
    comb = [(30000, 0)]
    for t in range(70):                              # loop-ok: fixtures
        comb += [(30000 + 40 * t + 20, 0), (30000 + 40 * t + 20, 300),
                 (30000 + 40 * t + 40, 300), (30000 + 40 * t + 40, 0)]
    comb += [(32800, -200), (30000, -200)]
    top.shapes(s1).insert(db.Polygon([db.Point(*p) for p in comb]))
    top.shapes(s2).insert(db.Box(30500, -100, 31500, 200))
    top.shapes(s1).insert(db.Box(34000, 0, 34100, 100))
    top.shapes(s2).insert(db.Box(33950, -50, 34200, 200))
    top.shapes(s1).insert(db.Box(35000, 0, 36000, 1000))
    top.shapes(s2).insert(db.Box(35400, 400, 35600, 600))
    top.shapes(s1).insert(db.Box(37000, 0, 37100, 100))
    top.shapes(s2).insert(db.Box(37100, 0, 37200, 100))


def _ribbon(centre, half_width):
    """The outline of a constant-width strip along a sampled curve.

    Parameters
    ----------
    centre : list of tuple
        ``(x, y, angle)`` along the centre line, in dbu and radians.
    half_width : float
        Half the strip's width, in dbu.

    Returns
    -------
    klayout.db.Polygon
        One side out, the other side back, rounded to the grid.
    """
    from klayout import db

    left = [(x - half_width * math.sin(a), y + half_width * math.cos(a))
            for x, y, a in centre]
    right = [(x + half_width * math.sin(a), y - half_width * math.cos(a))
             for x, y, a in centre]
    return db.Polygon([db.Point(round(x), round(y))
                       for x, y in left + right[::-1]])


def _quarter_turn(radius, steps):
    """The centre line of a 90-degree turn whose curvature is a triangle.

    Parameters
    ----------
    radius : int
        Where it ends: from (0, 0) heading +x to (radius, radius)
        heading +y.
    steps : int
        Number of segments, even.

    Returns
    -------
    list of tuple
        ``(x, y, angle)``, ``steps + 1`` of them.

    Notes
    -----
    The curvature grows linearly to the middle of the turn and falls
    back the same way, so the angle is quadratic in the arc length on
    each half. The position is its integral (Simpson's rule on every
    segment), scaled so that the end lands on (radius, radius).
    """
    def angle(u):
        half = 2.0 * u * u if u <= 0.5 else 1.0 - 2.0 * (1.0 - u) ** 2
        return half * math.pi / 2.0

    x, y, line = 0.0, 0.0, [(0.0, 0.0, 0.0)]
    for i in range(steps):
        a, b, c = (angle((i + part) / steps) for part in (0.0, 0.5, 1.0))
        x += math.cos(a) + 4.0 * math.cos(b) + math.cos(c)
        y += math.sin(a) + 4.0 * math.sin(b) + math.sin(c)
        line.append((x, y, c))
    return [(px * radius / x, py * radius / y, a) for px, py, a in line]


def _build_phot_mzi(path):
    """An interferometer: two splitters joined by two curved arms.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    HIERARCHY AND CURVES IN ONE SMALL FILE: 9 cells, 20 placements, and a
    turn of 254 points. The guide is 1/0, its cladding marker 2/0 and a
    heater strip over one arm 11/0.

    Every component ABUTS the next one end to end, and they are all
    children of the top cell, so what joins the guide into one connected
    shape is contact between siblings. The placements use every quarter
    turn and three of the four mirrored orientations.

    The arms climb by different amounts (6000 and 14000 dbu), which is
    what makes it an interferometer and keeps the two halves from being
    mirror images.
    """
    from klayout import db

    half, radius, span = 225, 9000, 16000
    lay = db.Layout()
    lay.dbu = 0.001
    guide, clad, metal = lay.layer(1, 0), lay.layer(2, 0), lay.layer(11, 0)
    top = lay.create_cell("INTERFEROMETER")

    def straight(name, length):
        cell = lay.create_cell(name)
        cell.shapes(guide).insert(db.Box(0, -half, length, half))
        cell.shapes(clad).insert(db.Box(0, half, length, half + 2000))
        cell.shapes(clad).insert(db.Box(0, -half - 2000, length, -half))
        return cell

    # Ports: one at (-2000, 0), two at (8000, +-750).
    splitter = lay.create_cell("SPLITTER")
    splitter.shapes(guide).insert(db.Box(0, -1500, 6000, 1500))
    splitter.shapes(guide).insert(db.Polygon([
        db.Point(-2000, -half), db.Point(-2000, half),
        db.Point(0, 600), db.Point(0, -600)]))
    for y in (750, -750):
        splitter.shapes(guide).insert(db.Polygon([
            db.Point(6000, y - 500), db.Point(6000, y + 500),
            db.Point(8000, y + half), db.Point(8000, y - half)]))
    turn = lay.create_cell("TURN")
    turn.shapes(guide).insert(_ribbon(_quarter_turn(radius, 136), half))
    low, high = straight("RISE_LOW", 6000), straight("RISE_HIGH", 14000)
    plain, heated = straight("SPAN", span), straight("SPAN_HEATED", span)
    heated.shapes(metal).insert(db.Box(1000, -1000, span - 1000, 1000))
    lead = straight("LEAD", 5000)
    edge = lay.create_cell("EDGE_TAPER")
    edge.shapes(guide).insert(db.Polygon([
        db.Point(0, -60), db.Point(0, 60),
        db.Point(12000, half), db.Point(12000, -half)]))

    def put(cell, trans, x, y):
        top.insert(db.CellInstArray(cell.cell_index(),
                                    db.Trans(trans, x, y)))

    t = db.Trans
    left, right = 8000, 8000 + 4 * radius + span
    put(splitter, t.R0, 0, 0)
    put(splitter, t.M90, right + 8000, 0)
    # Left to right: turn off the axis, climb, turn back, cross, and the
    # same again on the way down.
    for side, rise, cross, names in (
            (1, high, heated, (t.R0, t.R90, t.M45, t.M0, t.R270, t.R270)),
            (-1, low, plain, (t.M0, t.R270, t.R270, t.R0, t.R90, t.M45))):
        climb = 14000 if side > 0 else 6000
        y0, y1 = side * (750 + radius), side * (750 + radius + climb)
        y2 = side * (750 + 2 * radius + climb)
        put(turn, names[0], left, side * 750)
        put(rise, names[1], left + radius, y0)
        put(turn, names[2], left + radius, y1)
        put(cross, t.R0, left + 2 * radius, y2)
        put(turn, names[3], left + 2 * radius + span, y2)
        put(rise, names[4], left + 3 * radius + span, y1)
        put(turn, names[5], left + 3 * radius + span, y0)
    put(lead, t.R0, -7000, 0)
    put(lead, t.R180, right + 15000, 0)
    put(edge, t.R0, -19000, 0)
    put(edge, t.R180, right + 27000, 0)
    lay.write(path)


def _build_phot_mmi(path):
    """A splitter drawn flat: curved taper, body, two S-shaped outputs.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    THE DENSEST NON-MANHATTAN FIXTURE, and flat: one cell, six shapes on
    1/0, three of them curves of 204 to 210 points. The taper's half
    width follows a parabola; each output is a constant-width strip
    whose centre line is the smooth step 10u^3 - 15u^4 + 6u^5, flat at
    both ends, so it meets the body and its stub squarely. All six join
    into one shape.
    """
    from klayout import db

    lay = db.Layout()
    lay.dbu = 0.001
    guide = lay.layer(1, 0)
    top = lay.create_cell("SPLITTER_FLAT")
    shapes = top.shapes(guide)
    steps = 128
    rim = [(-9000 + 9000 * i / steps, 225 + 575 * (i / steps) ** 2)
           for i in range(steps + 1)]
    shapes.insert(db.Polygon(
        [db.Point(round(x), round(y)) for x, y in rim]
        + [db.Point(round(x), -round(y)) for x, y in rim[::-1]]))
    shapes.insert(db.Box(0, -1800, 11000, 1800))
    length, shift = 14000, 2600
    for side in (1, -1):
        line = []
        for i in range(steps + 1):
            u = i / steps
            step = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
            slope = 30.0 * u * u * (1.0 - u) ** 2 * shift / length
            line.append((11000 + length * u, side * (900 + shift * step),
                         side * math.atan(slope)))
        shapes.insert(_ribbon(line, 225))
        shapes.insert(db.Box(25000, side * 3500 - 225,
                             27000, side * 3500 + 225))
    lay.write(path)


def _build_phot_heater(path):
    """A heated guide: contact stacks, via lattices, metal buses.

    Parameters
    ----------
    path : str
        Destination ``.gds``.

    Notes
    -----
    A DEEP HIERARCHY WITH NO SLOPED EDGE: 17 cells on three levels, 35
    placements, 5 of them lattices, 9 layers.

    ON 1/0 EVERY CONTACT IS BETWEEN SIBLINGS. GUIDE holds a rib and two
    side strips that do not touch each other; TOP abuts a PORT to each
    end of the rib and lays a row of contact stacks along each strip,
    overlapping it by half its width, from one level further down. The
    stacks of a row abut, so the pad inside them touches ITSELF
    in the next placement.

    PORT is a rectangle stored with 200 vertices, all but four of them
    in the middle of a straight side: an orthogonal ring that is not
    four points long.
    """
    from klayout import db

    length = 240000
    lay = db.Layout()
    lay.dbu = 0.001
    layer = {name: lay.layer(number, 0) for name, number in (
        ("guide", 1), ("clad", 2), ("dope", 20), ("contact", 30),
        ("m1", 31), ("via1", 32), ("m2", 33), ("via2", 34), ("m3", 35))}
    top = lay.create_cell("HEATED_GUIDE")

    def cell(name, on=None, *boxes):
        made = lay.create_cell(name)
        for box in boxes:
            made.shapes(layer[on]).insert(db.Box(*box))
        return made

    def put(parent, child, x=0, y=0, trans=db.Trans.R0):
        parent.insert(db.CellInstArray(child.cell_index(),
                                       db.Trans(trans, x, y)))

    def lattice(parent, child, x, y, pitch, columns, rows):
        parent.insert(db.CellInstArray(
            child.cell_index(), db.Trans(x, y),
            db.Vector(pitch, 0), db.Vector(0, pitch), columns, rows))

    guide = cell("GUIDE", "guide", (0, -250, length, 250),
                 (0, 2250, length, 3250), (0, -3250, length, -2250))
    for name, inner, outer in (("dope", 2250, 9250), ("clad", 250, 2250)):
        guide.shapes(layer[name]).insert(db.Box(0, inner, length, outer))
        guide.shapes(layer[name]).insert(db.Box(0, -outer, length, -inner))
    port = lay.create_cell("PORT")
    rim = [round(8000 * i / 99) for i in range(100)]
    port.shapes(layer["guide"]).insert(db.Polygon(
        [db.Point(x, 250) for x in rim]
        + [db.Point(x, -250) for x in rim[::-1]], True))

    contact = cell("CONTACT", "contact", (0, 0, 600, 600))
    via1 = cell("VIA_1", "via1", (0, 0, 500, 500))
    via2 = cell("VIA_2", "via2", (0, 0, 700, 700))
    pad = (0, 0, 8000, 6000)
    side = cell("SIDE_STACK")
    put(side, cell("SIDE_GUIDE", "guide", pad))
    put(side, cell("SIDE_DOPE", "dope", pad))
    pad_m1 = cell("PAD_M1", "m1", pad)
    put(side, pad_m1)
    lattice(side, contact, 1500, 900, 1400, 4, 3)
    pads = [pad_m1, cell("PAD_M2", "m2", pad), cell("PAD_M3", "m3", pad)]
    end = cell("END_STACK")
    strip = (0, 0, length, 6000)
    buses = [cell(f"BUS_M{i}", f"m{i}", strip) for i in (1, 2, 3)]
    bus = cell("BUS_STACK")
    for stack, metals, columns in ((end, pads, 5), (bus, buses, 170)):
        for metal in metals:
            put(stack, metal)
        lattice(stack, via1, 700, 700, 1400, columns, 4)
        lattice(stack, via2, 600, 600, 1400, columns, 4)

    put(top, guide)
    put(top, port, length, 0)
    put(top, port, 0, 0, db.Trans.M90)
    for column in range(6):
        x = 96000 + 8000 * column
        put(top, side, x, 2750)
        put(top, side, x, -8750)
    for x in (0, length - 8000):
        put(top, end, x, 9250)
        put(top, end, x, -15250)
    put(top, bus, 0, 15250)
    put(top, bus, 0, -21250)
    lay.write(path)


KLAYOUT_BUILDERS = {
    "hier": _build_hier,
    "flat": _build_flat,
    "twintop": _build_twintop,
    "two_top": _build_two_top,
    "two_top_same": _build_two_top_same,
    "chip_extent": _build_chip_extent,
    "placed_extent": _build_placed_extent,
    "labelled_extent": _build_labelled_extent,
    "label_only_cell": _build_label_only_cell,
    "labelled_skew": _build_labelled_skew,
    "skew_sub_tops": _build_skew_sub_tops,
    "labels": _build_labels,
    "empty_cell": _build_empty_cell,
    "frac_mag": _build_frac_mag,
    "nest": _build_nest,
    "sibs": _build_sibs,
    "sibsdeep": _build_sibsdeep,
    "skew": _build_skew,
    "skiplev": _build_skiplev,
    "promo": _build_promo,
    "promo2": _build_promo2,
    "edgemix": _build_edgemix,
    "edgeskew": _build_edgeskew,
    "mirrorall": _build_mirrorall,
    "twins": _build_twins,
    "lifted": _build_lifted,
    "deepnets": _build_deepnets,
    "clip": _build_clip,
    "phot_mzi": _build_phot_mzi,
    "phot_mmi": _build_phot_mmi,
    "phot_heater": _build_phot_heater,
}

# Names the reference implementation writes.
KLAYOUT_FIXTURES = tuple(KLAYOUT_BUILDERS)


# Hand-written GDS: what KLayout cannot or will not emit.
GDS_BUILDERS = {
    "every_record": _gdsgen.every_record_gds,
    "exotic_records": _gdsgen.exotic_records_gds,
    "paths": _gdsgen.paths_gds,
    "flat_multiplicity": _gdsgen.flat_multiplicity_gds,
    "flat_multiplicity_hier":
        lambda: _gdsgen.flat_multiplicity_gds(hierarchical=True),
    "mm": _gdsgen.millimetre_gds,
    "wide": _gdsgen.wide_gds,
    "degenerate": _gdsgen.degenerate_gds,
    "zero_mag": _gdsgen.zero_magnification_gds,
    "cyclic": _gdsgen.cyclic_gds,
    "self_ref": _gdsgen.self_reference_gds,
    "dangling_sref": _gdsgen.dangling_sref_gds,
    "duplicate_names": _gdsgen.duplicate_names_gds,
    "no_units": _gdsgen.missing_units_gds,
    "bad_units": _gdsgen.bad_units_gds,
    "cut_units": _gdsgen.truncated_units_gds,
    "odd_xy": _gdsgen.odd_xy_gds,
    "short_record": _gdsgen.short_record_gds,
    "overrun_record": _gdsgen.overrun_record_gds,
    "no_endel": _gdsgen.missing_endel_gds,
    "no_endstr": _gdsgen.missing_endstr_gds,
    "no_endlib": _gdsgen.no_endlib_gds,
    "empty_library": _gdsgen.empty_library_gds,
    "unknown_record": _gdsgen.unknown_record_gds,
}

# Hand-written OASIS: all of it, including the CBLOCK matrix.
OASIS_BUILDERS = {
    "oas_every_record": _oasisgen.every_record,
    "oas_every_record_explicit": _oasisgen.every_record_explicit,
    "oas_every_repetition": _oasisgen.every_repetition,
    "oas_flat_multiplicity": _oasisgen.flat_multiplicity,
    "oas_every_ctrapezoid": _oasisgen.every_ctrapezoid,
    "oas_every_trapezoid": _oasisgen.every_trapezoid,
    "oas_every_real": _oasisgen.every_real,
    "oas_inline_cellnames": _oasisgen.inline_cellnames,
    "oas_huge_polygon": _oasisgen.huge_polygon,
    "oas_plain": lambda: _oasisgen.with_cblocks("none"),
    "oas_cblock_per_cell": lambda: _oasisgen.with_cblocks("per_cell"),
    "oas_cblock_split": lambda: _oasisgen.with_cblocks("split"),
    "oas_degenerate": _oasisgen.degenerate_shapes,
    "oas_bad_magic": _oasisgen.bad_magic,
    "oas_unknown_record": _oasisgen.unknown_record,
    "oas_bad_point_list": _oasisgen.bad_point_list,
    "oas_bad_repetition": _oasisgen.bad_repetition,
    "oas_bad_interval": _oasisgen.bad_interval,
    "oas_fractional_unit": _oasisgen.non_integral_unit,
    "oas_zero_unit": _oasisgen.zero_unit,
    "oas_dangling_cell": _oasisgen.dangling_cell_ref,
    "oas_dangling_placement": _oasisgen.dangling_placement,
    "oas_string_overruns": _oasisgen.string_overruns,
    "oas_truncated": _oasisgen.truncated_mid_record,
    "oas_no_end": _oasisgen.no_end_record,
    "oas_corrupt_cblock": _oasisgen.corrupt_cblock,
    "oas_cblock_size_lies": _oasisgen.cblock_size_lies,
    "oas_cblock_bad_compression": _oasisgen.cblock_bad_compression,
}

# Tracked, because another tool wrote them. See NOTICE for their origin.
PHOTONICS_FIXTURES = {
    # One polygon, 198 points, 196 of its edges sloped. Small enough to
    # assert exact numbers against.
    "phot_bend": "bend_s.gds.gz",
    # A real OASIS, written by something that is not us and not KLayout.
    "phot_oasis": "kfactory_flatten.oas.gz",
}


def write(path_, data):
    """Write bytes, making the directory if needed.

    Parameters
    ----------
    path_ : str
        Destination.
    data : bytes
        Content.

    Returns
    -------
    str
        The path written.
    """
    os.makedirs(os.path.dirname(path_), exist_ok=True)
    with open(path_, "wb") as fh:
        fh.write(data)
    return path_


def gzipped(src, dst):
    """The same bytes, gzipped.

    Parameters
    ----------
    src : str
        Existing file.
    dst : str
        Destination.

    Returns
    -------
    str
        The path written.
    """
    with open(src, "rb") as fh:
        raw = fh.read()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with gzip.open(dst, "wb") as fh:
        fh.write(raw)
    return dst


def to_oasis(src, dst):
    """Convert one GDS fixture to OASIS with KLayout.

    Parameters
    ----------
    src : str
        The GDS file.
    dst : str
        Destination ``.oas``.

    Returns
    -------
    str
        The path written.

    Notes
    -----
    THE REFERENCE IMPLEMENTATION WRITES IT, deliberately. This one
    exists so the SAME design can be read through both decoders and the
    two answers compared -- which only means something if the OASIS
    side was not written by us.

    Through ``klayout.db`` rather than the ``klayout`` binary, so it
    cannot be absent -- see :func:`run_klayout`.
    """
    from klayout import db

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    layout = db.Layout()
    layout.read(src)
    layout.write(dst)
    return dst


def run_klayout(root):
    """Have KLayout write the well-formed GDS designs.

    Parameters
    ----------
    root : str
        Directory to write into.

    Returns
    -------
    dict
        Fixture name to path. Never partial: ``klayout.db`` is a
        requirement of the suite, so an ImportError here is a broken
        environment and is allowed to say so.

    Notes
    -----
    THE MODULE, NOT THE BINARY, since 2026-09-04. It used to shell out
    to ``klayout -b -r <ruby file>``, which made every fixture below
    conditional on an OPTIONAL apt package: without it this returned
    ``{}``, roughly a hundred tests skipped, and CI stayed green while
    testing less than it claimed to. ``klayout.db`` is the same
    implementation, installed by pip from requirements-test.txt, and
    the fixtures it writes were compared byte-for-byte against the
    binary's -- identical but for the GDS timestamps.
    """
    os.makedirs(root, exist_ok=True)
    paths = {n: os.path.join(root, f"{n}.gds") for n in KLAYOUT_FIXTURES}
    for name, path_ in paths.items():
        KLAYOUT_BUILDERS[name](path_)
    return paths


def photonics(root):
    """Unpack the tracked photonics layouts.

    Parameters
    ----------
    root : str
        Directory to unpack into.

    Returns
    -------
    dict
        Fixture name to path. Both the gzipped original and the
        expanded copy are offered: the compressed one exercises the
        container sniff on a real file, the expanded one the plain
        path.
    """
    out = {}
    for name, filename in PHOTONICS_FIXTURES.items():
        src = os.path.join(PHOTONICS, filename)
        if not os.path.exists(src):
            continue
        out[f"{name}_gz"] = src
        plain = os.path.join(root, filename[:-3])
        os.makedirs(root, exist_ok=True)
        with gzip.open(src, "rb") as fh, open(plain, "wb") as dst:
            shutil.copyfileobj(fh, dst)
        out[name] = plain
    return out


def build_all(root):
    """Write every fixture and return a name to path map.

    Parameters
    ----------
    root : str
        Directory to build into -- the run's temporary directory, never
        the source tree.

    Returns
    -------
    dict
        Fixture name to path. EVERY name, always: the reference
        implementation arrives as a wheel and the photonics layouts are
        tracked, so nothing here is conditional on the environment and
        no test built on it can skip.
    """
    out = {}
    for name, builder in GDS_BUILDERS.items():
        out[name] = write(os.path.join(root, f"{name}.gds"), builder())
    for name, builder in OASIS_BUILDERS.items():
        out[name] = write(os.path.join(root, f"{name}.oas"), builder())
    out.update(run_klayout(root))
    # THE SAME DESIGN IN THE OTHER FORMAT, written by KLayout. This is
    # what makes the cross-format equivalence tests possible: one
    # design, two decoders, one answer.
    oas = to_oasis(out["hier"], os.path.join(root, "hier.oas"))
    out["oasis"] = oas
    out["oasis_gz"] = gzipped(oas, os.path.join(root, "hier.oas.gz"))
    # THE LABELS FIXTURE IN THE OTHER CONTAINER, converted the same way.
    # Label DISCOVERY has a decoder per format, and the GDS one walking
    # OASIS bytes was a process abort rather than a failing test.
    out["oasis_labels"] = to_oasis(out["labels"],
                                   os.path.join(root, "labels.oas"))
    # The per-cell boxes bound texts through each format's own decoder.
    out["oasis_labelled_extent"] = to_oasis(
        out["labelled_extent"], os.path.join(root, "labelled_extent.oas"))
    out["oasis_named_gds"] = write(
        os.path.join(root, "really_oasis.gds"),
        open(oas, "rb").read())
    out.update(photonics(root))
    # The generated photonics designs are offered gzipped too, like the
    # tracked ones.
    for name in ("phot_mzi", "phot_mmi", "phot_heater"):
        out[f"{name}_gz"] = gzipped(out[name],
                                    os.path.join(root, f"{name}.gds.gz"))
    out.update(_mangled(root, out))
    return out


def _mangled(root, built):
    """The variants that test detection rather than decoding.

    Parameters
    ----------
    root : str
        Directory to build into.
    built : dict
        What has been written so far.

    Returns
    -------
    dict
        Fixture name to path.

    Notes
    -----
    Derived from the good files by byte operations, so they stay in
    step automatically. The renamed ones matter because a corpus here
    contains GDS files named ``.oas`` -- eight real tapeout submissions
    -- and dispatching on the extension refuses a file every other tool
    reads.
    """
    good = built.get("hier") or built["every_record"]
    raw = open(good, "rb").read()
    out = {
        "gds_gz": gzipped(good, os.path.join(root, "hier.gds.gz")),
        "gds_named_oas": write(os.path.join(root, "really_gds.oas"), raw),
        "gds_named_sf": write(os.path.join(root, "stream.sf"), raw),
        "gds_named_gds2": write(os.path.join(root, "stream.gds2"), raw),
        "no_extension": write(os.path.join(root, "nameless"), raw),
        "empty": write(os.path.join(root, "empty.gds"), b""),
        "one_byte": write(os.path.join(root, "onebyte.gds"), b"\x00"),
        "garbage": write(os.path.join(root, "garbage.gds"),
                         b"this is not a layout" * 4),
        "garbage_unnamed": write(os.path.join(root, "garbage.dat"),
                                 b"\x7fELF" + b"\0" * 60),
        "truncated": write(os.path.join(root, "cut.gds"), raw[:len(raw) // 2]),
        "header_only": write(os.path.join(root, "headeronly.gds"), raw[:4]),
        "gz_empty": write(os.path.join(root, "hollow.gds.gz"),
                          b"\x1f\x8b" + b"\0" * 20),
        "gz_garbage": write(os.path.join(root, "notgz.gds.gz"),
                            b"\x1f\x8b\x08\x00" + b"\xff" * 40),
    }
    # A gzip CUT SHORT, which is not the same failure as a corrupted one
    # and does not take the same path through the reader.
    #
    # The format sniff inflates only the first 32 bytes, with its own
    # gzopen -- so a stream whose DATA is corrupt fails there (zlib reads
    # ahead by the whole file, so the error surfaces even though the 32
    # bytes it wanted were fine) and is reported as an unrecognised
    # format. A TRUNCATED stream has no data error: gzread returns what
    # is there, the sniff succeeds, and the failure lands where it
    # belongs -- in the full inflate, at gzclose, as an unfinished
    # stream. It is the only way in from here.
    whole_gz = open(out["gds_gz"], "rb").read()
    out["gz_truncated"] = write(os.path.join(root, "cutshort.gds.gz"),
                                whole_gz[: (len(whole_gz) * 3) // 4])
    oas = built.get("oas_cblock_per_cell")
    if oas:
        blob = open(oas, "rb").read()
        out["oas_gz"] = gzipped(oas, os.path.join(root, "cblock.oas.gz"))
        out["oas_named_gds"] = write(
            os.path.join(root, "really_oasis.gds"), blob)
    return out
