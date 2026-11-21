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
"""A partial boolean's rows answered once per LOCAL CONTEXT (``hier/image_relation.hpp``) against KLayout.

A planted contact block. Cell STD draws gate poly (5/0) and contacts
(6/0), as a standard cell does: a straight finger, a finger with a hole,
a triangle with a 45-degree edge, and a stub that runs past the cell's
right side into the neighbour placed beside it. Its contacts lie on the
poly, off it, across a poly edge, sharing an edge with it, in the hole,
across the sloped edge, and one on the cell's left side, which the left
neighbour's stub covers.

The top cell places STD in an abutting 5 x 3 array, once in each of the
eight orientations, and inside a cell MID that draws poly of its own over
one contact (MID itself placed twice, once turned). Foreign poly changes
single images: a top box over one array member's contact, a top box
across another's, and a sibling cell OTHER over the hole of one turned
placement. So most images share their cell's context, some see a context
of their own, and every answer is held to KLayout 0.30.9's flat answer as
a point set (an exclusive or that is empty, and as many polygons), with
the contexts on and off, and the contexts are seen to be reused.

THE HOST IS THEIR SUBJECT (the C++ route computes on the host).
"""

import numpy as np
import pytest

import davinci
from davinci import _cpphier, _cpphier_cover, _kernel, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

GATE, CONT, EMPTY, ACT, FAR = (5, 0), (6, 0), (7, 0), (1, 0), (8, 0)


@pytest.fixture(autouse=True)
def _cpp_route(monkeypatch):
    """The C++ route on a CPU run, the router's size floor off, the contexts on.

    Yields
    ------
    None
        Nothing; the session's route, device and switches afterwards.
    """
    before = settings.device
    settings.device = "cpu"
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    # the placed-partner route at the block's scale, as at a chip's: its
    # partners are a few hundred images here, millions there
    monkeypatch.setattr(_cpphier_cover, "PLACED_PARTNER_MIN_IMAGES", 0)
    # the block's foreign poly sends whole rows of STD flat (a row with one
    # image of another kind leaves with all 26): at the block's scale that
    # passes the "most goes flat" share, at a chip's it does not
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    was = _cpphier.set_enabled(True)
    # the contacts are related to the merged poly (the partial boolean), not
    # to its placed images (the small-receiver route and any view's placed
    # partner: TestUnionFormKey turns them on)
    was_cover = _cpphier_cover.set_cover_enabled(True, small_receiver=False, placed_partial=False)
    was_contexts = _kernel._image_contexts(True)
    yield
    _kernel._image_contexts(was_contexts)
    _cpphier_cover.set_cover_enabled(was_cover, small_receiver=True, placed_partial=True)
    _cpphier.set_enabled(was)
    settings.device = before


def _boxes(layout, cell, layer, boxes):
    """Insert boxes on one layer of a cell."""
    import klayout.db as kdb

    for x0, y0, x1, y1 in boxes:  # loop-ok: fixture
        cell.shapes(layout.layer(*layer)).insert(kdb.Box(x0, y0, x1, y1))


#: STD's contacts: on the finger (two), off it, across its edge, sharing its
#: edge, in the hole, on the holed finger, inside the triangle, across its
#: sloped edge, on the cell's left side, far from any poly.
STD_CONTACTS = [(370, 500, 430, 560), (370, 1200, 430, 1260), (600, 500, 660, 560), (470, 900, 530, 960),
                (500, 1500, 560, 1560), (1070, 470, 1130, 530), (950, 150, 1010, 210), (1750, 1050, 1810, 1110),
                (1600, 1080, 1660, 1140), (20, 170, 80, 230), (1000, 1700, 1060, 1760)]


def _std(layout, seam=False):
    """Cell STD of the module docstring; ``seam``: a second gate box overlapping the finger, its edge across a contact."""
    import klayout.db as kdb

    std = layout.create_cell("STD")
    gate = std.shapes(layout.layer(*GATE))
    gate.insert(kdb.Box(300, 100, 500, 1900))
    if seam:
        # inside the finger: an edge inside the union, across the upper contact
        gate.insert(kdb.Box(300, 1180, 520, 1230))
        # an active strip across the whole cell (it abuts the neighbours' in
        # the array: an abutting read, whose booleans answer as covers) and a
        # contact on it between the gates
        _boxes(layout, std, ACT, [(0, 600, 2000, 800)])
        _boxes(layout, std, CONT, [(1400, 650, 1460, 710)])
    holed = kdb.Polygon(kdb.Box(900, 100, 1300, 900))
    holed.insert_hole(kdb.Box(1000, 300, 1200, 700))
    gate.insert(holed)
    gate.insert(kdb.Polygon([kdb.Point(1500, 1000), kdb.Point(1900, 1400), kdb.Point(1900, 1000)]))
    gate.insert(kdb.Box(1700, 100, 2100, 300))  # into the right neighbour, over its side contact
    _boxes(layout, std, CONT, STD_CONTACTS)
    return std


def _block(path, foreign=True, union=False):
    """Write the planted contact block of the module docstring.

    Parameters
    ----------
    path : str
        The GDS file to write.
    foreign : bool, optional
        Draw the foreign poly that changes single images (top boxes, OTHER).
    union : bool, optional
        Also draw STD's gate finger in two overlapping pieces (an edge inside
        the union, across a contact) and a top box ENCLOSING array member
        (4, 2) whole: related as placed images, that member's windows hold
        the same edges as its siblings' but lie one ring deeper.
    """
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    std = _std(layout, seam=union)
    top = layout.create_cell("TOP")
    top.insert(kdb.CellInstArray(std.cell_index(), kdb.Trans(0, 0),
                                 kdb.Vector(2000, 0), kdb.Vector(0, 2000), 5, 3))
    # the eight orientations, apart from one another
    for k, rot in enumerate([kdb.Trans.R0, kdb.Trans.R90, kdb.Trans.R180, kdb.Trans.R270,  # loop-ok: fixture
                             kdb.Trans.M0, kdb.Trans.M45, kdb.Trans.M90, kdb.Trans.M135]):
        top.insert(kdb.CellInstArray(std.cell_index(), kdb.Trans(rot, 4000 + 5000 * k, 12000)))
    mid = layout.create_cell("MID")
    mid.insert(kdb.CellInstArray(std.cell_index(), kdb.Trans(0, 0)))
    _boxes(layout, mid, GATE, [(580, 480, 700, 600)])  # over STD's contact off the finger
    top.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans(0, 20000)))
    top.insert(kdb.CellInstArray(mid.cell_index(), kdb.Trans(kdb.Trans.R180, 9000, 22000)))
    if foreign:
        # over the far contact of member (2, 1); across the off contact of member (3, 2)
        _boxes(layout, top, GATE, [(4950, 3650, 5100, 3800), (6630, 4400, 6800, 4700)])
        # OTHER over the hole of the R90 placement (its contact there at x 8470..8530, y 13070..13130)
        other = layout.create_cell("OTHER")
        _boxes(layout, other, GATE, [(0, 0, 200, 200)])
        top.insert(kdb.CellInstArray(other.cell_index(), kdb.Trans(8400, 13000)))
    if union:
        # member (4, 2) sits at (8000, 4000); its geometry spans 20..2100 x 100..1900
        _boxes(layout, top, GATE, [(7950, 3950, 10150, 5950)])
        # a box far from everything, on a layer of its own
        _boxes(layout, top, FAR, [(60000, 60000, 61000, 61000)])
    layout.write(path)


def _big_block(path):
    """Cell BIG places STD 400 times, each its own record (20 x 20, every orientation in turn), with foreign poly over two."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.dbu = 0.001
    std = _std(layout)
    big = layout.create_cell("BIG")
    turns = [kdb.Trans.R0, kdb.Trans.R90, kdb.Trans.R180, kdb.Trans.R270,
             kdb.Trans.M0, kdb.Trans.M45, kdb.Trans.M90, kdb.Trans.M135]
    for k in range(400):  # loop-ok: fixture
        big.insert(kdb.CellInstArray(std.cell_index(), kdb.Trans(turns[k % 8], 3000 * (k % 20), 3000 * (k // 20))))
    top = layout.create_cell("TOP")
    top.insert(kdb.CellInstArray(big.cell_index(), kdb.Trans(0, 0)))
    # over the far contact of the record at (0, 0) and across the off contact of the one at (3000, 0) (R90)
    _boxes(layout, top, GATE, [(950, 1650, 1100, 1800), (2400, 550, 2600, 700)])
    layout.write(path)


def _region_of_rings(x, y, sizes):
    """A KLayout region of a ring stream (holes keyholed), merged."""
    import klayout.db as kdb

    region, start = kdb.Region(), 0
    for n in sizes.tolist():  # loop-ok: fixture
        region.insert(kdb.Polygon([kdb.Point(int(px), int(py))
                                   for px, py in zip(x[start:start + n].tolist(), y[start:start + n].tolist())],
                                  True))
        start += n
    return region.merged()


def _klayout(path, run):
    """KLayout 0.30.9's flat answer, merged."""
    import klayout.db as kdb

    layout = kdb.Layout()
    layout.read(path)
    top = layout.top_cell()
    regions = {key: kdb.Region(top.begin_shapes_rec(layout.layer(*key)))
               for key in (GATE, CONT, EMPTY, ACT, FAR)}  # loop-ok: five layers
    return run(regions).merged()


def _same_as_klayout(layer, path, run):
    """Whether our answer is KLayout's point set, polygon for polygon."""
    ours = _region_of_rings(*cpproute.CppLayer.adopt(layer)._cpp_region().rings())
    theirs = _klayout(path, run)
    return (ours ^ theirs).is_empty() and ours.count() == theirs.count()


def _open(path):
    """The block's reads, keyed by layer."""
    layout = davinci.Layout(path)
    return layout, {key: layout.read_layer(*key) for key in (GATE, CONT, EMPTY, ACT)}  # loop-ok: four (FAR: its test)


CASES = {
    "cont & gate": (lambda r: r[CONT] & r[GATE], lambda k: k[CONT] & k[GATE]),
    "cont - gate": (lambda r: r[CONT] - r[GATE], lambda k: k[CONT] - k[GATE]),
    # the deck's form: the squares of a derived subset, against the poly
    "squares & gate": (lambda r: (r[CONT] - r[EMPTY]).squares() & r[GATE],
                       lambda k: (k[CONT] - k[EMPTY]).squares() & k[GATE]),
    # a derived partner (merged for the boolean)
    "cont & derived": (lambda r: r[CONT] & (r[GATE] - r[EMPTY]), lambda k: k[CONT] & (k[GATE] - k[EMPTY])),
}


def _partials():
    """How many partial booleans the hierarchical route answered so far."""
    hier = _cpphier.route_counts()["hier"]
    return hier.get("__and__", 0) + hier.get("__sub__", 0)


class TestOneAnswerPerContext:
    """Each boolean is KLayout's, keyed or not, and keys are reused."""

    def test_the_contacts_are_clean_rows(self, tmp_path):
        path = str(tmp_path / "cont.gds")
        _block(path)
        _layout, reads = _open(path)
        audit = _cpphier.audit_entry(reads[CONT])
        assert audit is not None and not audit.abutting

    @pytest.mark.parametrize("foreign", [True, False])
    @pytest.mark.parametrize("case", sorted(CASES))
    def test_the_boolean(self, tmp_path, case, foreign):
        path = str(tmp_path / "cont.gds")
        _block(path, foreign=foreign)
        _layout, reads = _open(path)
        before, counts = _partials(), _kernel._image_context_counts()
        ours, theirs = CASES[case]
        got = ours(reads)
        after = _kernel._image_context_counts()
        assert isinstance(got, _cpphier.HierCppLayer), type(got).__name__
        assert _partials() > before
        # 26 placements of STD, two of them under MID: most reuse a key
        assert after["keyed"] > counts["keyed"]
        assert after["reused"] > counts["reused"]
        assert _same_as_klayout(got, path, theirs)

    @pytest.mark.parametrize("case", sorted(CASES))
    def test_the_switch(self, tmp_path, case):
        path = str(tmp_path / "cont.gds")
        _block(path)
        _layout, reads = _open(path)
        _kernel._image_contexts(False)
        counts = _kernel._image_context_counts()
        ours, theirs = CASES[case]
        got = ours(reads)
        assert _kernel._image_context_counts() == counts
        assert _same_as_klayout(got, path, theirs)

    @pytest.mark.parametrize("placed", [False, True])
    @pytest.mark.parametrize("case", ["cont & gate", "cont - gate"])
    def test_a_cell_of_many_records(self, tmp_path, case, placed):
        """400 records in one cell, cut into ranges the workers classify (2 threads): KLayout's answer."""
        path = str(tmp_path / "big.gds")
        _big_block(path)
        _layout, reads = _open(path)
        _cpphier_cover.set_cover_enabled(True, placed_partial=placed)
        was = settings.threads
        settings.threads = 2
        try:
            got = CASES[case][0](reads)
        finally:
            settings.threads = was
        assert isinstance(got, _cpphier.HierCppLayer), type(got).__name__
        assert _same_as_klayout(got, path, CASES[case][1])

    def test_a_foreign_box_changes_only_its_image(self, tmp_path):
        """The member under the top box: its far contact is inside, the others' are not."""
        path = str(tmp_path / "cont.gds")
        _block(path)
        _layout, reads = _open(path)
        got = reads[CONT] & reads[GATE]
        ours = _region_of_rings(*cpproute.CppLayer.adopt(got)._cpp_region().rings())
        import klayout.db as kdb

        far = kdb.Region()
        for member in (kdb.Box(5000, 3700, 5060, 3760), kdb.Box(3000, 3700, 3060, 3760)):  # loop-ok: two
            far.insert(member)
        assert (ours & far).area() == 60 * 60


#: The booleans the small-receiver route relates to the gate's PLACED images (the union form).
PLACED_CASES = {name: CASES[name] for name in ("cont & gate", "cont - gate")}

#: Any view against a partner not merged yet: the cases above, and a cover
#: answer as the partner (the abutting active strip less the gate).
VIEW_CASES = dict(CASES, **{
    "cont & cover": (lambda r: r[CONT] & (r[ACT] - r[GATE]), lambda k: k[CONT] & (k[ACT] - k[GATE])),
    "cont - cover": (lambda r: r[CONT] - (r[ACT] - r[GATE]), lambda k: k[CONT] - (k[ACT] - k[GATE])),
})
#: Those whose partner is related as placed images: a read, or a cover answer.
PLACED_PARTNERS = {"cont & gate", "cont - gate", "squares & gate", "cont & cover", "cont - cover"}


class TestUnionFormKey:
    """Related to the partner's placed images (the union form), the key holds the winding level too."""

    @pytest.mark.parametrize("contexts", [True, False])
    @pytest.mark.parametrize("case", sorted(PLACED_CASES))
    def test_the_boolean_on_placed_images(self, tmp_path, monkeypatch, case, contexts):
        """The contacts related to the gate's placed images, never merged: KLayout's answer; the cover module's relate is unkeyed."""
        path = str(tmp_path / "cont.gds")
        _block(path, union=True)
        _layout, reads = _open(path)
        monkeypatch.setattr(_cpphier_cover, "SMALL_RECEIVER_SHARE", 0)
        _cpphier_cover.set_cover_enabled(True, small_receiver=True)
        _kernel._image_contexts(contexts)
        placed = _cpphier.route_counts()["hier"].get("small read related to placed images", 0)
        counts = _kernel._image_context_counts()
        ours, theirs = PLACED_CASES[case]
        got = ours(reads)
        after = _kernel._image_context_counts()
        assert _cpphier.route_counts()["hier"].get("small read related to placed images", 0) == placed + 1
        # the small-receiver route relates through the cover module, which
        # keys no union-form relate, whatever the switch says
        assert after == counts
        assert _same_as_klayout(got, path, theirs)

    def test_the_cover_route_takes_no_key_on_placed_images(self, tmp_path):
        """The cover module's relate of placed images is unkeyed (the switch on), its bits the keyed walk's, row for row."""
        path = str(tmp_path / "cont.gds")
        _block(path, union=True)
        _layout, reads = _open(path)
        rings = _cpphier_cover._stored_partner(reads[CONT], reads[GATE])[0]
        audit = _cpphier.audit_entry(reads[CONT]).impl
        table = _cpphier_cover._read_table(reads[CONT])
        before = _kernel._image_context_counts()
        raw = audit.relate_images(rings.x, rings.y, rings.sizes, wound=True, unmerged=True)
        keyed = _kernel._image_context_counts()
        assert keyed["reused"] > before["reused"]  # the direct relate is keyed: STD's contacts are many
        _relation, bits = _cpphier_cover._rows_related(reads[CONT]._layout, table, [rings], audit)
        assert _kernel._image_context_counts() == keyed
        # the cover module's bits from the keyed walk's: 1 every image inside,
        # 2 every image outside, 4 either, 0 no image
        expect = np.full(raw.shape[0], 4, dtype=np.uint8)
        expect[raw == 2] = 2
        expect[raw == 1] = 1
        expect[raw == 0] = 0
        assert (bits == expect).all()

    def test_the_level_tells_the_enclosed_member_apart(self, tmp_path):
        """Keyed and unkeyed relates of the placed images agree row for row; the enclosed member's own key differs.

        Member (4, 2)'s windows hold the same gate edges as its siblings'
        (the enclosing box's edges lie outside them), so without the
        level its contacts off the gate would reuse a sibling's
        "outside"; the enclosing box puts them inside, so those rows
        answer both sides.
        """
        path = str(tmp_path / "cont.gds")
        _block(path, union=True)
        _layout, reads = _open(path)
        rings = _cpphier_cover._stored_partner(reads[CONT], reads[GATE])[0]
        audit = _cpphier.audit_entry(reads[CONT])
        answers = {}
        for on in (True, False):  # loop-ok: the two settings
            _kernel._image_contexts(on)
            before = _kernel._image_context_counts()
            answers[on] = audit.impl.relate_images(rings.x, rings.y, rings.sizes, wound=True, unmerged=True)
            moved = _kernel._image_context_counts()
            assert (moved["reused"] > before["reused"]) == on
        assert (answers[True] == answers[False]).all()
        # the contact off the finger and the far one: outside in every
        # sibling, inside in the enclosed member
        both = (answers[True] & 3) == 3
        assert int(both.sum()) >= 2

    @pytest.mark.parametrize("contexts", [True, False])
    @pytest.mark.parametrize("case", sorted(VIEW_CASES))
    def test_any_view_against_placed_images(self, tmp_path, case, contexts):
        """A view's boolean against a read or a cover answer not merged yet: KLayout's answer, the partner unmerged."""
        path = str(tmp_path / "cont.gds")
        _block(path, union=True)
        _layout, reads = _open(path)
        _cpphier_cover.set_cover_enabled(True, placed_partial=True)
        _kernel._image_contexts(contexts)
        before = _cpphier.route_counts()["hier"].get("partial against placed images", 0)
        ours, theirs = VIEW_CASES[case]
        got = ours(reads)
        moved = _cpphier.route_counts()["hier"].get("partial against placed images", 0) - before
        if case in PLACED_PARTNERS:
            assert moved >= 1
            assert isinstance(got, _cpphier.HierCppLayer), type(got).__name__
        assert _same_as_klayout(got, path, theirs)

    def test_a_refused_placed_attempt_is_not_counted(self, tmp_path, monkeypatch):
        """Most images flat against the placed images: refused, the merged route answers, and no give-up is counted."""
        path = str(tmp_path / "cont.gds")
        _block(path, union=True)
        _layout, reads = _open(path)
        _cpphier_cover.set_cover_enabled(True, placed_partial=True)
        monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 0.0)
        # the audit the boolean's view reads: its product read's
        audit = _cpphier.audit_entry(object.__getattribute__(cpproute.CppLayer.adopt(reads[CONT]), "_source"))
        refused = _cpphier.route_counts()["refused"].get("partial boolean: most goes flat", 0)
        got = reads[CONT] & reads[GATE]
        # the placed attempt and the merged route were both refused; only the merged one counts
        assert _cpphier.route_counts()["refused"].get("partial boolean: most goes flat", 0) == refused + 2
        assert audit.flat_partials == 1
        assert _same_as_klayout(got, path, CASES["cont & gate"][1])

    @pytest.mark.parametrize("op", ["not", "and"])
    def test_every_row_outside(self, tmp_path, op):
        """A partner no contact meets (a box far off): ``-`` is the receiver's own rows, ``&`` none, as KLayout."""
        path = str(tmp_path / "cont.gds")
        _block(path, union=True)
        layout, reads = _open(path)
        _cpphier_cover.set_cover_enabled(True, placed_partial=True)
        before = _cpphier.route_counts()["hier"].get("partial against placed images", 0)
        far = layout.read_layer(*FAR)
        got = reads[CONT] - far if op == "not" else reads[CONT] & far
        assert _cpphier.route_counts()["hier"].get("partial against placed images", 0) == before + 1
        assert isinstance(got, _cpphier.HierCppLayer), type(got).__name__
        assert _same_as_klayout(got, path, (lambda k: k[CONT] - k[FAR]) if op == "not" else (lambda k: k[CONT] & k[FAR]))
