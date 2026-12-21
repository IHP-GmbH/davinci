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
"""A cover partner's regions and the small receiver's placed partner against the reference bodies (67173255).

``_partner_regions`` (the owner's ruling 15: the base order and the None fallback, native) reads
every leaf's merged region in the leaves' order -- the first that cannot be read answers None and
the leaves after it are not read -- then drops the empty regions in one native pass
(``p7_nonempty_regions``), where the base asked each region's ``is_empty`` in Python. A refusal
(None) and an empty partner (``[]``) stay apart. ``_usable_partner``, ``_small_beside_partner``,
``placed_partner_bits`` and ``_placed_images`` route on layer state around compiled calls and stay
interface. Each body is compared with its 67173255 body, copied verbatim: the regions of reads,
joins, chains, empty leaves and derived layers under ``not`` and ``and``, refusals at every leaf
position, the emptiness pass on regions, foreign items and order; the small pin block's bits and
placed images; and the public booleans with the reference bodies in place.
"""
import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_cover as cover, _kernel, cpproute
from davinci.cpproute import CppLayer
import test_cpphier_cover as big
import test_cpphier_small_cover as small
from test_cpphier_small_cover import _cpp_route  # noqa: F401 -- the route fixture, the placed partner at block scale

pytestmark = pytest.mark.host


def base_partner_regions(other, op):
    """``_partner_regions`` at 67173255, verbatim."""
    from davinci.cpproute import region_of

    leaves = cover._leaves(other) if op == "not" else [other]
    try:
        regions = [region_of(leaf) for leaf in leaves]  # loop-ok: join leaves
    except NotImplementedError:
        return None
    return [region for region in regions if not region.is_empty()]  # loop-ok: leaves


def base_usable_partner(layer, other):
    """``_usable_partner`` at 67173255, verbatim."""
    from davinci._cppops import _kind, _raw

    return _kind(other) == "polygon" and not _raw(other) \
        and object.__getattribute__(other, "_layout") is layer._layout


def base_small_beside_partner(layer, other):
    """``_small_beside_partner`` at 67173255, verbatim (its partner test by the reference body)."""
    from davinci._cppcmds import _flat_row_count
    from davinci._cppheld import lent_region
    from davinci.cpproute import _set_slot

    if not (cover._SMALL_RECEIVER[0] and cover._STORED_PARTNER[0]) or type(layer) is not CppLayer \
            or not hier._still_valid(layer) or not base_usable_partner(layer, other):
        return False
    source = object.__getattribute__(layer, "_source")
    audit = None if source is None else hier.audit_entry(source)
    if audit is None or audit.abutting:
        return False
    leaves = cover._leaves(other)
    reads = [cover._whole_read(leaf) for leaf in leaves]  # loop-ok: join leaves
    if not reads or any(read is None or read._layout is not layer._layout for read in reads):  # loop-ok: leaves
        return False
    if all(_set_slot(leaf, "_handle") is not None or lent_region(leaf, touch=False) is not None
           for leaf in leaves):  # loop-ok: leaves
        return False  # the partner's merge is held or lent: reading it costs nothing more
    counts = [_flat_row_count(read) for read in reads]  # loop-ok: join leaves
    if any(count is None for count in counts):  # loop-ok: leaves
        return False
    mine = _kernel.p7_row_count(audit.mult, audit.cells)
    return mine * cover.SMALL_RECEIVER_SHARE <= sum(counts)


def base_placed_partner_bits(layer, other):
    """``placed_partner_bits`` at 67173255, verbatim (its test by the reference body)."""
    if not base_small_beside_partner(layer, other):
        return None
    regions = cover._stored_partner(layer, other)
    source = object.__getattribute__(layer, "_source")
    table = cover._read_table(source) if regions else None
    if table is None or table["sizes"].size == 0:
        return None
    core = source._layout
    relation, bits = cover._rows_related(core, table, regions, hier.audit_entry(source).impl)
    del relation  # its grids go before the flat leg
    if bits is None:
        return None
    cut = _kernel.p7_bit_rows(bits, 4)
    partner = cover._partner_rows(other, core) if (cover._IN_CELL[0] and cut.size) else None
    if partner is not None:
        covered = cover._cut_in_cells(layer, table, cut, partner, "not").covered()
        bits = _kernel.p7_covered_bits(bits, covered)
        hier._ANSWERED["rows covered in their cells"] += len(covered)
    hier._ANSWERED["small read related to placed images"] += 1
    return bits


def base_placed_images(layer, other):
    """``_placed_images`` at 67173255, verbatim."""
    from davinci._cppheld import lent_region
    from davinci.cpproute import region_of

    if not isinstance(other, cover.HierCoverLayer):
        if all(lent_region(leaf, touch=False) is not None for leaf in cover._leaves(other)):  # loop-ok: leaves
            return None
        regions = cover._stored_partner(layer, other)
        return regions[0] if regions else None
    if other._ctable is None or not hier._still_valid(other) or other._ccore is not layer._layout \
            or hier._HANDLE_SLOT.__get__(other, CppLayer) is not None \
            or lent_region(other, touch=False) is not None:
        return None
    streams = []
    if other._ctable["sizes"].size:
        streams.append(cover._table_rings(other._ccore, other._ctable))
    if other._cpart is not None:
        held = region_of(other._cpart)
        if not held.is_empty():
            x, y, sizes = held.hull_and_hole_rings()
            streams.append((sizes, x, y))
    if not streams:
        return None
    hier._ANSWERED["cover partner placed"] += 1
    return cover._PlacedRings(*cover._joined_streams(streams), source=other)


REFERENCE = (("_partner_regions", base_partner_regions), ("_usable_partner", base_usable_partner),
             ("_small_beside_partner", base_small_beside_partner),
             ("placed_partner_bits", base_placed_partner_bits), ("_placed_images", base_placed_images))


def listed(column):
    array = np.asarray(column)
    return str(array.dtype), array.tolist()


def regions_of(found):
    """Regions (or None) as their rings, in order."""
    if found is None:
        return None
    return [tuple(listed(c) for c in r.rings()) for r in found]  # loop-ok: leaves, three columns


def box_region(x0, y0, x1, y1):
    x = np.array([x0, x0, x1, x1], dtype=np.int64)
    y = np.array([y0, y1, y1, y0], dtype=np.int64)
    return _kernel.Region.from_rings(0, x, y, np.array([4], dtype=np.int64))


class Foreign:
    """An item that answers its own emptiness, recording each question."""

    def __init__(self, empty, asked):
        self.empty, self.asked = empty, asked

    def is_empty(self):
        self.asked.append(id(self))
        return self.empty


def test_the_emptiness_pass_matches_the_base_filter():
    empty, first, second = _kernel.Region.empty(0), box_region(0, 0, 10, 10), box_region(20, 0, 30, 5)
    for regions in ([], [empty], [first], [empty, first, empty, second], [first, second], [empty, empty],
                    (second, empty, first)):  # loop-ok: the cases
        want = [region for region in regions if not region.is_empty()]  # loop-ok: the base filter
        got = _kernel.p7_nonempty_regions(regions)
        assert type(got) is list and [id(r) for r in got] == [id(r) for r in want]  # loop-ok: kept
    # a foreign item: every item answers through its own is_empty, in order, as before
    asked, want_asked = [], []
    items = [first, Foreign(False, asked), empty, Foreign(True, asked)]
    want_items = [first, Foreign(False, want_asked), empty, Foreign(True, want_asked)]
    got = _kernel.p7_nonempty_regions(items)
    want = [region for region in want_items if not region.is_empty()]  # loop-ok: the base filter
    assert [type(r).__name__ for r in got] == [type(r).__name__ for r in want] and len(asked) == len(want_asked)
    with pytest.raises(AttributeError):
        _kernel.p7_nonempty_regions([first, object()])
    with pytest.raises(AttributeError):
        base = [first, object()]
        [region for region in base if not region.is_empty()]  # loop-ok: the base filter


def partners(reads):
    """The partners of a cover boolean: reads, joins, a chain, an empty leaf, derived layers."""
    hollow = reads[big.NWELL] - reads[big.NWELL]
    return {"read": reads[big.PSD], "join": reads[big.PSD].join(reads[big.NSDB]),
            "chain": reads[big.PSD].join(reads[big.NSDB]).join(reads[big.NWELL]),
            "empty leaf": reads[big.PSD].join(hollow), "empty": hollow,
            "derived": reads[big.PSD].sized(0.01)}


@pytest.mark.parametrize("fixture", ["block", "tangled"])
@pytest.mark.parametrize("op", ["not", "and"])
def test_the_partner_regions_match_the_reference(tmp_path, monkeypatch, fixture, op):
    path = str(tmp_path / "layout.gds")
    (big._block(path, inv_well=True) if fixture == "block" else big._tangled(path))
    _layout, reads = big._open(path)
    native, calls = _kernel.p7_nonempty_regions, []
    monkeypatch.setattr(_kernel, "p7_nonempty_regions", lambda regions: calls.append(1) or native(regions))
    for name, other in partners(reads).items():  # loop-ok: the partners
        before = len(calls)
        got, want = cover._partner_regions(other, op), base_partner_regions(other, op)
        assert regions_of(got) == regions_of(want), name
        assert len(calls) == before + 1, name


@pytest.mark.parametrize("refused", [0, 1, 2])
@pytest.mark.parametrize("error", [NotImplementedError, ValueError])
def test_a_refused_leaf_fails_as_the_reference(tmp_path, monkeypatch, refused, error):
    path = str(tmp_path / "tangled.gds")
    big._tangled(path)
    _layout, reads = big._open(path)
    other = reads[big.PSD].join(reads[big.NSDB]).join(reads[big.NWELL])
    leaves = [id(leaf) for leaf in cover._leaves(other)]  # loop-ok: join leaves
    at = min(refused, len(leaves) - 1)
    real = cpproute.region_of

    def run(body):
        asked = []

        def region_of(leaf):
            asked.append(leaves.index(id(leaf)))
            if len(asked) - 1 == at:
                raise error("refused")
            return real(leaf)

        with monkeypatch.context() as patch:
            patch.setattr(cpproute, "region_of", region_of)
            try:
                answer = regions_of(body(other, "not"))
            except ValueError as failure:
                answer = ("raised", type(failure).__name__, str(failure))
        return answer, asked

    want = run(base_partner_regions)
    assert run(cover._partner_regions) == want
    assert want[1] == list(range(at + 1))
    assert (want[0] is None) == (error is NotImplementedError)


@pytest.mark.parametrize("foreign", [True, False])
def test_the_small_receiver_matches_the_reference(tmp_path, foreign):
    path = str(tmp_path / "pins.gds")
    small._block(path, foreign=foreign)
    _layout, reads = small._open(path)
    pin, metal, empty = reads[small.PIN], reads[small.METAL], reads[small.EMPTY]
    for other in (metal, empty, metal.join(empty), pin, metal.sized(0.01)):  # loop-ok: the partners
        assert cover._usable_partner(pin, other) == base_usable_partner(pin, other)
        assert cover._small_beside_partner(pin, other) == base_small_beside_partner(pin, other)
        got, want = cover.placed_partner_bits(pin, other), base_placed_partner_bits(pin, other)
        assert (got is None) == (want is None) and (want is None or listed(got) == listed(want))
        got, want = cover._placed_images(pin, other), base_placed_images(pin, other)
        assert (got is None) == (want is None)
        if want is not None:
            assert [listed(getattr(got, k)) for k in ("sizes", "x", "y")] == \
                [listed(getattr(want, k)) for k in ("sizes", "x", "y")]  # loop-ok: three columns


@pytest.mark.parametrize("held", [False, True])
def test_a_cover_partner_places_as_the_reference(tmp_path, held):
    path = str(tmp_path / "tangled.gds")
    big._tangled(path)
    _layout, reads = big._open(path)
    partner = reads[big.ACTIV] - reads[big.PSD]
    assert isinstance(partner, cover.HierCoverLayer)
    if held:
        CppLayer.adopt(partner)._cpp_region()  # its merged region built: nothing to place
    for layer in (reads[big.NWELL], reads[big.NSDB]):  # loop-ok: two receivers
        got, want = cover._placed_images(layer, partner), base_placed_images(layer, partner)
        assert (got is None) == (want is None) and (want is None) == held
        if want is not None:
            assert [listed(getattr(got, k)) for k in ("sizes", "x", "y")] == \
                [listed(getattr(want, k)) for k in ("sizes", "x", "y")]  # loop-ok: three columns
            assert got._source is partner and want._source is partner


def answer_of(layer):
    return type(layer).__name__, regions_of([CppLayer.adopt(layer)._cpp_region()])


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("case", sorted(big.CASES))
def test_the_cover_booleans_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, case, stored):
    path = str(tmp_path / "tangled.gds")
    big._tangled(path)
    ours, _theirs = big.CASES[case]

    def run():
        cover.set_cover_enabled(True, stored_partner=stored)
        try:
            _layout, reads = big._open(path)
            return answer_of(ours(reads))
        finally:
            cover.set_cover_enabled(True, stored_partner=True)

    with monkeypatch.context() as patch:
        for name, body in REFERENCE:  # loop-ok: the reference bodies
            patch.setattr(cover, name, body)
        want = run()
    native, calls = _kernel.p7_nonempty_regions, []
    monkeypatch.setattr(_kernel, "p7_nonempty_regions", lambda regions: calls.append(1) or native(regions))
    assert run() == want
    if not stored and want[0] == "HierCoverLayer":
        assert calls, "the native emptiness pass did not run"


@pytest.mark.parametrize("foreign", [True, False])
@pytest.mark.parametrize("case", sorted(small.CASES))
def test_the_pin_booleans_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, case, foreign):
    path = str(tmp_path / "pins.gds")
    small._block(path, foreign=foreign)
    ours, _theirs = small.CASES[case]

    def run():
        _layout, reads = small._open(path)
        before = small._taken()
        answer = answer_of(ours(reads))
        return answer, small._taken() - before

    with monkeypatch.context() as patch:
        for name, body in REFERENCE:  # loop-ok: the reference bodies
            patch.setattr(cover, name, body)
        want = run()
    assert run() == want
    assert want[1] == 1
