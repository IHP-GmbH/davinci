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
"""A view's placed partner and the cover's admission against the reference bodies (67173255).

Every body of this package routes on layer state around compiled calls and stays interface:
``placed_partner_relate`` relates a view's kept rows to the partner's placed images in one native
call, ``near_flat_leg`` takes one native boolean against the images near the flat part,
``_all_outside_answer`` asks one native test and builds the view's answer, ``placed_partner_answer``
chooses among them and ``cover_takes`` reads the operands' audits. Each body is compared with its
67173255 body, copied verbatim, on the pin block (a small isolated read beside a large one, with
and without the foreign top metal) and the tangled block: the relate's bits and rings, the flat
part's boolean, the all-outside answers under both booleans, the admission of reads, covers,
derived and edge layers with the switches on and off; and the public booleans answer the same
with the reference bodies in place.
"""
import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_cover as cover, _kernel
from davinci.cpproute import CppLayer
import test_cpphier_cover as big
import test_cpphier_small_cover as small
from test_cpphier_small_cover import _cpp_route  # noqa: F401 -- the route fixture, the placed partner at block scale

pytestmark = pytest.mark.host


def base_placed_partner_relate(view, other):
    """``placed_partner_relate`` at 67173255, verbatim."""
    if not (cover._PLACED_PARTIAL[0] and cover._STORED_PARTNER[0] and hier._PARTIAL[0]) \
            or not cover._usable_partner(view, other):
        return None
    images = cover._placed_image_count(other)
    if images is not None and images < cover.PLACED_PARTNER_MIN_IMAGES:
        hier._refuse(view, 'placed partner: few images, merged')
        return None
    rings = cover._placed_images(view, other)
    if rings is None:
        return None
    audit = view._haudit
    keep = audit.native.mask(view._hier_rows())
    try:
        bits = audit.impl.relate_images(rings.x, rings.y, rings.sizes, keep, threads=cover._threads(),
                                        wound=True, unmerged=True)
    except ValueError:
        hier._refuse(view, 'placed partner: not related')
        return None
    return bits, rings


def base_near_flat_leg(like, part, rings, op):
    """``near_flat_leg`` at 67173255, verbatim."""
    from davinci._cppcmds import _boolean_of
    from davinci.cpproute import region_of

    mine = region_of(part)
    pieces, merged = _boolean_of(mine, rings.near(like, mine), op)
    return CppLayer.born("polygon", like, pieces, merged)


def base_all_outside_answer(view, op, bits):
    """``_all_outside_answer`` at 67173255, verbatim."""
    if view._hpart is not None or not _kernel.p7_all_outside(bits, view._hier_rows()):
        return None
    view._haudit.flat_partials = 0
    hier._ANSWERED["__and__" if op == "and" else "__sub__"] += 1
    if op == "not":
        return hier.HierCppLayer.over(view, view._hbase, view._hrows, view._haudit, whole=view._hwhole)
    return view._hier_subset(_kernel.p7_constant(0, 0), None)


def base_placed_partner_answer(layer, view, other, op):
    """``placed_partner_answer`` at 67173255, verbatim (its parts by the reference bodies)."""
    bits, rings = cover.placed_partner_bits(layer, other), None
    if bits is None:
        got = base_placed_partner_relate(view, other)
        if got is None:
            return None
        bits, rings = got
    answer = base_all_outside_answer(view, op, bits)
    if answer is None:
        answer = view._hier_partial(other, op, None, bits=bits, near=rings)
    if answer is not None and rings is not None:
        hier._ANSWERED["partial against placed images"] += 1
    return answer


def base_cover_takes(layer, other):
    """``cover_takes`` at 67173255, verbatim."""
    if not (hier._ENABLED[0] and cover._COVER[0]) or not cover._usable_partner(layer, other):
        return False
    if isinstance(layer, cover.HierCoverLayer):
        return layer._ctable is not None
    if type(layer) is not CppLayer or not hier._still_valid(layer):
        return False
    source = object.__getattribute__(layer, "_source")
    if source is None:
        return False
    audit = hier.audit_entry(source)
    return audit is not None and bool(audit.abutting)


REFERENCE = (("placed_partner_relate", base_placed_partner_relate), ("near_flat_leg", base_near_flat_leg),
             ("_all_outside_answer", base_all_outside_answer), ("placed_partner_answer", base_placed_partner_answer),
             ("cover_takes", base_cover_takes))


def listed(column):
    array = np.asarray(column)
    return str(array.dtype), array.tolist()


def merged(layer):
    """A layer's answer: its type and its merged rings."""
    if layer is None:
        return None
    return type(layer).__name__, [listed(c) for c in CppLayer.adopt(layer)._cpp_region().rings()]  # loop-ok: three


def relate_of(found):
    if found is None:
        return None
    bits, rings = found
    return listed(bits), [listed(getattr(rings, k)) for k in ("sizes", "x", "y")]  # loop-ok: three columns


@pytest.mark.parametrize("foreign", [True, False])
def test_the_view_relates_as_the_reference(tmp_path, foreign):
    path = str(tmp_path / "pins.gds")
    small._block(path, foreign=foreign)
    _layout, reads = small._open(path)
    pin, metal, empty = reads[small.PIN], reads[small.METAL], reads[small.EMPTY]
    view = hier.hier_view(pin)
    assert isinstance(view, hier.HierCppLayer)
    for other in (metal, metal.join(empty), empty, metal.sized(0.01)):  # loop-ok: the partners
        got, want = cover.placed_partner_relate(view, other), base_placed_partner_relate(view, other)
        assert relate_of(got) == relate_of(want)
        if want is not None:
            for op in ("and", "not"):  # loop-ok: both booleans
                part = metal.sized(0.02)
                assert merged(cover.near_flat_leg(pin, part, got[1], op)) == \
                    merged(base_near_flat_leg(pin, part, want[1], op))


@pytest.mark.parametrize("op", ["and", "not"])
@pytest.mark.parametrize("outside", [True, False])
def test_the_all_outside_answer_matches_the_reference(tmp_path, op, outside):
    path = str(tmp_path / "pins.gds")
    small._block(path)
    answers, parts = [], []
    for body in (cover._all_outside_answer, base_all_outside_answer):  # loop-ok: the pair
        _layout, reads = small._open(path)
        view = hier.hier_view(reads[small.PIN])
        rows = view._haudit.impl.row_boxes().shape[0]
        bits = _kernel.p7_byte_column(rows, 2 if outside else 4)
        parts.append(view._hpart is not None)
        answers.append(merged(body(view, op, bits)))
    assert answers[0] == answers[1] and parts[0] == parts[1]
    assert (answers[0] is None) == (not outside or parts[0])


@pytest.mark.parametrize("fixture", ["pins", "block", "tangled"])
def test_the_admission_matches_the_reference(tmp_path, fixture):
    path = str(tmp_path / "layout.gds")
    if fixture == "pins":
        small._block(path)
        _layout, reads = small._open(path)
        layers = [reads[small.PIN], reads[small.METAL], reads[small.EMPTY]]
    else:
        (big._block(path, inv_well=True) if fixture == "block" else big._tangled(path))
        _layout, reads = big._open(path)
        layers = [reads[big.ACTIV], reads[big.PSD], reads[big.ACTIV] - reads[big.PSD]]
    layers += [layers[1].sized(0.01), layers[0].to_edges()]
    for switch in (True, False):  # loop-ok: the cover switch
        was = cover.set_cover_enabled(switch)
        try:
            for layer in layers:  # loop-ok: receivers
                for other in layers:  # loop-ok: partners
                    assert cover.cover_takes(layer, other) == base_cover_takes(layer, other)
        finally:
            cover.set_cover_enabled(was)


@pytest.mark.parametrize("foreign", [True, False])
@pytest.mark.parametrize("case", sorted(small.CASES))
def test_the_pin_booleans_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, case, foreign):
    path = str(tmp_path / "pins.gds")
    small._block(path, foreign=foreign)
    ours, _theirs = small.CASES[case]

    def run():
        _layout, reads = small._open(path)
        return merged(ours(reads))

    with monkeypatch.context() as patch:
        for name, body in REFERENCE:  # loop-ok: the reference bodies
            patch.setattr(cover, name, body)
        want = run()
    assert run() == want


@pytest.mark.parametrize("small_receiver", [True, False])
@pytest.mark.parametrize("case", sorted(big.CASES))
def test_the_cover_booleans_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, case, small_receiver):
    path = str(tmp_path / "tangled.gds")
    big._tangled(path)
    ours, _theirs = big.CASES[case]

    def run():
        cover.set_cover_enabled(True, small_receiver=small_receiver)
        try:
            _layout, reads = big._open(path)
            return merged(ours(reads))
        finally:
            cover.set_cover_enabled(True, small_receiver=True)

    with monkeypatch.context() as patch:
        for name, body in REFERENCE:  # loop-ok: the reference bodies
            patch.setattr(cover, name, body)
        want = run()
    assert run() == want
