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
"""A hierarchical join's routing, operand holds and rows against the reference bodies (67173255).

``hier_join`` picks the operand kept stored, ``_joined_parts`` unites two flat parts in one native
boolean and ``_hier_join_rows`` concatenates the operands' streams natively: each stays interface,
one compiled call per operand. The operand holds (``_hold_operands``, ``defer_forget``,
``_release_operand``) are the lifetimes of Python objects (weak references, finalizers, the kept
view mark), pinned by test_cpphier_join; the join chain's leaves are native links
(test_py2cpp_full_py044). Each body is compared with its 67173255 body, copied verbatim, on
chains of one to three operands, related at once or deferred, and through the public join's
answers.
"""
import numpy as np
import pytest

from davinci import _cpphier
from davinci.cpproute import CppLayer
from test_cpphier_join import _cpp_route, _open, _planted_with_partners  # noqa: F401 -- the route fixture

pytestmark = pytest.mark.host


def base_hier_join_rows(self):
    """``HierCppLayer._hier_join_rows`` at 67173255, verbatim."""
    from davinci import _kernel
    from davinci.cpproute import _key

    from davinci._cpphier_cover import _joined_streams

    streams = [CppLayer.adopt(op)._cpp_stream() for op in self._hjoin]  # loop-ok: operands
    sizes, x, y = _joined_streams([(s, x, y) for x, y, s in streams])  # loop-ok: operands
    stream = (x, y, sizes)
    return _kernel.Region.from_rings(_key(self), *stream, merge=False)


def base_joined_parts(first, second):
    """``_joined_parts`` at 67173255, verbatim."""
    from davinci.cpproute import region_of

    return CppLayer.born("polygon", first, region_of(first).boolean(region_of(second), "or"))


def base_hier_join(layer, other):
    """``hier_join`` at 67173255, verbatim."""
    if not (_cpphier._ENABLED[0] and _cpphier._PARTIAL[0]) or isinstance(layer, _cpphier.HierCppLayer):
        return None
    operands = (layer, other)
    other = CppLayer.adopt(other)
    mine, theirs = _cpphier._audit_for_view(layer), _cpphier._audit_for_view(other)
    if mine is None and theirs is None:
        return None
    order = [(layer, other, mine), (other, layer, theirs)]
    if theirs is not None and (mine is None or theirs.images() > mine.images()):
        order.reverse()
    for stored, flat, audit in order:  # loop-ok: two operands
        if audit is None:
            continue
        view = _cpphier.hier_view(stored)
        if view is not None:
            return view._hier_absorb(flat, operands)
    return None


def listed(value):
    array = np.asarray(value.export() if hasattr(value, "export") else value)
    return str(array.dtype), array.tolist()


def rings(region):
    return tuple(listed(c) for c in region.rings())  # loop-ok: three columns


def chain(path, length):
    """A join of the via with ``length`` more layers, and its operands."""
    via, other, third = _open(path)
    grown = other.sized(0.01)
    answer = via.join(other)
    for operand in (third, grown)[:length - 1]:  # loop-ok: fixture
        answer = answer.join(operand)
    return answer


@pytest.mark.parametrize("length", [1, 2, 3])
def test_the_join_rows_match_the_reference(tmp_path, length):
    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)
    answer = chain(path, length)
    assert isinstance(answer, _cpphier.HierCppLayer) and answer._hjoin is not None
    assert len(answer._hjoin) == length + 1
    assert rings(answer._hier_join_rows()) == rings(base_hier_join_rows(answer))


@pytest.mark.parametrize("length", [1, 2, 3])
@pytest.mark.parametrize("deferred", [True, False])
def test_the_public_join_answers_as_with_the_reference_bodies(tmp_path, monkeypatch, length, deferred):
    from davinci import _cpphier_join

    path = str(tmp_path / "join.gds")
    _planted_with_partners(path)

    def run():
        was = _cpphier_join.set_join_relate_deferred(deferred)
        try:
            answer = chain(path, length)
            return answer.size, rings(CppLayer.adopt(answer)._cpp_region()), type(answer).__name__
        finally:
            _cpphier_join.set_join_relate_deferred(was)

    with monkeypatch.context() as patch:
        patch.setattr(_cpphier.HierCppLayer, "_hier_join_rows", base_hier_join_rows)
        patch.setattr(_cpphier, "_joined_parts", base_joined_parts)
        patch.setattr(_cpphier, "hier_join", base_hier_join)
        want = run()
    assert run() == want
