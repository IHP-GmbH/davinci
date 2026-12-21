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
"""A cover layer's emptiness, release and areas against the reference bodies (67173255).

Every body of this package is interface: ``is_empty`` asks one native test over the kept rows
(``p7_has_placed_area``) before the part's own, ``_invalidate`` and ``forget`` are the lifetime of
the Python layer object (slots, the kept-view mark, the route's release) and ``_handle_built``
reads a slot. ``_row_area2`` was one native call (``p7_signed_areas``) with no product caller:
removed as dead code; its 67173255 body is compared with that call. Each body is compared with
its 67173255 body, copied verbatim: covers with kept rows and none, with a flat part, without one
and with an empty one, the merged region built and not, a kept view and a released cover.
"""
import numpy as np
import pytest

from davinci import _cpphier as hier, _cpphier_cover as cover, _kernel
from davinci.cpproute import CppLayer
from test_cpphier_cover import ACTIV, NSDB, NWELL, PSD, _block, _cpp_route, _open, _tangled  # noqa: F401

pytestmark = pytest.mark.host


def base_is_empty(self):
    """``HierCoverLayer.is_empty`` at 67173255, verbatim (the slot test by the reference body)."""
    from davinci.placement import layout_tree

    if self._ctable is None or base_handle_built(self):
        return CppLayer.is_empty(self)
    table = self._ctable
    if _kernel.p7_has_placed_area(table, layout_tree(self._ccore).multiplicity()):
        return False
    return self._cpart is None or self._cpart.is_empty()


def base_invalidate(self):
    """``HierCoverLayer._invalidate`` at 67173255, verbatim."""
    for name in ("_ccore", "_ctable", "_cpart"):  # loop-ok: three slots
        object.__setattr__(self, name, None)
    CppLayer._invalidate(self)


def base_forget(self):
    """``HierCoverLayer.forget`` at 67173255, verbatim (the slot test by the reference body)."""
    from davinci.layer import _kept_view

    self._check()
    if _kept_view(self):
        hier.defer_forget(self)
        return None
    if not base_handle_built(self):
        self._invalidate()
        return True
    return CppLayer.forget(self)


def base_row_area2(table):
    """``_row_area2`` at 67173255, verbatim."""
    return _kernel.p7_signed_areas(table)


def base_handle_built(layer):
    """``_handle_built`` at 67173255, verbatim."""
    return hier._HANDLE_SLOT.__get__(layer, CppLayer) is not None


def states(path):
    """Covers in every state the bodies tell apart, from a fresh read of ``path``."""
    _layout, reads = _open(path)
    answer = reads[ACTIV] - reads[PSD]
    assert isinstance(answer, cover.HierCoverLayer)
    core, table = answer._ccore, answer._ctable
    none = cover._take(table, np.zeros(0, dtype=np.int64))
    built = reads[ACTIV] - reads[NSDB]
    assert isinstance(built, cover.HierCoverLayer)
    CppLayer.adopt(built)._cpp_region()
    out = {"answer": answer, "built": built,
           "no rows, part": cover.HierCoverLayer.over(answer, core, none, answer._cpart),
           "no rows, no part": cover.HierCoverLayer.over(answer, core, none, None),
           "no rows, empty part": cover.HierCoverLayer.over(answer, core, none, reads[NWELL] - reads[NWELL]),
           "rows, no part": cover.HierCoverLayer.over(answer, core, table, None)}
    within = cover.cover_boolean(reads[ACTIV], reads[NWELL], "and")
    if isinstance(within, cover.HierCoverLayer):
        out["activ & well"] = within
    return out


@pytest.mark.parametrize("fixture", ["block", "tangled", "empty well"])
def test_emptiness_and_areas_match_the_reference(tmp_path, fixture):
    path = str(tmp_path / "layout.gds")
    if fixture == "block":
        _block(path, inv_well=True)
    elif fixture == "tangled":
        _tangled(path)
    else:
        _block(path)  # no well: ``activ & well`` keeps no row and has no part
    found = states(path)
    assert fixture != "empty well" or "activ & well" in found
    for name, layer in found.items():  # loop-ok: the covers
        assert cover._handle_built(layer) == base_handle_built(layer), name
        assert layer.is_empty() == base_is_empty(layer), name
        got, want = _kernel.p7_signed_areas(layer._ctable), base_row_area2(layer._ctable)
        assert np.asarray(got).tolist() == np.asarray(want).tolist() and got.dtype == want.dtype, name
    assert not found["answer"].is_empty() and found["no rows, no part"].is_empty()
    assert not hasattr(cover, "_row_area2")


@pytest.mark.parametrize("state", ["answer", "built", "no rows, part", "no rows, no part", "kept view"])
def test_release_matches_the_reference(tmp_path, state):
    path = str(tmp_path / "tangled.gds")
    _tangled(path)
    outcomes = []
    for forget in (cover.HierCoverLayer.forget, base_forget):  # loop-ok: the pair
        layer = states(path)["answer" if state == "kept view" else state]
        if state == "kept view":
            object.__setattr__(layer, "_kept_as_view", True)  # another layer keeps it as its view
        answer = forget(layer)
        outcomes.append((answer, layer._ctable is None, layer._cpart is None, cover._handle_built(layer)))
    assert outcomes[0] == outcomes[1]
    if state == "kept view":
        assert outcomes[0][0] is None and not outcomes[0][1]
    elif state != "built":
        assert outcomes[0][:3] == (True, True, True)  # released as it is, its region never built


def test_invalidate_matches_the_reference(tmp_path):
    path = str(tmp_path / "tangled.gds")
    _tangled(path)
    outcomes = []
    for invalidate in (cover.HierCoverLayer._invalidate, base_invalidate):  # loop-ok: the pair
        found = states(path)
        for layer in found.values():  # loop-ok: the covers
            invalidate(layer)
        outcomes.append([(layer._ccore, layer._ctable, layer._cpart, cover._handle_built(layer))
                         for layer in found.values()])  # loop-ok: the covers
    assert outcomes[0] == outcomes[1]
    assert all(state[:3] == (None, None, None) for state in outcomes[0])  # loop-ok: the covers
