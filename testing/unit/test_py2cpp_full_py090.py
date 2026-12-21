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
"""The hierarchical space / enclosed pass and the check's special forms against the reference bodies (67173255).

``HierCppLayer._hier_intruder_rows`` hands ``enclosed``'s pass the enclosing layer's rows: a
derived layer's exported rings came with int64 sizes that the base copied again with a NumPy
``astype``; they are handed on as they are (``port_netstack_int64``: the column itself, no copy).
``_hier_pairs``, ``space``, ``enclosed``, ``separation`` and ``special_check`` route between
compiled calls and the interface's argument checks and stay interface. Each body is compared
with its 67173255 body, copied verbatim: the intruder rows of a deep read, a derived layer, an
edge layer, another layout's layer and a derived layer past the budget; the pass's pairs for
``space`` and ``enclosed`` (read and derived partners, with and without a crossing, the kissing
holes) and the tiled ``separation``; and every refusal and the foreign form of ``special_check``.
"""
import numpy as np
import pytest

import davinci
from davinci import _cpphier, _kernel, _port_p4_cmds as p4
from davinci.cpproute import CppLayer
from test_cpphier_distance import (ENCLOSURE, METAL, SPACE, VIA, _cpp_route, _ours, _planted,  # noqa: F401
                                   _run)

pytestmark = pytest.mark.host


def base_hier_pairs(self, name, other, args, kwargs):
    """``HierCppLayer._hier_pairs`` at 67173255, verbatim."""
    from davinci._cppchecks import _pair_layer, plan_distance_check
    from davinci.cpproute import _answer_width, count_route

    plan = plan_distance_check(self, name, args, kwargs)
    if plan is None or plan.net_match != "any" or plan.metric == "square" \
            or (name == "enclosed" and (plan.whole_edges or plan.min_projection
                                        or plan.max_projection >= 0)):
        _cpphier._refuse(self, f'{name}: options')
        return None
    # AN ENCLOSED PAIR IS ONE SUBJECT POLYGON'S AND THE OTHER LAYER'S:
    # the flat part answers itself on the flat route, beside the pass
    subject = self._hier_subject_rows(plan.d + 1, with_part=name == "space")
    if subject is None:
        return None
    hier, rows = subject
    intruder = base_hier_intruder_rows(self, other, hier) if name == "enclosed" else \
        {"x": rows["x"][:0], "y": rows["y"][:0], "sizes": _kernel.p7_constant(0, 0),
         "cell": _kernel.p7_constant(0, 0)}
    if intruder is None:
        return None
    answer = _cpphier._run_pass(name, hier, rows, intruder, plan)
    if answer is None:
        return None
    first, second = answer
    if name == "enclosed" and self._hpart is not None:
        first, second = _cpphier._with_pairs(first, second,
                                             self._hpart.enclosed(other, *args, **kwargs))
    columns = _kernel.p7_pair_result(first, second, _answer_width(self._layout, first, second) == np.int64)
    _cpphier._ANSWERED[name] += 1
    count_route(name)
    return _pair_layer(self, columns, plan.symmetric)


def base_hier_intruder_rows(self, other, hier):
    """``HierCppLayer._hier_intruder_rows`` at 67173255, verbatim."""
    from davinci import _cpphier_tables
    from davinci._cppops import _kind, _raw
    from davinci.cpproute import region_of

    top = int(hier["tops"][0])
    source = object.__getattribute__(other, "_source") if type(other) is CppLayer else None
    if source is not None and _cpphier._deep_polygon_read(source) \
            and source._layout is self._hbase._layout:
        rows = _cpphier_tables.driver_rows(source, "deep", _cpphier_tables.variant_codes(source._layout), top)
        if rows is not None:
            return rows
    if _kind(other) != "polygon" or _raw(other) \
            or object.__getattribute__(other, "_layout") is not self._hbase._layout:
        _cpphier._refuse(self, 'enclosed: other not taken')
        return None
    try:
        region = region_of(other)
    except NotImplementedError:
        _cpphier._refuse(self, 'enclosed: other not taken')
        return None
    # the counts first, so a region refused for its size is never exported
    # (its ring stream holds every ring vertex and more)
    exported = None
    if region.count() <= _cpphier.OTHER_BUDGET and region.vertex_count() <= _cpphier.OTHER_VERTICES:
        exported = region.vertex_keyhole_rings(_cpphier.KEYHOLE_WORK)  # no landing rounded (as the subject's part)
    if exported is None or exported[0].shape[0] > _cpphier.OTHER_VERTICES:
        # FOREIGN TO EVERY PLACEMENT, it is clipped and keyed in every
        # context: on SRAMBlocksTest_filled Cnt.c's 23,057 activ polygons
        # took 13.4 s there against 1.8 s on the flat route
        _cpphier._refuse(self, 'enclosed: derived other too large')
        return None
    x, y, sizes = exported
    return {"x": x, "y": y, "sizes": sizes.astype(np.int64),
            "cell": _kernel.p7_constant(sizes.shape[0], top)}


def base_space(self, *args, **kwargs):
    """``HierCppLayer.space`` at 67173255, verbatim (its pass by the reference body)."""
    if self._hier_usable() and _cpphier._DISTANCE[0]:
        got = base_hier_pairs(self, "space", None, args, kwargs)
        if got is not None:
            return got
    return CppLayer.space(self, *args, **kwargs)


def base_enclosed(self, other, *args, **kwargs):
    """``HierCppLayer.enclosed`` at 67173255, verbatim (its pass by the reference body)."""
    got = self._cpp_empty_partner("enclosed", other, args, kwargs)
    if got is not None:
        return got
    if self._hier_usable() and _cpphier._DISTANCE[0]:
        got = base_hier_pairs(self, "enclosed", other, args, kwargs)
        if got is None and _cpphier._PARTIAL[0]:
            got = self._hier_tiled("enclosed", other, args, kwargs)
        if got is not None:
            return got
    return CppLayer.enclosed(self, other, *args, **kwargs)


def base_separation(self, other, *args, **kwargs):
    """``HierCppLayer.separation`` at 67173255, verbatim."""
    got = self._cpp_empty_partner("separation", other, args, kwargs)
    if got is not None:
        return got
    if self._hier_usable() and _cpphier._DISTANCE[0] and _cpphier._PARTIAL[0]:
        got = self._hier_tiled("separation", other, args, kwargs)
        if got is not None:
            return got
    return CppLayer.separation(self, other, *args, **kwargs)


def base_special_check(layer, where, other, args, kwargs):
    """``special_check`` at 67173255, verbatim."""
    from davinci.checks import Flag

    if "filtering_option" in kwargs:
        return p4.filtered_check(layer, where, other, args, kwargs)
    if isinstance(other, Flag) and other.name == "foreign":
        if where not in ("separation", "sep"):
            raise TypeError(
                f"{where} against davinci.foreign is not "
                f"implemented: only separation's scanner has the "
                f"foreign scheme (it is the isolated scanner); the "
                f"{where} relation has no per-shape self-exclusion "
                f"path yet, and running it against the merged layer "
                f"would count each shape against itself")
        return layer._cpp_distance("isolated", None, args, kwargs)
    p4._validate_check(layer, where, other, args, kwargs)
    return None


REFERENCE = (("_hier_pairs", base_hier_pairs), ("_hier_intruder_rows", base_hier_intruder_rows),
             ("space", base_space), ("enclosed", base_enclosed), ("separation", base_separation))


def listed(column):
    array = np.asarray(column)
    return str(array.dtype), array.tolist()


def rows_of(found):
    return None if found is None else {key: listed(value) for key, value in found.items()}  # loop-ok: columns


def outcome(call, *args, **kwargs):
    """A call's answer, or its error's class and text."""
    try:
        got = call(*args, **kwargs)
    except Exception as failure:  # the refusals compared, class and text
        return "raised", type(failure).__name__, str(failure)
    if got is None:
        return None
    return type(got).__name__, _ours(got, False) if got.lay_type.startswith("edge_pair") else got.size


@pytest.mark.parametrize("crossing", [False, True])
def test_the_intruder_rows_match_the_reference(tmp_path, monkeypatch, crossing):
    path = str(tmp_path / "vias.gds")
    _planted(path, crossing=crossing, kissing=True)
    layout = davinci.Layout(path)
    via, metal, empty = layout.read_layer(*VIA), layout.read_layer(*METAL), layout.read_layer(3, 0)
    view = _cpphier.hier_view(via)
    assert isinstance(view, _cpphier.HierCppLayer)
    hier, _rows = view._hier_subject_rows(ENCLOSURE + 1, with_part=False)
    other_layout = davinci.Layout(path)
    partners = {"read": metal, "derived": metal.join(empty), "sized": metal.sized(0.01),
                "edges": metal.to_edges(), "another layout": other_layout.read_layer(*METAL)}
    native, calls = _kernel.port_netstack_int64, []
    monkeypatch.setattr(_kernel, "port_netstack_int64", lambda values, **kw: calls.append(1) or native(values, **kw))
    for name, other in partners.items():  # loop-ok: the partners
        got, want = view._hier_intruder_rows(other, hier), base_hier_intruder_rows(view, other, hier)
        assert rows_of(got) == rows_of(want), name
    assert calls, "the derived partner's sizes went through the native column"
    monkeypatch.setattr(_cpphier, "OTHER_BUDGET", 1)
    derived = metal.join(empty)
    assert view._hier_intruder_rows(derived, hier) is None and base_hier_intruder_rows(view, derived, hier) is None


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("crossing", [False, True])
@pytest.mark.parametrize("check", ["space", "enclosed", "separation"])
def test_the_checks_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, check, crossing, derived):
    path = str(tmp_path / "vias.gds")
    _planted(path, crossing=crossing, kissing=True)

    def run():
        before = dict(_cpphier.route_counts()["hier"])
        if check == "separation":
            layout = davinci.Layout(path)
            via = layout.read_layer(*VIA) - layout.read_layer(39, 0)
            metal = layout.read_layer(*METAL)
            if derived:
                metal = metal.join(layout.read_layer(3, 0))
            got = via.separation(metal, SPACE / 1000, metric=davinci.euclidean)
        else:
            got = _run(path, check, derived=derived)
        after = _cpphier.route_counts()["hier"]
        moved = sorted(k for k in after if after[k] != before.get(k, 0))  # loop-ok: the counters
        return _ours(got, check == "space"), moved

    with monkeypatch.context() as patch:
        for name, body in REFERENCE:  # loop-ok: the reference bodies
            patch.setattr(_cpphier.HierCppLayer, name, body)
        want = run()
    assert run() == want


SPECIAL = {
    "ordinary": ("space", None, (0.2,), {}),
    "negative": ("space", None, (-0.2,), {}),
    "past the bound": ("space", None, (2.0e6,), {}),
    "foreign space": ("space", davinci.foreign, (0.2,), {}),
    "foreign separation": ("separation", davinci.foreign, (0.2,), {}),
    "foreign sep": ("sep", davinci.foreign, (0.2,), {}),
    "not a layer": ("separation", 5, (0.2,), {}),
    "filtering": ("space", None, (0.2,), {"filtering_option": "<"}),
    "filtering, two bounds": ("space", None, (0.2,), {"filtering_option": "=="}),
    "filtering, refused": ("space", None, (0.2,), {"filtering_option": "~"}),
    "two layers": ("separation", "metal", (0.2,), {}),
    "edges vs polygons": ("separation", "edges", (0.2,), {}),
}


@pytest.mark.parametrize("case", sorted(SPECIAL))
def test_special_check_matches_the_reference(tmp_path, case):
    path = str(tmp_path / "vias.gds")
    _planted(path)
    results = []
    for body in (p4.special_check, base_special_check):  # loop-ok: the pair
        layout = davinci.Layout(path)
        via, metal = layout.read_layer(*VIA), layout.read_layer(*METAL)
        where, other, args, kwargs = SPECIAL[case]
        other = {"metal": metal, "edges": metal.to_edges()}.get(other, other) if isinstance(other, str) else other
        results.append(outcome(body, via, where, other, args, dict(kwargs)))
    assert results[0] == results[1]
