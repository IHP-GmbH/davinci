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
"""The distance checks' net records and filtering keyword against the reference bodies (67173255).

Every body of this package binds Python layer state to compiled calls and stays interface:
``filtered_check`` translates the filtering keyword into the bounded check; ``net_record`` and
``_top_net_record`` pick the native reader of a carrier's labels (its extraction record, its flat
rows, or a projection whose nets have one placed occurrence; their ``rings`` closures hand
columns to it); ``_expression_operands``, ``net_records`` and ``_paired_local_records`` bind the
merged regions and the shared reading of local labels (one native proof each). Each body is
compared with its 67173255 body, copied verbatim (the bodies of the other packages called as
they are): the constrained checks (plain, compared and filtered; ``props_eq`` / ``props_ne``)
on extracted, merged, local and ancestor-labelled carriers, and the filtering keyword's answers
and refusals.
"""
import pytest

import davinci
from davinci import _kernel, _port_p4_cmds as p4, cpproute
from davinci.settings import settings
import _distance_net_scenes as scenes
from test_cpproute_distance import _rows

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu():
    """The CPU run the distance tests use."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def base_filtered_check(layer, where, other, args, kwargs):
    """``filtered_check`` at 67173255, verbatim."""
    from fractions import Fraction

    from davinci.checks import _parse_options
    from davinci.drcexpr import CheckExpr, bounds_of

    name = "separation" if where == "sep" else where
    options = dict(kwargs)
    option = options.pop("filtering_option")
    value, parsed = _parse_options(name, args, options)
    if parsed.negative:
        raise TypeError(f"{where}: `negative` and filtering_option="
                        f"{option!r} both decide the polarity; give one of them")
    bounds = bounds_of(name, option, value)
    markers = tuple(a for a in args if not isinstance(a, (int, float, Fraction)))
    return p4._check_expression(layer, CheckExpr(name, other, markers, options, bounds))


def base_net_record(layer):
    """``net_record`` at 67173255, verbatim (its top record by the reference body)."""
    from davinci import flatness
    from davinci.cppnets import NetRegion, net_region

    record = net_region(layer)
    if record is not None or layer is None:
        return record
    if layer._net is None:
        return None
    if not (flatness._is_flat_already(layer) or flatness._all_in_top(layer)):
        return base_top_net_record(layer)

    def rings():
        """Supply handles to aligned raw rings and their net column."""
        x, y, sizes, _offsets = layer._host_row_vertices()
        return x, y, sizes, layer._net

    return NetRegion(rings, None)


def base_top_net_record(layer):
    """``_top_net_record`` at 67173255, verbatim."""
    from davinci.cppnets import NetRegion
    from davinci.placement import _memory_box_bytes, can_flatten_natively, host_plan

    if layer._net_frame is None or not can_flatten_natively(layer._layout):
        return None
    plan = host_plan(layer._layout)
    if not _kernel.port_p4_singleton_nets(layer._net, layer._net_frame, plan["_flat_multiplicity"]):
        return None
    columns = _kernel.port_p4_net_columns(layer)
    if columns is None:
        return None

    def rings():
        """Pass retained row columns and native source ids through one projection."""
        return _kernel.port_p4_project_net_rings(plan["_tree"], columns, layer._net, _memory_box_bytes())

    return NetRegion(rings, None)


def base_expression_operands(layer, expression, plan):
    """``_expression_operands`` at 67173255, verbatim (its records by the reference body)."""
    from davinci.cpproute import _key

    other = expression.other
    if plan.net_match == "any" and not plan.copy_props:
        return layer._cpp_region(), None if other is None else layer.adopt(other)._cpp_region(), None, None
    mine, theirs = base_net_records(layer, other, plan.copy_props)
    if mine is None or (other is not None and theirs is None):
        return None
    a = mine.merged(_key(layer))
    b = (None, None) if other is None else theirs.merged(_key(other))
    return None if a is None or b is None else (a[0], b[0], a[1], b[1])


def base_net_records(layer, other=None, copy_props=False):
    """``net_records`` at 67173255, verbatim (this package's bodies by their references)."""
    from davinci.cppnets import net_region

    mine = base_net_record(layer)
    theirs = None if other is None else base_net_record(other)
    if (mine is not None and (other is None or theirs is not None)
            and (copy_props or not p4._unshared_deep_nets(layer, other))):
        return mine, theirs
    if copy_props or net_region(layer) is not None:
        return None, None
    if other is not None:
        if other._layout is not layer._layout or net_region(other) is not None:
            return None, None
    scope = None
    if layer._net_frame is None or (other is not None and other._net_frame is not layer._net_frame):
        scope = p4._shared_local_scope(layer, other)
        if scope is None:
            return None, None
    if scope is None:
        return base_paired_local_records(layer, other)
    return p4._local_net_record(layer, scope), None if other is None else p4._local_net_record(other, scope)


def base_paired_local_records(layer, other):
    """``_paired_local_records`` at 67173255, verbatim."""
    from davinci.placement import can_flatten_natively, host_plan

    if layer._net is None or not can_flatten_natively(layer._layout):
        return None, None
    columns = _kernel.port_p4_net_columns(layer)
    partner = None if other is None else _kernel.port_p4_net_columns(other)
    if columns is None or (other is not None and (partner is None or other._net is None)):
        return None, None
    frames = _kernel.port_p4_row_net_frames(
        host_plan(layer._layout), columns, layer._net, layer._net_frame,
        partner, None if other is None else other._net)
    if frames is None:
        return None, None
    return (p4._local_net_record(layer, frames=frames),
            None if other is None else p4._local_net_record(other, frames=frames))


REFERENCE = (("filtered_check", base_filtered_check), ("net_record", base_net_record),
             ("_top_net_record", base_top_net_record), ("_expression_operands", base_expression_operands),
             ("net_records", base_net_records), ("_paired_local_records", base_paired_local_records))


def outcome(run):
    """An answer as its rows and route counts' moves, or its error's class and text."""
    before = cpproute.route_counts()
    try:
        rows = _rows(run())
    except Exception as failure:  # the refusals compared, class and text
        return "raised", type(failure).__name__, str(failure)
    after = cpproute.route_counts()
    moved = {kind: sorted(k for k in after[kind] if after[kind][k] != before[kind].get(k, 0))  # loop-ok
             for kind in ("cpp", "fallback")}  # loop-ok: two
    return rows, moved


@pytest.mark.parametrize("kind", scenes.KINDS)
@pytest.mark.parametrize("name", ["separation", "space"])
@pytest.mark.parametrize("mode", ["eq", "ne"])
@pytest.mark.parametrize("comparison", [None, "eq", "ne", "filtered"])
def test_constrained_checks_answer_as_with_the_reference_bodies(tmp_path, monkeypatch, kind, name, mode, comparison):
    constraint = getattr(davinci, "props_" + mode)

    def run(folder):
        a, b = scenes.receivers(kind, tmp_path / folder)
        return outcome(lambda: scenes.call(a, b, name, constraint, comparison))

    with monkeypatch.context() as patch:
        for attr, body in REFERENCE:  # loop-ok: the reference bodies
            patch.setattr(p4, attr, body)
        want = run("reference")
    assert run("ours") == want


@pytest.mark.parametrize("kind", ["extracted hier", "merged flat", "local", "ancestor"])
def test_the_records_match_the_reference(tmp_path, kind):
    a, b = scenes.receivers(kind, tmp_path)
    for layer in (a, b, None):  # loop-ok: the operands
        got, want = p4.net_record(layer), base_net_record(layer)
        assert type(got) is type(want)
    mine, theirs = p4.net_records(a, b), base_net_records(a, b)
    assert [type(r) for r in mine] == [type(r) for r in theirs]  # loop-ok: two
    for got, want in zip(mine, theirs):  # loop-ok: two
        if want is not None:
            g, w = got.merged(cpproute._key(a), owned=True), want.merged(cpproute._key(a))
            assert (g is None) == (w is None)


@pytest.mark.parametrize("option", ["<", "<=", ">", ">=", "==", "!=", "~"])
@pytest.mark.parametrize("negative", [False, True])
def test_the_filtering_keyword_matches_the_reference(tmp_path, option, negative):
    results = []
    for folder, body in (("ours", p4.filtered_check), ("reference", base_filtered_check)):  # loop-ok: the pair
        a, b = scenes.receivers("extracted flat", tmp_path / folder)
        kwargs = {"filtering_option": option, "negative": negative}
        results.append(outcome(lambda: body(a, "width", None, (davinci.projection, 0.5), kwargs)))
    assert results[0] == results[1]
