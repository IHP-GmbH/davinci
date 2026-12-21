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
"""The distance check's frame partition and regular remainder against the reference bodies (67173255).

Both PY055 bodies route on Python layer state around compiled calls and stay interface:
``check_partition`` binds the operands' frame columns and asks the native placement tree for the
patch a check near an off-quarter placement must project (one native call); ``regular_remainder``
keeps the partition's regular stored positions as an attributed owner (one native selection and
one native owner build). Each body is compared with its 67173255 body, copied verbatim, on
designs with off-quarter and magnified placements and on ordinary ones (no partition), one- and
two-layer, every metric; and the public checks answer the same pairs with the reference bodies in
place.
"""
import numpy as np
import pytest

import davinci
from davinci import _cppresolve
from davinci.layout import Layout
from davinci.settings import settings

pytestmark = pytest.mark.usefixtures("layouts")


def base_check_partition(layer, other, distance, metric):
    """``check_partition`` at 67173255, verbatim."""
    from davinci._port_p7_cmds import frame_columns as frame_row_columns
    from davinci.placement import can_flatten_natively, layout_tree

    first, second = _cppresolve.check_source(layer), _cppresolve.check_source(other)
    if first is None or (other is not None and second is None):
        return None
    if second is not None and second._layout is not first._layout:  # noqa: SLF001
        return None
    if not can_flatten_natively(first._layout):       # noqa: SLF001
        return None
    tree = layout_tree(first._layout)                 # noqa: SLF001
    if not len(tree.nonorthogonal_parts()["angle"]):
        return None
    a = frame_row_columns(first)
    b = None if second is None else frame_row_columns(second)
    got = tree.check_partition(a, b, distance, metric == "square")
    return None if got is None else (first, second, *got)


def base_regular_remainder(layer, patch):
    """``regular_remainder`` at 67173255, verbatim."""
    from davinci._native_builders import attributed_owner, deep_owner, host_attributed_rows
    from davinci.placement import host_plan

    if not patch["generated"]:
        return layer
    selected = layer.select(patch["positions"])
    columns = host_attributed_rows(selected, host_plan(layer._layout))  # noqa: SLF001
    if columns is None:
        return attributed_owner(selected, "distance")
    x, y, sizes, owners = columns
    return deep_owner(layer, owners, (x, y, sizes), compress=False, orient=False)


def plain(value):
    """A partition's parts as comparable plain values (layers by identity)."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in sorted(value.items())}  # loop-ok: keys
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]  # loop-ok: parts
    if hasattr(value, "_lay_type"):
        return ("layer", id(value))
    if hasattr(value, "__array__") or isinstance(value, np.ndarray):
        array = np.asarray(value)
        return str(array.dtype), array.tolist()
    return value


def rows_of(layer):
    x, y, sizes, _offsets = layer._host_row_vertices()
    return [np.asarray(c).tolist() for c in (x, y, sizes)]  # loop-ok: three columns


@pytest.fixture(autouse=True)
def cpu():
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


@pytest.mark.parametrize("name", ["skew", "frac_mag", "hier", "mirrorall", "nest"])
@pytest.mark.parametrize("metric", ["euclidian", "square", "projection"])
def test_the_partition_and_remainder_match_the_reference(layouts, name, metric):
    layout = Layout(layouts[name])
    layers = [layout.read_layer(int(lay), int(dt)) for lay, dt in layout.core.layers]  # loop-ok: layers
    for layer in layers:  # loop-ok: receivers
        for other in (None, layers[0]):  # loop-ok: one and two layers
            for distance in (0, 50, 5000):  # loop-ok: reaches
                got = _cppresolve.check_partition(layer, other, distance, metric)
                want = base_check_partition(layer, other, distance, metric)
                assert plain(got) == plain(want), (name, metric, distance)
                if want is None:
                    continue
                for patch, source in ((want[2], want[0]), (want[3], want[1])):  # loop-ok: two sides
                    if source is None or patch is None:
                        continue
                    mine = _cppresolve.regular_remainder(source, patch)
                    theirs = base_regular_remainder(source, patch)
                    assert (mine is source) == (theirs is source)
                    if mine is not source:
                        assert rows_of(mine) == rows_of(theirs)


@pytest.mark.parametrize("name", ["skew", "frac_mag"])
@pytest.mark.parametrize("check", ["width", "space", "separation"])
def test_the_checks_answer_as_with_the_reference_bodies(layouts, monkeypatch, name, check):
    from test_cpproute_distance import _rows

    def run():
        layout = Layout(layouts[name])
        layers = [layout.read_layer(int(lay), int(dt)) for lay, dt in layout.core.layers]  # loop-ok: layers
        a = layers[0]
        args = (layers[-1], 0.05) if check == "separation" else (0.05,)
        return _rows(getattr(a, check)(*args, metric=davinci.euclidean))

    with monkeypatch.context() as patch:
        patch.setattr(_cppresolve, "check_partition", base_check_partition)
        patch.setattr(_cppresolve, "regular_remainder", base_regular_remainder)
        want = run()
    assert run() == want
