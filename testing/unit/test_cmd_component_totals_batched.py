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
"""A deep antenna's per-net totals, measured by the native net geometry.

What is pinned: the IHP deck's chain -- ``evaluate_nets`` stage by stage,
then ``antenna_check`` -- answers the same with the component batching
budget (``_port_p5_cmds._TOTALS_BATCH_VERTICES``) made small enough to
batch every layer, and the native measure
(``_kernel.port_p5_net_geometry``) answers.
"""

import numpy as np
import pytest

import _cmdantenna as ca
from davinci import _port_p5_cmds as P5
from davinci.settings import settings


FIXTURE = ca.load("antenna_hier")

#: The IHP deck's chain, as in ``test_cmd_evaluate_nets_held``.
STAGES = [
    ([("p", "g"), ("g", "c"), ("p", "c")], "c",
     "put('c_ratio', area(s) / area)"),
    ([("c", "m1")], "m1", "put('m1_ratio', area(s) / area)"),
    ([("d1", "c")], "d1", "put('has_diode', area(s) > 0 ? 1 : 0)"),
]


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def opened(request, tmp_path_factory):
    """The case in one container, its layers read once per module."""
    import _cmdconn as cc

    root = tmp_path_factory.mktemp("batchtot" + request.param)
    layout = ca.opened(FIXTURE, str(root), request.param)
    found = cc.layers(FIXTURE, layout)
    found["layout"] = layout
    return found


@pytest.fixture()
def deep():
    """Every layer of this case deep (its ratio is 0.43)."""
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        yield
    finally:
        settings.flat_ratio_force_flattening = was


def _chain(opened):
    """The deck's chain, then an antenna check; every answer's columns."""
    conn = opened["layout"].connectivity()
    acc, answers = None, []
    for pairs, secondary, program in STAGES:          # loop-ok: stages
        for a, b in pairs:                            # loop-ok: args
            conn.connect(opened[a], opened[b])
        conn.extract()
        assert conn._deep                             # noqa: SLF001
        acc = conn.evaluate_nets(primary_layer=opened["g"],
                                 secondary_layers={"s": opened[secondary]},
                                 expression=program, into=acc)
        answers.append({name: np.asarray(acc._props.column(name))  # noqa: SLF001
                        for name in acc._props.names()})  # noqa: SLF001
    hit = conn.antenna_check(opened["g"], opened["m1"], 0.5)
    x, y, sizes, _off = hit.row_vertices()
    answers.append({"x": np.asarray(x),
                    "y": np.asarray(y),
                    "sizes": np.asarray(sizes)})
    return answers


@pytest.mark.parametrize("route", ("cpp",))
def test_the_deck_chain_answers_the_same_batched(opened, deep, monkeypatch, route):
    """Every stage's columns and the antenna check's markers are the ones
    the unbatched run gives, with the batching budget small enough to batch
    every layer: the native measure answers."""
    from davinci import _kernel

    plain = _chain(opened)
    native = []
    real_native = _kernel.port_p5_net_geometry

    def native_counted(*args, **kwargs):
        native.append(True)
        return real_native(*args, **kwargs)

    monkeypatch.setattr(_kernel, "port_p5_net_geometry", native_counted)
    monkeypatch.setattr(P5, "_TOTALS_BATCH_VERTICES", 8)
    batched = _chain(opened)
    assert native
    assert len(batched) == len(plain)
    for stage, (mine, theirs) in enumerate(zip(batched, plain)):  # loop-ok: stages
        assert sorted(mine) == sorted(theirs), stage
        for name, column in theirs.items():           # loop-ok: columns
            np.testing.assert_array_equal(mine[name], column,
                                          err_msg=f"stage {stage} {name}")
