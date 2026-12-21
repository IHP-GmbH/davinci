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
"""The single-cell boolean's regularity question without the retained plan, against 67173255.

``_single_cell_boolean`` (67173255) built the whole retained plan -- 18 placement columns gathered
into a new dict -- and read one flag of it. ``retained_plan_regular`` makes the same checks and
the same selection and answers the flag alone. Compared on flat, single-image, arrayed, rotated
and mirrored placements, both operand orders, and the refusal; the public booleans answer the
same with either source of the flag, and the single-image boolean no longer builds the plan.
"""
import numpy as np
import pytest

import davinci
from davinci import _kernel, _port_p2_cmds as p2
from davinci.settings import settings

import _gdsgen as g

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]


BODY = (g.boundary(1, 0, _rect(0, 0, 1000, 800)) + g.boundary(1, 0, _rect(700, 0, 1700, 800))
        + g.boundary(1, 0, [(2000, 0), (2600, 0), (2000, 600)])
        + g.boundary(2, 0, _rect(200, -100, 1200, 1000)) + g.boundary(2, 0, [(2100, 0), (2700, 600), (2700, 0)])
        + g.boundary(2, 0, _rect(4000, 0, 5000, 1000)))
SHAPES = {
    "flat": lambda: g.structure("TOP", BODY),
    "one image": lambda: g.structure("CELL", BODY) + g.structure("TOP", g.sref("CELL", 300, 700)),
    "one turned image": lambda: g.structure("CELL", BODY) + g.structure("TOP", g.sref("CELL", 0, 0, angle=90)),
    "one mirrored image": lambda: g.structure("CELL", BODY) + g.structure("TOP", g.sref("CELL", 5, 9, reflect=True)),
    "two images": lambda: g.structure("CELL", BODY) + g.structure(
        "TOP", g.sref("CELL", 0, 0) + g.sref("CELL", 20000, 0, angle=180)),
    "an array": lambda: g.structure("CELL", BODY) + g.structure("TOP", g.aref("CELL", 0, 0, 3, 2, 10000, 5000)),
    "nested": lambda: g.structure("CELL", BODY) + g.structure("MID", g.sref("CELL", 0, 0, angle=270)) + g.structure(
        "TOP", g.sref("MID", 100, 100) + g.sref("MID", 50000, 0, reflect=True)),
}


def layout_of(tmp_path, shape):
    path = tmp_path / "x.gds"
    path.write_bytes(g.library(SHAPES[shape]()))
    return davinci.Layout(str(path))


def outcome(call):
    try:
        return call()
    except Exception as error:  # noqa: BLE001 -- the error itself is the observation
        return type(error), str(error)


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_the_flag_is_the_retained_plans(tmp_path, shape):
    from davinci.cpproute import CppLayer
    from davinci.placement import host_plan

    layout = layout_of(tmp_path, shape)
    a, b = CppLayer.adopt(layout.read_layer(1, 0)), CppLayer.adopt(layout.read_layer(2, 0))
    acols, bcols = p2._local_read_columns(a._source), p2._local_read_columns(b._source)
    if acols is None or bcols is None:
        assert shape == "flat", "a placed read must have local columns"
        return
    plan = host_plan(a._source._layout)
    for first, second in ((acols[4], bcols[4]), (bcols[4], acols[4]), (acols[4], None)):  # loop-ok: orders
        for native in (False, True):  # loop-ok: both plan forms
            want = outcome(lambda: _kernel.retained_plan(plan, first, second, _native=native)["_regular"])
            assert outcome(lambda: _kernel.retained_plan_regular(plan, first, second)) == want
            assert isinstance(want, bool)


def test_the_refusal_is_the_retained_plans(tmp_path):
    from davinci.cpproute import CppLayer
    from davinci.placement import host_plan

    layout = layout_of(tmp_path, "two images")
    a, b = CppLayer.adopt(layout.read_layer(1, 0)), CppLayer.adopt(layout.read_layer(2, 0))
    first, second = p2._local_read_columns(a._source)[4], p2._local_read_columns(b._source)[4]
    plan = dict(host_plan(a._source._layout))
    plan["ct_mag"] = np.asarray(plan["ct_mag"])[:-1]
    want = outcome(lambda: _kernel.retained_plan(plan, first, second)["_regular"])
    assert want == (ValueError, "retained plan: unequal variant column lengths")
    assert outcome(lambda: _kernel.retained_plan_regular(plan, first, second)) == want


def answer(layer):
    from davinci._cppcmds import _flat_rows

    return layer.lay_type, layer.size, tuple(np.asarray(c).tolist() for c in _flat_rows(layer)[:3])


BOOLEANS = {"and": lambda a, b: a.and_(b), "not": lambda a, b: a.not_(b), "or": lambda a, b: a.or_(b),
            "xor": lambda a, b: a.xor(b), "raw and": lambda a, b: a.raw().and_(b),
            "raw not": lambda a, b: a.not_(b.raw())}


@pytest.mark.parametrize("shape", sorted(SHAPES))
@pytest.mark.parametrize("op", sorted(BOOLEANS))
def test_the_booleans_answer_as_with_the_retained_plans_flag(tmp_path, monkeypatch, shape, op):
    retained = _kernel.retained_plan
    monkeypatch.setattr(_kernel, "retained_plan_regular",
                        lambda plan, first, second=None: retained(plan, first, second, _native=True)["_regular"])
    layout = layout_of(tmp_path, shape)
    want = outcome(lambda: answer(BOOLEANS[op](layout.read_layer(1, 0), layout.read_layer(2, 0))))
    monkeypatch.undo()
    monkeypatch.setattr(settings, "device", "cpu")
    layout = layout_of(tmp_path, shape)
    assert outcome(lambda: answer(BOOLEANS[op](layout.read_layer(1, 0), layout.read_layer(2, 0)))) == want
    assert not isinstance(want[0], type)


def test_the_single_image_boolean_builds_no_retained_plan(tmp_path, monkeypatch):
    from davinci.cpproute import CppLayer

    layout = layout_of(tmp_path, "one image")
    a, b = CppLayer.adopt(layout.read_layer(1, 0)), CppLayer.adopt(layout.read_layer(2, 0))
    asked = []
    flag = _kernel.retained_plan_regular

    def spy(*args):
        asked.append("flag")
        return flag(*args)

    monkeypatch.setattr(_kernel, "retained_plan_regular", spy)
    monkeypatch.setattr(_kernel, "retained_plan", lambda *a, **k: pytest.fail("the retained plan was built"))
    got = p2._single_cell_boolean(a, b, "and", "and_")
    assert asked == ["flag"] and got is not None and got.size > 0
