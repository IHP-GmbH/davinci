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
"""The compiled expression evaluator against the preserved column evaluator."""

import numpy as np
import pytest

import davinci
from davinci import expressions
from davinci.props import Props
from davinci.settings import settings

from test_cpproute_distance import write_scene

from _frozen import Frozen

# The preserved evaluator's answers on these programs and scenes, frozen
# (data/frozen/test_port_p4_evaluate.json, see _frozen).
FROZEN = Frozen(__file__)


@pytest.fixture(autouse=True)
def route_settings():
    """Restore execution settings after each comparison."""
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _context():
    """A column context with missing numeric and string properties."""
    props = Props(4)
    props.put("A", np.array([1.0, 2.0, np.nan, -3.0]))
    props.put("S", np.array(["x", "", None, "z"], dtype=object))
    return expressions.Context(4, variables={"threshold": 1.5, "missing": None}, props=props)


@pytest.mark.parametrize("source", [
    "1 + 2 * 3", "(1 + 2) * 3", "A + threshold", "A / 0", "A % 2",
    "A < 2", "A >= 2", "A == 1", "A != 1", "-A + +threshold",
    "A && threshold", "A || 0", "!A", "A > 0 ? A : -A",
    "!missing", "missing == value('absent')", "S == 'x'", "S != 'z'", "!S", "S ? S : 'missing'",
    "A > 0 ? 'positive' : 2", "value('absent')", "skip", "skip(A < 0)",
    "var v = A * 2; put('B', v); put('C', v / 2)",
    "put('A', 5); put('B', value('A'))", "put('S', 'same')",
])
def test_program_native(request, source, monkeypatch):
    """Every operation runs natively and preserves column values and effects."""
    program = expressions.compile_expression(source)

    def refused(*args, **kwargs):
        raise AssertionError("Python expression evaluator executed")

    monkeypatch.setattr(expressions, "_eval", refused)
    actual = _context()
    result = program.run(actual)
    # the frozen answer is the preserved column evaluator's: the result,
    # every written column and the skipped rows
    got = {"result": _snap(result), "skipped": _snap(actual.skipped),
           "written": {name: _snap(column) for name, column in actual.written.items()}}
    got, want = FROZEN.expect(request, got)
    assert got == want


def _snap(column):
    """A column (or scalar) as exact comparable text, NaN and None included."""
    return [repr(v) for v in np.atleast_1d(np.asarray(column, dtype=object)).tolist()]


def _same(result, expected):
    """Compare numeric, string or mixed columns with missing values (test_wave_2_1_native uses it)."""
    left, right = np.broadcast_arrays(np.asarray(result), np.asarray(expected))
    if left.dtype.kind in "biuf" and right.dtype.kind in "biuf":
        assert np.allclose(left, right, equal_nan=True, rtol=0, atol=0)
    else:
        assert left.tolist() == right.tolist()


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The same small scene used by the distance differentials."""
    return write_scene(str(tmp_path_factory.mktemp("p4eval") / "scene.gds"))


@pytest.mark.parametrize("key", ["area", "perimeter", "holes", "bbox.width", "bbox.height"])
@pytest.mark.parametrize("layer_number", [1, 3, 99])
def test_native_shape_measurements(request, scene, key, layer_number):
    """Shape expressions preserve holes, curved edges, empty layers and units."""
    layer = davinci.Layout(scene).read_layer(layer_number, 0).merged()
    actual = layer.evaluate(f"put('measure', shape.{key})").props
    # the frozen answer is the preserved shape measurement's columns
    got, want = FROZEN.expect(request, {name: _snap(column) for name, column in actual.items()})
    assert got == want
