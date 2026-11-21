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
"""``selected_if``'s predicate on typed numeric columns answers what the general columns answer.

1.2.0 evaluated a predicate node by node as float columns (``expressions.py`` ``_eval`` 731-959 at 7e98fa4d).
The port's general path holds every row's value as a number-or-string variant and matches the operator's
name on every row; a predicate whose every node is a number now takes typed columns, the operator resolved
once per node (W324: counted). Pinned: over random numeric predicates -- NaN values, absent properties,
``==`` / ``%`` / ``&&`` / ``||`` / ``?:`` / unary forms, variables -- the typed path keeps exactly the rows the
general path keeps (the same predicate forced onto it by a string term true on every row), and a predicate
with a string falls back to the general path.
"""

import numpy as np
import pytest

from davinci import _kernel
from davinci._port_p3_cmds import expression_code
from davinci.expressions import compile_expression
from davinci.props import Props

ROWS = 600


def _region():
    """ROWS unit boxes in a row."""
    x = np.array([v for i in range(ROWS) for v in (10 * i, 10 * i + 5, 10 * i + 5, 10 * i)], dtype=np.int32)
    y = np.tile(np.array([0, 0, 5, 5], dtype=np.int32), ROWS)
    return _kernel.Region.from_rings(0, x, y, np.full(ROWS, 4, dtype=np.int64), merge=False)


def _props(seed):
    """Two number columns with NaNs and repeated values, and a string column 'a' on every row."""
    rng = np.random.default_rng(seed)
    props = Props(ROWS)
    for name in ("p", "q"):  # loop-ok: two columns
        values = rng.integers(-3, 4, ROWS).astype(np.float64) / 2
        values[rng.random(ROWS) < 0.1] = np.nan
        props.put(name, values)
    props.put("s", np.array(["a"] * ROWS, dtype=object))
    return props


def _rows(expression, props):
    """The kept rows of one predicate."""
    code = []
    root = expression_code(compile_expression(expression).tree, {}, code)
    return _kernel.port_p3_expression(_region(), code, root, props, 0.001).tolist()


PREDICATES = [
    "value('p') == 0 && value('q') >= 0.5",
    "value('p') == value('q')",
    "value('p') != value('q') || value('absent') == 1",
    "(value('p') + value('q')) % 2 >= 1",
    "value('p') ? value('q') : 1",
    "!value('p') || -value('q') > 0",
    "value('p') / value('q') < 1",
    "var t = value('p') * 2; t >= value('q')",
    "value('absent') != value('absent')",
    "value('p') >= 0.5 && value('p') <= 1",
]


def _general(predicate):
    """The same predicate AND a string term true on every row (its last statement, for a sequence)."""
    head, _, last = predicate.rpartition(";")
    return f"{head}{';' if head else ''} ({last.strip()}) && value('s') == 'a'"


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("predicate", PREDICATES)
def test_the_typed_columns_keep_the_general_columns_rows(predicate, seed):
    props = _props(seed)
    _kernel.port_p3_expression_runs(reset=True)
    typed = _rows(predicate, props)
    general = _rows(_general(predicate), props)
    runs = _kernel.port_p3_expression_runs(reset=True)
    assert runs == {"numeric": 1, "general": 1}
    assert typed == general


def test_a_string_term_keeps_the_general_path():
    props = _props(0)
    _kernel.port_p3_expression_runs(reset=True)
    assert _rows("value('s') == 'a'", props) == list(range(ROWS))
    assert _rows("value('s') == 'b' || value('p') > 100", props) == []
    assert _kernel.port_p3_expression_runs(reset=True) == {"numeric": 0, "general": 2}
