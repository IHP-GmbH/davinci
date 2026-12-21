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
"""The timing guards of ``testing/unit/test_py2cpp_full_py116.py``, moved here: performance, not correctness.

Collected only with ``--performance``; the correctness tests stay in the unit file.
"""

from davinci import _kernel

from test_py2cpp_full_scaling import assert_scaling


def chain(n):
    """n declarations, then n references to them: a name check against every earlier instruction is quadratic."""
    declared = [("var", f"v{i}", ("num", float(i))) for i in range(n)]
    uses = [("bin", "+", ("name", f"v{i}"), ("name", f"w{i % 7}")) for i in range(n)]
    return ("seq", declared + uses)


def test_lowering_time_grows_linearly_with_the_instructions():
    bindings = {f"w{i}": float(i) for i in range(7)}

    def prepare(n):
        tree = chain(n)
        return lambda: _kernel.port_expr_lower(tree, bindings)

    assert_scaling(prepare, 1000)
