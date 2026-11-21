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
"""``without_holes`` -- every row of anything read from a file.

NEITHER CONTAINER HAS A HOLE RECORD, so a ring with a hole arrives as
one outline with a cut stitched to the inner boundary and the hole
count reads zero on BOTH engines. The fixture's donut is exactly that
case, and the reference keeps it here and drops it under
``with_holes``.

THE BARE FORM IS 'EXACTLY NONE', the complement of the bare
``with_holes``'s 'at least one' -- and the deck spelling: both ported
``get_circle`` helpers call ``.without_holes()`` with no argument. The
reference's own DRC layer has no zero-argument form, so the oracle is
its ``without_holes(1, nil)``, which is the same predicate.

THE ANSWER HALF. The correctness replay of one committed KLayout 0.30.9
oracle over small generated structures; the wall and RSS bound for this
command lives in ``testing/performance/per_command/flat/`` and nothing
here times anything.
"""

import pytest

from _flatoracle import SelectOracle


CHECK = SelectOracle("without_holes", (11,))


@pytest.fixture(scope="module")
def replays(tmp_path_factory):
    """Return this command's generated committed fixtures."""
    return CHECK.replay(str(tmp_path_factory.mktemp(CHECK.command)))


def test_all_variant_rows_are_measured():
    """Require the owned MATRIX rows in the oracle."""
    CHECK.assert_matrix()


@pytest.mark.parametrize("pair", CHECK.answers, ids=CHECK.ids())
def test_stored_klayout_answer(pair, replays):
    """Reproduce one immutable KLayout answer."""
    CHECK.assert_answer(pair, replays)
