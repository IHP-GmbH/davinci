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
"""``inside_part`` -- the parts of an edge STRICTLY inside a region.

IT IS NOT ``inside`` AND IT IS NOT ``&``. ``inside`` keeps whole
edges; this CUTS at the boundary and returns the pieces. ``&`` keeps a
piece lying ON the outline and this DROPS it -- the fixture's first
tile is a box laid exactly on its own region, where ``&`` returns four
edges and this returns none.

THE PIECES ARE NOT JOINED, measured. The notched tile comes back cut at
the notch's two vertices as well as at the two crossings, so an edge
that is inside over one span and on the outline over the next is three
records and not one.

BOTH RECEIVERS ARE MEASURED. ``layer_30_0`` is the RAW edge collection,
which is what davinci hands back; ``layer_34_0`` is the same question
after ``merged()``, where the wall between the two abutting subjects
has cancelled and is no longer there to clip.

THE ANSWER HALF. The correctness replay of one committed KLayout 0.30.9
oracle over small generated structures; the wall and RSS bound for this
command lives in ``testing/performance/per_command/flat/`` and nothing
here times anything.
"""

from _flatoracle import EdgeOracle


CHECK = EdgeOracle("inside_part", ('layer_30_0', 'layer_34_0'))


def test_the_matrix_is_covered():
    """Every variant this command owns is in its fixture."""
    CHECK.assert_matrix()


def test_the_stored_answers_replay(tmp_path):
    """Reproduce every immutable KLayout answer."""
    CHECK.assert_answers(CHECK.receivers(str(tmp_path)))
