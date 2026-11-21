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
"""``texts`` -- the two spellings, the surface, and the refusals.

THE ORACLE REPLAY IS ``test_flatoracle_texts.py``; this is the half that
is about the CALL. The reference reads a bare string as a GLOB and
``text(...)`` as a literal, the box it makes is 2x2 DATABASE UNITS
centred on the label's own point, and the answer is a POLYGON layer --
which is what makes ``a.interacting(t.texts(...))``, what all six fenced
IHP rules do with it, mean anything at all.
"""

import davinci
import pytest

import _cmdtexts as ct

ORACLE = ct.load()


@pytest.fixture(scope="module", params=ct.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module."""
    root = tmp_path_factory.mktemp("g11t" + request.param)
    return ct.receivers(ORACLE, ct.opened(ORACLE, str(root), request.param))


# --------------------------------------------------- the surface and refusals

def test_the_bare_form_answers_a_readable_reference(case):
    """No output mode leaves the labels as labels, and the reference can
    still be read back -- `text_array` gathers for one."""
    got = case["t"].texts("isolbox")
    assert got.lay_type == "text_ref"
    assert got.size == 3
    assert got.text_array.text == ["isolbox"] * 3


def test_the_markers_are_exported():
    for name in ("as_boxes", "as_dots", "text", "pattern"):
        assert hasattr(davinci, name), name            # loop-ok: args
        assert name in davinci.__all__


def test_a_polygon_layer_has_no_labels(case):
    with pytest.raises(TypeError):
        case["a"].texts("isolbox")


def test_one_pattern_and_one_mode(case):
    with pytest.raises(TypeError, match="one pattern"):
        case["t"].texts("a", "b")
    with pytest.raises(TypeError, match="one output mode"):
        case["t"].texts(davinci.as_boxes, davinci.as_boxes)
    with pytest.raises(TypeError, match="unexpected argument"):
        case["t"].texts(3)


def test_brace_alternation_is_refused_rather_than_approximated(case):
    """The reference's `tl::GlobPattern` reads `{a,b}`; `fnmatch` does
    not, and matching the braces as literals would answer a different
    question without saying so."""
    with pytest.raises(ValueError, match="brace alternation"):
        case["t"].texts("isol{box,boxes}")


def test_as_dots_is_refused_by_name(case):
    with pytest.raises(NotImplementedError, match="as_dots"):
        case["t"].texts("isolbox", davinci.as_dots)
