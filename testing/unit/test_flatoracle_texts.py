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
"""``texts`` -- the label selector, against its committed oracle.

Every answer is KLAYOUT 0.30.9's, on both containers, over ten labels
and three polygons. The SEMANTICS half -- the refusals, the two spellings
and the surface -- is ``test_cmd_texts.py``; this is the replay and what
the corpus predicts about it.

WHAT THE CORPUS IS FOR is the one thing a reading of the documentation
would get wrong: a BARE STRING IS A GLOB, not a literal, so a label whose
own name holds a ``*`` is the one input where ``texts("star*name")`` and
``texts(text("star*name"))`` give different answers -- and the corpus
holds exactly that label.
"""

import davinci
import pytest

import _cmdtexts as ct

ORACLE = ct.load()


@pytest.fixture(scope="module", params=ct.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module."""
    root = tmp_path_factory.mktemp("g11to" + request.param)
    return ct.receivers(ORACLE, ct.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", ct.answers(ORACLE),
                         ids=lambda r: f"VAR{r['var']}")
def test_matches_the_reference(case, record):
    got = ct.rings_of(ct.call(record, case))
    assert got == record["rings"], (
        f"VAR {record['var']} {record['reference']}: "
        f"{len(got)} rings against {record['count']}")


def test_the_fixture_names_its_reference_version():
    assert ORACLE["klayout"] == "0.30.9"
    assert ORACLE["command"] == "texts"


def test_every_spelling_cites_both_engines_calls():
    for record in ct.answers(ORACLE):                  # loop-ok: args
        assert "texts(" in record["reference"]
        assert "texts(" in record["davinci"]


# ------------------------------------------------ what the corpus predicts

def _answer(var):
    return next(r for r in ct.answers(ORACLE) if r["var"] == var)


def test_a_bare_string_is_a_glob_and_a_literal_is_not():
    """The one input where the two spellings must disagree.

    The corpus holds ``star*name`` and ``starXname``. As a GLOB,
    ``"star*name"`` matches both -- the ``*`` stands for ``X`` in the
    second and for nothing in the first. As a LITERAL it matches only
    the label that really carries the star. The reference reads a bare
    string as a glob (``_texts_impl`` sets ``as_pattern = true``), so
    davinci does too, and neither collapses into the other.
    """
    assert _answer(7)["count"] == 2, "a bare string must be a GLOB"
    assert _answer(8)["count"] == 1, "text(...) must be a LITERAL"


def test_the_two_spellings_agree_where_the_label_is_plain():
    """`isolbox` has no metacharacter, so glob and literal are one set."""
    assert _answer(1)["rings"] == _answer(2)["rings"]
    assert _answer(1)["count"] == 3


def test_each_metacharacter_selects_what_it_says():
    """`*` is any run, `?` is one character, `[...]` is one of a set."""
    assert _answer(3)["count"] == 4, "isolbox* takes isolboxes too"
    assert _answer(4)["count"] == 3, "*_pin takes M1, M2 and M10"
    assert _answer(5)["count"] == 2, "M?_pin is one character: not M10"
    assert _answer(6)["count"] == 2, "M[12]_pin is M1 and M2"


def test_no_pattern_is_every_label():
    assert _answer(9)["count"] == len(ORACLE["labels"])


def test_a_pattern_that_matches_nothing_is_an_empty_layer():
    assert _answer(13)["count"] == 0
    assert _answer(13)["rings"] == []


def test_the_box_is_two_database_units_on_a_side():
    """Centred on the label's own point, at the enlargement the
    reference defaults to -- 1 dbu, on all four sides."""
    labels = {(x, y) for x, y, _s in ORACLE["labels"]}  # loop-ok: args
    for ring in _answer(9)["rings"]:                   # loop-ok: args
        xs = {p[0] for p in ring}
        ys = {p[1] for p in ring}
        assert len(ring) == 4 and len(xs) == 2 and len(ys) == 2
        assert max(xs) - min(xs) == 2 and max(ys) - min(ys) == 2
        assert ((min(xs) + max(xs)) // 2,
                (min(ys) + max(ys)) // 2) in labels


def test_the_boxes_select_the_polygons_the_deck_selects(case):
    """`a.interacting(t.texts(...))` is the whole point of `as_boxes`."""
    picked = case["a"].interacting(
        case["t"].texts("isolbox", davinci.as_boxes))
    assert picked.size == 2
    assert case["a"].not_interacting(
        case["t"].texts("isolbox", davinci.as_boxes)).size == 1
