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
"""``drc`` -- the expression objects, the two spellings, and the refusals.

THE ORACLE REPLAY IS ``test_flatoracle_drc.py``; this is everything that
does not need a layout: what each comparison operator builds, that the
``filtering_option`` keyword the ported decks write builds the SAME
thing, that the bounds land on the right database unit, and what the
form refuses.

THE TWO SPELLINGS ARE ONE CALL, and that is asserted here rather than
assumed: upstream writes ``plfuse.drc(width != 0.18.um)`` and the ported
deck writes ``plfuse.width(0.18, filtering_option="!=")``, and if those
two ever answered differently the decks would be reading a different
engine from the one the oracle measures.
"""

import davinci
import pytest

from davinci import drcexpr as X


# ------------------------------------------------------- what each operator is

@pytest.mark.parametrize("build,fields", [
    (lambda: X.width < 0.5, {"lt": 0.5}),
    (lambda: X.width <= 0.5, {"le": 0.5}),
    (lambda: X.width > 0.5, {"gt": 0.5}),
    (lambda: X.width >= 0.5, {"ge": 0.5}),
    (lambda: X.width == 0.5, {"le": 0.5, "ge": 0.5}),
    (lambda: X.width != 0.5, {"lt": 0.5, "gt": 0.5}),
])
def test_each_operator_collects_the_bound_the_reference_collects(build, fields):
    """The reference's own `DRCOpNodeWithCompare`, field for field."""
    got = build().bounds
    for name in ("lt", "le", "gt", "ge"):              # loop-ok: fixed
        assert getattr(got, name) == fields.get(name), name


def test_only_unequal_is_a_union():
    assert (X.width != 0.5).bounds.mode_or is True
    for build in (lambda: X.width == 0.5, lambda: X.width < 0.5,
                  lambda: X.width >= 0.5):             # loop-ok: fixed
        assert build().bounds.mode_or is False


# ------------------------------------------------ the two distances, in dbu

@pytest.mark.parametrize("build,below,start", [
    (lambda: X.width < 0.5, 500, None),
    (lambda: X.width <= 0.5, 501, None),
    (lambda: X.width > 0.5, None, 501),
    (lambda: X.width >= 0.5, None, 500),
    (lambda: X.width == 0.5, 501, 500),
    (lambda: X.width != 0.5, 500, 501),
])
def test_the_bounds_are_database_units_and_the_step_is_one(build, below, start):
    """`< v + 1` IS `<= v`: a distance is an integer count of dbu.

    The reference's own arithmetic, and the reason no float ever enters
    the comparison. At dbu 1000 the value 0.5 is 500, and every
    inclusive/exclusive pair differs by exactly one unit.
    """
    assert build().bounds.limits_dbu(1000) == (below, start)


def test_the_value_is_read_as_a_decimal_not_a_float():
    """2.5005 um is 2 501 dbu, half away from zero, as everywhere else."""
    assert (X.width < 2.5005).bounds.limits_dbu(1000) == (2501, None)


def test_a_comparison_against_nothing_is_refused():
    with pytest.raises(ValueError, match="needs a comparison"):
        X.Bounds().limits_dbu(1000)


def test_a_negative_value_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        (X.width < -0.5).bounds.limits_dbu(1000)


# ---------------------------------------------- the keyword the decks write

@pytest.mark.parametrize("option,fields", [
    ("<", {"lt": 0.18}), ("<=", {"le": 0.18}),
    (">", {"gt": 0.18}), (">=", {"ge": 0.18}),
    ("==", {"le": 0.18, "ge": 0.18}),
    ("!=", {"lt": 0.18, "gt": 0.18}),
])
def test_filtering_option_builds_the_operator_it_names(option, fields):
    """`width(0.18, filtering_option="!=")` IS `width != 0.18`."""
    got = X.bounds_of("width", option, 0.18)
    for name in ("lt", "le", "gt", "ge"):              # loop-ok: fixed
        assert getattr(got, name) == fields.get(name), name
    assert got.mode_or is (option == "!=")


def test_an_unknown_filtering_option_is_refused():
    with pytest.raises(TypeError, match="filtering_option must be"):
        X.bounds_of("width", "=~", 0.18)


# ----------------------------------------------------------- the node itself

def test_a_check_node_takes_its_options_by_call():
    node = X.enclosing(None, davinci.projection) == 0.2
    assert node.check == "enclosing"
    assert node.args == (davinci.projection,)
    assert node.bounds.ge == 0.2


def test_a_two_layer_check_needs_its_other_layer():
    with pytest.raises(TypeError, match="other layer first"):
        X.enclosing()


def test_a_node_carries_one_comparison_only():
    with pytest.raises(TypeError, match="already carries"):
        (X.width < 0.5) < 0.4
    with pytest.raises(TypeError, match="already carries"):
        (X.width < 0.5)(davinci.projection)
    with pytest.raises(TypeError, match="already carries"):
        (X.length > 2) > 3


def test_the_bare_nodes_are_never_mutated():
    """`davinci.width` is shared by every deck in the process."""
    before = X.width.bounds
    _ = X.width < 0.5
    _ = X.width != 0.5
    assert X.width.bounds is before is None


def test_the_package_exports_the_reference_globals():
    for name in ("width", "space", "isolated", "separation", "sep",
                 "overlap", "enclosing", "enclosed", "length"):
        assert hasattr(davinci, name), name           # loop-ok: args
        assert name in davinci.__all__


# ------------------------------------------------------------- the refusals

def test_drc_takes_a_davinci_expression():
    layer = _polygon_layer()
    with pytest.raises(TypeError, match="davinci check expression"):
        layer.drc(0.5)


def test_drc_needs_the_comparison():
    layer = _polygon_layer()
    with pytest.raises(TypeError, match="needs a comparison"):
        layer.drc(davinci.width)
    with pytest.raises(TypeError, match="needs a comparison"):
        layer.drc(davinci.length)


def test_drc_refuses_an_edge_receiver():
    """`requires_region` opens the reference's own `drc`."""
    layer = _polygon_layer()
    with pytest.raises(TypeError):
        layer.to_edges().drc(davinci.width < 0.5)


def test_the_expression_form_takes_no_value_in_its_arguments():
    layer = _polygon_layer()
    with pytest.raises(TypeError, match="from the comparison"):
        layer.drc(davinci.width(0.5) < 0.5)


def test_negative_and_filtering_option_do_not_both_decide():
    layer = _polygon_layer()
    with pytest.raises(TypeError, match="both decide the polarity"):
        layer.width(0.5, davinci.negative, filtering_option="!=")


def _polygon_layer():
    """A two-bar polygon layer, built without a file."""
    import _layoutgen
    import _gdsgen
    import os
    import tempfile

    root = tempfile.mkdtemp()
    body = b"".join(
        _gdsgen.boundary(1, 0, [(0, y), (2000, y), (2000, y + h), (0, y + h)])
        for y, h in ((0, 400), (1000, 500)))           # loop-ok: args
    blob = _gdsgen.library(_gdsgen.structure("TOP", body),
                           user_per_db=1e-3, metres_per_db=1e-9)
    path = _layoutgen.write(os.path.join(root, "case.gds"), blob)
    return davinci.Layout(path).read_layer(1, 0).merged()


# ----------------------------------------------- the two spellings agree

@pytest.mark.parametrize("option", ["<", "<=", ">", ">=", "==", "!="])
def test_the_keyword_and_the_operator_answer_the_same(option):
    """The ported deck's spelling and the reference's are ONE call.

    Measured on the layer, not asserted on the node: the two paths meet
    at `evaluate`, and a divergence anywhere before that would show here
    as two different answers to the same question.
    """
    layer = _polygon_layer()
    node = {"<": davinci.width < 0.5, "<=": davinci.width <= 0.5,
            ">": davinci.width > 0.5, ">=": davinci.width >= 0.5,
            "==": davinci.width == 0.5,
            "!=": davinci.width != 0.5}[option]
    theirs = layer.width(0.5, filtering_option=option)
    ours = layer.drc(node)
    assert ours.lay_type == theirs.lay_type
    assert ours.size == theirs.size
