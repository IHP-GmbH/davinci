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
"""Property-constrained checks with an absent layer asked before extraction."""

import pytest

import davinci
from davinci import _cppchecks, _cpphier, cppnets, cpproute
from davinci.settings import settings

pytestmark = pytest.mark.host

TWO_LAYER = ("separation", "enclosed", "enclosing", "overlap")
PROPS = (davinci.props_eq, davinci.props_ne, davinci.props_copy,
         davinci.props_eq + davinci.props_copy, davinci.props_ne + davinci.props_copy)
SELF_CHECKS = (("space", davinci.props_eq), ("space", davinci.props_ne),
               ("space", davinci.props_copy), ("isolated", davinci.props_eq),
               ("isolated", davinci.props_ne), ("isolated", davinci.props_copy),
               ("width", davinci.props_copy), ("notch", davinci.props_copy))


@pytest.fixture(params=("deep", "flat"))
def scene(request, tmp_path, monkeypatch):
    """Two small placed cells, an absent layer and two wires 400 dbu apart."""
    import klayout.db as db

    monkeypatch.setattr(settings, "flat_ratio_force_flattening",
                        0.999999 if request.param == "deep" else 0.0)
    layout = db.Layout()
    layout.dbu = 0.001
    top, child = layout.create_cell("TOP"), layout.create_cell("WIRE")
    child.shapes(layout.layer(2, 0)).insert(db.Box(0, 0, 1000, 1000))
    child.shapes(layout.layer(3, 0)).insert(db.Box(1400, 0, 2400, 1000))
    top.insert(db.CellInstArray(child.cell_index(), db.Trans(0, 0)))
    top.insert(db.CellInstArray(child.cell_index(), db.Trans(10000, 0)))
    path = tmp_path / "absent-nets.gds"
    layout.write(str(path))
    engine = davinci.Layout(str(path))
    absent, a, b, absent2 = (engine.read_layer(n, 0) for n in (1, 2, 3, 5))
    conn = engine.connectivity()
    conn.connect(absent, a)
    conn.connect(a, b)
    conn.connect(absent2, a)
    return conn, absent, a, b, absent2


def _operands(scene, late=False, both=False):
    """Ask the absent nets first, or after the populated layer extracted."""
    conn, absent, a, _b, absent2 = scene
    if late:
        conn.nets(a)
    empty = conn.nets(absent)
    assert (cppnets.net_region(empty) is not None) is late
    if not late:
        assert conn._labels is None
        assert empty._net_frame is None
    assert empty._net.dtype.name == "int64" and empty._net.size == 0
    return empty, conn.nets(absent2) if both else conn.nets(a)


def _native_empty(receiver, name, args, kwargs, monkeypatch):
    """Require one native answer and no fallback, with no edge pairs."""
    def refused(*_args, **_kwargs):
        raise AssertionError("empty nets reached the fallback")

    monkeypatch.setattr(cpproute.CppLayer, "_cpp_fallback", refused)
    before = cpproute.route_counts()
    answer = getattr(receiver, name)(*args, **kwargs)
    after = cpproute.route_counts()
    assert answer.lay_type.removesuffix("_ref") == "edge_pair"
    assert answer.size == 0
    assert sum(after["cpp"].values()) == sum(before["cpp"].values()) + 1
    assert after["fallback"] == before["fallback"]
    if kwargs.get("prop_constraint", davinci.props_eq).copy:
        assert answer._net is not None and answer._net.size == 0


@pytest.mark.parametrize("name", TWO_LAYER)
@pytest.mark.parametrize("prop", PROPS)
@pytest.mark.parametrize("late", (False, True), ids=("early", "registered"))
@pytest.mark.parametrize("side", ("partner", "receiver", "both"))
def test_absent_nets_two_layer(scene, monkeypatch, name, prop, late, side):
    """Every accepted property mode and operand order answers natively."""
    empty, populated = _operands(scene, late, side == "both")
    receiver, other = (empty, populated) if side == "receiver" else (populated, empty)
    _native_empty(receiver, name, (other, 0.5), {"prop_constraint": prop}, monkeypatch)


@pytest.mark.parametrize("name", TWO_LAYER)
@pytest.mark.parametrize("prop", PROPS)
@pytest.mark.parametrize("reverse", (False, True))
def test_empty_answers_with_mixed_registration(scene, monkeypatch, name, prop, reverse):
    """Distinct empty operands can straddle the first extraction."""
    conn, absent, a, _b, absent2 = scene
    first = conn.nets(absent)
    conn.nets(a)
    second = conn.nets(absent2)
    assert cppnets.net_region(first) is None
    assert cppnets.net_region(second) is not None
    receiver, other = (first, second) if reverse else (second, first)
    _native_empty(receiver, name, (other, 0.5), {"prop_constraint": prop}, monkeypatch)


@pytest.mark.parametrize("name,prop", SELF_CHECKS)
@pytest.mark.parametrize("late", (False, True), ids=("early", "registered"))
def test_absent_nets_self_check(scene, monkeypatch, name, prop, late):
    """An absent receiver has no self pairs under each accepted constraint."""
    empty, _ = _operands(scene, late, both=True)
    conn = scene[0]
    _native_empty(empty, name, (0.5,), {"prop_constraint": prop}, monkeypatch)
    assert (conn._labels is not None) is late


@pytest.mark.parametrize("name", TWO_LAYER)
@pytest.mark.parametrize("prop", PROPS)
@pytest.mark.parametrize("options", (
    {"metric": "square"}, {"metric": "projection"}, {"whole_edges": True},
    {"projection_limits": (0.1, 0.9)}, {"transparent": True},
    {"angle_limit": 135}, {"zero_distance": "always"},
    {"rect_filter": davinci.two_opposite_sides_allowed}))
def test_absent_partner_options(scene, monkeypatch, name, prop, options):
    """Options selecting positive pairs cannot create an absent partner edge."""
    empty, populated = _operands(scene)
    _native_empty(populated, name, (empty, 0.5),
                  {"prop_constraint": prop, **options}, monkeypatch)


@pytest.mark.parametrize("name", TWO_LAYER)
@pytest.mark.parametrize("prop", PROPS)
def test_positional_property_and_alias(scene, monkeypatch, name, prop):
    """Bare property markers use the same parser; sep retains its native count."""
    empty, populated = _operands(scene)
    _native_empty(populated, name, (empty, 0.5, prop), {}, monkeypatch)
    if name == "separation":
        _native_empty(populated, "sep", (empty, 0.5, prop), {}, monkeypatch)


@pytest.mark.parametrize("name", TWO_LAYER)
@pytest.mark.parametrize("prop", PROPS)
def test_negative_keeps_its_refusal(scene, name, prop):
    """Negative property output is still refused before shortcut dispatch."""
    empty, populated = _operands(scene)
    before = cpproute.route_counts()
    with pytest.raises(ValueError, match="cannot be combined"):
        getattr(populated, name)(empty, 0.5, prop_constraint=prop, negative=True)
    assert cpproute.route_counts() == before
    assert populated._cpp_empty_partner(name, empty, (0.5,),
                                        {"prop_constraint": prop, "negative": True}) is None


@pytest.mark.parametrize("name", ("width", "notch"))
@pytest.mark.parametrize("prop", (davinci.props_eq, davinci.props_ne))
def test_intra_polygon_matching_keeps_its_refusal(scene, name, prop):
    """An empty receiver does not bypass the public intra-polygon restriction."""
    empty, _ = _operands(scene)
    with pytest.raises(TypeError, match="intra-polygon"):
        getattr(empty, name)(0.5, prop_constraint=prop)


@pytest.mark.parametrize("prop", (davinci.props_eq, davinci.props_ne, davinci.props_copy))
@pytest.mark.parametrize("joined", (False, True))
def test_nonempty_pairs_are_release_answers(scene, prop, joined):
    """Frozen release-head columns for two pairs of wires, joined or separate."""
    conn, _absent, a, b, _absent2 = scene
    if joined:
        conn.connect_global(a, "SUPPLY")
        conn.connect_global(b, "SUPPLY")
    an, bn = conn.nets(a), conn.nets(b)
    key = "separation: empty partner"
    before = _cpphier._ANSWERED[key]
    answer = an.separation(bn, 0.5, prop_constraint=prop)
    arr = answer.edge_pair_array
    got = sorted(zip(*(getattr(arr, c).tolist() for c in
                       ("a_x1", "a_y1", "a_x2", "a_y2", "b_x1", "b_y1", "b_x2", "b_y2"))))
    excluded = (prop is davinci.props_eq and not joined) or (prop is davinci.props_ne and joined)
    expected = [] if excluded else [
        (1000, 1000, 1000, 0, 1400, 0, 1400, 1000),
        (11000, 1000, 11000, 0, 11400, 0, 11400, 1000)]
    assert got == expected
    assert _cpphier._ANSWERED[key] == before


def test_registered_empty_keeps_existing_path(scene):
    """Already readable records stay on the existing native net scanner."""
    empty, populated = _operands(scene, late=True)
    key = "separation: empty partner"
    before = _cpphier._ANSWERED[key]
    assert populated.separation(empty, 0.5, prop_constraint=davinci.props_copy).size == 0
    assert _cpphier._ANSWERED[key] == before


def test_shortcut_switch_preserves_unanswered(scene, monkeypatch):
    """The regression's deep call still refuses when the shortcut is disabled."""
    from davinci._command_bodies import Unanswered
    from davinci._port_p4_cmds import net_records

    empty, populated = _operands(scene)
    records = net_records(populated, empty)
    monkeypatch.setattr(_cppchecks, "_EMPTY_PARTNER", [False])
    if records[0] is None:
        with pytest.raises(Unanswered):
            populated.separation(empty, 0.5, prop_constraint=davinci.props_ne)
    else:
        assert populated.separation(empty, 0.5, prop_constraint=davinci.props_ne).size == 0
