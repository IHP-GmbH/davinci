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
"""``antenna_check`` -- the ratio over a net's accumulated area.

WHAT IS PINNED, net by net of the antenna stack, against KLayout
0.30.9's stored output (the merged metal of every violating net):

    the threshold either side       60 um^2 of poly on one gate violates
                                    at 50 and not at 100; the compare is
                                    strict, so exactly 31 on 1 does not
                                    violate 31 and does violate 30.99
    the gate floor                  a one-dbu^2 gate is skipped, a
                                    two-dbu^2 gate is not
    a gate-less net                 skipped, whatever its metal
    two gates on one net            their areas add
    overlapping raw metal           counted once -- 30, not 40
    the diode                       scaled, it raises the ratio by area
                                    times factor; bare, it skips the net
    the incremental stack           via1 and metal2 connected after the
                                    metal1 checks, and metal1's answer
                                    does not change
    the output                      the violating nets' metal, MERGED,
                                    carrying its net ids; empty when
                                    nothing violates

And the refusals: a layer the connectivity never saw, a gate or a
metal that is not a layer, a diode spec of the wrong shape.
"""

from fractions import Fraction

import davinci
import numpy as np
import pytest

import _cmdconn as cc

ORACLE = cc.load("antenna_check")


@pytest.fixture(scope="module", params=cc.CONTAINERS)
def case(request, tmp_path_factory):
    """The case in one container, opened once per module, both stages declared."""
    root = tmp_path_factory.mktemp("ant" + request.param)
    return cc.receivers(ORACLE, cc.opened(ORACLE, str(root), request.param))


@pytest.mark.parametrize("record", ORACLE["answers"], ids=lambda r: r["category"])
def test_matches_the_reference(case, record):
    stack = case["grown"] if record["stage"] == 2 else case["connectivity"]
    got = cc.polygons_of(cc.antenna(record, case, stack))
    assert got == cc.stored_polygons(record), (
        f"{record['category']}: {len(got)} polygons against {record['count']}")


def _blocks(layer):
    """Which x tiles a result's polygons are centred in."""
    return sorted({int(layer.vertices_of(i)[:, 0].min()
                       + layer.vertices_of(i)[:, 0].max()) // 2 // cc.TILE
                   for i in range(layer.size)})               # loop-ok: rows


class TestTheNets:
    """One question per net of the stack."""

    def test_the_threshold_is_strict(self, case):
        c, g, m1 = case["connectivity"], case["g"], case["m1"]
        # net C: 31 um^2 of metal1 on a 1 um^2 gate
        assert 2 in _blocks(c.antenna_check(g, m1, 30.99))
        assert 2 not in _blocks(c.antenna_check(g, m1, 31))
        assert 2 not in _blocks(c.antenna_check(g, m1, Fraction(31)))
        assert 2 in _blocks(c.antenna_check(g, m1, Fraction(3099, 100)))

    def test_the_gate_floor_is_one_dbu_squared_exclusive(self, case):
        c = case["connectivity"]
        got = _blocks(c.antenna_check(case["g"], case["p"], 1))
        assert 9 not in got, "a one-dbu^2 gate is out"
        assert 10 in got, "a two-dbu^2 gate is in"

    def test_a_gate_less_net_is_skipped_and_two_gates_add(self, case):
        c, g, m1 = case["connectivity"], case["g"], case["m1"]
        assert 4 not in _blocks(c.antenna_check(g, m1, 0)), "no gate, no ratio"
        assert 5 in _blocks(c.antenna_check(g, m1, 15)), "40 over 2 gates"
        assert 5 not in _blocks(c.antenna_check(g, m1, 25))

    def test_overlapping_raw_metal_is_counted_once(self, case):
        c, g, m1 = case["connectivity"], case["g"], case["m1"]
        assert 7 in _blocks(c.antenna_check(g, m1, 25)), "merged 30"
        assert 7 not in _blocks(c.antenna_check(g, m1, 35)), "a raw sum would say 40"
        assert 8 in _blocks(c.antenna_check(g, m1, 9)), "the diamond net, 9.09"
        assert 8 not in _blocks(c.antenna_check(g, m1, 10))

    def test_a_diode_scales_the_ratio_or_skips_the_net(self, case):
        c, g, m1, d = case["connectivity"], case["g"], case["m1"], case["d"]
        assert 3 in _blocks(c.antenna_check(g, m1, 25))
        assert 3 not in _blocks(c.antenna_check(g, m1, 25, [d, 10])), "25 + 4 * 10"
        assert 3 in _blocks(c.antenna_check(g, m1, 25, [d, 1])), "25 + 4 * 1 < 33"
        assert 3 not in _blocks(c.antenna_check(g, m1, 25, d)), "bare: skipped"
        assert 3 not in _blocks(c.antenna_check(g, m1, 25, (d, 0)))

    def test_the_stack_grows_between_checks(self, case):
        first, grown = case["connectivity"], case["grown"]
        g, m1, m2 = case["g"], case["m1"], case["m2"]
        with pytest.raises(ValueError, match="not used in a connect"):
            first.antenna_check(g, m2, 25)
        assert _blocks(grown.antenna_check(g, m2, 25)) == [6]
        assert _blocks(first.antenna_check(g, m1, 25)) == _blocks(grown.antenna_check(g, m1, 25))

    def test_the_output_is_the_merged_metal_with_its_nets(self, case):
        c, g, m1 = case["connectivity"], case["g"], case["m1"]
        out = c.antenna_check(g, m1, 35)
        assert out.lay_type == "polygon" and out.size == 1
        assert out.net_ids is not None and len(out.net_ids) == 1
        assert out.layer == m1.layer and out.datatype == m1.datatype
        # net H's two overlapping raw boxes come out as one ring
        hit = c.antenna_check(g, m1, 25)
        assert 7 in _blocks(hit)
        rows = [i for i in range(hit.size)                    # loop-ok: rows
                if int(hit.vertices_of(i)[:, 0].max()) // cc.TILE == 7]
        assert len(rows) == 1

    def test_no_violation_is_an_empty_reference(self, case):
        out = case["connectivity"].antenna_check(case["g"], case["m1"], 1000)
        assert out.size == 0 and out.is_ref
        # numpy on a CPU run (the host verdict), a tensor otherwise
        assert out.net_ids is not None and np.asarray(out.net_ids).size == 0


class TestTheRefusals:
    """Every wrong operand names its fix."""

    def test_a_layer_the_connectivity_never_saw(self, case):
        c = case["connectivity"]
        stranger = case["m1"] & case["m1"]
        with pytest.raises(ValueError, match="not used in a connect"):
            c.antenna_check(case["g"], stranger, 25)
        with pytest.raises(ValueError, match="not used in a connect"):
            c.antenna_check(case["g"], case["m1"], 25, [stranger, 1])

    def test_an_operand_that_is_not_a_layer(self, case):
        c = case["connectivity"]
        with pytest.raises(TypeError, match="gate must be a polygon layer"):
            c.antenna_check(25, case["m1"], 25)
        with pytest.raises(TypeError, match="metal must be a polygon layer"):
            c.antenna_check(case["g"], "m1", 25)
        with pytest.raises(TypeError, match="expected a number"):
            c.antenna_check(case["g"], case["m1"], "25")
        with pytest.raises(TypeError, match="expected a number"):
            c.antenna_check(case["g"], case["m1"], True)

    def test_a_diode_spec_of_the_wrong_shape(self, case):
        c = case["connectivity"]
        with pytest.raises(TypeError, match="argument 4"):
            c.antenna_check(case["g"], case["m1"], 25, [case["d"]])
        with pytest.raises(TypeError, match="argument 5"):
            c.antenna_check(case["g"], case["m1"], 25, case["d"], 7)
        with pytest.raises(TypeError, match="polygon layer"):
            c.antenna_check(case["g"], case["m1"], 25, case["d"].to_edges())

    def test_the_deck_spelling_of_the_ratio_is_exact(self):
        from davinci._port_p5_cmds import exact_fraction

        assert exact_fraction(0.54, "t") == Fraction(27, 50)
        assert exact_fraction(400, "r") == Fraction(400)
        assert exact_fraction(Fraction(1, 3), "r") == Fraction(1, 3)
        with pytest.raises(TypeError):
            exact_fraction(float("nan"), "r")
        assert davinci.props_eq.mode == "eq" and davinci.props_copy.mode is None


def test_a_net_keeps_its_own_perimeter_through_the_split():
    """The net measure carries the net through the split's merge. Read
    through the split's SHAPE numbering instead, a net's perimeter
    landed on whichever net that number named -- antenna-1's 92 um
    metal1 net measured 200 dbu of perimeter against 374 um2 of area,
    and the perimeter rules picked the wrong nets on both routes. The
    oracle is the reference's own per-net perimeter over the same
    merged rings, on a seeded shuffle of twelve nets built from one
    to three overlapping boxes each, several with a hole."""
    import random

    from klayout import db

    from davinci import _kernel

    rnd = random.Random(7)
    rings, nets, want = [], [], []
    for n in range(12):                               # loop-ok: fixed
        ox, oy = (n % 4) * 20000, (n // 4) * 20000
        reg = db.Region()
        for _ in range(rnd.randint(1, 3)):            # loop-ok: fixed
            x0, y0 = ox + rnd.randint(0, 4000), oy + rnd.randint(0, 4000)
            reg.insert(db.Box(x0, y0, x0 + rnd.randint(2000, 9000),
                              y0 + rnd.randint(2000, 9000)))
        if n % 3 == 0:
            reg -= db.Region(db.Box(ox + 4500, oy + 4500, ox + 5500,
                                    oy + 5500))
        merged = reg.merged()
        want.append(merged.perimeter())
        for poly in merged.each():                    # loop-ok: fixed
            pts = [(p.x, p.y) for p in poly.each_point_hull()]
            for h in range(poly.holes()):             # loop-ok: fixed
                hole = [(p.x, p.y) for p in poly.each_point_hole(h)]
                # the store's keyhole form: a cut from the hull's first
                # vertex to the hole and back
                pts = pts[:1] + hole + [hole[0]] + pts[:1] + pts[1:]
            rings.append(pts)
            nets.append(n)
    order = list(range(len(rings)))
    rnd.shuffle(order)
    rings = [rings[i] for i in order]
    nets = [nets[i] for i in order]
    # the native measure (``_kernel.port_p5_net_geometry`` on host columns)
    x = np.array([p[0] for r in rings for p in r], dtype=np.int32)
    y = np.array([p[1] for r in rings for p in r], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.int64)
    _area, perimeter = _kernel.port_p5_net_geometry(
        x, y, sizes, np.array(nets, dtype=np.int64), 12, True, geometry=False)[2:]
    assert np.asarray(perimeter).tolist() == want
