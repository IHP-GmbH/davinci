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
"""A flat ``antenna_check`` is decided and answered on the host on a CPU run.

The other side of each comparison -- release 1.2.0's Python
``antenna_verdict``, its ``_totals`` and its answers to the stored checks --
was computed once and is frozen in ``data/frozen/test_antenna_host.json``
(see ``_frozen``); those bodies were removed, so the file is the only form
of it left.

The native verdict (``port_p5_antenna_verdict``) is ``antenna_verdict`` net for net over random
totals and factors (ties, zero areas, bare and scaled diodes, a factor under
the effective cutoff); each layer's per-net areas on ``data/antenna_stack``
(the ``_native_totals`` the check reads) are the frozen ``_totals`` areas,
stage by stage; a check whose ratio no net exceeds answers an empty
selection; and every stored answer that hits nets is, polygon for polygon
(area, box, values -- not ring start), the frozen one. The case runs on the
CPU.
"""

from fractions import Fraction

import numpy as np
import pytest

import _cmdantenna as ca
from davinci import _kernel
from davinci.settings import settings

pytestmark = pytest.mark.host

ORACLE = ca.load("antenna_stack")
LAYERS = ("g", "p", "c", "m1", "d1", "d2", "v1", "m2", "v2", "m3")


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """The flat case, opened once on a CPU run, every stage declared."""
    before = settings.device
    try:
        settings.device = "cpu"
        root = tmp_path_factory.mktemp("anthost")
        yield ca.receivers(ORACLE, ca.opened(ORACLE, str(root), "gds"))
    finally:
        settings.device = before


FACTORS = [Fraction(1), Fraction(0), Fraction(3, 2), Fraction(1, 10**7), Fraction(7, 3)]


@pytest.mark.parametrize("seed", range(6))
def test_the_host_verdict_is_the_1_2_0_verdict(request, seed):
    """The native verdict (``_kernel.port_p5_antenna_verdict``) is release
    1.2.0's ``antenna_verdict``'s, frozen in ``data/frozen/test_antenna_host.json``."""
    from _frozen import Frozen

    frozen = Frozen(__file__)
    rng = np.random.default_rng(seed)
    n = 200
    columns = [rng.integers(0, 6, size=n) * int(rng.integers(1, 10**6)) for _ in range(5)]  # loop-ok: five
    columns[1][::7] = 0
    ratio = Fraction(int(rng.integers(1, 60)), int(rng.integers(1, 4)))
    af, mf = (FACTORS[int(i)] for i in rng.integers(0, len(FACTORS), size=2))  # loop-ok: two
    diodes = [(columns[3], FACTORS[int(rng.integers(0, len(FACTORS)))]),
              (columns[4], Fraction(int(rng.integers(0, 3)), 2))]
    for count in (0, 1, 2):                           # loop-ok: three
        zero = np.zeros(n, dtype=np.int64)
        got = _kernel.port_p5_antenna_verdict(ratio, (columns[0], zero, af, Fraction(0)),
                                              (columns[1], zero, mf, Fraction(0)), diodes[:count], 1000)
        mine, want = frozen.expect(request, got.tolist(), str(count))
        assert mine == want


def test_a_tie_does_not_violate():
    one = np.array([1_000_000], dtype=np.int64)       # 1 um^2 at dbu 1000
    zero = np.zeros(1, dtype=np.int64)
    metal = one * 25
    got = _kernel.port_p5_antenna_verdict(Fraction(25), (one, zero, Fraction(1), Fraction(0)),
                                          (metal, zero, Fraction(1), Fraction(0)), [], 1000)
    assert got.tolist() == [False]
    got = _kernel.port_p5_antenna_verdict(Fraction(25), (one, zero, Fraction(1), Fraction(0)),
                                          (metal + 1, zero, Fraction(1), Fraction(0)), [], 1000)
    assert got.tolist() == [True]


@pytest.mark.parametrize("stage", [1, 2, 3])
def test_the_host_totals_are_the_1_2_0_totals(request, case, stage):
    """Each layer's per-net areas (``_native_totals``) are release 1.2.0's ``_totals`` areas, frozen."""
    from _frozen import Frozen

    frozen = Frozen(__file__)
    conn = case["stacks"][stage]
    conn._ensure_extracted()                          # noqa: SLF001
    assert all(isinstance(lab, np.ndarray) for lab in conn._labels)  # noqa: SLF001  # loop-ok: layers
    seen = 0
    for name in LAYERS:                               # loop-ok: layers
        layer = case.get(name)
        try:
            k = conn._index_of(layer, "test")         # noqa: SLF001
        except (ValueError, KeyError, TypeError):
            continue
        del k
        got = np.asarray(conn._native_totals(layer, False)[0])  # noqa: SLF001
        mine, want = frozen.expect(request, got.tolist(), name)
        assert mine == want, name
        seen += 1
    assert seen >= 3


def _polygons(layer):
    """Each answer polygon as (doubled area, bbox, values) -- blind to ring start and keyhole spelling."""
    flat = layer.as_flat()
    values = ca.values_of(flat)
    out = []
    for i in range(int(flat.size)):                   # loop-ok: rows
        v = np.asarray(flat.vertices_of(i)).astype(np.int64)
        x, y = v[:, 0], v[:, 1]
        a2 = abs(int((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))
        out.append((a2, int(x.min()), int(y.min()), int(x.max()), int(y.max()), values[i]))
    return sorted(out)


def _replayed(root, records):
    """Every record's answer on a CPU run."""
    before = settings.device
    try:
        settings.device = "cpu"
        found = ca.receivers(ORACLE, ca.opened(ORACLE, root, "gds"))
        return [_polygons(ca.replay(r, found)) for r in records]  # loop-ok: records
    finally:
        settings.device = before


def test_a_check_that_hits_is_the_1_2_0_answer(request, tmp_path):
    """Release 1.2.0's answers to the stored checks are frozen in
    ``data/frozen/test_antenna_host.json`` (see ``_frozen``)."""
    from _frozen import Frozen

    records = [r for r in ORACLE["answers"] if r["count"]]  # loop-ok: records
    assert len(records) >= 30
    host = _replayed(str(tmp_path / "cpp"), records)
    frozen = Frozen(__file__)
    for at, (record, mine) in enumerate(zip(records, host)):  # loop-ok: records
        got, theirs = frozen.expect(request, mine, f"{at}-{record['category']}")
        assert got == theirs, record["category"]
        assert len(mine) == record["count"], record["category"]


def test_a_check_that_hits_nothing_answers_an_empty_selection(case):
    conn = ca.restacked(ORACLE, case)["stacks"][1]
    want = conn.antenna_check(case["g"], case["m1"], 10**6)
    assert want.as_flat().size == 0

    conn = ca.restacked(ORACLE, case)["stacks"][1]
    got = conn.antenna_check(case["g"], case["m1"], 10**6)
    assert got.as_flat().size == 0
    assert type(got) is type(want)
    # one that hits still answers
    conn = ca.restacked(ORACLE, case)["stacks"][1]
    assert conn.antenna_check(case["g"], case["m1"], 25).as_flat().size > 0
