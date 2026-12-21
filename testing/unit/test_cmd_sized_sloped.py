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
"""``sized`` on a CURVE -- four cuts of a ring waveguide, against the reference.

THE CASES ARE A PHOTONIC RING'S OWN EDGES: four cuts of the sloped 0.5 um
waveguide of a gdsfactory ring with heater, 11 to 37 vertices each, edges
13 to 140 dbu long and turns down to a tenth of a degree. They are where a
shrink used to leave the input: ``sized(-0.15)`` of the 11-vertex cut came
back as four polygons, three of them needles up to a micron OUTSIDE the
shape, and its opening by 0.2 um as a 1.27 um^2 polygon where the
reference has nothing.

THE OPERATIONS ARE THE PHOTONICS DECK'S: grow 0.05, shrink 0.15, closing
0.15 (and closing minus the input, what PH.SZ3 reports), opening 0.2.

THE ANSWER IS THE REFERENCE'S FLAT SIZING, stored whole -- count, area,
box AND the polygons -- because on a curve the comparison is geometric:
the offset is irrational, and the reference's merge and this union may
put a snapped vertex a dbu apart. So a result must have the reference's
polygon COUNT exactly, and its XOR with the stored polygons must vanish
once every sliver at most one dbu wide is waived -- the gate's own
tolerance, applied on the doubled grid exactly as the gate applies it. A
shrink must also lie inside its input, which holds for any tolerance.

THEY HOLD THE C++ ROUTE'S OWN SIZER (``bridge/sizer.cpp``), the only
sizer the engine has: release 1.2.0's Python sloped sizing (the known F1,
whose fix was parked) was removed with its bodies.

A TWO-STEP ANSWER (closing, opening) IS JUDGED PER STEP:
each step within one dbu of the reference's own sizing of the SAME input
-- the cut for step one, this sizer's step-one answer for step two. The
cases in TWO_STEP_ON_A_CURVE stay strict
expected failures: the reference's own second step moves beyond one dbu
when its first-step answer moves by one dbu, so a stored two-step answer
asks for the reference's step-one VERTICES, not a step within the gate.
"""

import json
import os

import klayout.db as kdb
import pytest

import _cmdbuilders as cb
from davinci import settings

with open(os.path.join(cb.DATA, "sized_sloped", "klayout_0_30_9.json"),
          encoding="utf-8") as _fh:
    ORACLE = json.load(_fh)

ANSWERS = {(a["case"], a["op"]): a for a in ORACLE["answers"]}

# THE STORED TWO-STEP ANSWERS THAT DEMAND THE REFERENCE'S STEP-ONE
# VERTICES: every step of each is within one dbu of the
# reference on the same input (test_each_step_of_a_two_step_answer), but
# the reference's second step amplifies a one-dbu change of its input
# beyond one dbu. The ``closing_minus_input`` rows are the same thing in
# another form: the sub-dbu slivers between a closing and its input are
# counted, and their number depends on where each vertex was snapped.
# STRICT: a change that makes one of them pass is noticed. ring_short's
# ``closing_minus_input`` passes since the boolean keeps a sliver that is a
# triangle with two vertices a unit apart (Clipper2 patch 0004): the
# reference counts those slivers too.
# ring_sz2's closing passes since a growth settles its concave loops on the
# grid before the union (the sizer's pixel noding): its step-one vertices
# are the reference's own there.
# SINCE THE MERGE SNAPS AS KLAYOUT DOES (decision 309, 07 Dec 2026; geometry/
# merge_snap.hpp: a vertex within half a dbu of a sloped edge is cut into
# it before the union): ring_seg's and ring_sz2's openings are KLayout's
# exactly and left this set. Two of ring_seg's difference pieces now
# touch at (3915, 20707) and belong to one merged polygon.
# THE REFERENCE IS KLAYOUT 0.30.9 AGAIN (15 Dec 2026): the stored answers
# are the live wheel's and the straight band is 0.30.9's (a fixed sine);
# ring_seg's and ring_sz2's closing minus input are the stored answers
# again, ring_sz4's stays strict.
TWO_STEP_ON_A_CURVE = {("ring_sz4", "closing_minus_input")}

_STEP_ONE_VERTICES = pytest.mark.xfail(
    strict=True,
    reason="KI-U-01 (docs/KNOWN_DIFFERENCES.md): two-step on a curve: the reference's own "
           "second step is not stable under a 1-dbu change of its input")

TWO_STEP = sorted(key for key, a in ANSWERS.items()
                  if len(a["steps_dbu"]) == 2)

# THE SAME CUTS UNDER TWO ANISOTROPIC SIZINGS -- an elliptic pen wider
# than tall growing, a narrower one shrinking. The reference's flat
# answers, stored whole as above (KLayout 0.30.9,
# ``Region.sized(dx, dy, 2)``).
with open(os.path.join(cb.DATA, "sized_sloped",
                       "klayout_0_30_9_anisotropic.json"),
          encoding="utf-8") as _fh:
    ANISOTROPIC = {(a["case"], a["op"]): a
                   for a in json.load(_fh)["answers"]}


# THE ROUTE IS THE HOST: the C++ sizer has no device path, so a device
# trace judges every test here by design rather than as a dropped device.
pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpp():
    """The C++ route on a CPU run for each test, the session's afterwards.

    Yields
    ------
    None
        Nothing.

    Notes
    -----
    THE DEVICE IS PINNED TOO, as ``test_cpproute.py`` pins it: these are
    the route's cases, and a GPU run answers them on the host the same way
    (``test_cpproute_device.py``).
    """
    before = settings.device
    settings.device = "cpu"
    yield
    settings.device = before


def _layer(case, root, container):
    """One cut, written in one container and read back.

    Parameters
    ----------
    case : str
        The cut's name.
    root : str
        The test's temporary directory.
    container : str
        ``"gds"`` or ``"oas"``.

    Returns
    -------
    davinci.layer.Layer
        Its layer 1/0.
    """
    fixture = {"dbu_per_um": ORACLE["dbu_per_um"], "top": ORACLE["top"],
               "rings": ORACLE["cases"][case]}
    return cb.opened(fixture, root, container).read_layer(*ORACLE["layer"])


def _region(polygons):
    """Point lists as a region of the reference's.

    Parameters
    ----------
    polygons : list
        Point lists in dbu.

    Returns
    -------
    klayout.db.Region
        The polygons, merged.
    """
    region = kdb.Region()
    for points in polygons:
        region.insert(kdb.Polygon([kdb.Point(*p) for p in points]))
    return region.merged()


def _rows(layer):
    """A result layer's rows as point lists.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer.

    Returns
    -------
    list
        One point list per row.
    """
    import numpy as np

    x, y, sizes, _ = layer.row_vertices()
    x, y = np.asarray(x).tolist(), np.asarray(y).tolist()
    out, at = [], 0
    for n in np.asarray(sizes).tolist():
        out.append(list(zip(x[at:at + n], y[at:at + n])))
        at += n
    return out


def _sized(layer, answer):
    """The answer's operation, applied to the cut.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The cut's layer.
    answer : dict
        The stored answer.

    Returns
    -------
    davinci.layer.Layer
        The result.
    """
    got = layer
    for step in answer["steps_dbu"]:
        got = got.sized(step / ORACLE["dbu_per_um"])
    return got - layer if answer["minus_input"] else got


@pytest.fixture(params=cb.CONTAINERS)
def container(request):
    """Each container in turn.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Carries the container name.

    Returns
    -------
    str
        ``"gds"`` or ``"oas"``.
    """
    return request.param


@pytest.mark.parametrize("key", [
    pytest.param(key, id="-".join(key),
                 marks=[_STEP_ONE_VERTICES] if key in TWO_STEP_ON_A_CURVE else [])
    for key in sorted(ANSWERS)])
def test_the_reference_answer(key, container, tmp_path):
    """Count exact, geometry within one dbu."""
    answer = ANSWERS[key]
    want = _region(answer["polygons"])
    # The oracle records the merged region. A boolean difference can store
    # separate rows for pieces that meet at a single snapped vertex.
    result = _sized(_layer(key[0], str(tmp_path), container), answer)
    rows = _rows(result.merged())
    assert len(rows) == answer["count"]
    xor = _region(rows) ^ want
    # THE GATE'S TOLERANCE: on the doubled grid a 1-dbu opening waives
    # exactly the slivers at most one dbu wide.
    assert xor.transformed(kdb.ICplxTrans(2)).sized(-1).is_empty(), \
        f"{key}: {xor.area()} dbu^2 off beyond one dbu"


def _within_one_dbu(got, want, label):
    """The gate's test on two merged regions: same count, XOR within 1 dbu.

    Parameters
    ----------
    got, want : klayout.db.Region
        Merged regions, this sizer's and the reference's.
    label : str
        Names the comparison in a failure.
    """
    assert got.count() == want.count(), \
        f"{label}: {got.count()} polygons, the reference {want.count()}"
    xor = got ^ want
    assert xor.transformed(kdb.ICplxTrans(2)).sized(-1).is_empty(), \
        f"{label}: {xor.area()} dbu^2 off beyond one dbu"


@pytest.mark.parametrize("key", TWO_STEP, ids="-".join)
def test_each_step_of_a_two_step_answer(key, container, tmp_path):
    """Step one on the cut, step two on OUR step one: each within one dbu.

    The reference is the live one (``klayout.db``, default corner mode):
    step one is its sizing of the cut, step two its sizing of this
    sizer's step-one answer -- the same input each step was given. A
    regression in either step fails here, whatever the stored two-step
    answer says.
    """
    answer = ANSWERS[key]
    first, second = answer["steps_dbu"]
    cut = _layer(key[0], str(tmp_path), container)
    step_one = cut.sized(first / ORACLE["dbu_per_um"])
    ours_one = _region(_rows(step_one))
    cut_region = _region(r["points"] for r in ORACLE["cases"][key[0]])
    _within_one_dbu(ours_one, cut_region.sized(first, 2).merged(),
                    f"{key} step one")
    ours_two = _region(_rows(step_one.sized(second / ORACLE["dbu_per_um"])))
    _within_one_dbu(ours_two, ours_one.sized(second, 2).merged(),
                    f"{key} step two")


def _opened(region):
    """A region without its parts at most one dbu wide, back on its grid.

    The gate's reading of a marker set: on the doubled grid an opening by
    one removes exactly what is at most one dbu wide.

    Parameters
    ----------
    region : klayout.db.Region
        A merged region.

    Returns
    -------
    klayout.db.Region
        The opened region, merged, on the doubled grid.
    """
    return region.transformed(kdb.ICplxTrans(2)).sized(-1).sized(1).merged()


@pytest.mark.parametrize("case", sorted(ORACLE["cases"]))
def test_closing_minus_input_as_the_gate_reads_it(case, container, tmp_path):
    """``closing - input`` within one dbu, counted after the 1-dbu opening.

    The stored rows count sub-dbu slivers, whose number follows where each
    vertex was snapped (they are strict expected failures above); what the
    gate reads of them -- the geometry within one dbu, and the polygons
    wider than one dbu -- must match.
    """
    answer = ANSWERS[(case, "closing_minus_input")]
    got = _region(_rows(_sized(_layer(case, str(tmp_path), container),
                               answer)))
    want = _region(answer["polygons"])
    xor = got ^ want
    assert xor.transformed(kdb.ICplxTrans(2)).sized(-1).is_empty(), \
        f"{case}: {xor.area()} dbu^2 off beyond one dbu"
    assert _opened(got).count() == _opened(want).count()


@pytest.mark.parametrize("key", sorted(ANISOTROPIC), ids="-".join)
def test_the_reference_answer_anisotropic(key, container, tmp_path):
    """Two distances: count exact, geometry within one dbu."""
    answer = ANISOTROPIC[key]
    dist_x, dist_y = (d / ORACLE["dbu_per_um"] for d in answer["dist_dbu"])
    layer = _layer(key[0], str(tmp_path), container)
    rows = _rows(layer.sized(dist_x, dist_y))
    assert len(rows) == answer["count"]
    xor = _region(rows) ^ _region(answer["polygons"])
    assert xor.transformed(kdb.ICplxTrans(2)).sized(-1).is_empty(), \
        f"{key}: {xor.area()} dbu^2 off beyond one dbu"


@pytest.mark.parametrize("case", sorted(ORACLE["cases"]))
def test_a_shrink_stays_inside_its_input(case, container, tmp_path):
    """The defect itself: what a shrink returns lies inside its input."""
    layer = _layer(case, str(tmp_path), container)
    got = _region(_rows(layer.sized(-0.15)))
    assert (got - _region(r["points"] for r in ORACLE["cases"][case])
            ).is_empty()
