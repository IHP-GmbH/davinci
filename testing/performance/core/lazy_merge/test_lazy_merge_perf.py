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
"""Benchmark: the interaction walk over the five bench subjects.

The walk is :meth:`Layer.find_polygon_interactions` -- the map a lazy
merge reads, built by the C++ hierarchy index -- so the group keeps the
name of the merge it was first written for.

NOT collected by an ordinary ``pytest`` run. See ``testing/conftest.py``
for the switch; in short::

    pytest --performance --perf-group=core/lazy_merge
    pytest --performance --perf-group=core/lazy_merge -k basilisk
    pytest --performance --perf-group=core/lazy_merge --perf-heavy

WHY THIS ONE DOES NOT USE ``DATASET_PATH``. A kernel that takes polygon
columns and knows nothing about cells is measured on the stored FLAT
arrays. This one measures the opposite half: a walk whose whole cost is
decided by the shape of a hierarchy. A flat array has no hierarchy to
walk, so the subject has to be a LAYOUT -- addressed by
``DAVINCI_LAYOUTS``, which has no default:
the group skips, naming the variable when it is unset and the path when
a subject is absent.

THE FIVE SUBJECTS are the bench set: three GF180MCU caravels, one IHP
SG13G2 (basilisk) and one photonics (ebeam). They are not five sizes of
the same thing -- they differ in the axis this walk is sensitive to:

    caravels    a wide standard-cell hierarchy, orthogonal, arrays of
                vias -- the lattice-band path
    basilisk    the deepest and by far the largest, 1.7 GB of GDS
    ebeam       111,587 cells and ~90 edges per polygon, 69.8% of them
                non-Manhattan -- the sloped push-down

WHAT IS ASSERTED, AND WHY THAT IS THE POINT HERE. A benchmark that
asserts nothing measures a walk that may be wrong, so every cell
re-checks the invariants that hold whatever the design is: ordered and
distinct pairs, indices inside the layer, no polygon paired with itself,
and -- the one with teeth -- that two polygons stored in ONE cell are
never called interacting when their stored boxes do not even touch.
Those run at corpus scale, where the unit fixtures cannot reach.

THAT LAST ONE HOLDS ONLY WHERE THE CELL IS PLACED ONCE, and saying so is
a correction rather than a weakening: two placements of a cell put its
one stored frame in two places, so two of its rings CAN meet across the
placements with their stored boxes far apart. Nothing found such a pair
until sibling promotion landed, which is why the unrestricted form held
by accident for as long as it did. A run in which the restricted check
examines nothing at all is refused outright -- see
:func:`test_the_interaction_walk`.

The TIMING is recorded rather than gated; see the note on ``RATIO_CAP``
for the measured reason. One call, no warm-up, no repeats: nothing here
is small enough for per-call overhead to matter, and repeating would
only measure the same data-dependent walk again.

MEMORY is ``ru_maxrss`` HIGH-WATER, which is a property of the process
and not of the cell -- it is recorded per cell for the shape of the
curve, and only the run's final figure is meaningful as a peak.
"""

import json
import os
import resource
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))

# The corpus lives OUTSIDE the repository. Layouts never go inside it,
# and no path to it is written here: a run without the variable skips,
# naming it.
DAVINCI_LAYOUTS = os.environ.get("DAVINCI_LAYOUTS", "")

# The conductor stacks, from the decks -- the same lists the bench script
# carries, because a second copy that drifts is worse than a duplicate
# that does not.
GF180 = ("33/0", "34/0", "35/0", "36/0", "38/0",
         "42/0", "40/0", "46/0", "41/0", "81/0")
IHP = ("6/0", "8/0", "19/0", "10/0", "29/0", "30/0", "49/0",
       "50/0", "66/0", "67/0", "125/0", "126/0", "133/0", "134/0")
PHOTONICS = ("1/0", "68/0", "1/10", "998/0", "1/99", "10/0", "81/0",
             "99/0", "200/0")

SUBJECTS = {
    "caravel_1800105a": (f"{DAVINCI_LAYOUTS}/gf180mcu/mpw0/"
                         f"caravel_1800105a.oas", GF180, False),
    "caravel_180056c6": (f"{DAVINCI_LAYOUTS}/gf180mcu/mpw0/"
                         f"caravel_180056c6.oas", GF180, False),
    "caravel_180045d6": (f"{DAVINCI_LAYOUTS}/gf180mcu/mpw0/"
                         f"caravel_180045d6.oas", GF180, False),
    # OPT-IN. Its 1/0 alone is 669 K polygons at ~70 edges each with
    # 69.8% of those edges sloped, which is the exact-hit test's worst
    # case and takes longer than every other subject in this file put
    # together. Left in the default set it turned the battery's gate
    # into a 300 s timeout kill.
    "ebeam_2024_05": (f"{DAVINCI_LAYOUTS}/photonics/siepic_openebl_2024_05/"
                      f"merge_EBeam_2024_05_18.oas", PHOTONICS, True),
    # OPT-IN: 1.7 GB of GDS and the deepest hierarchy in the set. It is an
    # order of magnitude past the rest on both axes, which is exactly what
    # --perf-heavy is for.
    "basilisk": (f"{DAVINCI_LAYOUTS}/ihp130/hier/curated/TO_May2024_gds/"
                 f"basilisk.gds", IHP, True),
}

REFERENCE_PATH = os.path.join(HERE, "reference_lazy_merge.json")
REFERENCE = (json.load(open(REFERENCE_PATH, encoding="utf-8"))
             if os.path.exists(REFERENCE_PATH) else {})

# WHAT THIS BENCHMARK IS FOR, given what was measured.
#
# The timings here are NOT a tripwire, and the numbers below say why.
# Two runs of the identical cells, minutes apart on the same machine,
# on the three caravels:
#
#     1800105a 36/0     6.271 s   then   0.790 s
#     180045d6 34/0     4.013 s   then   8.992 s
#     180056c6 34/0     5.807 s   then   4.490 s
#
# Eight-fold on one cell. It is not the walk: the interaction kernel
# sizes its memory slabs from FREE MEMORY, so the same call does
# genuinely different work depending on what else has run. A ratio gate
# tight enough to catch a regression here would fire on the page cache.
#
# So the value of this file is the OTHER two things: the measurements it
# records, and the invariants it asserts at corpus scale, where the unit
# fixtures cannot reach. The ratio check below is kept for the case it
# can still see -- a cell that was seconds and became tens of them --
# and is deliberately blind to everything smaller.
#
# THE NUMBERS TO READ are the bench script's, not these: it runs the
# subjects SERIALLY under a capped runner on a quiet machine, and reproduces to
# within a few percent.
RATIO_CAP = 5.0

# Below this a cell is not compared at all. Measured, not chosen: the
# spread above lives entirely under two seconds of reference.
RATIO_FLOOR_S = 2.0


def _results_path():
    """Where a run writes its measurements.

    Returns
    -------
    str
        A path under ``DAVINCI_TEST_TMP``, never inside the repository.
    """
    import _runtemp

    return os.path.join(_runtemp.TEST_TMP, "lazy_merge_results.json")


def _peak_gb():
    """This process's peak RSS so far, in GiB.

    Returns
    -------
    float
        ``ru_maxrss`` is in kilobytes on linux.
    """
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def _record(row):
    """Append one measurement to the run's results file.

    Parameters
    ----------
    row : dict
        The cell's measurement.
    """
    path = _results_path()
    got = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            got = json.load(fh)
    got.append(row)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(got, fh, indent=1)


def _check(layer, ia):
    """The invariants that hold whatever the design is.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The layer walked.
    ia : InteractionArray
        Its interactions.

    Returns
    -------
    int
        How many pairs the same-cell check examined. The caller sums it
        over a subject's layers and refuses a run where it is zero --
        see :func:`test_the_interaction_walk`.

    Notes
    -----
    A benchmark that asserts nothing measures a walk that may be wrong,
    and a walk that is wrong is usually also FAST -- so these run on
    every cell, at full corpus size, where the unit fixtures cannot.

    THE SAME-CELL CHECK IS THE ONE WITH TEETH. Two polygons stored in
    ONE cell are in one frame already, so if they interact their STORED
    boxes must overlap -- no transform, no hierarchy, nothing to argue
    about. It is the only property of the answer that can be verified
    at corpus scale without an oracle, and it fails loudly if the group
    keys ever stop separating cells.

    ONLY WHERE THE CELL IS PLACED ONCE, and this is a correction. The
    reasoning above is sound for a cell with one placement and FALSE for
    a cell with two: two placements put one stored frame in two
    different places, so two rings of that cell can meet ACROSS the
    placements while their stored boxes sit far apart. Nothing carried
    that pair before sibling promotion existed -- a downward walk cannot
    reach sideways -- so the invariant held by accident, and promotion
    landing made it wrong: 652 pairs on every caravel, each in a cell
    placed between 6 and 990 times, none of them a defect.

    Restricting to singly-placed cells keeps the teeth rather than
    dropping the check: the TOP cell is singly placed by definition and
    carries most of a design's own geometry, and a group key that
    stopped separating cells would still fail here loudly.
    """
    a = np.asarray(ia.pid_1).astype(np.int64)
    b = np.asarray(ia.pid_2).astype(np.int64)
    assert a.size == b.size
    if not a.size:
        return 0
    assert bool((a < b).all()), "pairs are not ordered, or one is a self-pair"
    assert int(a.min()) >= 0 and int(b.max()) < layer.size, \
        "a pair indexes a polygon this layer does not have"

    ct = _variant_of(layer)
    same = np.flatnonzero((ct[a] == ct[b]) & _placed_once(layer)[a])
    if not same.size:
        return 0
    box = _stored_boxes(layer)
    u, v = a[same], b[same]
    apart = ((box[2][u] < box[0][v]) | (box[2][v] < box[0][u])
             | (box[3][u] < box[1][v]) | (box[3][v] < box[1][u]))
    assert not bool(apart.any()), (
        f"{int(apart.sum())} pair(s) stored in ONE cell, and that cell is "
        f"placed ONCE, have stored boxes that do not even touch -- one "
        f"frame, one placement, so this is not a transform question")
    return int(same.size)


def _placed_once(layer):
    """Per polygon: is its cell placed exactly once in the design.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The layer.

    Returns
    -------
    numpy.ndarray
        bool, indexed like the polygon columns.

    Notes
    -----
    WHY THE SAME-CELL CHECK NEEDS IT: see :func:`_check`. A cell placed
    twice holds one stored frame that appears in two places, so two of
    its rings may interact across the two placements with their stored
    boxes nowhere near each other.
    """
    from davinci.layer import flat_multiplicity

    plan = layer._flatten_plan()                     # noqa: SLF001
    once = np.asarray(flat_multiplicity(plan)) == 1
    return once[np.asarray(plan["cell_of"]).astype(np.int64)][
        _variant_of(layer)]


def _variant_of(layer):
    """The owning variant of each polygon, as an int64 column.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The layer.

    Returns
    -------
    numpy.ndarray
        int64, one per polygon.
    """
    return np.asarray(layer.polygon_array.cell_trans_id).astype(np.int64)


def _stored_boxes(layer):
    """Per-polygon boxes over the layer's stored vertices.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The layer.

    Returns
    -------
    tuple of numpy.ndarray
        The four box columns ``(xmin, ymin, xmax, ymax)``, at the run's
        coordinate width.
    """
    x, y = np.asarray(layer.x), np.asarray(layer.y)
    sizes = np.asarray(layer.sizes).astype(np.int64)
    starts = np.cumsum(sizes) - sizes
    return (np.minimum.reduceat(x, starts), np.minimum.reduceat(y, starts),
            np.maximum.reduceat(x, starts), np.maximum.reduceat(y, starts))


def _ratio_check(name, tag, wall):
    """Compare one cell against its stored reference.

    Parameters
    ----------
    name : str
        Subject.
    tag : str
        Layer.
    wall : float
        Measured seconds.

    Notes
    -----
    Absent reference: nothing to compare, and the measurement is still
    recorded -- that is how a reference gets taken in the first place.
    """
    ref = REFERENCE.get(name, {}).get(tag)
    if ref is None or ref < RATIO_FLOOR_S:
        return
    assert wall <= ref * RATIO_CAP, (
        f"{name} {tag}: the interaction walk took {wall:.3f}s against a "
        f"stored {ref:.3f}s -- {wall / ref:.1f}x. See "
        f"{os.path.basename(REFERENCE_PATH)}; a reference is refreshed "
        f"deliberately, not to make a run pass.")


@pytest.mark.parametrize("name", sorted(SUBJECTS))
def test_the_interaction_walk(name, request):
    """Walk every conductor layer of one subject, timed per layer.

    Parameters
    ----------
    name : str
        Subject name.
    request : pytest.FixtureRequest
        For ``--perf-heavy``.

    Notes
    -----
    ONE LAYER AT A TIME, read then walked then forgotten -- the
    lifecycle a deck uses.

    THAT NO LONGER BOUNDS THE PEAK TO ONE LAYER. Forgetting an ORIGINAL
    is a shadow delete: its rows are kept because reference layers
    resolve against them, so nothing is returned to the OS until the
    layout itself goes. The peak across a subject is now the SUM of its
    layers. What still helps is that the interaction map and every
    transient of the walk are released per layer, which is the larger
    half on any layer big enough to matter.
    """
    import davinci

    path, layers, heavy = SUBJECTS[name]
    if heavy and not request.config.getoption("--perf-heavy"):
        pytest.skip(f"{name} is opt-in: --perf-heavy")
    if not DAVINCI_LAYOUTS:
        pytest.skip("DAVINCI_LAYOUTS is not set: it names the folder the "
                    "bench subjects are read from")
    if not os.path.exists(path):
        pytest.skip(f"subject not found under DAVINCI_LAYOUTS="
                    f"{DAVINCI_LAYOUTS}: {path}")

    t0 = time.monotonic()
    layout = davinci.Layout(path)
    open_s = time.monotonic() - t0

    seen = 0
    for tag in layers:                                  # loop-ok: layers
        ln, _, dt = tag.partition("/")
        seen += _one_layer(name, layout, int(ln), int(dt or 0), tag, open_s)
        open_s = 0.0
    # NOT VACUOUS. The same-cell check only applies where a cell is
    # placed once (see `_check`), and on a layer whose every cell is
    # placed many times it examines nothing at all -- 0 of 1,109
    # same-cell pairs on `caravel_1800105a` 33/0. Summed over a
    # subject's layers it must still be looking at something, or the
    # restriction has quietly turned the gate off.
    assert seen > 0, (
        f"{name}: the same-cell check examined no pairs on any layer -- "
        f"it is passing because it is vacuous, not because the walk is "
        f"right")


def _one_layer(name, layout, ln, dt, tag, open_s):
    """Read, walk, check and record one layer.

    Parameters
    ----------
    name : str
        Subject.
    layout : davinci.layout.Layout
        The opened layout.
    ln, dt : int
        Layer and datatype.
    tag : str
        ``"<layer>/<datatype>"``.
    open_s : float
        Seconds the open cost, recorded against the first layer only.

    Returns
    -------
    int
        How many pairs the same-cell check examined -- summed by the
        caller so a mask that quietly made it vacuous cannot pass.
    """
    t0 = time.monotonic()
    layer = layout.read_layer(ln, dt)
    read_s = time.monotonic() - t0
    if layer.size == 0:
        layout._forget(ln, dt, "polygon")
        return 0

    t0 = time.monotonic()
    ia = layer.find_polygon_interactions()
    wall = time.monotonic() - t0

    seen = _check(layer, ia)
    _record({"subject": name, "layer": tag, "polygons": int(layer.size),
             "pairs": int(ia.size), "open_s": round(open_s, 3),
             "read_s": round(read_s, 3), "merge_s": round(wall, 3),
             "peak_rss_gb": round(_peak_gb(), 3)})
    del ia, layer
    layout._forget(ln, dt, "polygon")
    _ratio_check(name, tag, wall)
    return seen
