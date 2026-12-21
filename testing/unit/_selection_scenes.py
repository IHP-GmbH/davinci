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
"""Scenes for the selection commands' differential tests against their 67173255 bodies.

A scene is layers 1/0 (the receiver) and 2/0 (the argument) of one layout:

* ``flat``: every row in TOP;
* ``regular``: the rows in LEAF, placed plain, mirrored, turned and as a turned 2 x 2
  array (unit quarter turns only);
* ``oblique``: LEAF placed at 30, 45 (mirrored), 137 and 0 degrees, its 1/0 rows apart
  from each other (``cell_frame_rows`` certifies it: the cell-frame measures answer);
* ``magnified``: LEAF placed twice at magnification 2 and twice plain (a raw read's
  measures go by occurrence class: ``frame_filter``, generated rows where they differ);
* ``rectilinear``: placed as ``regular``, its 1/0 rows rectilinear and apart (no triangle,
  nothing shared), so a union of them stays in its cells (``clean_union``).

1/0 holds a box, a square, a sloped triangle, a donut (one hole) and an L; outside
``oblique`` and ``rectilinear`` also a repeated square and two abutting boxes (one
rectangle once merged).
2/0 holds, beside them, a box across the box, one equal to the square, one in the donut's
hole, one across the L and one apart; and in TOP a box over the origin and one over the
triangle of one unturned image only (its images disagree on ``inside``). 3/0 holds one
small box apart, the second operand of :func:`clean_union`; 5/0 two labels.
Width 64 writes OASIS with a far box on 99/0, so the run's coordinates are int64.

A receiver is 1/0 merged or ``raw()``, with or without a payload (a numeric and a string
property column and net ids per row). :func:`outcomes` lists each command's answer as
data -- its kind, its report markers IN ORDER with their properties, its net ids, whether
it kept the receiver's net frame -- or the error's class and text, so two runs (the
current bodies, then the reference bodies patched in) compare exactly. A command's
arguments may name :data:`OTHER` (2/0, raw when the receiver is) or :data:`OTHER_EDGES`
(its edges).
"""

import functools
from collections import Counter

import klayout.db as kdb
import numpy as np

import davinci

#: Rows of every scene, apart from each other.
BOXES = ((0, 0, 2000, 1000), (4000, 0, 5000, 1000))
RINGS = (((7000, 0), (7500, 1500), (8000, 0)),
         ((14000, 0), (14000, 2000), (15000, 2000), (15000, 1000), (16000, 1000), (16000, 0)))
DONUT = ((10000, 0, 13000, 3000), (11000, 1000, 12000, 2000))
#: Rows sharing points, outside the oblique scene: a repeated square and two abutting boxes.
SHARED = ((4000, 0, 5000, 1000), (17000, 0, 18000, 1000), (18000, 0, 19000, 1000))
#: The argument layer 2/0 beside the rows, and its boxes in TOP: one over the origin, one over
#: the triangle (in ``rectilinear``, the box) of ONE unturned image only (so the images of that
#: row disagree on ``inside``).
ARGUMENT = ((500, 500, 1500, 1500), (4000, 0, 5000, 1000), (11200, 1200, 11800, 1800),
            (14500, 1500, 15500, 2500), (24000, 0, 25000, 1000))
TOP_ARGUMENTS = {"flat": (6900, -100, 8100, 1600), "regular": (6900, -100, 8100, 1600),
                 "oblique": (156900, -100, 158100, 1600), "magnified": (6900, 19900, 8100, 21600),
                 "rectilinear": (-100, -100, 2100, 1100)}
TOP_ARGUMENT = (-1000, -1000, 100, 100)
#: 3/0: the second operand of :func:`clean_union`, apart from everything.
UNION_OPERAND = (21000, 0, 21010, 10)
#: 5/0: two labels beside the rows (a text layer: ``read_labels(5, 0)``).
LABELS = (("A", 100, 100), ("B", 4500, 500))

PLACEMENTS = {
    "regular": ((kdb.ICplxTrans(1, 0, False, 0, 0),), (kdb.ICplxTrans(1, 0, True, 0, 10000),),
                (kdb.ICplxTrans(1, 90, False, 40000, 0),),
                (kdb.ICplxTrans(1, 180, False, 70000, 0), kdb.Vector(25000, 0), kdb.Vector(0, 25000), 2, 2)),
    "oblique": ((kdb.ICplxTrans(1, 30, False, 0, 0),), (kdb.ICplxTrans(1, 45, True, 50000, 0),),
                (kdb.ICplxTrans(1, 137, False, 100000, 0),), (kdb.ICplxTrans(1, 0, False, 150000, 0),)),
    "magnified": ((kdb.ICplxTrans(2, 0, False, 0, 0),), (kdb.ICplxTrans(2, 0, False, 60000, 0),),
                  (kdb.ICplxTrans(1, 0, False, 0, 20000),), (kdb.ICplxTrans(1, 0, False, 60000, 20000),)),
}
PLACEMENTS["rectilinear"] = PLACEMENTS["regular"]

#: The net frame every payload carries: an answer that keeps it keeps this object.
NET_FRAME = object()


class _Argument:
    """A placeholder in a command's arguments, bound per run by :func:`outcomes`."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


OTHER, OTHER_EDGES = _Argument("<2/0>"), _Argument("<2/0 edges>")


def write_scene(tmp_path, plan, width):
    """Write the scene's layout.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Where.
    plan : str
        ``flat``, ``regular``, ``oblique`` or ``magnified``.
    width : int
        32 (GDS) or 64 (OASIS, int64 coordinates).

    Returns
    -------
    pathlib.Path
        The file.
    """
    layout = kdb.Layout()
    layout.dbu = 0.001
    top = layout.create_cell("TOP")
    cell = top if plan == "flat" else layout.create_cell("LEAF")
    shapes = cell.shapes(layout.layer(1, 0))
    for box in BOXES + (() if plan in ("oblique", "rectilinear") else SHARED):  # loop-ok: fixture rows
        shapes.insert(kdb.Box(*box))
    for ring in RINGS[1:] if plan == "rectilinear" else RINGS:  # loop-ok: fixture rows
        shapes.insert(kdb.Polygon([kdb.Point(*p) for p in ring]))
    donut = kdb.Polygon(kdb.Box(*DONUT[0]))
    donut.insert_hole(kdb.Box(*DONUT[1]))
    shapes.insert(donut)
    for box in ARGUMENT:  # loop-ok: fixture rows
        cell.shapes(layout.layer(2, 0)).insert(kdb.Box(*box))
    for box in (TOP_ARGUMENT, TOP_ARGUMENTS[plan]):  # loop-ok: two boxes
        top.shapes(layout.layer(2, 0)).insert(kdb.Box(*box))
    cell.shapes(layout.layer(3, 0)).insert(kdb.Box(*UNION_OPERAND))
    for text, x, y in LABELS:  # loop-ok: fixture labels
        cell.shapes(layout.layer(5, 0)).insert(kdb.Text(text, kdb.Trans(kdb.Vector(x, y))))
    for trans, *array in PLACEMENTS.get(plan, ()):  # loop-ok: fixture placements
        top.insert(kdb.CellInstArray(cell.cell_index(), trans, *array))
    if width == 64:
        top.shapes(layout.layer(99, 0)).insert(kdb.Box(1 << 30, 0, (1 << 30) + 10, 10))
    path = tmp_path / (f"{plan}.oas" if width == 64 else f"{plan}.gds")
    layout.write(str(path))
    return path


def receiver(path, raw=False, payload=False):
    """Layer 1/0 of a scene.

    Parameters
    ----------
    path : pathlib.Path
        The scene.
    raw, payload : bool
        As :func:`dressed`.

    Returns
    -------
    Layer
        The receiver.
    """
    return dressed(davinci.Layout(str(path), top_cell="TOP").read_layer(1, 0), raw, payload)


def dressed(layer, raw=False, payload=False):
    """A read as a receiver.

    Parameters
    ----------
    layer : Layer
        The read.
    raw : bool
        Take ``raw()`` (rows as drawn).
    payload : bool
        Attach a property table (numeric ``A``, string ``S``) and net ids, one per row, and
        :data:`NET_FRAME`.

    Returns
    -------
    Layer
        The receiver.
    """
    from davinci.props import Props

    if raw:
        layer = layer.raw()
    if payload:
        props = Props(layer.size)
        props.put("A", np.arange(layer.size, dtype=np.float64) + 1.0)
        props.put("S", np.array([f"s{k}" for k in range(layer.size)], dtype=object))  # loop-ok: fixture
        layer._props = props
        layer._net = np.arange(layer.size, dtype=np.int64) + 10
        layer._net_frame = NET_FRAME
    return layer


def outcome(call):
    """One command's answer as comparable data.

    Parameters
    ----------
    call : callable
        Runs the command.

    Returns
    -------
    tuple
        ``(kind, markers, nets, kept_frame)`` -- the report markers in order, each with its
        sorted property values (``hiercorpus.compare.marker_rows``: placed through the
        file's own placements, so deep answers list too) -- or ``(kind, value)`` for an
        answer that is no layer, or ``("raised", class, text)``.
    """
    from hiercorpus.compare import marker_rows

    try:
        answer = call()
        if not hasattr(answer, "lay_type"):
            return ("value", answer)
        if answer.lay_type.removesuffix("_ref") == "text":
            return (answer.lay_type,) + text_rows(answer)
        nets = getattr(answer, "_net", None)
        return (answer.lay_type, marker_rows(answer, properties=True),
                None if nets is None else np.asarray(nets).tolist(),
                getattr(answer, "_net_frame", None) is NET_FRAME)
    except Exception as error:  # the outcome IS the class and the text
        return ("raised", type(error).__name__, str(error))


def text_rows(answer):
    """A label answer's rows (the report parser has no labels): strings, positions, owners, in order.

    Parameters
    ----------
    answer : Layer
        A text layer or reference (``text_array`` gathers a reference's rows).

    Returns
    -------
    tuple
        ``(strings, x, y, cell_trans_id)`` as lists.
    """
    arr = answer.text_array
    return (list(arr.text),) + tuple(np.asarray(c).tolist() for c in (arr.x, arr.y, arr.cell_trans_id))  # loop-ok


def clean_union(layout):
    """1/0 grown by 1 dbu, united with 3/0: on a deep layout, a clean deep owner (``deep_clean_owner``).

    Parameters
    ----------
    layout : davinci.Layout
        The scene, opened.

    Returns
    -------
    Layer
        The union, as the deep route answers it (in its cells where it can).
    """
    return layout.read_layer(1, 0).sized(0.001) | layout.read_layer(3, 0)


def outcomes(path, commands, raw=False, payload=False, *, make=None, other_payload=False):
    """Every command's :func:`outcome` on ONE receiver of the scene, in order.

    Parameters
    ----------
    path : pathlib.Path
        The scene.
    commands : sequence
        ``(name, args)`` pairs; ``name`` is the receiver's method; :data:`OTHER` and
        :data:`OTHER_EDGES` in ``args`` stand for 2/0 of the same layout (raw when ``raw``)
        and its edges.
    raw, payload : bool
        As :func:`dressed`.
    make : callable, optional
        ``make(layout)`` gives the receiver instead (e.g. :func:`clean_union`).
    other_payload : bool
        Give 2/0 a payload too.

    Returns
    -------
    dict
        ``"name args"`` to its outcome.
    """
    layout = davinci.Layout(str(path), top_cell="TOP")
    layer = dressed(layout.read_layer(1, 0), raw, payload) if make is None else make(layout)
    other = dressed(layout.read_layer(2, 0), raw, other_payload)
    return {f"{name} {args}": outcome(functools.partial(_run, layer, name, args, other))
            for name, args in commands}  # loop-ok: the command list


def calls_outcomes(path, calls_of):
    """Every call's :func:`outcome` on one opened scene, in order.

    Parameters
    ----------
    path : pathlib.Path
        The scene.
    calls_of : callable
        ``calls_of(layout)`` gives ``{name: callable}`` over the opened layout.

    Returns
    -------
    dict
        ``name`` to its outcome.
    """
    calls = calls_of(davinci.Layout(str(path), top_cell="TOP"))
    return {name: outcome(call) for name, call in calls.items()}  # loop-ok: the calls


def _run(layer, name, args, other):
    """``layer.name(*args)`` with :data:`OTHER` / :data:`OTHER_EDGES` bound to ``other`` / its edges.

    Returns
    -------
    object
        The command's answer.
    """
    bound = [other if a is OTHER else other.to_edges() if a is OTHER_EDGES else a for a in args]  # loop-ok: args
    return getattr(layer, name)(*bound)


def spy(patch, cls, names):
    """Count the calls of ``cls``'s methods ``names``, and how many gave an answer.

    Parameters
    ----------
    patch : pytest.MonkeyPatch
        Undoes the wrapping.
    cls : type
        The class holding the methods.
    names : sequence of str
        The methods.

    Returns
    -------
    collections.Counter
        ``name`` -> calls; ``name + " answered"`` -> calls whose answer was not None (nor a
        tuple of Nones).
    """
    counts = Counter()
    for name in names:  # loop-ok: a few methods
        patch.setattr(cls, name, _counting(getattr(cls, name), name, counts))
    return counts


def _counting(real, name, counts):
    """``real``, counting its calls and answers into ``counts``.

    Returns
    -------
    callable
        The wrapper.
    """
    @functools.wraps(real)
    def call(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        counts[name] += 1
        empty = out is None or (isinstance(out, tuple) and all(v is None for v in out))  # loop-ok: a pair
        counts[name + " answered"] += not empty
        return out
    return call
