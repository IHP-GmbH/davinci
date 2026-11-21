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
"""The replay machinery the twenty-one whole-row select suites share.

ONE FIXTURE SHAPE, TWENTY-ONE COMMANDS. Each of
``data/<command>/klayout_0_30_9.json`` carries the cases that command
was measured on: the vertex lists that were WRITTEN, the container each
was measured in, and one record per measured selection -- the call, its
arguments, the marker count and the bounding boxes, every one citing the
line of the KLayout 0.30.9 probe log it came from.

NO LAYOUT IS COMMITTED AND NO DATASET LAYOUT IS READ. A case is rebuilt
in the run's temporary directory from its vertex lists, a few hundred
bytes at a time, through the suite's own encoders -- the same two the
corpus was generated with, at OASIS point-list kind 4, so a fixture and
the file the reference measured carry the same rings.

THE CONTAINER IS PART OF THE CASE. Three cases were measured in both
GDS and OASIS and one in both windings as well; the answers agreed every
time, which is a fact about the readers worth keeping rather than
flattening, so each record is replayed in the container it was measured
in.

DEAD ROWS ARE NAMED, NOT HIDDEN. Two cases carry a zero-area ring that
davinci's reader DROPS while decoding and KLayout keeps. The ring stays
in the written geometry -- the file is the file -- and ``case["dead"]``
lists the bboxes it accounts for, so a suite asserts
``davinci == anchor - dead`` instead of pretending the two readers found
the same number of rows.

THE COMPARISON IS A BBOX MULTISET, SORTED. Nothing fixes the reader's
row order, and every case places its subject rows in tiles 100 000 dbu
apart so the reference's merged output is one marker per row.
"""

import json
import os

import numpy as np

from davinci.layer import Layer

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# One box, CW-outer -- the winding the whole relation algebra depends
# on, so a constructed witness matches what the encoders emit.
BOX = [(0, 0), (0, 4000), (4000, 4000), (4000, 0)]

# The commands whose selection takes an argument layer. The rest measure
# one scalar per row and take bounds.
RELATIONS = ("interacting", "not_interacting", "overlapping",
             "not_overlapping", "outside", "not_outside", "not_inside",
             "select_inside", "select_not_inside", "not_covering", "not_in")


def load(command):
    """The committed KLayout 0.30.9 answers for one command.

    Parameters
    ----------
    command : str
        The ``Layer`` method's name.

    Returns
    -------
    dict
        ``{"klayout", "command", "vars", "source", "cases": [...]}``.

    Notes
    -----
    NOT GUARDED WITH A SKIP. The file is committed data and the single
    reference run behind it will not be repeated, so a missing fixture
    is a broken checkout and has to be loud.
    """
    path = os.path.join(DATA, command, "klayout_0_30_9.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def key_of(case):
    """The name one case is replayed under.

    Parameters
    ----------
    case : dict
        A case record.

    Returns
    -------
    str
        ``"<stem>.<container>"`` -- the container is part of the key
        because three cases were measured in two of them.
    """
    return f"{case['stem']}.{case['fmt']}"


def case_of(oracle, stem, fmt="oas"):
    """One case record by stem and container.

    Parameters
    ----------
    oracle : dict
        From :func:`load`.
    stem : str
        The case id.
    fmt : str, optional
        The container.

    Returns
    -------
    dict
        Its record.
    """
    return next(c for c in oracle["cases"]
                if c["stem"] == stem and c["fmt"] == fmt)


def _oasis(case):
    """One case as an OASIS blob.

    Parameters
    ----------
    case : dict
        A case record.

    Returns
    -------
    bytes
        The file, point lists at kind 4 -- the only kind that carries a
        repeated vertex, which two of these cases depend on.
    """
    import _oasisgen

    body = b"".join(_oasisgen.polygon(r["layer"], r["datatype"],
                                      [tuple(p) for p in r["pts"]], kind=4)
                    for r in case["rings"])
    head = (_oasisgen.cellname(case["top"]) + _oasisgen.cell(ref=0)
            + _oasisgen.record(_oasisgen.XYABSOLUTE))
    return _oasisgen.assemble(head + body, unit=case["dbu"])


def _gds(case):
    """One case as a GDSII library.

    Parameters
    ----------
    case : dict
        A case record.

    Returns
    -------
    bytes
        The file, at the case's own database unit.
    """
    import _gdsgen

    body = b"".join(_gdsgen.boundary(r["layer"], r["datatype"],
                                     [tuple(p) for p in r["pts"]])
                    for r in case["rings"])
    return _gdsgen.library(_gdsgen.structure(case["top"], body),
                           user_per_db=1.0 / case["dbu"],
                           metres_per_db=1e-6 / case["dbu"])


def write_case(case, root):
    """One case, written into the run's directory.

    Parameters
    ----------
    case : dict
        A case record.
    root : str
        The run's temporary directory.

    Returns
    -------
    str
        The path written.
    """
    import _layoutgen

    gds = case["fmt"].startswith("gds")
    blob = _gds(case) if gds else _oasis(case)
    name = f"{key_of(case)}.{'gds' if gds else 'oas'}"
    return _layoutgen.write(os.path.join(root, name), blob)


def replay(oracle, root):
    """Every case of one command, rebuilt in the run's directory.

    Parameters
    ----------
    oracle : dict
        From :func:`load`.
    root : str
        The run's temporary directory.

    Returns
    -------
    dict
        ``key_of(case) -> path``.
    """
    return {key_of(c): write_case(c, root) for c in oracle["cases"]}


#: The stored oracles measured in the reference's RAW mode
#: (``merged_semantics=false``, every row alone): a five-vertex box is
#: a non-rectangle there, and the rows of a ratio window are counted
#: one by one. Every other oracle is the reference's merged semantics,
#: which is what a plain read answers here.
RAW_ORACLES = frozenset({"squares", "non_squares", "rectangles",
                         "non_rectangles", "with_area_ratio",
                         "without_area_ratio"})


def operands(paths, case, raw=False):
    """One case's subject and argument, from a freshly opened layout.

    Parameters
    ----------
    paths : dict
        From :func:`replay`.
    case : dict
        A case record.
    raw : bool, optional
        Hand back the layers' ``raw()`` views -- the rows as drawn,
        which is the reference's raw mode. Off by default: a plain
        read answers through its MERGED polygons, as the reference's
        ``input`` does, and that is how most oracles were measured.

    Returns
    -------
    tuple
        The subject layer and the argument layer, or ``None`` for the
        argument when the case is a row filter's.

    Notes
    -----
    ONE LAYOUT PER CALL. A ``Layout`` is mutable state -- a layer read
    populates its tables -- so a shared one would make these tests
    order-dependent.
    """
    from davinci.layout import Layout

    layout = Layout(paths[key_of(case)])
    subject = layout.read_layer(*case["subject"])
    argument = None if case["arg"] is None else layout.read_layer(*case["arg"])
    if raw:
        subject = subject.raw()
        argument = None if argument is None else argument.raw()
    return subject, argument


def boxes(layer):
    """Every row's bbox, as sorted fixture keys.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A polygon layer or a polygon reference.

    Returns
    -------
    list of str
        ``"x0,y0,x1,y1"`` per row, SORTED -- nothing fixes the reader's
        row order and a positional compare would assert something
        untrue.
    """
    out = []
    for i in range(int(layer.size)):
        v = layer.vertices_of(i)
        out.append(f"{int(v[:, 0].min())},{int(v[:, 1].min())},"
                   f"{int(v[:, 0].max())},{int(v[:, 1].max())}")
    return sorted(out)


def run(command, case, answer, paths):
    """One measured selection, replayed through the Layer method.

    Parameters
    ----------
    command : str
        The method's name.
    case : dict
        Its case record.
    answer : dict
        The measured record: ``var``, ``args``, ``n``, ``bboxes``.
    paths : dict
        From :func:`replay`.

    Returns
    -------
    davinci.layer.Layer
        The ``polygon_ref`` the command returns.
    """
    subject, argument = operands(paths, case, raw=command in RAW_ORACLES)
    call = getattr(subject, command)
    if command in RELATIONS:
        return call(argument, *answer["args"])
    return call(*answer["args"])


def answers(oracle):
    """Every measured selection, flat, for one parametrised test.

    Parameters
    ----------
    oracle : dict
        From :func:`load`.

    Returns
    -------
    list of tuple
        ``(case, answer)`` pairs in fixture order.
    """
    return [(c, a) for c in oracle["cases"] for a in c["answers"]]


def ident(pair):
    """A readable pytest id for one ``(case, answer)`` pair.

    Parameters
    ----------
    pair : tuple
        From :func:`answers`.

    Returns
    -------
    str
        Case, container and the probe label.
    """
    case, answer = pair
    return f"{key_of(case)}:{answer['label']}"


def ids(pairs):
    """Ids for a whole parametrisation.

    Parameters
    ----------
    pairs : list of tuple
        From :func:`answers`.

    Returns
    -------
    list of str
        One id per pair.
    """
    return [ident(p) for p in pairs]


def live(case, which="subject"):
    """How many rows davinci's reader gives back on one operand.

    Parameters
    ----------
    case : dict
        A case record.
    which : str, optional
        ``"subject"`` or ``"arg"``.

    Returns
    -------
    int
        The row count, dead rings already excluded.
    """
    pair = case[which]
    if pair is None:
        return 0
    return int(case["live"].get(f"{pair[0]}/{pair[1]}", 0))


def expected_anchor(case):
    """The subject rows davinci should read: the reference's, less dead.

    Parameters
    ----------
    case : dict
        A case record.

    Returns
    -------
    list of str
        Sorted bbox keys.

    Notes
    -----
    THE SUBTRACTION IS THE POINT. A zero-area ring is a row on the
    reference and no row here, so the two anchors differ by exactly the
    rings the reader dropped -- and naming them is what keeps that a
    measured difference rather than an unexplained one.
    """
    dead = list(case["dead"])
    out = []
    for box in case["anchor"]:
        if box in dead:
            dead.remove(box)
            continue
        out.append(box)
    return sorted(out)


def guard_layout(root):
    """A file carrying a polygon, a label and an empty layer.

    Parameters
    ----------
    root : str
        The run's temporary directory.

    Returns
    -------
    str
        The path written.

    Notes
    -----
    A TEXT LAYER IS THE CHEAPEST NON-POLYGON THAT HAS A LAYOUT, which is
    the only way to reach a command's kind refusal from a read: a
    constructed edge layer would be refused earlier, for having no
    layout at all. 99/0 is declared and never drawn, so the same file
    also answers what an empty operand does.
    """
    import _gdsgen
    import _layoutgen

    body = _gdsgen.boundary(1, 0, BOX)
    body += _gdsgen.boundary(2, 0, [(x + 20000, y) for x, y in BOX])
    body += _gdsgen.text(7, 0, 0, 0, "LBL")
    return _layoutgen.write(
        os.path.join(root, "guards.gds"),
        _gdsgen.library(_gdsgen.structure("GUARDS", body)))


def made(rings):
    """A polygon layer built from vertex lists, owning its arrays.

    Parameters
    ----------
    rings : list of list of tuple
        One vertex list per row, first point not repeated.

    Returns
    -------
    davinci.layer.Layer
        A ``polygon`` layer with NO layout behind it, so a command that
        converts a rule value in microns has nothing to convert against.
    """
    pts = [p for ring in rings for p in ring]
    x = np.array([p[0] for p in pts], dtype=np.int32)
    y = np.array([p[1] for p in pts], dtype=np.int32)
    sizes = np.array([len(r) for r in rings], dtype=np.uint32)
    return Layer.from_vertices(1, 0, x, y, sizes)
