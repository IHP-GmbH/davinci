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
"""The halo map's FLAT CONTRACT, by brute force over every image of every stored row.

A layout is described here (cells of boxes on 1/0 and placements: single or
array, any of the eight orientations), written as GDS, and walked in Python
image by image, each image carrying its PLACEMENT PATH -- the (parent cell,
placement record, member) items from the top down. The contract the C++ map
answers (``src/kernel/hier/halo_map.hpp``):

- PAIRS: two different stored rows with images whose boxes come within the
  halo (closed), and two different own rows of any cell -- placed or not --
  within the halo in that cell;
- LATTICE ROWS: two images within the halo whose paths part at a cell into
  two different PLACEMENT items (records, or members of one array): the rows
  (a row with itself included) and that cell.

Rows are matched to the stored rows by cell name and box, so every box of a
cell must be distinct.
"""

import numpy as np

import _gdsgen as g

ROT = {0: (1, 0, 0, 1), 90: (0, -1, 1, 0), 180: (-1, 0, 0, -1), 270: (0, 1, -1, 0)}


def place(child, x, y, angle=0, reflect=False, cols=1, rows=1, col_step=0, row_step=0, array=False):
    """One placement record of a described cell (``array`` writes a 1x1 as an AREF)."""
    return {"child": child, "x": x, "y": y, "angle": angle, "reflect": reflect, "cols": cols,
            "rows": rows, "cs": col_step, "rs": row_step, "array": array or cols * rows > 1}


def library(cells):
    """GDS bytes of ``cells``: a list of ``(name, boxes, placements)``, the top last."""
    body = b""
    for name, boxes, places in cells:                 # loop-ok: test fixture
        el = b"".join(g.boundary(1, 0, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)])  # loop-ok: test
                      for x0, y0, x1, y1 in boxes)
        for p in places:                              # loop-ok: test fixture
            kw = {"reflect": p["reflect"], "angle": float(p["angle"]) if p["angle"] else None}
            if p["array"]:
                el += g.aref(p["child"], p["x"], p["y"], p["cols"], p["rows"], p["cs"], p["rs"], **kw)
            else:
                el += g.sref(p["child"], p["x"], p["y"], **kw)
        body += g.structure(name, el)
    return g.library(body)


def _apply(t, box):
    """A box through a transform ``(a, b, c, d, dx, dy, mirror)``: mirror about x, turn, shift."""
    a, b, c, d, dx, dy, mirror = t
    pts = []
    for px, py in ((box[0], box[1]), (box[2], box[3])):  # loop-ok: two corners
        if mirror:
            py = -py
        pts.append((a * px + b * py + dx, c * px + d * py + dy))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]  # loop-ok: two
    return (min(xs), min(ys), max(xs), max(ys))


def _compose(outer, p, col, row):
    """``outer`` after placement ``p``'s member ``(col, row)``, as one transform."""
    a2, b2, c2, d2 = ROT[int(p["angle"]) % 360]
    ox = p["x"] + col * p["cs"]
    oy = p["y"] + row * p["rs"]
    m2 = p["reflect"]
    a1, b1, c1, d1, dx1, dy1, m1 = outer
    # inner: v -> R2 * M2 v + o ; outer: w -> R1 * M1 w + o1
    # M1 R2 M2 = R2' M' with M' = M2 xor M1 and R2' = M1 R2 M1 (a mirror flips the turn)
    if m1:
        a2, b2, c2, d2 = a2, -b2, -c2, d2
        oy = -oy
    a = a1 * a2 + b1 * c2
    b = a1 * b2 + b1 * d2
    c = c1 * a2 + d1 * c2
    d = c1 * b2 + d1 * d2
    return (a, b, c, d, a1 * ox + b1 * oy + dx1, c1 * ox + d1 * oy + dy1, m1 != m2)


def images(cells):
    """Every image of every described box: ``(cell, box, flat box, path)``, the top last in ``cells``."""
    table = {name: (boxes, places) for name, boxes, places in cells}  # loop-ok: test
    out = []

    def walk(name, t, path):
        boxes, places = table[name]
        for box in boxes:                             # loop-ok: test
            out.append((name, tuple(box), _apply(t, box), path))
        for k, p in enumerate(places):                # loop-ok: test
            for col in range(p["cols"]):              # loop-ok: test
                for row in range(p["rows"]):          # loop-ok: test
                    walk(p["child"], _compose(t, p, col, row), path + ((name, k, col * p["rows"] + row),))

    walk(cells[-1][0], (1, 0, 0, 1, 0, 0, False), ())
    return out


def _near(a, b, halo):
    return not (a[0] - halo > b[2] or b[0] - halo > a[2] or a[1] - halo > b[3] or b[1] - halo > a[3])


def stored_rows(layer):
    """``(cell name, box) -> stored row`` and ``cell name -> cell id`` of a read layer."""
    from davinci.placement import host_plan

    core = layer._layout
    plan = host_plan(core)
    x, y, sizes, off = (np.asarray(c) for c in layer._host_row_vertices())  # loop-ok: four
    ctid = np.asarray(layer.polygon_array.cell_trans_id).astype(np.int64)
    cell_of = np.asarray(plan["cell_of"])[ctid]
    names = core.cells.names
    rows = {}
    for r in range(int(sizes.shape[0])):              # loop-ok: test
        px, py = x[off[r]:off[r] + sizes[r]], y[off[r]:off[r] + sizes[r]]
        key = (names[int(cell_of[r])], (int(px.min()), int(py.min()), int(px.max()), int(py.max())))
        assert key not in rows, f"two rows of one cell share a box: {key}"
        rows[key] = r
    return rows, {name: i for i, name in enumerate(names)}  # loop-ok: test


def flat_map(cells, layer, halo):
    """The contract's ``(pairs, lattice)`` for the described layout read as ``layer``."""
    rows, cell_id = stored_rows(layer)
    pairs, lattice = set(), set()
    for name, boxes, _places in cells:                # loop-ok: test (own rows, every cell read)
        if any((name, tuple(b)) not in rows for b in boxes):  # loop-ok: test
            continue                                  # a cell the read did not reach
        own = [rows[(name, tuple(b))] for b in boxes]  # loop-ok: test
        for i, a in enumerate(boxes):                 # loop-ok: test
            for j in range(i + 1, len(boxes)):        # loop-ok: test
                if _near(a, boxes[j], halo):
                    pairs.add((min(own[i], own[j]), max(own[i], own[j])))
    imgs = images(cells)
    for i, (ci, bi, fi, pi) in enumerate(imgs):       # loop-ok: test
        ri = rows[(ci, bi)]
        for cj, bj, fj, pj in imgs[i + 1:]:          # loop-ok: test
            if not _near(fi, fj, halo):
                continue
            rj = rows[(cj, bj)]
            if ri != rj:
                pairs.add((min(ri, rj), max(ri, rj)))
            depth = 0
            while depth < min(len(pi), len(pj)) and pi[depth] == pj[depth]:
                depth += 1
            if depth < len(pi) and depth < len(pj):
                lattice.add((min(ri, rj), max(ri, rj), cell_id[pi[depth][0]]))
    return pairs, lattice
