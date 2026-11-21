#!/usr/bin/env python3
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
"""_flatten_worker.py -- flatten ONE layout to single-cell OASIS.

The per-design worker behind build_dataset.py's flatten stages. One
design per process, on purpose: a flatten holds the whole design in
memory, and a process is the one boundary that reliably gives that
memory back and that a memory cap can kill without taking the batch
down with it.

Runs two ways, same code either way:

    klayout -b -r _flatten_worker.py            (the KLayout binary)
    python3 _flatten_worker.py SRC OUT          (needs the klayout pip module)

Inputs come from the environment -- DV_FLATTEN_SRC and DV_FLATTEN_OUT --
because that is the one channel both runners share; the argv form is a
convenience for running it by hand.

What it does: read SRC (GDS/OASIS, gzip accepted), flatten every top
cell all the way down with child pruning, verify the result -- the live
cell count must equal the top-cell count and no instance may survive --
and write OUT as OASIS. Any violation raises, so a bad flatten is a
nonzero exit and a recorded failure, never a quietly wrong file.
"""
import os
import sys

try:
    import pya
except ImportError:
    import klayout.db as pya


def run(src, out):
    """Flatten one layout file into single-cell OASIS.

    Parameters
    ----------
    src : str
        Input layout path (GDS or OASIS; gzip accepted).
    out : str
        Output path, written as OASIS whatever its name says.

    Raises
    ------
    RuntimeError
        If pruning leaves more live cells than top cells, or an
        instance survives the flatten -- the output would not be flat.
    """
    ly = pya.Layout()
    ly.read(src)
    tops = ly.top_cells()
    for top in tops:                    # loop-ok: layers
        top.flatten(-1, True)           # all levels, prune emptied cells
    # Layout#cells() counts the cell index space (pruned cells leave
    # freed slots), so count live cells via each_cell instead.
    live = sum(1 for _ in ly.each_cell())
    if live != len(tops):
        raise RuntimeError(
            f"{src}: {live} live cells left after flatten "
            f"(expected {len(tops)})")
    for top in tops:                    # loop-ok: layers
        if sum(1 for _ in top.each_inst()) != 0:
            raise RuntimeError(f"{src}: top {top.name} still has instances")
    opts = pya.SaveLayoutOptions()
    opts.format = "OASIS"
    ly.write(out, opts)


def _main():
    """Resolve SRC/OUT from the environment (or argv) and run.

    Raises
    ------
    SystemExit
        When neither the environment nor argv names both paths.
    """
    src = os.environ.get("DV_FLATTEN_SRC")
    out = os.environ.get("DV_FLATTEN_OUT")
    if not src and len(sys.argv) == 3:
        src, out = sys.argv[1], sys.argv[2]
    if not src or not out:
        raise SystemExit(
            "set DV_FLATTEN_SRC and DV_FLATTEN_OUT, or run: "
            "_flatten_worker.py SRC OUT")
    run(src, out)


if os.environ.get("DV_FLATTEN_WORKER") == "1" or __name__ == "__main__":
    _main()
