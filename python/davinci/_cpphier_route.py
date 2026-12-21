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
"""Read-route admission, selector modes and reporting counters.

THE ROUTER. A read is taken only when hierarchy can pay: its flat
row count is at least :data:`F_SMALL` and at least :data:`MIN_REUSE`
times its stored rows, and at most :data:`MAX_FLAT_SHARE` of its flat rows
go flat. Every other layer keeps the flat route unchanged.
"""

import collections
import os
import weakref

from davinci import _flatlog

#: Flat rows below which a layer keeps the flat route: the audit and the
#: per-row bookkeeping cost more than they save on so little work.
F_SMALL = 250_000

#: Flat rows per stored row below which a layer keeps the flat route. Kept
#: stored, FMD_QNC_merged_aes's contacts (4.5x) split into squares in 0.45
#: GB, not 2.2; GF180 metals reused 2.3-2.9x abut, so their audit is waste.
MIN_REUSE = 3

#: The largest share of a layer's flat rows that may go flat (rows in a
#: crossing and their twins) for the rest to be kept stored.
MAX_FLAT_SHARE = 0.5

#: Answers given here, and refusals by reason.
_ANSWERED = collections.Counter()
_REFUSED = collections.Counter()

#: Layout keys are weak; values are opaque native trees, with weak layout links.
_ROUTE_TREES = weakref.WeakKeyDictionary()


def _set_route_mode(value):
    """Validate switch text and cache its canonical mode; O(text length).

    Parameters
    ----------
    value : str
        Constants, probe, neighbour-probe, seeded fuzz mode, or one of the
        two measurement modes ``force_flat`` / ``force_hier`` that send
        every gated read the same way (to time each route on the same
        layers; the audit's own refusals still apply under ``force_hier``).

    Returns
    -------
    str
        The canonical mode, with an integer fuzz seed.
    """
    global _ROUTE_MODE
    if value in ("constants", "probe", "probe_neighbour_checks", "force_flat", "force_hier"):
        _ROUTE_MODE = value
    elif isinstance(value, str) and value.startswith("fuzz:"):
        try:
            _ROUTE_MODE = "fuzz:" + str(int(value[5:]))
        except ValueError:
            raise ValueError("DAVINCI_ROUTE_SELECT fuzz seed must be an integer") from None
    else:
        raise ValueError("DAVINCI_ROUTE_SELECT must be constants, probe, "
                         "probe_neighbour_checks, force_flat, force_hier or fuzz:<integer>")
    return _ROUTE_MODE


# Parse once so changes to the environment cannot reroute an active run.
_ROUTE_MODE = _set_route_mode(os.environ.get("DAVINCI_ROUTE_SELECT", "constants"))


def _select_read_route(read, stored, flat, mode, trees):
    """Pass a read key and scalar settings to the native gate; return bool.

    Reads without layer metadata pass None for native fallback.
    This admission gate prices reach zero. Native code owns all profile,
    metric and neighbour caches. First probe costs the native profile pass;
    later calls cost O(layer class rows), fuzz costs O(seed length).

    Parameters
    ----------
    read : Layer
        The polygon read, carrying its layout and layer key.
    stored, flat : int
        Stored rows and placed row count.
    mode : str
        Canonical selector mode.
    trees : weakref.WeakKeyDictionary
        Registry retaining trees for live layouts.

    Returns
    -------
    bool
        Whether the native gate selects hierarchy.
    """
    from davinci import _kernel
    from davinci.placement import layout_tree

    tree = layout_tree(read._layout)
    mode, seed, priced = _kernel.hier_route_request(mode)
    budget = 0
    if priced:
        from davinci import machine
        budget = machine.resources().plan_bytes
    if getattr(read, "layer", None) is None or getattr(read, "datatype", None) is None:
        take_hier = tree.route_gate(None, stored, flat, mode, seed, budget)
    else:
        take_hier = tree.route_gate(_kernel.hier_route_key(read.layer, read.datatype),
                                    stored, flat, mode, seed, budget)
    trees[read._layout] = tree
    return take_hier


def route_counts(state):
    """How many commands were answered here, and why others were not.

    Parameters
    ----------
    state : dict
        Exported counters, mode and registry from the calling module.

    Returns
    -------
    dict
        ``{"hier": {name: n}, "refused": {reason: n}}``. Opt-in selector
        modes also expose ``selected`` counts by route, before the audit.
        Reporting costs O(live layouts); the counters themselves stay native.
    """
    counts = {"hier": dict(state["_ANSWERED"]), "refused": dict(state["_REFUSED"])}
    if state["_ROUTE_MODE"] != "constants":
        selected = collections.Counter()
        for tree in list(state["_ROUTE_TREES"].values()):
            native = tree.route_counts()
            for route in ("flat", "hier"):
                if native[route]:
                    selected[route] += native[route]
        counts["selected"] = dict(selected)
    return counts


def _take_flat(read, stored, flat, state):
    """Apply the constants gate or the selected native gate.

    Parameters
    ----------
    read : Layer
        The polygon read.
    stored, flat : int
        Stored rows and placed row count.
    state : dict
        Exported mode, thresholds and selector from the calling module.

    Returns
    -------
    bool
        Whether the read keeps the flat route.
    """
    from davinci import _flatlog

    _ROUTE_MODE = state["_ROUTE_MODE"]
    F_SMALL, MIN_REUSE = state["F_SMALL"], state["MIN_REUSE"]
    if _ROUTE_MODE == "constants":
        take_flat = flat < F_SMALL or flat < MIN_REUSE * stored
    elif _ROUTE_MODE in ("force_flat", "force_hier"):
        take_flat = _ROUTE_MODE == "force_flat"
    else:
        take_flat = not state["_select_read_route"](read, stored, flat)
    if take_flat:
        if _ROUTE_MODE == "constants":
            why = "below F_SMALL" if flat < F_SMALL else "below MIN_REUSE"
        else:
            why = f"route selector {_ROUTE_MODE}: flat"
        _flatlog.note(read, why, remember=True)
    return take_flat


def _row_counts(core, rows):
    """Count stored rows and their placed images for admission.

    Parameters
    ----------
    core : Layout
        Layout owning the placement tree.
    rows : dict
        Stored sizes and cell indices.

    Returns
    -------
    tuple of int
        Stored count and placed count, zero when no rows are stored.
    """
    from davinci import _kernel
    from davinci.placement import layout_tree

    return int(rows["sizes"].shape[0]), _kernel.p7_row_count(layout_tree(core).multiplicity(), rows["cell"])


def _refuse(layer, reason, remember=False):
    """Count a refusal and attribute its text to the affected operand.

    Parameters
    ----------
    layer : Layer or None
        Refused operand, or the current command's receiver.
    reason : str
        The existing refusal-counter key.
    remember : bool
        Whether this is a cached read-admission verdict.
    """
    _REFUSED[reason] += 1
    detail = ("placements not orthogonal or not taken" if reason == "placements not taken" and remember
              else reason)
    _flatlog.note(layer, detail, remember=remember)
