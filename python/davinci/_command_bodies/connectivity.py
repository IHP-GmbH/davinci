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
"""THE CONNECTIVITY COMMANDS' SHARED STATE: ``connect``, ``nets``, ``antenna_check``.

WHAT A CONNECTIVITY IS. The reference's ``Netter`` (_drc_netter.rb):
a set of polygon layers declared electrically joined, pair by pair,
and -- once asked -- the partition of every shape on them into NETS.
``layout.connectivity()`` makes one, as the reference's ``netter``
makes a fresh netter; the decks then write

    connectivity.connect(poly, contact)
    connectivity.connect(contact, metal1)
    nwell_nets = connectivity.nets(nwell)
    nwell_nets.space(0.62, prop_constraint=davinci.props_eq)
    connectivity.antenna_check(gate, davinci.perimeter_only(metal1, 0.54),
                               400, [diode, 800])

WHAT CONNECTS. Every layer named in a ``connect`` is registered, and
a registered layer is connected to ITSELF: two of its shapes that
share an edge, a corner or any area are one net (``LayoutToNetlist::
connect (const Region &)`` is called for both operands of every
``connect (a, b)``, _drc_netter.rb:101-116). Across a declared pair the
same predicate joins a shape of one layer to a shape of the other, and
the nets are the connected components over the whole stack
(``_kernel.net_components``).

WHAT A NET ID IS, AND WHERE IT LIVES. A dense integer, one id space per
extraction, carried by a reference layer as a per-row column
(``Layer._net``). ``nets(layer)`` hands back a reference over EVERY row
of the layer with that column set -- "nets are always complete"
(_drc_layer.rb:5628) -- and the column follows every select, survives
``merged``, and is DROPPED by every builder, exactly as the reference
erases properties under its default ``IgnoreProperties`` constraint.
See ``Layer.nets``.

WHEN THE EXTRACTION RUNS. Lazily, on the first ``nets`` or
``antenna_check`` after a ``connect``; a later ``connect`` invalidates
it. ``extract()`` runs it now; the ported decks spell that, the
reference does not have it.

WHAT LIVES HERE. Only what every connectivity carries: the slots of
:class:`Connectivity` and :class:`AreaAndPerimeter`, and the per-layout
registry of the most recent connectivity (``_DEFAULT``). Every command is
answered by :mod:`davinci.connectivity` through the compiled net kernels
(:mod:`davinci.cppnets`, :mod:`davinci._port_p5_cmds`).
"""

from __future__ import annotations

import weakref

__all__ = ["Connectivity", "AreaAndPerimeter"]

# The most recently created connectivity of each layout, weakly held
# and keyed by the core layout's id. It is what a bare `layer.nets()`
# resolves, as the reference's bare `layer.nets` resolves the engine's
# default netter; the Layout wrapper keeps the strong reference.
_DEFAULT = weakref.WeakValueDictionary()


class AreaAndPerimeter:
    """An antenna operand's slots: a layer and how its effective area is formed.

    ``A_eff = area_factor * A + perimeter_factor * P``, with ``A`` in
    square microns and ``P`` in microns -- the reference's
    ``DRCAreaAndPerimeter`` (_drc_engine.rb:618-634). The constructor is
    :class:`davinci.connectivity.AreaAndPerimeter`'s.
    """

    __slots__ = ("layer", "area_factor", "perimeter_factor")


class Connectivity:
    """One netter's slots: the declared pairs, and the nets they imply.

    See the module docstring for what connects and where a net id
    lives. Made by ``layout.connectivity()``; every method is
    :class:`davinci.connectivity.Connectivity`'s.
    """

    __slots__ = ("_layout", "_layers", "_index", "_pairs", "_flat",
                 "_labels", "_n_nets", "_merged", "_globals",
                 "_soft_pairs", "_top_level", "_name_prefix", "_texts",
                 "_implicit", "_explicit", "_deep", "_copies", "_torn",
                 "_net_frame", "_cpp", "_net_remap", "_extraction", "_spare",
                 "_extracted", "_previous", "__weakref__")
