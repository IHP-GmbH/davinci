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
"""The 1.3.0 port's command registry: each port area routes its own commands.

An area ``<a>`` (``p1`` ... ``p8``) may add ``davinci/_port_<a>_cmds.py``
defining ``COMMANDS`` (the Layer command names it answers in C++),
optionally ``KEYWORD_COMMANDS`` (those of them that take keywords) and
``Mixin`` (a class with ``__slots__ = ()`` holding the C++-route methods,
mixed into :class:`~davinci.cpproute.CppLayer` ahead of the route's own
mixins). A port module imports only ``davinci._kernel`` and plain helpers
at module level; anything else it imports inside its methods.
"""
import importlib

#: The port areas, in the order their mixins come first in CppLayer's bases.
AREAS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8")


def modules():
    """The areas' command modules that exist, in :data:`AREAS` order.

    Returns
    -------
    list
        Imported modules.
    """
    found = []
    for area in AREAS:  # loop-ok: eight names
        name = f"davinci._port_{area}_cmds"
        try:
            found.append(importlib.import_module(name))
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
    return found


def commands():
    """Every area's routed command names.

    Returns
    -------
    tuple
        Names, without repeats.
    """
    names = []
    for module in modules():  # loop-ok: areas
        names.extend(n for n in getattr(module, "COMMANDS", ()) if n not in names)
    return tuple(names)


def keyword_commands():
    """Every area's routed commands that take keywords.

    Returns
    -------
    tuple
        Names.
    """
    return tuple(n for module in modules()  # loop-ok: areas
                 for n in getattr(module, "KEYWORD_COMMANDS", ()))


def mixins():
    """Every area's C++-route mixin.

    Returns
    -------
    tuple
        Classes.
    """
    return tuple(module.Mixin for module in modules() if hasattr(module, "Mixin"))  # loop-ok: areas
