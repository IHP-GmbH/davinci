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
"""Every public command refuses a bad call in the words it used in 1.3.0.

A refusal is observable behaviour: its exception type and its text are what
a deck author reads and what tests match. Release 1.3.0 answered a call the
C++ route did not translate with a second engine's command bodies, and their
argument checks were the refusals a deck saw. That engine is gone; the
checks live on in the commands' interface. ``data/refusals_130.json`` holds
what 1.3.0 answered to eight malformed calls of every public command on a
polygon and on an edge receiver -- the exception type and its text, or the
API type it returned -- and every command is held to it here.
"""

import json
import os
import re

import pytest

import davinci
from davinci.layer import Layer

#: Never called here: they end the layer, write files, or need a report.
_UNSAFE = frozenset(("forget", "output", "save", "write", "trim_memory"))

#: What 1.3.0 answered, by ``"<command>|<kind>"``: ``[label, verdict, text]``
#: per malformed call, in the order of :func:`_malformed`.
_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                           "refusals_130.json")
with open(_TABLE_PATH, encoding="utf-8") as _fh:
    _TABLE = json.load(_fh)

# New interfaces have no historical entry. Record their malformed-call contract
# separately so the release-1.3.0 oracle remains unchanged.
_NEW_REFUSALS = {
    "rows_with_vertices": (ValueError, TypeError, ValueError, ValueError,
                           TypeError, TypeError, TypeError, TypeError),
}


def _wrapped_commands():
    """Every public layer command the C++ route's dispatcher stands in front of.

    Returns
    -------
    list of str
        Method names, sorted, so the parametrisation is stable.
    """
    # ``row_vertices`` and ``vertices_of`` are row accessors, not commands:
    # the route answers them from its own rows.
    # loop-ok: fixed
    return sorted(name for name in dir(Layer)
                  if not name.startswith("_") and name not in _UNSAFE
                  and name not in ("row_vertices", "vertices_of")
                  and hasattr(getattr(Layer, name, None),
                              "__davinci_cpp_original__"))


def _recorded():
    """The ``(command, kind)`` pairs the 1.3.0 table holds that Layer still has.

    Returns
    -------
    list of tuple
        Sorted ``(name, kind)``.
    """
    # loop-ok: fixed
    return sorted(tuple(key.split("|")) for key in _TABLE
                  if callable(getattr(Layer, key.split("|")[0], None)))


def _malformed(other):
    """The calls a command must refuse -- or accept -- as it did in 1.3.0.

    Returns
    -------
    list of tuple
        ``(label, args, kwargs)``.
    """
    return [
        ("no arguments", (), {}),
        ("a string", ("x",), {}),
        ("none", (None,), {}),
        ("a negative number", (-1,), {}),
        ("a layer and a string", (other, "x"), {}),
        ("seven arguments", (other, 1, 2, 3, 4, 5, 6), {}),
        ("an unknown keyword", (), {"bogus_keyword": 1}),
        ("a layer and an unknown keyword", (other,), {"bogus_keyword": 1}),
    ]


def _public_type(value):
    """The name of the API type a value is: its first class davinci exports.

    Returns
    -------
    str
        ``"Layer"`` for a ``cpproute.CppLayer`` -- the C++ route's Layer,
        an implementation the API never names -- and the value's own
        type name for anything davinci does not export.
    """
    # loop-ok: class chain
    return next((k.__name__ for k in type(value).__mro__
                 if getattr(davinci, k.__name__, None) is k),
                type(value).__name__)


def _outcome(call):
    """What a call did: its refusal, or the API type of what it returned.

    Returns
    -------
    tuple
        ``(exception type name, text)`` or ``("returned", type name)``.
    """
    try:
        return "returned", _public_type(call())
    except Exception as refusal:                # noqa: BLE001 -- any refusal
        return (type(refusal).__name__,
                re.sub(r"0x[0-9a-fA-F]+", "0x?", str(refusal)))


def _subjects(layouts, kind):
    """A fresh receiver of one kind and a second polygon layer.

    Returns
    -------
    tuple of Layer
        Receiver and operand, from a layout nothing else has touched.
    """
    layout = davinci.Layout(layouts["flat"])
    polygons = layout.read_layer(1, 0)
    receiver = polygons if kind == "polygon" else polygons.to_edges()
    return receiver, layout.read_layer(5, 0)


def test_every_public_command_is_recorded():
    """No public command is outside the table: a new one is recorded first."""
    recorded = {key.split("|")[0] for key in _TABLE} | _NEW_REFUSALS.keys()
    # loop-ok: fixed
    public = {name for name in dir(Layer)
              if not name.startswith("_") and name not in _UNSAFE
              and callable(getattr(Layer, name, None))}
    assert public - recorded == set()


@pytest.mark.parametrize(("name", "kind"), _recorded())
def test_a_refusal_is_the_commands_own(layouts, name, kind):
    """A command answers each malformed call as it did in 1.3.0.

    Parameters
    ----------
    layouts : dict
        Generated layout fixture paths.
    name : str
        One public layer command.
    kind : str
        The receiver's kind; most commands refuse one of the two by name.

    Notes
    -----
    The whole sequence runs on a layout of its own, so no cache another
    test left behind is met.
    """
    receiver, other = _subjects(layouts, kind)
    # loop-ok: fixed
    for (label, args, kwargs), (_label, verdict, text) in zip(
            _malformed(other), _TABLE[f"{name}|{kind}"]):
        got = _outcome(lambda: getattr(receiver, name)(*args, **kwargs))
        assert got == (verdict, text), f"{name} on a {kind} layer, given {label}"


def test_a_negative_halo_is_refused_with_a_wider_map_already_kept(layouts):
    """A kept interaction map serves narrower halos -- and -1 is not one.

    Parameters
    ----------
    layouts : dict
        Generated layout fixture paths.

    Notes
    -----
    The one call of the 3,160 that stopped being refused: the plan keeps a
    halo map and answers any narrower halo from it, and a negative halo is
    narrower than every map there is.
    """
    layer = davinci.Layout(layouts["flat"]).read_layer(1, 0)
    layer.find_polygon_interactions(100)
    with pytest.raises(ValueError, match="non-negative dbu distance"):
        layer.find_polygon_interactions(-1)


@pytest.mark.parametrize("name", _NEW_REFUSALS)
@pytest.mark.parametrize("kind", ("polygon", "edge"))
def test_new_interface_refusals(layouts, name, kind):
    """New row interfaces declare their own contract without rewriting history."""
    receiver, other = _subjects(layouts, kind)
    for (_, args, kwargs), expected in zip(_malformed(other), _NEW_REFUSALS[name]):
        with pytest.raises(TypeError if kind == "edge" else expected):
            getattr(receiver, name)(*args, **kwargs)
