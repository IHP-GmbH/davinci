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
"""Prove a block was answered natively, from counters rather than patches.

WHY. Many tests prove "the native route answered" by monkeypatching
``CppLayer._cpp_fallback`` and ``CppLayer._cpp_interface`` (and named
preserved kernels such as ``rowfilter.row_area``) with a function that
raises. That proof names the preserved bodies, so it stops importing
once they are removed. :func:`answered_natively` makes the same proof
from two signals that do not name a body:

* the route's own fallback counter (``cpproute.route_counts()``), which
  every routed call the route could not answer increments; and
* the native guard (``davinci._native_guard``) in count mode, which
  records every Python function of the preserved command bodies
  (``davinci._command_bodies``) and of the kernels a caller names that
  starts while the block runs -- a body run directly, outside the
  fallback counter, included.

A body or kernel that no longer exists simply cannot be recorded, so the
check keeps passing for the right reason after the bodies are gone.

One more signal bridges a gap of the two above while the bodies exist.
A routed command may hand a call to the layer's direct body entry
(:data:`DIRECT`) without counting a fallback, and a call refused while
its arguments are bound (an unknown keyword) raises before any body
function starts, so the guard sees nothing either. The helper therefore
records every entry into :data:`DIRECT` for the block, if the layer
class still has it: looked up by name, so once the entry is removed the
watch is skipped and nothing that uses the helper changes.

USAGE::

    with answered_natively("with_area"):
        result = native.with_area(616.06)

The guard is left in the mode it was in. An environment-selected
``strict`` or ``count`` run keeps its own records (the check compares
counts before and after the block); a guard that was off is switched to
``count`` for the block and its records cleared on both sides of it.

WHAT IT DOES NOT CLAIM. Native paths may still call small host helpers
(rule-value conversions such as ``davinci._hostforms.area_threshold``),
so the check is limited to the bodies'
package and the kernels named, not every guarded function.
"""

from contextlib import contextmanager

from davinci import _native_guard, cpproute

#: The preserved command bodies' package: any function of it is a body.
BODIES = "davinci._command_bodies."


def pinned_routes(*names):
    """A ``route`` parametrisation, one case per route named.

    The engine has one compute route, the C++ route, so a test passes
    ``"cpp"`` alone. The parametrisation stays because the case id keys
    the test's frozen answer, and an unchanged id keeps that answer.

    Parameters
    ----------
    *names : str
        The routes, i.e. ``"cpp"``.

    Returns
    -------
    list
        ``pytest.param`` values, ids the route names.
    """
    import pytest

    return [pytest.param(name, id=name) for name in names]


#: The route layer's direct, uncounted entry into a preserved body.
DIRECT = "_cpp_interface"


def _calls(records, prefixes):
    """Calls per recorded function whose qualified name starts with a prefix."""
    return {name: record["calls"] for name, record in records.items()
            if name.startswith(prefixes)}


@contextmanager
def _watch_direct(entries):
    """Record each entry into the layer's direct body entry, if it exists."""
    owner = cpproute.CppLayer
    original = getattr(owner, DIRECT, None)
    if original is None:
        yield
        return
    own = DIRECT in vars(owner)

    def entered(self, name, *args, **kwargs):
        entries.append(name)
        return original(self, name, *args, **kwargs)

    setattr(owner, DIRECT, entered)
    try:
        yield
    finally:
        if own:
            setattr(owner, DIRECT, original)
        else:
            delattr(owner, DIRECT)


@contextmanager
def answered_natively(*commands, kernels=()):
    """Assert the block ran no preserved body and fell back nowhere.

    Parameters
    ----------
    *commands : str
        Routed command names that must each have been answered on the
        C++ route at least once more inside the block
        (``cpproute.route_counts()["cpp"]``). Empty: not checked.
    kernels : tuple of str
        Further qualified function names (or module prefixes) that must
        not start inside the block, e.g. a preserved kernel the block's
        native path replaced. Prefix match, like :data:`BODIES`.

    Yields
    ------
    None
        On a normal exit the three conditions are asserted; an exception
        from the block propagates unchanged, the guard restored.
    """
    prefixes = (BODIES, *kernels)
    before = cpproute.route_counts()
    previous = _native_guard.MODE
    if previous == "off":
        # an off guard records nothing, so there is no run record to keep
        _native_guard.reset()
        _native_guard.set_mode("count")
    start = _calls(_native_guard.records(), prefixes)
    entries = []
    try:
        with _watch_direct(entries):
            yield
        ran = {name: calls - start.get(name, 0)
               for name, calls in _calls(_native_guard.records(), prefixes).items()
               if calls != start.get(name, 0)}
    finally:
        if previous == "off":
            _native_guard.set_mode("off")
            _native_guard.reset()
    after = cpproute.route_counts()
    fell = {name: count - before["fallback"].get(name, 0)
            for name, count in after["fallback"].items()
            if count != before["fallback"].get(name, 0)}
    assert not fell, f"the route fell back: {fell}"
    assert not entries, f"a preserved body was entered directly: {entries}"
    assert not ran, f"preserved Python ran: {ran}"
    missing = [name for name in commands
               if after["cpp"].get(name, 0) <= before["cpp"].get(name, 0)]
    assert not missing, f"not answered on the C++ route: {missing}"
