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
"""The route-counter proof of native execution fails on each thing it guards.

Every probe here is made without a preserved body: a function compiled
under a body module's name stands for one, so the helper's own test does
not depend on what it guards against.
"""

import pytest

import _gdsgen as g
import davinci
from davinci import _native_guard, cpproute
from davinci.settings import settings
from _routecheck import DIRECT, answered_natively

REFUSED = (AssertionError, _native_guard.NativeStrictError)


def _probe(module):
    """A Python function whose frames report ``module`` as their module."""
    namespace = {"__name__": module}
    exec(compile("def probe():\n    return 1\n", "<routecheck>", "exec"), namespace)  # noqa: S102
    return namespace["probe"]


@pytest.fixture
def native_layer(tmp_path):
    """A one-box layer read on the C++ route, settings restored after."""
    box = [(0, 0), (0, 1000), (1000, 1000), (1000, 0)]
    path = tmp_path / "box.gds"
    path.write_bytes(g.library(g.structure("TOP", g.boundary(1, 0, box))))
    before = settings.device
    settings.device = "cpu"
    yield davinci.Layout(str(path)).read_layer(1, 0)
    settings.device = before


def test_a_native_command_passes_and_restores_the_guard(native_layer):
    """A command the route answers passes, and the guard mode is unchanged."""
    mode = _native_guard.MODE
    with answered_natively("merged"):
        merged = native_layer.merged()
    assert merged.size == 1
    assert _native_guard.MODE == mode


def test_a_body_function_is_caught():
    """A function of the bodies' package starting inside the block fails it."""
    probe = _probe("davinci._command_bodies.probe")
    with pytest.raises(REFUSED, match="probe"):
        with answered_natively():
            probe()


def test_a_named_kernel_is_caught():
    """A kernel the caller names is caught; an unnamed one is not."""
    probe = _probe("davinci.routecheck_probe")
    with answered_natively():
        probe()
    with pytest.raises(REFUSED, match="routecheck_probe"):
        with answered_natively(kernels=("davinci.routecheck_probe",)):
            probe()


def test_a_counted_fallback_is_caught():
    """A fallback the route counts inside the block fails it."""
    try:
        with pytest.raises(AssertionError, match="fell back"):
            with answered_natively():
                cpproute._FALLEN["routecheck_probe"] += 1  # noqa: SLF001
    finally:
        cpproute._FALLEN.pop("routecheck_probe", None)  # noqa: SLF001


def test_a_direct_body_entry_is_caught(native_layer):
    """An uncounted entry into the direct body entry fails the block.

    The entry is called with a command no layer has, so it refuses
    before any body could run; without the entry there is nothing to
    watch and the layer must not have it either.
    """
    entry = getattr(type(native_layer), DIRECT, None)
    if entry is None:
        with answered_natively():
            assert not hasattr(native_layer, DIRECT)
        return
    with pytest.raises(AssertionError, match="entered directly"):
        with answered_natively():
            with pytest.raises(AttributeError):
                getattr(native_layer, DIRECT)("routecheck_no_such_command")
    assert getattr(type(native_layer), DIRECT) is entry


def test_an_unanswered_command_is_caught(native_layer):
    """A command named but not answered on the C++ route fails the block."""
    with pytest.raises(AssertionError, match="not answered"):
        with answered_natively("merged"):
            assert native_layer.size == 1


def test_an_error_in_the_block_propagates_with_the_guard_restored():
    """The block's own exception reaches the caller unchanged."""
    mode = _native_guard.MODE
    with pytest.raises(KeyError):
        with answered_natively():
            raise KeyError("block")
    assert _native_guard.MODE == mode
