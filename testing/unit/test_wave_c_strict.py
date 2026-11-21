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
"""Deck-run paths that must stay compiled under the native-only guard.

Each case here is a call a real rule deck makes that stopped a native-only
deck run: the density marker notes and the antenna totals carried through
a growing connectivity stack. Every case runs under the strict guard (a
Python body outside the interface raises) and is compared with the answer
the unguarded run gives.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

import _cmdantenna as ca
import davinci
from davinci import _native_guard as guard
from davinci import _cppresolve, cppnets
from davinci.settings import settings
from davinci.writer import density_notes


@pytest.fixture(autouse=True)
def native_settings(monkeypatch):
    """The C++ route on one host thread; the guard restored afterwards."""
    for name, value in (("device", "cpu"), ("threads", 1)):  # loop-ok: settings
        monkeypatch.setattr(settings, name, value)
    before = guard.set_mode("off")
    guard.reset()
    yield
    guard.set_mode("off")
    guard.reset()
    guard.set_mode(before)


def _strict(function, *args, **kwargs):
    """Run one call under the strict guard and prove nothing was trapped."""
    guard.reset()
    guard.set_mode("strict")
    try:
        with guard.command("deck"):
            out = function(*args, **kwargs)
    finally:
        guard.set_mode("off")
    assert guard.records() == {}
    return out


def test_density_notes_module_is_an_interface():
    """The density note formatter is classified as interface, not computation."""
    assert not guard.guarded("davinci.writer.density_notes")
    assert "davinci.writer.density_notes" in guard._SHIPPED_ALLOWLIST  # noqa: SLF001


@pytest.mark.parametrize("mode", ["min", "max"])
def test_global_density_notes_run_native(mode):
    """The deck's global density marker notes, unchanged by the guard."""
    args = ((0.0, -1.5, 200.25, 100.0), 20025.0 + 150.0, 3000.5, 0.1487, 0.35, mode)
    expected = density_notes.global_density_notes(*args)
    got = _strict(density_notes.global_density_notes, *args)
    assert got == expected and len(got) == 8
    assert all(isinstance(line, str) for line in got)


def test_global_density_notes_refuse_an_unknown_mode():
    """A limit that is neither min nor max is a usage error, before any C++."""
    with pytest.raises(ValueError, match="'min' or 'max'"):
        _strict(density_notes.global_density_notes, (0, 0, 1, 1), 1.0, 0.5, 0.5, 0.4, "avg")


def _host_kept():
    """Earlier per-net totals as the native extraction keeps them (int64 columns)."""
    return {0: (np.array([1, 2, 3], dtype=np.int64), np.array([4, 5, 6], dtype=np.int64), True),
            1: (np.array([7, 8, 9], dtype=np.int64), None, False),
            2: (np.array([2, 2, 2], dtype=np.int64), np.array([1, 1, 1], dtype=np.int64), True)}


def _plain(out):
    """Carried totals as lists, comparable across forms."""
    return {k: (np.asarray(a).tolist(), None if p is None else np.asarray(p).tolist(), h)
            for k, (a, p, h) in out.items()}


def _oracle_carried_totals(kept, net_of_old, n_nets, carry=None):
    """The earlier per-net totals summed into the new nets, in numpy.

    Parameters
    ----------
    kept : dict
        Layer index to ``(area, perimeter, has_perimeter)``, int64 per
        earlier net (the perimeter None when it was not measured).
        Emptied as it is read.
    net_of_old : numpy.ndarray
        int64 new net of each earlier net.
    n_nets : int
        The new net count.
    carry : set of int, optional
        The layers to carry; None carries every kept layer.

    Returns
    -------
    dict
        The carried layers, ``(area, perimeter, has_perimeter)`` per new net.
    """
    rename = np.asarray(net_of_old, dtype=np.int64)
    out = {}
    for k in list(kept):                                  # loop-ok: layers
        area, perimeter, has_perimeter = kept.pop(k)
        if carry is not None and k not in carry:
            continue
        new_area = np.zeros(n_nets, dtype=np.int64)
        np.add.at(new_area, rename, np.asarray(area, dtype=np.int64))
        new_perimeter = None
        if perimeter is not None:
            new_perimeter = np.zeros(n_nets, dtype=np.int64)
            np.add.at(new_perimeter, rename, np.asarray(perimeter, dtype=np.int64))
        out[k] = (new_area, new_perimeter, has_perimeter)
    return out


@pytest.mark.parametrize("carry", [{0, 1, 2}, {1}, {0, 2}, set()])
def test_carried_host_totals_are_compiled_and_equal_the_oracle(carry):
    """Host columns are summed by the compiled call; the answer equals the
    numpy oracle's, the layers not carried are dropped and the input empties."""
    rename = np.array([1, 0, 1], dtype=np.int64)
    oracle = _oracle_carried_totals(_host_kept(), rename, 2, carry)
    kept = _host_kept()
    got = _strict(cppnets._carried_totals, kept, rename, 2, carry)  # noqa: SLF001
    assert kept == {}
    assert _plain(got) == _plain(oracle)
    assert sorted(got) == sorted(carry)
    if 1 in carry:
        assert got[1][1] is None and got[1][2] is False
        assert got[1][0].tolist() == [8, 16]


def test_carried_totals_never_reach_the_shared_python_form():
    """The native extension sums host totals itself: the values written here."""
    out = cppnets._carried_totals(_host_kept(), np.array([0, 0, 1]), 2, {0})  # noqa: SLF001
    assert out[0][0].tolist() == [3, 3] and out[0][1].tolist() == [9, 6]


def test_lift_threshold_import_runs_no_python_under_strict(tmp_path):
    """The C++ boolean reads ``LIFT_MIN_COPIES``: a cold import of its module
    under the strict guard must run no guarded function."""
    script = ("import davinci\n"
              "import davinci._cppresolve as lift\n"
              "print(lift.LIFT_MIN_COPIES)\n")
    env = dict(os.environ, DAVINCI_NATIVE_STRICT="1", OMP_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True,
                            text=True, timeout=120, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[0] == str(_cppresolve.LIFT_MIN_COPIES)
    assert "[NATIVE] clean" in result.stderr


def test_host_level_check_runs_native_on_a_hierarchy(opened):
    """The route's hierarchy acceptance on a CPU run is one compiled call."""
    from davinci import _cpphier_tables

    _strict(_cpphier_tables.level_check, opened["g"]._layout)  # noqa: SLF001


@pytest.fixture(scope="module", params=ca.CONTAINERS)
def opened(request, tmp_path_factory):
    """The hierarchical antenna case in one container, its layers read once."""
    import _cmdconn as cc

    fixture = ca.load("antenna_hier")
    layout = ca.opened(fixture, str(tmp_path_factory.mktemp("cstrict" + request.param)),
                       request.param)
    found = cc.layers(fixture, layout)
    found["layout"] = layout
    return found


@pytest.fixture()
def deep():
    """Every layer of this case deep."""
    was = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0.99
    try:
        yield
    finally:
        settings.flat_ratio_force_flattening = was


def _growing_stack(opened):
    """The decks' stage-by-stage stack: extract, check, extend, check again."""
    g, p, c, m1, d1 = (opened[k] for k in ("g", "p", "c", "m1", "d1"))
    conn = opened["layout"].connectivity()
    for a, b in ((p, g), (g, c), (p, c), (d1, c)):  # loop-ok: args
        conn.connect(a, b)
    conn.extract()
    answers = [conn.antenna_check(g, p, 0.5), conn.antenna_check(g, c, 0.05, [d1, 2.0])]
    conn.connect(c, m1)
    conn.extract()
    carried = bool(conn._copies.get("kept_totals"))  # noqa: SLF001
    answers += [conn.antenna_check(g, m1, 0.5), conn.antenna_check(g, m1, 0.5, [d1, 2.0]),
                conn.antenna_check(davinci.area_and_perimeter(g, 0.25), m1, 0.5)]
    return answers, carried


def _rows(layer):
    """A layer's vertices, comparable as plain lists (read outside the guard)."""
    return [np.asarray(column).tolist()
            for column in layer.row_vertices()[:3]]  # loop-ok: columns


def test_growing_stack_antenna_runs_native_and_equals_the_unguarded_run(opened, deep):
    """The stack that stopped a native-only deck run now runs compiled throughout."""
    expected, _ = _growing_stack(opened)
    got, carried = _strict(_growing_stack, opened)
    assert carried
    assert [_rows(a) for a in got] == [_rows(a) for a in expected]
    assert any(len(_rows(a)[2]) for a in expected)
