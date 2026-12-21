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
"""The resource probes, asked once per command or once per setting.

``davinci.cmdscope`` keeps a machine reading for the length of one
command; ``resolve_threads`` (``davinci.host``) keeps its answer for as
long as the two thread settings are unchanged. What must survive the
caching is pinned here: a reading is taken once per command and again in
the next one; a changed ``settings.threads`` / ``max_threads`` is seen at
the very next call; and two threads in commands at once each keep their
own scope.
"""

import os
import threading

import pytest

from davinci import cmdscope
from davinci import host as C
from davinci.settings import settings


@pytest.fixture
def keep_settings():
    """Restore the thread and memory settings, and the pool, afterwards.

    Yields
    ------
    None
        Control to the test.
    """
    saved = (settings.threads, settings.max_threads, settings.max_memory_gb)
    yield
    settings.threads, settings.max_threads, settings.max_memory_gb = saved
    C.resolve_threads()                      # the pool, back to the settings


def _counting_host(free):
    """A host reading that counts itself and answers ``free`` bytes.

    Parameters
    ----------
    free : int
        What every host reading answers.

    Returns
    -------
    tuple
        ``(read, taken)``: the reading as a callable for
        :func:`davinci.cmdscope.reading`, and the list that gets one entry
        per reading actually taken.
    """
    taken = []

    def host():
        """Take the reading, counted."""
        taken.append(1)
        return free

    return (lambda: cmdscope.reading("host_free", host)), taken


def test_a_reading_is_taken_once_per_command():
    """Inside a command the host is read once; outside, at every call."""
    read, taken = _counting_host(8 << 30)
    scope = cmdscope.enter()
    try:
        read()
        read()
        assert len(taken) == 1
    finally:
        cmdscope.leave(scope)
    read()
    read()
    assert len(taken) == 3


def test_the_next_command_reads_again():
    """A command's reading ends with it."""
    read, taken = _counting_host(8 << 30)
    for _ in range(2):                       # loop-ok: two commands
        scope = cmdscope.enter()
        read()
        cmdscope.leave(scope)
    assert len(taken) == 2


def test_nested_scopes_share_the_reading_and_check_once(monkeypatch):
    """A command inside a command reuses its reading; only the outermost
    scope hands the heap check its start."""
    read, taken = _counting_host(8 << 30)
    checked = []
    monkeypatch.setattr(cmdscope, "after_command", checked.append)
    outer = cmdscope.enter()
    inner = cmdscope.enter()
    read()
    cmdscope.leave(inner)
    read()
    assert not checked
    cmdscope.leave(outer)
    assert checked == [outer] and len(taken) == 1


def test_each_thread_keeps_its_own_command(monkeypatch):
    """Two threads: each its own depth, readings and outermost close."""
    closed = []
    opened, done = threading.Event(), threading.Event()
    seen = {}

    def record_close(started):
        """Record which thread's outermost scope closed."""
        closed.append(threading.current_thread().name)

    monkeypatch.setattr(cmdscope, "after_command", record_close)

    def first():
        """Open a command, read, and hold it open until the second ends."""
        scope = cmdscope.enter()
        seen["first"] = cmdscope.reading("x", lambda: "first")
        opened.set()
        done.wait(30)
        seen["first again"] = cmdscope.reading("x", lambda: "other")
        cmdscope.leave(scope)

    def second():
        """Read outside a command, then inside one of its own."""
        opened.wait(30)
        seen["outside"] = cmdscope.reading("x", lambda: "live")
        scope = cmdscope.enter()
        seen["second"] = cmdscope.reading("x", lambda: "second")
        cmdscope.leave(scope)
        done.set()

    threads = [threading.Thread(target=first, name="first"),
               threading.Thread(target=second, name="second")]
    for thread in threads:                   # loop-ok: two threads
        thread.start()
    for thread in threads:                   # loop-ok: two threads
        thread.join(60)
    assert seen == {"first": "first", "outside": "live", "second": "second",
                    "first again": "first"}
    assert closed == ["second", "first"]


def test_a_changed_thread_setting_is_seen(keep_settings):
    """``resolve_threads`` keeps its answer only while the settings hold."""
    settings.max_threads = None
    settings.threads = 3
    assert C.resolve_threads() == 3
    settings.threads = 2
    assert C.resolve_threads() == 2
    settings.max_threads = 1
    assert C.resolve_threads() == 1


def test_thread_policy_does_not_read_python_core_counts(
        monkeypatch, keep_settings):
    """Core observations belong to C++ for both initial and repeated calls."""
    counted = []
    monkeypatch.setattr(os, "cpu_count", lambda: counted.append("cpu_count") or 8)
    monkeypatch.setattr(os, "process_cpu_count", lambda: counted.append("process_cpu_count") or 8,
                        raising=False)
    settings.max_threads = None
    settings.threads = None
    assert C.resolve_threads() >= 1
    settings.threads = 2
    assert C.resolve_threads() == 2
    assert C.resolve_threads() == 2
    assert not counted
