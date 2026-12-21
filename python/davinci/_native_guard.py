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
"""Fail closed when a command reaches Python execution outside the interface.

``DAVINCI_NATIVE_STRICT`` is read once, when this module is imported by
``import davinci``. ``1`` raises before a guarded function starts; ``count``
records calls without changing their results; the default has no hook.
Tests can use ``set_mode`` and ``command`` without changing the environment.
``records`` is a detached function -> calls / first-command snapshot.

Only exact module names in ``testing/native_allowlist.txt`` are exempt.
The shipped snapshot below also works in installations without the test
tree; a source checkout reads the file instead. Native dispatch, store,
settings, logging and facade wrappers are exempt by exact module name.
The commands' interface (``davinci._command_bodies``) is never exempt: it
checks and refuses calls, and a deck run reaching it is reported.
Module and class definitions are import scaffolding, not function calls.
Compiled extension functions are not Python execution.

On interpreters with ``sys.monitoring``, unrelated code disables its own
events after one visit. A caught strict failure leaves the trap armed.
Older interpreters use a chained profile hook (current and future threads);
after catching its exception callers must rearm it with ``set_mode(1)``
because those interpreters remove a profile hook that raises.
"""

from __future__ import annotations

# pylint: disable=no-member  # sys.monitoring and the inspect code flags exist at run time (3.12+); pylint lacks them
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
import logging
import os
from pathlib import Path
import sys
import threading

# Keep this installation snapshot equal to testing/native_allowlist.txt.
_SHIPPED_ALLOWLIST = frozenset((
    'davinci',
    'davinci._cppbent',
    'davinci._cppboxes',
    'davinci._cppchecks',
    'davinci._cppcmds',
    'davinci._cppfilters',
    'davinci._cppgpu',
    'davinci._cppheld',
    'davinci._cpphier',
    'davinci._cpphier_cover',
    'davinci._cpphier_join',
    'davinci._cpphier_parts',
    'davinci._cpphier_polygons',
    'davinci._cpphier_route',
    'davinci._cpphier_tables',
    'davinci._cpphmerge',
    'davinci._cppmeets',
    'davinci._cppops',
    'davinci._cppparted',
    'davinci._cpppayload',
    'davinci._cppresolve',
    'davinci._flatlog',
    'davinci._hostforms',
    'davinci._kernelparts',
    'davinci._native_guard',
    'davinci._port_p1_cmds',
    'davinci._port_p2_cmds',
    'davinci._port_p3_cmds',
    'davinci._port_p4_cmds',
    'davinci._port_p5_cmds',
    'davinci._port_p6_cmds',
    'davinci._port_p7_cmds',
    'davinci._port_p8_cmds',
    'davinci._port_routes',
    'davinci._runcontext',
    'davinci._strange',
    'davinci._version',
    'davinci.arrays',
    'davinci.arrays.edge',
    'davinci.arrays.edge_pair',
    'davinci.arrays.polygon',
    'davinci.arrays.text',
    'davinci.builders',
    'davinci.cells',
    'davinci.checks',
    'davinci.cmdscope',
    'davinci.connectivity',
    'davinci.conversions',
    'davinci.cppnets',
    'davinci.cpproute',
    'davinci.density',
    'davinci.drcexpr',
    'davinci.evaluate',
    'davinci.expressions',
    'davinci._native_builders',
    'davinci.flatness',
    'davinci.host',
    'davinci.heap',
    'davinci.interactions',
    'davinci.layer',
    'davinci.layout',
    'davinci.machine',
    'davinci.measure',
    'davinci.placement',
    'davinci.props',
    'davinci.rawreport',
    'davinci.report',
    'davinci.results',
    'davinci.selects',
    'davinci.settings',
    'davinci.splitsel',
    'davinci.store',
    'davinci.strange',
    'davinci.writer',
    'davinci.writer.density_notes',
    'davinci.writer.lyrdb_calibration',
    'davinci.writer.notes',
))
_FORCED = ("davinci._command_bodies",)
_COMMAND = ContextVar("native_command", default=None)
_COUNTS = {}
_CACHE = {}
_LOCK = threading.RLock()
_TOOL_ID = None
_PREVIOUS = None
_THREAD_PREVIOUS = None
MODE = "off"


class NativeStrictError(RuntimeError):
    """A Python implementation reached by a native-only run."""


def _allowlist():
    """Read the checkout's list, or the installed snapshot.

    Returns
    -------
    frozenset
        Exact interface module names; package entries never exempt children.
    """
    path = Path(__file__).resolve().parents[2] / "testing/native_allowlist.txt"
    if not path.is_file():
        return _SHIPPED_ALLOWLIST
    return frozenset(line.split("#", 1)[0].strip()
                     for line in path.read_text().splitlines()
                     if line.split("#", 1)[0].strip())


ALLOWLIST = _allowlist()


def guarded(module):
    """Classify a module without importing it.

    Parameters
    ----------
    module : str
        Fully qualified module name.

    Returns
    -------
    bool
        Whether its Python functions must be trapped.
    """
    if not (module == "davinci" or module.startswith("davinci.")):
        return False
    if any(module == root or module.startswith(root + ".") for root in _FORCED):
        return True
    return module not in ALLOWLIST


def _function(frame):
    """Cache the classification of one Python code object and namespace.

    Parameters
    ----------
    frame : frame
        Function about to execute.

    Returns
    -------
    str or None
        Qualified guarded function name, or an exempt call.
    """
    code = frame.f_code
    module = frame.f_globals.get("__name__", "")
    key = (code, module)
    if key not in _CACHE:
        _CACHE[key] = (f"{module}.{code.co_qualname}"
                       if code.co_flags & inspect.CO_NEWLOCALS
                       and guarded(module) else None)
    return _CACHE[key]


def _reached_by(frame):
    """Find the outer command without retaining any frames or engine data.

    Parameters
    ----------
    frame : frame
        Current call, walked only for a guarded function.

    Returns
    -------
    str
        Explicit scope, outer Layer command, or source location.
    """
    explicit = _COMMAND.get()
    if explicit is not None:
        return explicit
    found = None
    location = "<import>"
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        local = frame.f_locals
        owner = local.get("self", local.get("receiver"))
        if owner is not None and any(
                c.__name__ in ("Layer", "Connectivity", "Layout")
                for c in type(owner).__mro__):
            name = local.get("name", frame.f_code.co_name)
            if isinstance(name, str) and (
                    not name.startswith("_") or name.startswith("__")):
                found = f"{type(owner).__name__}.{name}"
        if not module.startswith(("davinci", "importlib", "_frozen_importlib")):
            location = f"{frame.f_code.co_filename}:{frame.f_lineno}"
        frame = frame.f_back
    return found or location


def _hit(function, frame):
    """Count a forbidden call and, in strict mode, stop before its body.

    Parameters
    ----------
    function : str
        Qualified function.
    frame : frame
        Caller stack for command attribution.
    """
    with _LOCK:
        record = _COUNTS.get(function)
        command_name = None
        if record is None or MODE == "strict":
            command_name = _reached_by(frame)
        if record is None:
            record = _COUNTS[function] = {"calls": 0, "command": command_name}
        record["calls"] += 1
    if MODE == "strict":
        raise NativeStrictError(
            f"[NATIVE] {function} reached by {command_name}")


def _monitor(code, offset, *args):
    """Handle a Python function start or generator resumption/throw.

    Parameters
    ----------
    code : code
        Code about to execute.
    offset : int
        Instruction offset supplied by the interpreter.
    *args : object
        Exception payload for a generator throw event, unused.

    Returns
    -------
    object
        DISABLE for unrelated sites; None for guarded sites.
    """
    frame = sys._getframe(1)
    function = _function(frame)
    if function is None:
        # Dynamic exec can reuse code in a different module namespace.
        # Leave those sites enabled; normal functions have fixed globals.
        return (None if args or code.co_filename.startswith("<")
                else sys.monitoring.DISABLE)
    if MODE != "off":
        _hit(function, frame)


def _profile(frame, event, arg):
    """Fallback hook on interpreters without the monitoring API.

    Parameters
    ----------
    frame : frame
        Profiled frame.
    event : str
        Interpreter profile event.
    arg : object
        Event argument forwarded to an existing hook.
    """
    previous = _PREVIOUS if threading.current_thread() is threading.main_thread() else _THREAD_PREVIOUS
    if previous is not None:
        previous(frame, event, arg)
    if event == "call" and MODE != "off":
        function = _function(frame)
        if function is not None:
            _hit(function, frame)


def _start():
    """Install a hook without taking another profiler's monitoring slot.

    Raises
    ------
    RuntimeError
        If no monitoring slot is free (fail closed).
    """
    global _TOOL_ID, _PREVIOUS, _THREAD_PREVIOUS
    if hasattr(sys, "monitoring"):
        monitor = sys.monitoring
        for slot in range(5, -1, -1):  # loop-ok: six profiler identifiers
            if monitor.get_tool(slot) is None:
                monitor.use_tool_id(slot, "davinci-native")
                _TOOL_ID = slot
                break
        else:
            raise RuntimeError("native guard needs a free monitoring tool slot")
        events = (monitor.events.PY_START | monitor.events.PY_RESUME
                  | monitor.events.PY_THROW)
        monitor.register_callback(_TOOL_ID, monitor.events.PY_START, _monitor)
        monitor.register_callback(_TOOL_ID, monitor.events.PY_RESUME, _monitor)
        monitor.register_callback(_TOOL_ID, monitor.events.PY_THROW, _monitor)
        monitor.set_events(_TOOL_ID, events)
    else:
        _PREVIOUS, _THREAD_PREVIOUS = sys.getprofile(), threading.getprofile()
        sys.setprofile(_profile)
        threading.setprofile(_profile)


def _stop():
    """Release only the hook owned by this guard.

    Returns
    -------
    None
        Monitoring slots and prior profile hooks restored.
    """
    global _TOOL_ID
    if _TOOL_ID is not None:
        sys.monitoring.set_events(_TOOL_ID, 0)
        for event in (sys.monitoring.events.PY_START, sys.monitoring.events.PY_RESUME,
                      sys.monitoring.events.PY_THROW):  # loop-ok: three hook kinds
            sys.monitoring.register_callback(_TOOL_ID, event, None)
        sys.monitoring.free_tool_id(_TOOL_ID)
        _TOOL_ID = None
    elif not hasattr(sys, "monitoring"):
        sys.setprofile(_PREVIOUS)
        threading.setprofile(_THREAD_PREVIOUS)


def set_mode(value):
    """Switch the process guard without rereading the environment.

    Parameters
    ----------
    value : str or bool or int
        ``1`` / ``strict``, ``count``, or ``0`` / ``off``.

    Returns
    -------
    str
        Previous mode, suitable for restoring in a finally block.
    """
    global MODE
    word = str(value).lower()
    modes = {"1": "strict", "true": "strict", "strict": "strict",
             "count": "count", "0": "off", "false": "off", "off": "off", "": "off"}
    if word not in modes:
        raise ValueError("native guard mode must be 1, count, or off")
    previous = MODE
    MODE = "off"
    if previous != "off":
        _stop()
    _CACHE.clear()
    if modes[word] != "off":
        _start()
    MODE = modes[word]
    return previous


@contextmanager
def command(name):
    """Attribute guarded calls to one command, including nested helpers.

    Parameters
    ----------
    name : str
        Deck-facing command or matrix case name.

    Yields
    ------
    None
        Attribution restored even if execution fails.
    """
    token = _COMMAND.set(str(name))
    try:
        yield
    finally:
        _COMMAND.reset(token)


def reset():
    """Clear measurements without changing the active mode.

    Returns
    -------
    None
        No retained function or engine objects.
    """
    with _LOCK:
        _COUNTS.clear()


def records():
    """Return a detached snapshot of counts and first commands.

    Returns
    -------
    dict
        Qualified function -> {calls: int, command: str}.
    """
    with _LOCK:
        return {name: dict(record) for name, record in sorted(_COUNTS.items())}


def _lines():
    """Format deterministic diagnostics from a snapshot.

    Returns
    -------
    list of str
        One [NATIVE] line per function, or an explicit clean line.
    """
    return [f"[NATIVE] {name} calls={rec['calls']} command={rec['command']!r}"
            for name, rec in records().items()] or ["[NATIVE] clean"]


def report(stream=None):
    """Print the native coverage report.

    Parameters
    ----------
    stream : file-like, optional
        Destination, stderr by default.

    Returns
    -------
    str
        The text printed, with a final newline.
    """
    body = "\n".join(_lines()) + "\n"
    (sys.stderr if stream is None else stream).write(body)
    return body


def log_report(logger=None):
    """Emit the same lines through the run's logger.

    Parameters
    ----------
    logger : logging.Logger, optional
        Destination, davinci.native by default.
    """
    logger = logging.getLogger("davinci.native") if logger is None else logger
    for line in _lines():  # loop-ok: diagnostic function records
        logger.warning(line)


def _at_exit():
    """Print measurements only for an environment-enabled run.

    Returns
    -------
    None
        Exit diagnostics, with the guard detached before other exit hooks.
    """
    set_mode("off")
    report()


_ENV_MODE = os.environ.get("DAVINCI_NATIVE_STRICT", "off")
set_mode(_ENV_MODE)
if MODE != "off":
    atexit.register(_at_exit)
