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
"""Expected answers frozen as data, one file per test module.

WHY. Several suites used to compute their expected answer by running
the same command a second time on the 1.2.0 Python bodies (a second
engine, since removed) and comparing the native answer to it. Those
answers do not change any more, so each was written down once and
the suite compares against the file: ``data/frozen/<module>.json``,
keyed by the test's own id (its parameters included) and an optional
suffix when one test checks several answers.

HOW AN ANSWER WAS FROZEN. With ``DAVINCI_FREEZE_RECORD=1`` in the
environment, :meth:`Frozen.expect` stores the answer it is handed
instead of comparing it, and the file is written when the process
exits. A recording run is only made on a tree where the same tests,
still comparing against the bodies, pass -- so what is stored is the
bodies' answer. A normal run never writes: a missing key fails.
:meth:`Frozen.stored` is the other form: the recording run computed the
oracle's answer itself (release 1.2.0's Python bodies) and stored it whole, for tests
that read inside the expected answer or whose answer differs from it by
design.

COMPARABLE FORM. An answer is compared in its JSON form (tuples become
lists, numpy scalars and arrays plain numbers and lists), the form it is
stored in, so the two sides cannot differ by container type alone. A
long answer is stored and compared as the SHA-256 of its canonical JSON
(:func:`comparable`), which keeps the files small and the check exact.
"""

import atexit
import json
import os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "frozen")
RECORDING = os.environ.get("DAVINCI_FREEZE_RECORD") == "1"
_RECORDED = {}


def plain(value):
    """A value in the form JSON stores it.

    Parameters
    ----------
    value : object
        Nested tuples, lists, dicts, numbers, strings, numpy values.

    Returns
    -------
    object
        The same value after a JSON round trip.
    """
    def default(obj):
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if isinstance(obj, (set, frozenset)):
            return sorted(obj)
        raise TypeError(f"not JSON-comparable: {type(obj).__name__}")

    return json.loads(json.dumps(value, default=default))


# An answer whose JSON is longer than this is stored as its digest.
DIGEST_ABOVE = 256


def comparable(value):
    """A value as it is stored and compared: plain, or a digest when long.

    Parameters
    ----------
    value : object
        Anything :func:`plain` accepts.

    Returns
    -------
    object
        :func:`plain` of it when its canonical JSON is at most
        ``DIGEST_ABOVE`` bytes, else ``{"sha256": <hex>, "json_bytes": n}``
        of that canonical JSON -- still an exact comparison, only the
        failure message is shorter.
    """
    import hashlib

    value = plain(value)
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    if len(text) <= DIGEST_ABOVE:
        return value
    return {"sha256": hashlib.sha256(text.encode()).hexdigest(), "json_bytes": len(text)}


def _write_recorded():
    """Merge what a recording run stored into each module's file.

    Returns
    -------
    None
        One file per module, keys sorted, one answer per line.
    """
    for name, answers in _RECORDED.items():
        path = os.path.join(DATA, f"{name}.json")
        merged = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                merged = json.load(fh)["answers"]
        merged.update(answers)
        lines = [f"  {json.dumps(k)}: {json.dumps(merged[k], separators=(',', ':'))}"
                 for k in sorted(merged)]
        os.makedirs(DATA, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write('{\n "what": "expected answers of ' + name
                     + ', frozen from the 1.2.0 bodies (see testing/unit/_frozen.py)",\n'
                     + ' "answers": {\n' + ",\n".join(lines) + "\n }\n}\n")


if RECORDING:
    atexit.register(_write_recorded)


def _without_route(request, name, route):
    """A test's key with its route parameter left out, so every route shares one answer.

    ``test[cpp-a-b]`` and ``test[a-cpp-b]`` both key as ``test[a-b]``, and
    ``test[cpp]`` as ``test`` -- the key the answer had before the test was
    parametrised over routes (release 1.2.0's tests ran more than one
    route under the same key; the C++ route is the one left). The route is the case's
    ``route`` parameter (a ``parametrize`` argument or a parametrised
    fixture of that name) whose id is the route's name.
    """
    if route is None:
        return name
    spec = request.node.callspec
    assert spec.params.get("route") == route, "the route parameter is named 'route'"
    ids = list(spec._idlist)  # pylint: disable=protected-access  # pytest's per-parameter ids
    assert route in ids, f"the route's id must be its name in {name!r}"
    ids.remove(route)
    prefix = name[:name.index("[")] if "[" in name else name
    return prefix + (f"[{'-'.join(ids)}]" if ids else "")


class Frozen:
    """The frozen answers of one test module.

    Parameters
    ----------
    module_file : str
        The module's ``__file__``; its stem names the data file.
    """

    def __init__(self, module_file):
        self.name = os.path.splitext(os.path.basename(module_file))[0]
        self._answers = None

    def _stored(self):
        """The module's answers, read once.

        Returns
        -------
        dict
            Key -> stored answer.
        """
        if self._answers is None:
            with open(os.path.join(DATA, f"{self.name}.json"), encoding="utf-8") as fh:
                self._answers = json.load(fh)["answers"]
        return self._answers

    def expect(self, request, got, suffix="", route=None, record=None):
        """The answer and the frozen one, both in comparable form.

        Parameters
        ----------
        request : pytest.FixtureRequest
            The test's request; its node name (with parameters) keys it.
        got : object
            The native answer, in the test's own comparable spelling.
        suffix : str, optional
            Distinguishes several answers checked by one test.
        route : str, optional
            The test's ``route`` parameter: every route of the test is held
            to ONE frozen answer (see :func:`_without_route`).
        record : callable, optional
            Computes the ORACLE's answer (the old code), called only while
            recording: what is stored is then that answer, and the recording
            run compares ``got`` against it as it stores it. Without it a
            recording run stores ``got`` (the procedure of the module
            docstring).

        Returns
        -------
        tuple
            ``(got, want)``, for the caller to assert equal, both in
            :func:`comparable` form.
        """
        key = _without_route(request, request.node.name, route) + (f"#{suffix}" if suffix else "")
        got = comparable(got)
        if RECORDING:
            want = comparable(record()) if record is not None else got
            self._record(key, want)
            return got, want
        return got, self._stored()[key]

    def _record(self, key, value):
        """Store one recorded answer, refusing a key two answers share.

        Raises
        ------
        AssertionError
            The key was recorded already with another answer (two tests,
            e.g. of two classes, that one key cannot tell apart).
        """
        answers = _RECORDED.setdefault(self.name, {})
        if key in answers and answers[key] != value:
            raise AssertionError(f"frozen key {key!r} of {self.name} recorded twice, differently")
        answers[key] = value

    def stored(self, request, record=None, suffix="", route=None):
        """The oracle's answer itself, whole (never a digest), in plain form.

        For a test that reads inside its expected answer -- its length,
        one row, a deduplication -- rather than only comparing it.

        Parameters
        ----------
        request : pytest.FixtureRequest
            The test's request; its id within the module (class, name and
            parameters) keys it.
        record : callable, optional
            Computes the oracle's answer; called only while recording. A
            recording run without it keeps the answer already stored.
        suffix : str, optional
            Distinguishes several answers of one test.
        route : str, optional
            As for :meth:`expect`.

        Returns
        -------
        object
            The answer in :func:`plain` form (tuples are lists).
        """
        key = _without_route(request, "::".join(request.node.nodeid.split("::")[1:]), route) \
            + (f"#{suffix}" if suffix else "")
        if RECORDING:
            value = plain(record()) if record is not None else self._stored()[key]
            self._record(key, value)
            return value
        return self._stored()[key]
