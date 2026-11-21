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
"""Small-input deep routing and a static, strict discrepancy ledger."""

import functools
import json
from pathlib import Path

import pytest


@functools.lru_cache(maxsize=1)
def known_failures():
    path = Path(__file__).with_name("known_failures.json")
    return json.loads(path.read_text())["failures"] if path.exists() else {}


@pytest.fixture(autouse=True)
def corpus_runtime(request, monkeypatch):
    """Admit small fixtures to the deep route; restore every setting afterwards.

    Expected failures come only from the checked-in ledger. New discrepancies
    fail normally, and a repaired case is a strict XPASS that fails the suite.
    """
    from davinci import _cpphier
    from davinci.settings import settings

    key = request.node.nodeid.split("/")[-1]
    reason = known_failures().get(key)
    if reason:
        request.node.add_marker(pytest.mark.xfail(strict=True, reason=reason))
    monkeypatch.setattr(_cpphier, "F_SMALL", 0)
    monkeypatch.setattr(_cpphier, "MIN_REUSE", 1)
    monkeypatch.setattr(_cpphier, "MAX_FLAT_SHARE", 1.0)
    monkeypatch.setattr(settings, "threads", 1)
    before = _cpphier.set_enabled(True), _cpphier.set_partial_enabled(True)
    try:
        yield
    finally:
        _cpphier.set_partial_enabled(before[1])
        _cpphier.set_enabled(before[0])
