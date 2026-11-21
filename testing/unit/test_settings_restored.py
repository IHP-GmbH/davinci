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
"""A test whose fixture teardown fails leaves no setting behind.

The suite's root conftest restores every setting after each test
(``settings_restored``). Here a one-module project runs under that conftest
in a SUBPROCESS (``-p conftest``, as ``test_run_temp.py`` does, for the same
reason: the conftest reads its environment at import time): its first test's
fixture sets ``flat_ratio_force_flattening = 0`` and raises in its teardown
before restoring it; the second test must see the setting's default again.
"""

import os
import subprocess
import sys

TESTING = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROJECT = '''
import pytest
from davinci.settings import settings

DEFAULT = settings.flat_ratio_force_flattening


@pytest.fixture
def flattening_off():
    before = settings.flat_ratio_force_flattening
    settings.flat_ratio_force_flattening = 0
    yield
    raise MemoryError("teardown refused before restoring")
    settings.flat_ratio_force_flattening = before


def test_a_sets_and_fails_teardown(flattening_off):
    assert settings.flat_ratio_force_flattening == 0


def test_b_sees_the_default():
    assert settings.flat_ratio_force_flattening == DEFAULT
'''


def test_a_failed_teardown_leaves_no_setting_behind(tmp_path):
    """Test b passes; test a errors in teardown, as it must."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "test_subject.py").write_text(PROJECT, encoding="utf-8")
    (project / "pytest.ini").write_text(
        "[pytest]\naddopts = -p no:cacheprovider\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["DAVINCI_TEST_TMP"] = str(tmp_path / "root")
    env["PYTHONPATH"] = os.pathsep.join(
        [TESTING] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "conftest", "-q", "-rA", str(project)],
        cwd=project, env=env, capture_output=True, text=True, timeout=600, check=False)
    out = proc.stdout + proc.stderr
    assert "PASSED test_subject.py::test_b_sees_the_default" in out, out[-3000:]
    assert "ERROR test_subject.py::test_a_sets_and_fails_teardown" in out, out[-3000:]
