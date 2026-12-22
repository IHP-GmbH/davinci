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
"""The README's first rule deck runs as written: examples/quick_start.py.

The script is run as a user runs it -- from a folder holding example.gds, by
path, in this process so the session's settings apply -- and its report
is read back: exactly one marker under each of the five rules, as
examples/README.md lists them. A clean shape flagged, or a violation missed,
changes a count. The deck template of docs/NEW_DECK.md passes its own tests.
"""
import pathlib
import runpy
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"

#: The rules quick_start.py writes and the markers example.gds draws for each.
EXPECTED = {"M1.1": 1, "M1.2": 1, "M1.4": 1, "V1.3": 1, "V1.1": 1}


def _markers_per_rule(lyrdb):
    """Count a report's markers by rule.

    Parameters
    ----------
    lyrdb : pathlib.Path
        A ``.lyrdb`` marker database.

    Returns
    -------
    collections.Counter
        Rule name (quotes stripped) -> markers under it; a rule with no
        marker is absent.
    """
    root = ET.parse(lyrdb).getroot()
    return Counter(item.findtext("category").strip("'\"")
                   for item in root.iter("item"))


def _declared_rules(lyrdb):
    """The rule names a report declares, whether or not they hold markers.

    Parameters
    ----------
    lyrdb : pathlib.Path
        A ``.lyrdb`` marker database.

    Returns
    -------
    set of str
        Every top-level category name, quotes stripped.
    """
    root = ET.parse(lyrdb).getroot()
    return {cat.findtext("name").strip("'\"")
            for cat in root.find("categories").findall("category")}


def test_quick_start_reports_one_marker_per_rule(tmp_path, monkeypatch):
    """quick_start.py on example.gds: one marker for each of its five rules.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The run folder: the example's files are copied here, so the
        working tree is left as it was.
    monkeypatch : pytest.MonkeyPatch
        Changes into the run folder for the script, and back.
    """
    for name in ("quick_start.py", "example.gds"):
        shutil.copy(EXAMPLES / name, tmp_path / name)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(tmp_path / "quick_start.py"), run_name="__main__")

    report = tmp_path / "drc.lyrdb"
    assert report.is_file()
    assert _declared_rules(report) == set(EXPECTED)
    assert _markers_per_rule(report) == Counter(EXPECTED)


def test_deck_template_passes_its_own_tests(tmp_path):
    """The template a new deck is copied from works as copied.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds the copy, so the working tree is left as it was.
    """
    deck = tmp_path / "deck"
    shutil.copytree(EXAMPLES / "deck_template", deck)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                          cwd=deck, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]
