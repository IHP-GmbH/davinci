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
"""The ``profile`` GPU check reads a deck run's ``[CMD]`` lines into a per-command table.

``python -m testing.gpu_checks profile`` runs a deck on a design per gpu switch
with ``DAVINCI_COMMAND_PROFILE=1`` and aggregates the ``[CMD]`` lines the
engine's run logger writes (``davinci._flatlog``). The aggregation and the
check's argument rules are pinned here on a hand-written log, without a deck
or a device: per command the calls, the seconds and the lane counters summed,
the deck's own total read, lines of other kinds ignored; and ``profile`` is
refused without its deck and design.
"""

import pytest

import gpu_checks  # pylint: disable=import-error  # testing/, on the path in a test run

#: A parser of logs: no engine command runs, on any device.
pytestmark = pytest.mark.host

LOG = """\
$ python run_drc.py --path=chip.oas
[davinci] layer 1/0 TOTAL: 2 polygons, 8 edges, from 1 cells
[CMD] cmd=space seconds=1.500000 lane_calls=1 lane_markers=120 net_joins=0 relation_calls=0 merge_clusters=0 lane_declined=0 lane_startup=0.250000 pid=10
[FLAT] layer=1/0 cmd=space why=build stored_rows=2 cells=1 flat_rows=2 flat_points=8 bytes=96 seconds=0.000100 pid=10
[CMD] cmd=space seconds=0.250000 lane_calls=0 lane_markers=0 net_joins=0 relation_calls=0 merge_clusters=0 lane_declined=1 pid=11
[CMD] cmd=interacting seconds=2.000000 lane_calls=0 lane_markers=0 net_joins=1 relation_calls=1 merge_clusters=0 pid=11
[CMD] cmd=merged seconds=0.125000 lane_calls=0 lane_markers=0 net_joins=0 relation_calls=0 merge_clusters=3 lane_declined=0 pid=10
[CMD] cmd=sized seconds=3.000000 lane_calls=0 lane_markers=0 net_joins=0 relation_calls=0 merge_clusters=0 lane_declined=0 lane_startup=0.000000 rss_mib=1000.500->3500.250 hwm_mib=4000.000 pid=12
[CMD] cmd=sized seconds=1.000000 lane_calls=0 lane_markers=0 net_joins=0 relation_calls=0 merge_clusters=0 lane_declined=0 lane_startup=0.000000 rss_mib=3500.250->3000.000 hwm_mib=4000.000 pid=12
01-Dec-2026 15:00:00 | INFO    | Total DRC Run time: 86.02 seconds (including execution, analysis, and reporting)
[cap] rc=1 elapsed=90s peak_pss_gb=9.00 caps=CLEAN
"""


def test_the_profile_sums_each_command_and_reads_the_deck_total(tmp_path):
    """Two space calls become one row of two calls; the lane counters add up; the total is the deck's."""
    log = tmp_path / "profile-auto.log"
    log.write_text(LOG, encoding="utf-8")
    table, total, drc = gpu_checks.profile_of(str(log))
    assert set(table) == {"space", "interacting", "merged", "sized"}
    assert table["space"] == {"calls": 2, "seconds": 1.75, "lane_calls": 1, "lane_markers": 120, "net_joins": 0,
                              "relation_calls": 0, "merge_clusters": 0, "lane_declined": 1, "lane_startup": 0.25,
                              "startups": 1, "rss_growth_mib": 0.0, "hwm_mib": 0.0}
    # a line without the declined count or the start-up (an older engine's) reads as none
    assert table["interacting"]["calls"] == 1 and table["interacting"]["net_joins"] == 1
    assert table["interacting"]["lane_declined"] == 0 and table["interacting"]["startups"] == 0
    assert table["interacting"]["relation_calls"] == 1 and table["merged"]["merge_clusters"] == 3
    # the memory fields: growth only (the second call shrank the process), the highest high-water mark
    assert table["sized"]["calls"] == 2 and table["sized"]["rss_growth_mib"] == pytest.approx(2499.75)
    assert table["sized"]["hwm_mib"] == 4000.0 and table["merged"]["hwm_mib"] == 0.0
    assert total == pytest.approx(7.875) and drc == pytest.approx(86.02)


def test_a_log_without_profile_lines_is_empty(tmp_path):
    """A run without the switch gives no table and no total, so the check fails it as 'no [CMD] lines'."""
    log = tmp_path / "profile-off.log"
    log.write_text("$ python run_drc.py\n[davinci] layer 1/0 TOTAL: 2 polygons\n", encoding="utf-8")
    assert gpu_checks.profile_of(str(log)) == ({}, 0.0, 0.0)


def test_the_profile_check_needs_its_deck_and_design():
    """``profile`` without --deck and --design is a usage error; with both it parses its own options."""
    with pytest.raises(SystemExit):
        gpu_checks.parse_arguments(["profile", "--deck", "/decks/one"])
    args = gpu_checks.parse_arguments(["profile", "--deck", "/decks/one", "--design", "/designs/chip.oas",
                                       "--design-args=--mp=4,--max_threads=8", "--arms", "off,auto", "--top", "10",
                                       "--route", "relations"])
    assert args.checks == ("profile",) and args.design_args == "--mp=4,--max_threads=8"
    assert args.arms == "off,auto" and args.top == 10 and args.route == "relations"
