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
"""The deckmem diagnostic (``testing/deck_memory.py``) on fake decks.

A diagnostic that read a deck run wrongly would point at the wrong table, so
its reading is tested here: each arm is this interpreter and a folder whose
``run_drc.py`` prints the parallel runner's lines, writes a report and a log
into its run folder and exits 1 as a deck run with violations does. No
layout, deck or engine call is involved.
"""

import json
import os
import sys

import pytest

from testing import deck_memory

#: A fake deck runner: PEAKS / BASE / TOTAL are filled in per arm.
FAKE_RUNNER = '''
import os, sys
switches = dict(a.split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
run = switches["--run_dir"]
os.makedirs(run, exist_ok=True)
for table, peak in PEAKS.items():
    print(f"01-Dec | INFO | [PAR] table={table} wall=1.50 cpu=3.00 threads=2 "
          f"peak_private_mib={peak} base_mib=BASE exit=0 threads_max=2")
print("01-Dec | INFO | Parallel tables done in 3.0 s; this process's CPU meanwhile 0.1 s; run total "
      "at most TOTAL MiB as read (ceiling 21504 MiB); paused 1, stopped 0, out of their share 2, "
      "re-run alone 0, re-run alone with private bytes not counted 0; thread shares raised 0, "
      "given back 0")
with open(os.path.join(run, "chip_main.log"), "w") as fh:
    fh.write("[PAR] table=logged wall=0.50 cpu=0.50 threads=1 peak_private_mib=7 base_mib=BASE "
             "exit=0 threads_max=1\\n")
with open(os.path.join(run, "chip_main_full.lyrdb"), "w") as fh:
    fh.write("<report-database/>")
site = sys.modules.get("sitecustomize")
print("switches", " ".join(sorted(k for k in switches if k not in ("--path", "--run_dir"))))
print("trace", os.environ.get("DECKMEM_TRACE"), getattr(site, "__file__", None))
# the decks' runner forks its table workers from a thread of its own: the hook must be there too
import threading
seen = []
worker = threading.Thread(target=lambda: seen.append(sys.getprofile() is not None))
worker.start()
worker.join()
print("thread profile", seen[0], "main profile", sys.getprofile() is not None, flush=True)
sys.exit(1)
'''


def _deck(tmp_path, name, peaks, base, total):
    """A fake deck folder whose runner reports these tables, base and total."""
    folder = tmp_path / name
    folder.mkdir()
    text = FAKE_RUNNER.replace("PEAKS", repr(peaks)).replace("BASE", str(base)).replace("TOTAL", str(total))
    (folder / "run_drc.py").write_text(text)
    return folder


def _run(tmp_path, *extra):
    """deckmem's main on two fake arms: its exit status and the log folder."""
    base = _deck(tmp_path, "deck_a", {"metal1": 100, "via1": 200}, 50, 900)
    port = _deck(tmp_path, "deck_b", {"metal1": 130, "via1": 190}, 60, 950)
    logs = tmp_path / "logs"
    code = deck_memory.main([f"--design={tmp_path / 'chip.oas'}",
                             f"--arm=base:{sys.executable}:{base}", f"--arm=port:{sys.executable}:{port}",
                             "--design-args=--mp=4,--max_threads=2", *extra, f"--log-dir={logs}"])
    return code, logs / "deckmem"


def test_tables_are_compared_largest_growth_first(tmp_path, capsys):
    code, logs = _run(tmp_path, "--rounds=2")
    out = capsys.readouterr().out
    assert code == 0
    # the table rows are indented four spaces (a run's cgroup line six)
    rows = [line.split() for line in out.splitlines() if line.startswith("    ") and line[4] != " "]
    assert [row[:4] for row in rows] == [["metal1", "100", "130", "+30"], ["logged", "7", "7", "+0"],
                                         ["via1", "200", "190", "-10"]]
    assert "sum of the tables' peaks: 307 -> 327 MiB (+20)" in out
    assert "median base: 50.00 -> 60.00 MiB (+10.00)" in out
    assert "median total: 900.00 -> 950.00 MiB (+50.00)" in out
    runs = [line for line in out.splitlines() if line.startswith("  base_r") or line.startswith("  port_r")]
    assert len(runs) == 4 and all("p/s/o/r 1/0/2/0" in line and "3 tables" in line for line in runs)
    # the rounds alternate the arms: base first, then port first
    assert [line.split()[1] for line in out.splitlines() if line.startswith("[deckmem] ") and ": rc" in line] \
        == ["base_r1:", "port_r1:", "port_r2:", "base_r2:"]


def test_reports_are_hashed_then_removed_and_logs_stay(tmp_path, capsys):
    code, logs = _run(tmp_path)
    out = capsys.readouterr().out
    assert code == 0
    hashes = {line.split("reports ")[1] for line in out.splitlines() if "reports " in line}
    assert len(hashes) == 1                    # both arms wrote the same report
    for label in ("base_r1", "port_r1"):
        assert not list((logs / label / "rd").glob("*.lyrdb"))
        assert (logs / label / "rd" / "chip_main.log").exists()
        text = (logs / label / "stdout.log").read_text()
        assert "switches --max_threads --mp" in text
        # no trace asked: no trace folder named, no site module of the run's own loaded
        line = next(x for x in text.splitlines() if x.startswith("trace "))
        assert line.startswith("trace None ") and str(logs / label) not in line
        assert "thread profile False main profile False" in text


def test_the_trace_reaches_the_deck_interpreter(tmp_path, capsys):
    code, logs = _run(tmp_path, "--trace")
    capsys.readouterr()
    assert code == 0
    for label in ("base_r1", "port_r1"):
        folder = logs / label
        text = (folder / "stdout.log").read_text()
        line = next(x for x in text.splitlines() if x.startswith("trace "))
        assert line == f"trace {folder / 'trace'} {folder / 'site' / 'sitecustomize.py'}"
        # the engine is installed where the suite runs, so the hook is on: on the main thread and
        # on a thread started later (where the decks' runner forks its table workers)
        assert "thread profile True main profile True" in text


def test_a_trace_is_read_per_process(tmp_path):
    # a row: call, resident at its start, peak, at its end, seconds, private bytes after it, their growth
    rows = {"101": [["@output", "M1.1"], ["space", 1000, 5000, 1200, 0.5, 300, 200],
                    ["merged", 2000, 3000, 2500, 0.1, 900, 600], ["space", 4000, 6000, 4100, 0.2, 800, -100]],
            "102": [["width", 100, 900, 150, 0.2, 50, 50]],
            "103": [["read_layer", 0, 7000, 7000, 1.0, 7000, 7000]]}
    for pid, lines in rows.items():
        (tmp_path / f"{pid}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in lines))
    # a process that wrote no rule is named by its peak's rank, so two arms' runners and parents compare
    assert deck_memory.read_trace(str(tmp_path)) == {
        "M1.1": {"rises": {"space": 4000, "merged": 1000}, "peak": (6000, "space", 4000),
                 "grown": {"space": 100, "merged": 600}, "private": 900},
        "silent#1": {"rises": {"read_layer": 7000}, "peak": (7000, "read_layer", 0),
                     "grown": {"read_layer": 7000}, "private": 7000},
        "silent#2": {"rises": {"width": 800}, "peak": (900, "width", 100),
                     "grown": {"width": 50}, "private": 50}}


def test_the_trace_comparison_names_the_process_and_the_call(capsys):
    base = {"M1.1": {"rises": {"space": 1024}, "peak": (4096, "space", 1024), "grown": {"space": 1024},
                     "private": 2048}}
    port = {"M1.1": {"rises": {"space": 1024}, "peak": (5120, "space", 1024), "grown": {"space": 3072},
                     "private": 4096}}
    deck_memory.print_trace([{"arm": "base", "trace": base}, {"arm": "port", "trace": port}], "base", "port", 8)
    rows = [line.split() for line in capsys.readouterr().out.splitlines() if line.startswith("    ")]
    assert rows[0] == ["M1.1", "priv", "2", "4", "+2", "peak", "4", "5", "space", "(1)", "/", "space", "(1)"]
    assert rows[1] == ["M1.1", "space", "1", "1", "+0"]       # the transient rise: equal
    assert rows[2] == ["M1.1", "space", "1", "3", "+2"]       # the private bytes the calls added: +2 MiB


def test_a_failed_run_fails_the_diagnostic(tmp_path, capsys):
    deck = tmp_path / "broken"
    deck.mkdir()
    (deck / "run_drc.py").write_text("import sys\nprint('no layout')\nsys.exit(2)\n")
    code = deck_memory.main([f"--design={tmp_path / 'chip.oas'}", f"--arm=only:{sys.executable}:{deck}",
                             f"--log-dir={tmp_path / 'logs'}"])
    out = capsys.readouterr().out
    assert code == 1 and "      | no layout" in out


@pytest.mark.parametrize("spec", ["bad", "name:python", "name::deck"])
def test_an_arm_names_an_interpreter_and_a_deck(spec):
    with pytest.raises(SystemExit):
        deck_memory.parse_arguments(["--design=x", f"--arm={spec}"])


def test_the_cgroup_is_read_by_its_parts():
    got = deck_memory.cgroup_parts(os.getpgid(0))
    if got is not None:                        # a cgroup v2 machine (the servers): its parts and outsiders
        parts, outside, names = got
        assert set(parts) <= set(deck_memory.STAT_KEYS) and all(v >= 0 for v in parts.values())
        assert outside >= 0 and isinstance(names, set)
    assert deck_memory.cgroup_current() is None or deck_memory.cgroup_current() > 0


def test_an_arm_names_its_versions():
    line = deck_memory.arm_versions(sys.executable)
    assert line.startswith("python ") and " numpy " in line and " davinci " in line
    assert deck_memory.arm_versions(os.devnull).startswith(("exit ", "cannot ask"))
