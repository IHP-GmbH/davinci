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
"""The native default is shared by API calls and public setup reports."""

import json
import os
import subprocess
import sys

import pytest

from davinci import _kernel


_AFFINITIES = [count for count in (1, 2, 3, 6)
               if hasattr(os, "sched_getaffinity")
               and count <= len(os.sched_getaffinity(0))]


def _child(body, *, count=None, app_team=None):
    """Read only scalar context state in an isolated OpenMP process."""
    env = dict(os.environ)
    env.pop("OMP_NUM_THREADS", None)
    if app_team is not None:
        env["OMP_NUM_THREADS"] = str(app_team)
    prefix = ""
    if count is not None:
        prefix = ("import os; os.sched_setaffinity(0, "
                  f"sorted(os.sched_getaffinity(0))[:{count}])\n")
    source = prefix + """
import json
import os
import davinci
from davinci import _kernel
from davinci._runcontext import resolve_threads
s = davinci.settings
s.threads = s.max_threads = None

def api_threads():
    import numpy as np
    layer = davinci.Layer.from_vertices(
        1, 0, np.array([0, 10, 10, 0], dtype=np.int32),
        np.array([0, 0, 10, 10], dtype=np.int32),
        np.array([4], dtype=np.int64))
    assert layer.merged().size == 1
    return _kernel.run_context_threads()
""" + body
    result = subprocess.run([sys.executable, "-c", source], env=env,
                            capture_output=True, text=True, check=True,
                            timeout=30)
    return json.loads(result.stdout)


@pytest.mark.parametrize("count", _AFFINITIES)
@pytest.mark.parametrize("setup_first", [False, True], ids=["api-first", "setup-first"])
def test_affinity_defaults(count, setup_first):
    """Affinity and quota bound the formula whichever interface is used first."""
    result = _child(f"""
host_team = _kernel.max_threads()
first = davinci.run_setup()["threads"] if {setup_first} else api_threads()
setup = davinci.run_setup()
print(json.dumps([first, api_threads(), setup, host_team]))
""", count=count)
    first, api, setup, host_team = result
    assert 1 <= setup["usable_cores"] <= count
    # On an unrestricted cgroup the affinity mask is the usable budget.
    with open("/proc/self/cgroup", encoding="ascii") as stream:
        group = stream.read().split("0::")[-1].strip()
    quota_path = "/sys/fs/cgroup" + group + "/cpu.max"
    quota = 0
    if os.path.isfile(quota_path):
        with open(quota_path, encoding="ascii") as stream:
            quota = _kernel._parse_cpu_quota(stream.read())
    assert setup["usable_cores"] == min(count, quota or count)
    want, reserve = _kernel._thread_plan(
        setup["machine_cores"], setup["usable_cores"], setup["idle_cores"], host_team)
    assert setup["reserve_cores"] == reserve
    budget = min(max(1, setup["usable_cores"] - reserve), setup["idle_cores"])
    expected = (host_team if host_team != setup["usable_cores"]
                else max(1, budget - budget // 3))
    assert first == api == setup["threads"] == want == expected


@pytest.mark.parametrize("count", _AFFINITIES)
def test_formula_with_matching_host_team(count):
    """An uncustomized host team uses the measured native idle budget."""
    setup = _child(f"_kernel.set_threads({count})\n"
                   "print(json.dumps(davinci.run_setup()))", count=count)
    usable = setup["usable_cores"]
    want, _ = _kernel._thread_plan(
        setup["machine_cores"], usable, setup["idle_cores"], count)
    assert setup["threads"] == want


@pytest.mark.parametrize("count", _AFFINITIES)
def test_affinity_change_updates_cached_budget(count):
    """A changed affinity refreshes the budget without adopting our own team."""
    result = _child(f"""
_kernel.set_threads({count})
first = davinci.run_setup()
again = davinci.run_setup()
os.sched_setaffinity(0, [min(os.sched_getaffinity(0))])
last = davinci.run_setup()
print(json.dumps([first, again, last]))
""", count=count)
    first, again, last = result
    assert first == again
    assert last["usable_cores"] == last["idle_cores"] == 1
    want = count if first["usable_cores"] != count else 1
    assert last["threads"] == want


def test_explicit_ceiling_and_restore():
    """Explicit and automatic settings have one ceiling and no feedback loop."""
    result = _child("""
auto = resolve_threads()
s.threads = 7
explicit = resolve_threads()
s.max_threads = 1
capped_explicit = resolve_threads()
s.threads = None
capped_auto = resolve_threads()
s.max_threads = None
restored = resolve_threads()
print(json.dumps([auto, explicit, capped_explicit, capped_auto, restored,
                  davinci.run_setup()["threads"]]))
""", count=1, app_team=2)
    assert result == [2, 7, 1, 1, 2, 2]


def test_explicit_first_preserves_original_host_team():
    """An explicit first command cannot replace the captured host preference."""
    result = _child("""
s.threads = 7
explicit = resolve_threads()
s.threads = None
print(json.dumps([explicit, resolve_threads(), davinci.run_setup()["threads"]]))
""", count=1, app_team=2)
    assert result == [7, 2, 2]


def test_presized_host_team():
    """A host-supplied team is adopted; no parallel work is launched."""
    result = _child("""
api = resolve_threads()
s.max_threads = 2
print(json.dumps([api, davinci.run_setup()["threads"], resolve_threads()]))
""", count=1, app_team=3)
    assert result == [3, 2, 2]


@pytest.mark.parametrize("machine,usable,idle,host,want,reserve", [
    (64, 1, 1, 1, 1, 2), (64, 2, 2, 2, 1, 2),
    (64, 3, 3, 3, 1, 2), (64, 6, 6, 6, 3, 2),
    (64, 47, 47, 47, 30, 2), (64, 48, 48, 48, 30, 4),
    (64, 6, 2, 6, 2, 2), (64, 6, 6, 2, 2, 2),
])
def test_native_rule_uses_usable_budget(machine, usable, idle, host, want, reserve):
    """Reserve thresholds, idle limits and rounding use usable CPUs."""
    assert _kernel._thread_plan(machine, usable, idle, host) == (want, reserve)


@pytest.mark.parametrize("text,want", [
    ("max 100000\n", 0), ("200000 100000", 2),
    ("250000 100000", 3), ("1 100000", 1),
    ("18446744073709551615 1", 2147483647),
])
def test_cpu_quota_parser(text, want):
    """cpu.max rounds fractional CPU quotas up and recognizes unlimited."""
    assert _kernel._parse_cpu_quota(text) == want


@pytest.mark.parametrize("text", ["", "max", "0 100", "1 0", "-1 10",
                                  "1 x", "max 0", "1 2 extra", "1.5 10",
                                  "18446744073709551616 1"])
def test_cpu_quota_parser_rejects_invalid(text):
    """Malformed or overflowing quota readings cannot create a thread budget."""
    with pytest.raises(ValueError, match="cpu.max"):
        _kernel._parse_cpu_quota(text)
