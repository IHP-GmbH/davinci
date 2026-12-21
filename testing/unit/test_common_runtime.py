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
"""``davinci.host``: the run setup and the host's free memory.

This covers the run's resource decision (the OpenMP pool the C++ kernels
share, the user's ceilings, the machine's cores) and the host memory free
to this process.

MEMORY IS TESTED WITH A FAKE FILESYSTEM, not a real cgroup. The free
memory is the tighter of host-free and the cgroup allowance, and a test
that could only run inside a container would never run. The cgroup files
are monkeypatched, so the minimum is exercised on any machine.
"""

import pytest

from davinci import _kernel
from davinci import host as C
from davinci.settings import settings


@pytest.fixture
def keep_ceiling():
    """Restore ``settings.max_memory_gb`` afterwards.

    Yields
    ------
    None
        The test runs in between.
    """
    before = settings.max_memory_gb
    yield
    settings.max_memory_gb = before


@pytest.fixture
def keep_setup():
    """Restore every setting used by the fake-machine table."""
    before = (settings.device, settings.threads, settings.max_threads,
              settings.max_memory_gb, settings.gpu)
    yield
    settings.device, settings.threads = before[:2]
    settings.max_threads, settings.max_memory_gb, settings.gpu = before[2:]


FAKE_MACHINES = [
    pytest.param(24, 22, 8, 2, 24, 2.0,
                 "cpu", 2, 2, id="ceiling-below-explicit"),
    pytest.param(24, 22, 2, 8, 24, 4.0,
                 "cpu", 2, 2, id="ceiling-above-explicit"),
    pytest.param(24, 22, None, 12, 5, None,
                 "cpu", 5, 2, id="adopt-app-pool"),
    pytest.param(24, 22, None, 3, 5, 2.0,
                 "cpu", 3, 2, id="cap-app-pool"),
    pytest.param(24, 24, None, None, 24, 1.0,
                 "auto", 15, 2, id="automatic-laptop"),
    pytest.param(48, 8, None, 4, 48, 2.0,
                 "cpu", 4, 4, id="busy-server"),
]


@pytest.mark.parametrize(
    "cores,idle,threads,max_threads,app_pool,max_memory_gb,"
    "device,want_threads,want_reserve",
    FAKE_MACHINES)
def test_fake_machine_decisions(keep_setup, monkeypatch, cores, idle, threads,
                                max_threads, app_pool, max_memory_gb,
                                device, want_threads, want_reserve):
    """One deterministic table drives every run-setup decision."""
    settings.device = device
    settings.gpu = "auto"
    settings.threads = threads
    settings.max_threads = max_threads
    settings.max_memory_gb = max_memory_gb
    native_team, reserve = _kernel._thread_plan(cores, cores, idle, app_pool)
    assert reserve == want_reserve
    assert min(threads or native_team, max_threads or cores) == want_threads
    monkeypatch.setattr(_kernel, "run_context_resources", lambda: {
        "machine_cores": cores, "usable_cores": cores, "idle_cores": idle,
        "reserve_cores": reserve})
    monkeypatch.setattr(C, "_RUN_SETUP_LOGGED", False)
    setup = C.run_setup()
    assert setup["threads"] == C.resolve_threads()
    # rulings 8 and 8b: "auto" may use the GPU, so the setup says "auto", not the host
    assert setup == {"device": device,
                     "threads": C.resolve_threads(), "max_threads": max_threads,
                     "max_memory_gb": max_memory_gb,
                     "machine_cores": cores, "usable_cores": cores, "idle_cores": idle,
                     "reserve_cores": want_reserve}


@pytest.mark.parametrize("device,gpu,said", [
    ("auto", "auto", "auto"), ("auto", "on", "auto"), ("gpu", "auto", "gpu"),
    ("auto", "off", "cpu"), ("gpu", "off", "cpu"), ("cpu", "on", "cpu")])
def test_the_setup_names_the_device_policy(keep_setup, monkeypatch, device, gpu, said):
    """``"cpu"`` whenever the device word or the gpu switch keeps the run on the host."""
    settings.device = device
    settings.gpu = gpu
    monkeypatch.setattr(C, "_RUN_SETUP_LOGGED", False)
    assert C.run_setup()["device"] == said


def test_public_run_setup_logs_once(keep_setup, monkeypatch, caplog):
    """The public snapshot and auto's temporary choice share one log."""
    import davinci

    settings.device = "auto"
    settings.gpu = "off"
    settings.threads = None
    settings.max_threads = 2
    settings.max_memory_gb = 3.0
    monkeypatch.setattr(C, "_RUN_SETUP_LOGGED", False)
    caplog.set_level("INFO", logger="davinci")
    first = davinci.run_setup()
    second = davinci.run_setup()
    messages = [record.getMessage() for record in caplog.records
                if record.name == "davinci"]
    assert first == second
    assert first["device"] == "cpu"
    assert 1 <= first["threads"] <= 2
    assert first["threads"] == _kernel.run_context_threads()
    assert len(messages) == 1
    assert messages[0].startswith("run setup: ")


class TestFreeBytes:
    """The tighter of host-free and the cgroup allowance (``host_free_bytes``)."""

    def test_it_returns_a_positive_int(self, keep_ceiling):
        settings.max_memory_gb = None
        free = C.host_free_bytes()
        assert isinstance(free, int)
        assert free > 0

    def test_the_cgroup_allowance_tightens_it(self, keep_ceiling, tmp_path,
                                              monkeypatch):
        """A container's box, faked so the branch runs anywhere.

        ``memory.max`` minus ``memory.current`` is the allowance, and a
        run inside one must budget against it rather than against the
        host.
        """
        settings.max_memory_gb = None
        group = tmp_path / "sys" / "fs" / "cgroup" / "davinci"
        group.mkdir(parents=True)
        (group / "memory.max").write_text("1048576\n")      # 1 MB
        (group / "memory.current").write_text("0\n")
        self._fake_cgroup(monkeypatch, tmp_path, "/davinci")
        assert C.host_free_bytes() <= (1 << 20)

    def test_an_exhausted_cgroup_gives_zero(self, keep_ceiling, tmp_path,
                                            monkeypatch):
        settings.max_memory_gb = None
        group = tmp_path / "sys" / "fs" / "cgroup" / "davinci"
        group.mkdir(parents=True)
        (group / "memory.max").write_text("1000\n")
        (group / "memory.current").write_text("4000\n")     # over its box
        self._fake_cgroup(monkeypatch, tmp_path, "/davinci")
        assert C.host_free_bytes() == 0

    def test_an_unlimited_cgroup_is_ignored(self, keep_ceiling, tmp_path,
                                            monkeypatch):
        """``memory.max`` of "max" means no box; do not parse it as one."""
        settings.max_memory_gb = None
        group = tmp_path / "sys" / "fs" / "cgroup" / "davinci"
        group.mkdir(parents=True)
        (group / "memory.max").write_text("max\n")
        self._fake_cgroup(monkeypatch, tmp_path, "/davinci")
        assert C.host_free_bytes() > 0

    def test_no_cgroup_files_at_all(self, keep_ceiling, tmp_path,
                                    monkeypatch):
        """Not every kernel has cgroup v2; the read must not raise."""
        settings.max_memory_gb = None
        self._fake_cgroup(monkeypatch, tmp_path, "/absent")
        assert C.host_free_bytes() > 0

    @staticmethod
    def _fake_cgroup(monkeypatch, root, path):
        """Redirect the two cgroup reads into a temporary tree.

        Parameters
        ----------
        monkeypatch : pytest.MonkeyPatch
            The patcher.
        root : pathlib.Path
            Tree holding ``sys/fs/cgroup``.
        path : str
            What ``/proc/self/cgroup`` should report.
        """
        member = root / "proc" / "self" / "cgroup"
        member.parent.mkdir(parents=True)
        member.write_text(f"0::{path}\n")
        monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(root))

    def test_it_survives_settings_being_unimportable(self, monkeypatch):
        """The reading must be usable when loaded outside the package.

        A sizing decision that cannot be made without the settings
        module is a sizing decision that cannot be made at all.
        ``sys.modules[name] = None`` is what makes an import raise
        ImportError without unloading the real module.
        """
        import sys
        monkeypatch.setitem(sys.modules, "davinci.settings", None)
        free = C.host_free_bytes()
        assert isinstance(free, int) and free > 0
