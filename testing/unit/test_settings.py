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
"""``davinci.settings``, everything except the finding policies.

The policies have their own file. What is here is the rest of the only
configuration surface the engine has: the spill directory, the mode,
the device, and the thread and memory ceilings.

WHAT A SETTING OWES THE USER. Each of these refuses a bad value AT THE
SETTER, not at the first use -- a script that sets an unwritable spill
directory, opens a 4 GB layout and only then hears about it has been
told in the wrong place. That is a property worth testing directly,
because it is invisible from the outside until the day it matters:
these tests assert the raise happens on assignment and that the
attribute is UNCHANGED afterwards, which is the half a `pytest.raises`
alone would miss.

THE SETTINGS OBJECT IS PROCESS-WIDE. Every test here restores what it
touched -- see the ``keep`` fixture -- because a leaked setting does
not fail this file, it fails a later one.
"""

import os
import tempfile

import pytest

from davinci import _kernel
from davinci.settings import Settings, settings

DEFAULTS = {
    "temp_dir": None,
    "mode": "deep",
    # the owner's ruling 8b: the GPU where it is measured faster, else the CPU
    "device": "auto",
    "memory_ceiling_gb": None,
    "max_memory_gb": None,
    "max_threads": None,
    "threads": None,
}


@pytest.fixture
def keep():
    """Restore every non-finding setting afterwards.

    Yields
    ------
    None
        The test runs in between.
    """
    before = {name: getattr(settings, name) for name in DEFAULTS}
    yield
    for name, value in before.items():               # loop-ok: fixed
        setattr(settings, name, value)


#: The environment variables that seed a Settings' defaults (a runner sets
#: some of them, e.g. ``DAVINCI_GPU=off`` on CI's CPU path).
SEEDS = ("DAVINCI_DEVICE", "DAVINCI_GPU", "DAVINCI_GPU_DEVICES",
         "DAVINCI_GPU_DISTANCE_MIN_EDGES", "DAVINCI_MACHINE_PROBE",
         "DAVINCI_MAX_GPU_MEMORY_GB")


@pytest.fixture
def fresh(monkeypatch):
    """A private Settings, for tests that must not touch the singleton.

    Returns
    -------
    Settings
        A new instance at the code's defaults: the environment variables
        that would seed them are cleared first.
    """
    for name in SEEDS:                                 # loop-ok: fixed
        monkeypatch.delenv(name, raising=False)
    return Settings()


class TestDefaults:
    """A fresh Settings starts at values, not at probes."""

    @pytest.mark.parametrize("name,value", sorted(DEFAULTS.items()))
    def test_default(self, fresh, name, value):
        assert getattr(fresh, name) == value

    def test_no_default_depends_on_the_machine(self, fresh):
        """Only the memory ceiling may say "ask the kernel", and it
        does that with None rather than with a guessed number.
        """
        assert fresh.memory_ceiling_gb is None
        assert fresh.temp_dir is None

    def test_the_singleton_is_a_settings(self):
        assert isinstance(settings, Settings)

    def test_it_holds_no_attribute_it_did_not_declare(self, fresh):
        assert not hasattr(fresh, "__dict__")
        with pytest.raises(AttributeError):
            fresh.nonesuch = 1


class TestTempDir:
    """The spill directory: created and checked at assignment."""

    def test_none_means_the_platform_default(self, keep):
        settings.temp_dir = None
        assert settings.temp_dir is None
        assert settings.resolve_temp_dir() == tempfile.gettempdir()

    def test_a_path_is_stored_and_resolved(self, keep, tmp_path):
        target = str(tmp_path / "spill")
        settings.temp_dir = target
        assert settings.temp_dir == target
        assert settings.resolve_temp_dir() == target

    def test_it_is_created_if_absent(self, keep, tmp_path):
        target = str(tmp_path / "deep" / "nested" / "spill")
        assert not os.path.exists(target)
        settings.temp_dir = target
        assert os.path.isdir(target)

    def test_an_existing_directory_is_accepted(self, keep, tmp_path):
        settings.temp_dir = str(tmp_path)
        assert settings.temp_dir == str(tmp_path)

    def test_a_pathlike_is_accepted(self, keep, tmp_path):
        """``os.fspath``: a ``Path`` is what a modern script has."""
        settings.temp_dir = tmp_path / "viapath"
        assert settings.temp_dir == str(tmp_path / "viapath")

    def test_an_empty_path_refuses(self, keep):
        with pytest.raises(ValueError, match="non-empty path or None"):
            settings.temp_dir = ""

    def test_a_path_that_cannot_be_created_refuses(self, keep, tmp_path):
        """A file where a directory must go.

        ``makedirs`` raises ``NotADirectoryError``/``FileExistsError``
        here, and the setter has to turn either into the ValueError
        the API documents.
        """
        blocker = tmp_path / "iamafile"
        blocker.write_text("x")
        with pytest.raises(ValueError, match="cannot be created"):
            settings.temp_dir = str(blocker / "under")

    def test_an_unwritable_directory_refuses(self, keep, tmp_path):
        """And under root there is nothing to refuse, so it accepts.

        WRITTEN AS A SKIP UNTIL 2026-09-04. Root ignoring the write bit
        is not an absent test, it is the OTHER behaviour, and a summary
        line saying "skipped" cannot tell the two apart. Both branches
        are asserted, so whichever user the suite runs as, it records
        an answer.
        """
        locked = tmp_path / "locked"
        locked.mkdir(mode=0o500)
        try:
            if os.geteuid() == 0:
                settings.temp_dir = str(locked)
                assert settings.temp_dir == str(locked)
            else:
                with pytest.raises(ValueError, match="not writable"):
                    settings.temp_dir = str(locked)
        finally:
            locked.chmod(0o700)

    def test_a_refusal_leaves_the_old_value(self, keep, tmp_path):
        """The half a bare ``raises`` would miss.

        A setter that validated after assigning would pass every test
        above and leave the object holding a value it just refused.
        """
        settings.temp_dir = str(tmp_path)
        with pytest.raises(ValueError):
            settings.temp_dir = ""
        assert settings.temp_dir == str(tmp_path)


class TestMode:
    """One legal value, and two different refusals."""

    def test_deep_is_the_default_and_is_accepted(self, keep):
        settings.mode = "deep"
        assert settings.mode == "deep"

    def test_case_and_padding_are_forgiven(self, keep):
        settings.mode = "  DEEP  "
        assert settings.mode == "deep"

    def test_flat_raises_not_implemented(self, keep):
        """``flat`` gets its own exception type, deliberately.

        A deck asking for flat is asking for something that existed
        and was removed; anything else is a typo. ``NotImplementedError``
        against ``ValueError`` is how the message tells them apart.
        """
        with pytest.raises(NotImplementedError, match="deep is the only"):
            settings.mode = "flat"

    def test_flat_is_also_case_insensitive(self, keep):
        with pytest.raises(NotImplementedError):
            settings.mode = "FLAT"

    def test_anything_else_raises_value_error(self, keep):
        with pytest.raises(ValueError, match='must be "deep"'):
            settings.mode = "hierarchical"

    def test_a_refusal_leaves_the_old_value(self, keep):
        with pytest.raises(ValueError):
            settings.mode = "nonsense"
        assert settings.mode == "deep"

    def test_the_message_names_the_flat_route_distinction(self, keep):
        """The refusal must not read as "the engine cannot do flat".

        It still runs a top-down leg internally; the message says so,
        and that sentence is the whole reason the setter refuses with
        prose instead of a bare name.
        """
        with pytest.raises(NotImplementedError) as caught:
            settings.mode = "flat"
        assert "routing decision" in str(caught.value)


class TestDevice:
    """``cpu`` or ``gpu`` -- and never the backend's own word."""

    @pytest.mark.parametrize("value", ["cpu", "gpu", "auto", " GPU ", "Cpu"])
    def test_accepted(self, keep, value):
        settings.device = value
        assert settings.device == value.strip().lower()

    def test_cuda_is_refused(self, keep):
        """The vendor's word is not this API's word.

        Accepting it would bind the public vocabulary to one
        implementation and make a vendor-neutral backend a breaking
        change instead of a substitution.
        """
        with pytest.raises(ValueError, match='"cpu", "gpu" or "auto"'):
            settings.device = "cuda"

    @pytest.mark.parametrize("value", ["", "CUDA:0", "mps", "xpu", "0"])
    def test_other_values_refuse(self, keep, value):
        with pytest.raises(ValueError):
            settings.device = value

    def test_a_refusal_leaves_the_old_value(self, keep):
        settings.device = "gpu"
        with pytest.raises(ValueError):
            settings.device = "cuda"
        assert settings.device == "gpu"


class TestMaxMemory:
    """A ceiling, and the headroom measured against it."""

    def test_none_is_the_default_and_accepted(self, keep):
        settings.max_memory_gb = None
        assert settings.max_memory_gb is None

    @pytest.mark.parametrize("value", [1, 0.5, 12, 1e-6])
    def test_a_positive_number_is_stored_as_a_float(self, keep, value):
        settings.max_memory_gb = value
        assert settings.max_memory_gb == float(value)
        assert isinstance(settings.max_memory_gb, float)

    @pytest.mark.parametrize("value", [0, -1, -0.5])
    def test_non_positive_refuses(self, keep, value):
        with pytest.raises(ValueError, match="positive or None"):
            settings.max_memory_gb = value

    def test_a_string_number_is_coerced(self, keep):
        settings.max_memory_gb = "2.5"
        assert settings.max_memory_gb == 2.5

    def test_a_non_number_refuses(self, keep):
        with pytest.raises((ValueError, TypeError)):
            settings.max_memory_gb = "plenty"

    def test_a_refusal_leaves_the_old_value(self, keep):
        settings.max_memory_gb = 4.0
        with pytest.raises(ValueError):
            settings.max_memory_gb = -1
        assert settings.max_memory_gb == 4.0

    def test_the_old_name_is_a_quiet_two_way_alias(self, keep):
        """Both spellings share one value without emitting a warning."""
        settings.memory_ceiling_gb = 2.5
        assert settings.max_memory_gb == 2.5
        settings.max_memory_gb = 3.5
        assert settings.memory_ceiling_gb == 3.5


class TestMemoryHeadroom:
    """``memory_headroom()``: bytes left under the ceiling."""

    def test_none_when_no_ceiling_is_set(self, keep):
        settings.max_memory_gb = None
        assert settings.memory_headroom() is None

    def test_a_generous_ceiling_leaves_headroom(self, keep):
        settings.max_memory_gb = 1 << 12              # 4 TB
        room = settings.memory_headroom()
        assert isinstance(room, int)
        assert room > 0

    def test_a_ceiling_below_the_footprint_gives_zero(self, keep):
        """Clamped at zero, never negative.

        A negative headroom would arrive at a slab-sizing division as
        a negative count, and the loop that consumed it would produce
        an empty batch and a silently empty result.
        """
        settings.max_memory_gb = 1e-6
        assert settings.memory_headroom() == 0

    def test_it_measures_the_current_footprint(self, keep):
        """Two answers to the same question, both correct.

        Headroom is measured against RSS NOW, so allocating between
        two calls must reduce it. A cached answer would not move.
        """
        settings.max_memory_gb = 1 << 12
        before = settings.memory_headroom()
        ballast = bytearray(256 << 20)                # 256 MB, touched
        ballast[::4096] = b"\x01" * (len(ballast) // 4096)
        after = settings.memory_headroom()
        del ballast
        assert after < before

    def test_an_unreadable_statm_gives_none(self, keep, monkeypatch, tmp_path):
        """The engine must not die because /proc is not mounted.

        Containers without a procfs are a normal place to run. The
        setting degrades to "no answer", which the callers already
        handle, rather than raising out of a sizing decision.
        """
        settings.max_memory_gb = 8.0

        monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
        assert settings.memory_headroom() is None

    def test_a_malformed_statm_gives_none(self, keep, monkeypatch, tmp_path):
        fake = tmp_path / "proc" / "self" / "statm"
        fake.parent.mkdir(parents=True)
        fake.write_text("not numbers at all")
        settings.max_memory_gb = 8.0
        monkeypatch.setattr(_kernel, "_resource_fs_root", bytes(tmp_path))
        assert settings.memory_headroom() is None


class TestThreads:
    """The thread pool's size, and the default that is not "every core"."""

    def test_it_defaults_to_letting_the_engine_choose(self, fresh):
        assert fresh.threads is None

    def test_an_explicit_count_is_kept(self, keep):
        settings.threads = 6
        assert settings.threads == 6

    def test_none_restores_the_engines_own_choice(self, keep):
        settings.threads = 6
        settings.threads = None
        assert settings.threads is None

    @pytest.mark.parametrize("bad", [0, -1, -24])
    def test_zero_and_negative_refuse(self, keep, bad):
        with pytest.raises(ValueError, match="settings.threads must be a "
                                             "positive int"):
            settings.threads = bad

    def test_a_refusal_leaves_the_old_value(self, keep):
        settings.threads = 4
        with pytest.raises(ValueError):
            settings.threads = 0
        assert settings.threads == 4


class TestMaxThreads:
    """The optimizer may use less than this hard ceiling."""

    def test_a_positive_ceiling_is_kept(self, keep):
        """A positive count is a legal ceiling."""
        settings.max_threads = 6
        assert settings.max_threads == 6

    def test_none_removes_the_ceiling(self, keep):
        """None returns thread sizing to the engine policy."""
        settings.max_threads = 6
        settings.max_threads = None
        assert settings.max_threads is None

    @pytest.mark.parametrize("bad", [0, -1, -24])
    def test_zero_and_negative_refuse(self, keep, bad):
        """A non-positive pool ceiling cannot make progress."""
        with pytest.raises(ValueError, match="settings.max_threads must be a "
                                             "positive int"):
            settings.max_threads = bad

    def test_a_refusal_leaves_the_old_value(self, keep):
        """Validation happens before assignment."""
        settings.max_threads = 4
        with pytest.raises(ValueError):
            settings.max_threads = 0
        assert settings.max_threads == 4


class TestGpuMemoryCeiling:
    """``max_gpu_memory_gb`` takes its default from ``DAVINCI_MAX_GPU_MEMORY_GB``.

    A scheduler sharing one GPU between jobs hands each its share in the
    environment (a job's GPU memory, in GiB); the deck names none.
    """

    def test_unset_is_no_ceiling(self, fresh):
        assert fresh.max_gpu_memory_gb is None

    @pytest.mark.parametrize("given, ceiling", [("64", 64.0), (" 0.5 ", 0.5), ("", None)])
    def test_the_environment_sets_the_default(self, monkeypatch, given, ceiling):
        monkeypatch.setenv("DAVINCI_MAX_GPU_MEMORY_GB", given)
        assert Settings().max_gpu_memory_gb == ceiling

    @pytest.mark.parametrize("given", ["0", "-3", "abc", "inf", "nan"])
    def test_a_bad_value_is_refused_by_name(self, monkeypatch, given):
        monkeypatch.setenv("DAVINCI_MAX_GPU_MEMORY_GB", given)
        with pytest.raises(ValueError, match="DAVINCI_MAX_GPU_MEMORY_GB must be a positive number"):
            Settings()

    def test_an_assignment_still_wins(self, monkeypatch):
        monkeypatch.setenv("DAVINCI_MAX_GPU_MEMORY_GB", "64")
        mine = Settings()
        mine.max_gpu_memory_gb = 2
        assert mine.max_gpu_memory_gb == 2.0
        mine.max_gpu_memory_gb = None
        assert mine.max_gpu_memory_gb is None


class TestIndependence:
    """Setting one must not move another."""

    def test_each_setting_is_separate(self, keep):
        settings.device = "gpu"
        settings.max_memory_gb = 44.0
        settings.max_threads = 3
        assert settings.device == "gpu"
        assert settings.max_memory_gb == 44.0
        assert settings.max_threads == 3

    def test_two_instances_do_not_share(self):
        a, b = Settings(), Settings()
        a.max_threads = 2
        assert b.max_threads is None

    def test_the_findings_list_is_not_shared(self):
        """``[WARN] * len(FINDINGS)`` per instance, not a class attribute.

        A list built once at class scope would be shared by every
        Settings ever made, and setting a policy on one would set it
        on all of them.
        """
        a, b = Settings(), Settings()
        a.on_collinear_ring = "error"
        assert b.on_collinear_ring == "warn"


class TestRemovedSettings:
    """Knobs with no consumers are no longer silent.

    ``execution`` went with lazy and graph execution: every command runs
    when it is called.
    """

    @pytest.mark.parametrize("name", ["union_slab_rings",
                                      "descend_slab_pairs",
                                      "fork_threshold", "execution"])
    def test_read_and_assignment_raise_attribute_error(self, fresh, name):
        """A removed knob can no longer accept a silent assignment."""
        with pytest.raises(AttributeError):
            getattr(fresh, name)
        with pytest.raises(AttributeError):
            setattr(fresh, name, 1)


class TestRepr:
    """``repr`` shows what a reader most often wants to confirm."""

    def test_shows_the_three(self, fresh):
        text = repr(fresh)
        assert text.startswith("Settings(")
        assert "temp_dir=None" in text
        assert "mode='deep'" in text
        assert "device='auto'" in text

    def test_tracks_assignment(self, keep, tmp_path):
        settings.device = "gpu"
        settings.temp_dir = str(tmp_path)
        text = repr(settings)
        assert "device='gpu'" in text
        assert repr(str(tmp_path)) in text

    def test_is_one_line(self, fresh):
        assert "\n" not in repr(fresh)


class TestPushToEngine:
    """``_push`` mirrors into the extension, and forgives its absence."""

    def test_temp_dir_pushes(self, keep, tmp_path, monkeypatch):
        seen = {}
        monkeypatch.setattr("davinci._core.apply_settings",
                            lambda **kw: seen.update(kw))
        settings.temp_dir = str(tmp_path)
        assert seen["temp_dir"] == str(tmp_path)

    def test_none_pushes_the_empty_string(self, keep, monkeypatch):
        """The native side takes a string, so None becomes "".

        Pushing None would be a type error at the boundary; the empty
        string is how "no directory configured" crosses.
        """
        seen = {}
        monkeypatch.setattr("davinci._core.apply_settings",
                            lambda **kw: seen.update(kw))
        settings.temp_dir = None
        assert seen["temp_dir"] == ""

    def test_findings_cross_as_ordinals(self, keep, monkeypatch):
        seen = {}
        monkeypatch.setattr("davinci._core.apply_settings",
                            lambda **kw: seen.update(kw))
        settings.temp_dir = None
        assert seen["findings"] == [1, 1, 1, 1]
        assert all(isinstance(v, int) for v in seen["findings"])

    def test_a_missing_apply_costs_nothing(self, keep, tmp_path,
                                           monkeypatch):
        """An extension without the symbol must not break a setter."""
        import davinci._core as core
        monkeypatch.delattr(core, "apply_settings", raising=False)
        settings.temp_dir = str(tmp_path)
        assert settings.temp_dir == str(tmp_path)

    def test_a_missing_extension_costs_nothing(self, keep, tmp_path,
                                               monkeypatch):
        """Settings must work before the extension is built.

        The pure-Python writers read these values from here directly,
        so an import failure is silent by design rather than by
        oversight.
        """
        import builtins
        real_import = builtins.__import__

        def refuse(name, *args, **kwargs):
            if name == "davinci" and args and args[2] \
                    and "_core" in args[2]:
                raise ImportError("no extension")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", refuse)
        settings.temp_dir = str(tmp_path)
        assert settings.temp_dir == str(tmp_path)
