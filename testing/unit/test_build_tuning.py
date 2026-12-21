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
"""The tuned build's decisions (python/_toolbuild.py: DAVINCI_TUNE).

Nothing here compiles: the compiler's answers are stood in for, so each
test pins one decision -- off by default, the CPU named from the
compiler's report, the LTO jobs from the memory, and the flags that keep
the answers (``-ffp-contract=off``, no fast-math) never dropped.
"""
import importlib.util
import os
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(os.path.dirname(os.path.dirname(HERE)), "python")


def _load():
    """Import python/_toolbuild.py by path (it is not part of the package).

    Returns
    -------
    module
    """
    spec = importlib.util.spec_from_file_location(
        "_toolbuild_under_test", os.path.join(PYTHON, "_toolbuild.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


toolbuild = _load()

GCC_NATIVE = """The following options are target specific:
  -m128bit-long-double        \t[enabled]
  -march=                     \tznver5
  -mtune=                     \tznver5
"""


def _ran(stdout, returncode=0):
    """A stand-in for subprocess.run that answers with ``stdout``.

    Parameters
    ----------
    stdout : str
    returncode : int, optional

    Returns
    -------
    callable
    """
    def run(argv, **_kwargs):
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout)
    return run


@pytest.fixture(name="clean_env")
def fixture_clean_env(monkeypatch):
    """No build variable from the calling shell decides a test."""
    for name in ("DAVINCI_TUNE", "DAVINCI_MARCH", "DAVINCI_LTO_JOBS"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_the_tuned_build_is_off_by_default(clean_env):
    """Unset, empty or 0: no profile, and the default flags are named."""
    assert toolbuild.tune_profile() is None
    for value in ("", "0", "off", "No"):
        assert toolbuild.tune_profile(value) is None
    assert "default build flags" in toolbuild.describe(None)
    assert toolbuild.tune_link_args(None, ["-O3"]) == []


def test_an_unknown_tune_value_is_refused(clean_env):
    """A typo is an error, never silently the default build."""
    with pytest.raises(ValueError, match="DAVINCI_TUNE"):
        toolbuild.tune_profile("maybe")


def test_native_is_named_from_the_compilers_own_report(clean_env):
    """GCC's -Q --help=target names the CPU; a compiler that does not say gives None."""
    clean_env.setattr(toolbuild.subprocess, "run", _ran(GCC_NATIVE))
    assert toolbuild.resolve_native("g++") == ("znver5", "znver5")
    clean_env.setattr(toolbuild.subprocess, "run", _ran("", returncode=1))
    assert toolbuild.resolve_native("clang++") is None
    clean_env.setattr(toolbuild.subprocess, "run", _ran("  -march=  \tnative\n"))
    assert toolbuild.resolve_native("g++") is None


def test_the_compiler_family_is_read_from_its_version(clean_env):
    """GCC and clang are told apart by --version."""
    clean_env.setattr(toolbuild.subprocess, "run", _ran(
        "g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0\nCopyright (C) 2025 Free Software Foundation, Inc.\n"))
    assert toolbuild.compiler_family("g++") == "gcc"
    clean_env.setattr(toolbuild.subprocess, "run", _ran("Ubuntu clang version 21.1.0\n"))
    assert toolbuild.compiler_family("clang++") == "clang"


@pytest.mark.parametrize("cpus, family, expected", [
    (30, "gcc", 30),            # every usable CPU: no size or limit assumed
    (2, "gcc", 2),
    (0, "gcc", 1),
    (30, "clang", 0),           # LTO is set up for GCC only
    (30, "other", 0),
])
def test_without_a_measurement_lto_takes_every_usable_cpu(clean_env, cpus, family, expected):
    """Unset DAVINCI_LTO_JOBS: every usable CPU (install.sh --tune measures and sets it)."""
    jobs, why = toolbuild.lto_jobs(cpus, family)
    assert jobs == expected
    assert why


def test_no_memory_size_or_job_limit_is_written_into_the_builder():
    """The builder assumes no GiB figure and no cap: the installer measures them."""
    text = open(os.path.join(PYTHON, "_toolbuild.py"), encoding="utf-8").read()
    for name in ("LTO_LINK_GIB", "LTO_JOB_GIB", "LTO_JOBS_MAX", "LINKS_AT_ONCE", "available_memory"):
        assert name not in text


def test_davinci_lto_jobs_decides_when_set(clean_env):
    """N chooses, 0 switches LTO off, anything else is refused."""
    clean_env.setenv("DAVINCI_LTO_JOBS", "3")
    assert toolbuild.lto_jobs(1, "clang")[0] == 3
    clean_env.setenv("DAVINCI_LTO_JOBS", "0")
    assert toolbuild.lto_jobs(64, "gcc")[0] == 0
    clean_env.setenv("DAVINCI_LTO_JOBS", "four")
    with pytest.raises(ValueError, match="DAVINCI_LTO_JOBS"):
        toolbuild.lto_jobs(64, "gcc")


def test_a_tuned_build_names_the_cpu_and_keeps_the_answers(clean_env):
    """Named -march/-mtune, the tuned flags, LTO; nothing that changes an answer."""
    clean_env.setattr(toolbuild, "resolve_native", lambda _c: ("arrowlake-s", "arrowlake-s"))
    clean_env.setattr(toolbuild, "compiler_family", lambda _c: "gcc")
    profile = toolbuild.tune_profile("1", compiler="g++", cpus=24)
    assert profile.march == ["-march=arrowlake-s", "-mtune=arrowlake-s"]
    assert {"-fno-semantic-interposition", "-fno-plt", "-fno-math-errno", "-flto"} <= set(profile.compile)
    assert profile.lto_jobs == 24
    assert "-flto=24" in profile.link and "-Wl,-Bsymbolic-functions" in profile.link
    every = profile.march + profile.compile + profile.link
    for forbidden in ("-ffast-math", "-Ofast", "-funsafe-math-optimizations",
                      "-ffinite-math-only", "-fassociative-math", "-ffp-contract=fast"):
        assert forbidden not in every
    assert profile.notes and "arrowlake-s" in toolbuild.describe(profile)


def test_a_named_or_generic_target_is_kept_as_given(clean_env):
    """DAVINCI_MARCH=generic (or a name) is not replaced by the tuned build."""
    clean_env.setattr(toolbuild, "compiler_family", lambda _c: "gcc")
    clean_env.setenv("DAVINCI_MARCH", "generic")
    profile = toolbuild.tune_profile("on", compiler="g++", cpus=24)
    assert profile.march == toolbuild.march_flags("generic")
    clean_env.setenv("DAVINCI_MARCH", "x86-64-v3")
    profile = toolbuild.tune_profile("on", compiler="g++", cpus=24)
    assert profile.march == ["-march=x86-64-v3"]


def test_without_a_named_native_cpu_native_is_kept(clean_env):
    """A compiler that does not name its native CPU keeps -march=native."""
    clean_env.setattr(toolbuild, "resolve_native", lambda _c: None)
    clean_env.setattr(toolbuild, "compiler_family", lambda _c: "clang")
    profile = toolbuild.tune_profile("1", compiler="clang++", cpus=24)
    assert profile.march == ["-march=native"]
    assert profile.lto_jobs == 0 and "-flto" not in profile.compile
    assert not any(flag.startswith("-flto") for flag in profile.link)


def test_an_lto_link_repeats_the_optimisation_of_the_units(clean_env):
    """An LTO link gets -O3, the -march and -ffp-contract=off; never includes or -std."""
    profile = toolbuild.TuneProfile(["-march=znver5"], ["-fno-plt", "-flto"],
                                    ["-Wl,-O1", "-flto=8", "-fuse-linker-plugin"], 8, [])
    units = ["-std=c++20", "-fopenmp", "-ffp-contract=off", "-march=znver5", "-O3", "-g0",
             "-fno-plt", "-flto", "-I/src", "-DX=1"]
    args = toolbuild.tune_link_args(profile, units)
    assert args[:3] == ["-Wl,-O1", "-flto=8", "-fuse-linker-plugin"]
    for flag in ("-O3", "-ffp-contract=off", "-march=znver5", "-fopenmp", "-fno-plt"):
        assert flag in args
    for flag in ("-std=c++20", "-flto", "-I/src", "-DX=1"):
        assert flag not in args
    no_lto = profile._replace(lto_jobs=0, link=["-Wl,-O1"])
    assert toolbuild.tune_link_args(no_lto, units) == ["-Wl,-O1"]
