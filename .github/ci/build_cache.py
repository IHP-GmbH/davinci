# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""Build the engine once per content, publish it, and install it verified.

CI's build cache, used by this repository's workflows and by the PDK deck
workflows. Every job of a push used to compile the engine from scratch
(five times a push, ~55 s each); now one job builds, keyed on CONTENT, and
everyone else installs that build after checking it is the build of the
sources they test.

THE KEY IS CONTENT, NEVER TIMESTAMPS. setuptools does not track headers and
Cython regenerates on timestamp, so a reused build tree has shipped stale
code before. The key here is:

* the SOURCE id -- the git object ids of the build inputs (``python``,
  ``src``, ``LICENSE``, ``NOTICE``), computed from the files themselves the
  way git computes them, so it equals ``git rev-parse HEAD:<path>`` on a
  fresh checkout and needs no repository to compute;
* the ENVIRONMENT -- interpreter version and ABI, the C++ compiler's
  ``--version``, the numpy / Cython / setuptools versions, and the
  flag variables a build reads (``CFLAGS`` ... ``DAVINCI_COVERAGE``).

Inside a build that misses, two finer caches keep the work to what changed:
ccache for every object (keyed by ccache on the preprocessed source, the
compiler and the flags), and a cache of Cython's generated ``.cpp`` keyed on
the content of the ``.pyx``/``.pxd``/``.pxi`` sources, ``setup.py`` (the
directives) and the Cython version.

THE LIFE OF A BUILD (folder ``--cache``, outside every checkout):

* ``staged/<build id>/``    -- built by ``build``; usable by the jobs of the
  same CI run, which name it by id;
* ``builds/<build id>/``    -- moved there by ``publish`` once the run's
  suites are green; only a published build is installed by a deck job;
* ``latest/<branch>``       -- the build id of a branch's last green run
  and that run's number (it only moves forward);
* ``cython/<key>/``         -- generated ``.cpp`` files;
* ``docs/<fingerprint>``    -- a record of a green documentation build;
* ``decks/<deck key>/<deck>@<deck ref>`` -- a deck run's verdict on an
  engine build (``deck_key``) for one ref of the deck (``refs/heads/main``,
  quoted), written by the deck run itself; the engine CI dispatches a deck
  ref only when this build has no accepted verdict of THAT ref yet.

Every build carries ``manifest.json``: the source id, the commit, the build
id, the wheel's name and sha256, and the environment. ``install`` checks the
wheel's sha256 against the manifest and the manifest's source id against the
checkout being tested, and refuses -- it never compiles -- when either
differs or nothing is found.

Subcommands (``--help`` on each):

    key            print the source id, environment and build id
    build          reuse or build the wheel into staged/
    install        install a staged or published build into a venv, verified
    publish        move a staged build to builds/ and point latest/<branch>
    docs-key       print the documentation fingerprint
    docs-hit       exit 0 when a green docs build of this fingerprint exists
    docs-record    record a green docs build of this fingerprint
    deck-key       print the deck key of a checkout and a build id
    deck-seen      say whether a deck ref has an accepted verdict on a deck key
    deck-record    record a deck run's verdict for its deck ref (the deck
                   workflow's last step)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.parse
from importlib import metadata
from pathlib import Path

# The paths whose content IS the wheel: the package and setup files
# (python), and the C++ the two extensions compile (src/core, src/kernel, src/third_party).
BUILD_INPUTS = ("python", "src", "LICENSE", "NOTICE")

# What a build writes inside the inputs (and the documentation build inside
# docs/), and nothing else: the exact places, so that a TRACKED file that
# merely looks like an output (a `build/` folder of sources) still counts.
# Never tracked, so leaving them out keeps the id equal to git's tree id on
# a fresh checkout while making it stable on a tree built in place; on a
# git checkout the id is checked against git's own (`_check_against_git`).
_BUILD_OUTPUTS = re.compile(
    r"^python/build(/|$)"
    r"|^python/[^/]*\.egg-info(/|$)"
    r"|^python/davinci/_(core|kernel)(\.cpp|\.[^/]*\.so|\.so)$"
    r"|^docs/_build(/|$)"
    r"|(^|/)__pycache__(/|$)|\.pyc$")

# Every environment variable the build reads, which therefore keys it:
#   setup.py           DAVINCI_COVERAGE (Cython directives, flags, macros)
#   _toolbuild.py      CXX (the tool's compiler)
#   the C++ compiler setup of setuptools' distutils
#                      CC CXX CPP LDSHARED LDCXXSHARED AR ARFLAGS RANLIB
#                      CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
#   setuptools         SETUPTOOLS_EXT_SUFFIX (the extension's file name),
#                      SETUPTOOLS_USE_DISTUTILS (which distutils builds)
#   sysconfig          _PYTHON_HOST_PLATFORM (also in `platform`)
# DAVINCI_MARCH is not read from the environment at all: a CI build is
# always CI_MARCH (below), and the build id carries it.
# Read and deliberately NOT keyed, because they cannot change what is
# built: CCACHE_* (set per build by `_ccache_env`), CYTHON_FORCE_REGEN
# (regenerates the same C++), CYTHON_CACHE_DIR / XDG_CACHE_HOME (where
# Cython caches), XML_RESULTS (a report), SOURCE_DATE_EPOCH (archive
# timestamps only), DAVINCI_BUILD_JOBS (how many compiles run at once).
_FLAG_VARS = ("DAVINCI_COVERAGE", "CC", "CXX", "CPP", "LDSHARED", "LDCXXSHARED", "AR", "ARFLAGS",
              "RANLIB", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "SETUPTOOLS_EXT_SUFFIX",
              "SETUPTOOLS_USE_DISTUTILS", "_PYTHON_HOST_PLATFORM")

# THE CPU A CI BUILD TARGETS: always generic (setup.py's DAVINCI_MARCH). A
# build is a wheel that other jobs, other runners and the deck runs install,
# and every object in it may come from ccache -- whose key is the command
# line, in which `-march=native` reads the same on every CPU. A native object
# made on one runner and served to a runner with a lesser CPU stops with an
# illegal instruction; a generic one runs on every x86-64 CPU. Set here, not
# read from the environment, and part of the build id.
CI_MARCH = "generic"

# Builds kept in builds/ besides those a latest/ pointer names: ~20 x 39 MB.
_KEEP_BUILDS = 20

# What a deck run takes from the engine checkout besides the wheel: the
# requirements it installs, the helper that installs it (this file -- not
# the rest of .github/ci, which holds the engine CI's own helpers, such as
# the suite runner, that no deck run reads), the workflow that dispatches
# it. Part of the deck key (see `deck_key`).
DECK_INPUTS = ("requirements.txt", "requirements-test.txt", ".github/ci/build_cache.py",
               ".github/workflows/pdk_regressions.yml")


# --------------------------------------------------------------------------
# the source id: git tree ids, computed from the files
# --------------------------------------------------------------------------

def _git_object_id(kind: str, payload: bytes) -> bytes:
    """The 20-byte id git gives an object of ``kind`` with ``payload``."""
    return hashlib.sha1(f"{kind} {len(payload)}\0".encode() + payload).digest()


def _tree_id(root: Path, rel: str = "") -> bytes | None:
    """Git's tree id of directory ``root/rel``, or None when it holds no file.

    Parameters
    ----------
    root : Path
        The checkout.
    rel : str
        The directory, relative to ``root`` with ``/`` separators.

    Notes
    -----
    Git orders a tree's entries by name, a directory as if its name ended in
    ``/``; a file is mode 100644 or 100755 (executable), a link 120000, a
    directory 40000. Empty directories do not exist for git. Build outputs
    (``_BUILD_OUTPUTS``) are skipped. O(bytes under the directory).
    """
    entries = []
    for entry in os.scandir(root / rel if rel else root):
        path = f"{rel}/{entry.name}" if rel else entry.name
        if entry.name == ".git" or _BUILD_OUTPUTS.search(path):
            continue
        if entry.is_symlink():
            target = os.readlink(entry.path).encode()
            entries.append((entry.name.encode(), b"120000", _git_object_id("blob", target)))
        elif entry.is_dir():
            sub = _tree_id(root, path)
            if sub is not None:
                entries.append((entry.name.encode() + b"/", b"40000", sub))
        else:
            mode = b"100755" if os.stat(entry.path).st_mode & stat.S_IXUSR else b"100644"
            entries.append((entry.name.encode(), mode, _git_object_id("blob", Path(entry.path).read_bytes())))
    if not entries:
        return None
    entries.sort(key=lambda e: e[0])
    payload = b"".join(mode + b" " + name.rstrip(b"/") + b"\0" + oid for name, mode, oid in entries)
    return _git_object_id("tree", payload)


def source_id(repo: Path) -> str:
    """The build inputs' content id: ``path=<git object id>`` per input, joined.

    Parameters
    ----------
    repo : Path
        An engine checkout (fresh, or built in place).

    Returns
    -------
    str
        For example ``python=1f3c...,src=9a0b...,LICENSE=2e4f...``.
    """
    parts = []
    for name in BUILD_INPUTS:
        parts.append(f"{name}={_object_id(repo, name)}")
    return ",".join(parts)


def _object_id(repo: Path, rel: str) -> str:
    """Git's id of the file or directory ``rel`` in ``repo``, or ``absent``."""
    path = repo / rel
    if path.is_dir():
        tid = _tree_id(repo, rel)
        return tid.hex() if tid else "absent"
    if path.is_file():
        return _git_object_id("blob", path.read_bytes()).hex()
    return "absent"


def _check_against_git(repo: Path, source: str) -> str | None:
    """On a git checkout, the reason the computed source id differs from git's, else None.

    The id is computed from the files so that it needs no repository; on a
    checkout that HAS one (every CI job), each part must equal
    ``git rev-parse HEAD:<dir>``. A difference means the files are not the
    commit's -- an output pattern that hides a tracked file, a checkout
    filter, an end-of-line conversion, an edit after the checkout -- and
    the build would be keyed on content nobody committed, so it is refused.
    One ``git rev-parse`` call per input.
    """
    if not (repo / ".git").exists():
        return None
    for part in source.split(","):
        name, _, ours = part.partition("=")
        done = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet",
                               f"HEAD:{name}"], capture_output=True, text=True, check=False)
        theirs = done.stdout.strip() if done.returncode == 0 else "absent"
        if theirs != ours:
            return (f"{name}/ in the checkout has content id {ours}, but the commit's is {theirs}: "
                    f"the files are not the commit's")
    return None


# --------------------------------------------------------------------------
# the environment
# --------------------------------------------------------------------------

def _version(dist: str) -> str:
    """An installed distribution's version, or ``absent``."""
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "absent"


def _compiler_line(cmd: str | None) -> str:
    """The first line of ``<cmd> --version``, or ``absent``."""
    if not cmd:
        return "absent"
    try:
        out = subprocess.run([*cmd.split(), "--version"], capture_output=True, text=True,
                             check=False, timeout=30).stdout
    except OSError:
        return "absent"
    return out.splitlines()[0].strip() if out else "absent"


def environment() -> dict:
    """What, besides the sources, decides the bytes of a build.

    Returns
    -------
    dict
        Interpreter version and ABI tag, platform, the C and C++ compilers'
        version lines (the extension compiles with the interpreter's
        configured compiler unless ``CC``/``CXX`` override it), the build
        requirements' versions and the flag variables.
    """
    cc = os.environ.get("CC") or sysconfig.get_config_var("CC")
    cxx = os.environ.get("CXX") or sysconfig.get_config_var("CXX")
    return {
        "python": sys.version.split()[0],
        "soabi": sysconfig.get_config_var("SOABI") or "",
        "platform": sysconfig.get_platform(),
        "cc": _compiler_line(cc),
        "cxx": _compiler_line(cxx),
        "numpy": _version("numpy"),
        "cython": _version("Cython"),
        "setuptools": _version("setuptools"),
        "flags": {v: os.environ.get(v, "") for v in _FLAG_VARS},
        "march": CI_MARCH,
    }


def build_id(source: str, env: dict) -> str:
    """The build's id: sha256 of the source id and the environment."""
    blob = json.dumps({"source": source, "env": env}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:32]


# --------------------------------------------------------------------------
# the cache
# --------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    """A file's sha256, hex."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_manifest(folder: Path) -> dict | None:
    """``folder/manifest.json``, or None when absent or unreadable."""
    try:
        return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def verify(folder: Path, source: str | None = None) -> tuple[dict | None, str]:
    """Check a cached build: its manifest, its wheel's sha256, its source id.

    Parameters
    ----------
    folder : Path
        ``staged/<id>`` or ``builds/<id>``.
    source : str, optional
        The source id the build must have been made from.

    Returns
    -------
    (dict or None, str)
        The manifest when every check holds, else None; and the reason.
    """
    man = _read_manifest(folder)
    if man is None:
        return None, f"no readable manifest in {folder}"
    wheel = folder / man.get("wheel", "")
    if not man.get("wheel") or not wheel.is_file():
        return None, f"manifest names wheel {man.get('wheel')!r}, absent from {folder}"
    got = _sha256(wheel)
    if got != man.get("wheel_sha256"):
        return None, f"wheel {wheel.name} sha256 {got} differs from the manifest's {man.get('wheel_sha256')}"
    if source is not None and man.get("source") != source:
        return None, f"built from source {man.get('source')}, not {source}"
    return man, "verified"


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so a reader sees the old or the new file, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def _cython_key(repo: Path) -> str:
    """Content key of Cython's output: its sources, setup.py, the Cython version, the build's variables.

    The variables (``_FLAG_VARS``) are in it because setup.py chooses
    Cython's directives from one of them (``DAVINCI_COVERAGE=1`` turns on
    ``linetrace`` and ``binding``); the rest are there so the key never has
    to know which.
    """
    h = hashlib.sha256(_version("Cython").encode())
    h.update(json.dumps({v: os.environ.get(v, "") for v in _FLAG_VARS}, sort_keys=True).encode())
    pkg = repo / "python"
    for path in sorted([*pkg.rglob("*.pyx"), *pkg.rglob("*.pxd"), *pkg.rglob("*.pxi"), pkg / "setup.py"]):
        if _BUILD_OUTPUTS.search(path.relative_to(repo).as_posix()):
            continue
        h.update(path.relative_to(repo).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:32]


def _ccache_env(repo: Path) -> dict:
    """The build's environment: ccache's compiler links when present, paths made relative.

    ``CC``/``CXX`` are ccache's own links because the interpreter names its
    compiler by absolute path (PATH alone never reaches the extension) and
    the tool build takes ``$CXX`` as ONE executable. ``CCACHE_BASEDIR``
    makes the checkout's absolute paths relative in ccache's hash and
    ``CCACHE_NOHASHDIR`` leaves the working directory out of it, so two
    runners' checkouts at different paths share objects.
    """
    env = dict(os.environ)
    for link in ("/usr/lib/ccache", "/usr/local/lib/ccache"):
        if os.access(f"{link}/g++", os.X_OK) or os.access(f"{link}/c++", os.X_OK):
            cxx = f"{link}/g++" if os.access(f"{link}/g++", os.X_OK) else f"{link}/c++"
            cc = f"{link}/gcc" if os.access(f"{link}/gcc", os.X_OK) else f"{link}/cc"
            env.setdefault("CC", cc)
            env.setdefault("CXX", cxx)
            break
    env["CCACHE_BASEDIR"] = str(repo.resolve())
    env["CCACHE_NOHASHDIR"] = "true"
    env["DAVINCI_MARCH"] = CI_MARCH
    return env


def _ccache_counts(env: dict) -> dict:
    """ccache's counters (hits, misses, ...) as ints; empty when ccache is absent.

    Read before and after a build and subtracted, rather than zeroed, so the
    runner user's own statistics are left alone.
    """
    try:
        out = subprocess.run(["ccache", "--print-stats"], env=env, capture_output=True,
                             text=True, check=False).stdout
    except OSError:
        return {}
    counts = {}
    for line in out.splitlines():
        key, _, value = line.partition("\t")
        if value.strip().isdigit():
            counts[key] = int(value)
    return counts


def _prune(cache: Path) -> None:
    """Keep the newest builds and every build a latest/ pointer names; drop old staging."""
    named = set()
    for ptr in (cache / "latest").glob("*"):
        named.add(_read_latest(ptr)[0])
    builds = sorted((p for p in (cache / "builds").glob("*") if p.is_dir()),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    for old in builds[_KEEP_BUILDS:]:
        if old.name not in named:
            shutil.rmtree(old, ignore_errors=True)
    now = time.time()
    for folder in ("staged", "tmp"):
        for old in (cache / folder).glob("*"):
            if now - old.stat().st_mtime > 2 * 86400:
                shutil.rmtree(old, ignore_errors=True)
    cython = sorted((cache / "cython").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in cython[_KEEP_BUILDS:]:
        shutil.rmtree(old, ignore_errors=True)
    for old in (cache / "decks").glob("*"):
        if now - old.stat().st_mtime > 30 * 86400:
            shutil.rmtree(old, ignore_errors=True)


def cmd_key(args) -> int:
    """Print the source id, environment and build id as JSON."""
    repo = Path(args.repo)
    source = source_id(repo)
    env = environment()
    print(json.dumps({"source": source, "env": env, "build_id": build_id(source, env)}, indent=1))
    return 0


def cmd_build(args) -> int:
    """Reuse the build of this content, or build it once into staged/."""
    repo, cache = Path(args.repo).resolve(), Path(args.cache)
    t0 = time.time()
    source = source_id(repo)
    mismatch = _check_against_git(repo, source)
    if mismatch:
        print(f"::error::not building: {mismatch}")
        return 1
    env = environment()
    bid = build_id(source, env)
    print(f"source {source}\nbuild id {bid}")
    for where in ("builds", "staged"):
        man, why = verify(cache / where / bid, source)
        if man is not None:
            print(f"build cache HIT ({where}/{bid}, commit {man.get('commit')}): nothing compiled "
                  f"({time.time() - t0:.1f} s)")
            _outputs(args, bid, "hit")
            return 0
    print("build cache MISS: building")
    pkg = repo / "python"
    shutil.rmtree(pkg / "build", ignore_errors=True)
    ckey = _cython_key(repo)
    # setup.py writes Cython's output under build/cython/, one .cpp per .pyx.
    gen = pkg / "build" / "cython" / "davinci"
    generated = [gen / (p.stem + ".cpp") for p in sorted((pkg / "davinci").glob("*.pyx"))]
    ccached = cache / "cython" / ckey
    if all((ccached / g.name).is_file() for g in generated):
        # Copied in AFTER the checkout, so newer than every Cython input:
        # cythonize skips them. The key is the content of those inputs, so
        # the skip is right by construction, not by timestamp luck.
        gen.mkdir(parents=True, exist_ok=True)
        for g in generated:
            shutil.copyfile(ccached / g.name, g)
        print(f"cython cache HIT ({ckey})")
    else:
        for g in generated:
            g.unlink(missing_ok=True)
        print(f"cython cache MISS ({ckey})")
    benv = _ccache_env(repo)
    tmp = Path(tempfile.mkdtemp(prefix=f"{bid}.", dir=_mkdir(cache / "tmp")))
    before = _ccache_counts(benv)
    done = subprocess.run([sys.executable, "-m", "pip", "wheel", str(pkg), "--no-deps",
                           "--no-build-isolation", "--wheel-dir", str(tmp)], env=benv, check=False)
    if done.returncode:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"::error::the engine build failed (exit {done.returncode})")
        return done.returncode
    after = _ccache_counts(benv)
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in after}
    print(f"ccache: {delta.get('direct_cache_hit', '?')} direct + {delta.get('preprocessed_cache_hit', '?')} "
          f"preprocessed hits, {delta.get('cache_miss', '?')} misses (this build; another build at the "
          f"same moment would be counted too)")
    if not all((ccached / g.name).is_file() for g in generated) and all(g.is_file() for g in generated):
        stage = Path(tempfile.mkdtemp(prefix=f"{ckey}.", dir=cache / "tmp"))
        for g in generated:
            shutil.copyfile(g, stage / g.name)
        _publish_dir(stage, ccached)
    wheels = sorted(tmp.glob("*.whl"))
    if len(wheels) != 1:
        print(f"::error::expected one wheel, found {[w.name for w in wheels]}")
        return 1
    manifest = {
        "build_id": bid, "source": source, "commit": args.commit or "", "ref": args.ref or "",
        "wheel": wheels[0].name, "wheel_sha256": _sha256(wheels[0]), "env": env,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    _publish_dir(tmp, cache / "staged" / bid, lambda d: verify(d, source)[0] is not None)
    print(f"built {wheels[0].name} sha256 {manifest['wheel_sha256']} in {time.time() - t0:.1f} s")
    _outputs(args, bid, "miss")
    _prune(cache)
    return 0


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _publish_dir(src: Path, dst: Path, sound=None) -> None:
    """Move a finished folder into place in one rename.

    When ``dst`` already exists, a concurrent twin got there first: it holds
    the same content, so it stays and ours is dropped -- unless ``sound``
    (a check of a folder) says the folder in place is damaged. Then that one
    is renamed aside into ``tmp/`` (pruned later) and ours goes in, so a bad
    folder cannot hold its key until the prune.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dst)
        return
    except OSError:
        pass
    if sound is not None and not sound(dst):
        aside = Path(tempfile.mkdtemp(prefix=f"{dst.name}.damaged.", dir=_mkdir(dst.parent.parent / "tmp")))
        try:
            os.rename(dst, aside / dst.name)
            os.rename(src, dst)
            print(f"replaced a damaged {dst.parent.name}/{dst.name} (kept aside in {aside})")
            return
        except OSError:
            pass
    shutil.rmtree(src, ignore_errors=True)


def _outputs(args, bid: str, result: str) -> None:
    """Hand the build id and the cache result to later steps (GITHUB_OUTPUT)."""
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"build_id={bid}\ncache={result}\n")


def find_build(cache: Path, repo: Path, bid: str | None, published_only: bool):
    """The verified build to install for checkout ``repo``, or None and the reason.

    Parameters
    ----------
    cache : Path
        The cache folder.
    repo : Path
        The engine checkout being tested; its source id must be the build's.
    bid : str, optional
        A build id (the jobs of the CI run that made it): that build only.
        Without it, the newest PUBLISHED build of the checkout's sources.
    published_only : bool
        Never a staged build.

    Returns
    -------
    ((Path, dict) or None, str, str)
        The build's folder and manifest, or None; the checkout's source id;
        the reason when nothing verifies. A build verifies when its manifest
        names this source, its wheel's sha256 is the manifest's, and it was
        made for this interpreter's ABI.
    """
    source = source_id(repo)
    mismatch = _check_against_git(repo, source)
    if mismatch:
        return None, source, mismatch
    soabi = sysconfig.get_config_var("SOABI") or ""
    reasons = []
    if bid:
        places = [cache / "builds" / bid]
        if not published_only:
            places.append(cache / "staged" / bid)
    else:
        places = sorted((p for p in (cache / "builds").glob("*") if p.is_dir()),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    for folder in places:
        # The manifest's source first: hashing a wheel (~39 MB) only for
        # the builds that could be the answer.
        if not bid and (_read_manifest(folder) or {}).get("source") != source:
            continue
        man, why = verify(folder, source)
        if man is None:
            reasons.append(why)
            continue
        if man["env"].get("soabi") != soabi:
            reasons.append(f"{folder.name} is for {man['env'].get('soabi')}, this interpreter is {soabi}")
            continue
        return (folder, man), source, "verified"
    return None, source, (f"(source {source}) " + ("; ".join(reasons) if reasons
                                                   else "no build of these sources has been published"))


def cmd_install(args) -> int:
    """Install a verified build into a venv (made with --system-site-packages).

    With ``--build-id``: that staged or published build (the jobs of the CI
    run that made it). With ``--published-only``: a published build of the
    sources in ``--repo`` (a deck job) -- never a staged one, never a
    compile. Refuses loudly when nothing verifies.
    """
    if not (args.venv or args.target):
        print("::error::install needs --venv or --target")
        return 2
    repo = Path(args.repo).resolve()
    found, source, why = find_build(Path(args.cache), repo, args.build_id, args.published_only)
    if found is None:
        print(f"::error::no verified davinci build for {args.ref or source}; nothing is compiled here. {why}")
        return 1
    folder, man = found
    wheel = folder / man["wheel"]
    if args.target:
        # Into a plain folder (put it on PYTHONPATH): for a host where a venv
        # is not wanted. The wheel's bin/ tool lands in <target>/bin.
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--quiet",
                        "--upgrade", "--target", args.target, str(wheel)], check=True)
        bindir = Path(args.target) / "bin"
    else:
        venv = Path(args.venv)
        if not (venv / "bin" / "python").exists():
            subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
        subprocess.run([str(venv / "bin" / "python"), "-m", "pip", "install", "--no-deps", "--no-index",
                        "--force-reinstall", "--quiet", str(wheel)], check=True)
        bindir = venv / "bin"
    print(f"installed {man['wheel']} from {folder.parent.name}/{folder.name}: sha256 verified, "
          f"source {source} (commit {man.get('commit')})")
    gh_path = os.environ.get("GITHUB_PATH")
    if gh_path:
        with open(gh_path, "a", encoding="utf-8") as fh:
            fh.write(f"{bindir}\n")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"build_id={man['build_id']}\n")
    return 0


def _read_latest(ptr: Path) -> tuple[str, int]:
    """A latest/ pointer's build id and the run number that wrote it (-1 when unknown)."""
    try:
        words = ptr.read_text(encoding="utf-8").split()
    except OSError:
        return "", -1
    number = int(words[1]) if len(words) > 1 and words[1].isdigit() else -1
    return (words[0] if words else ""), number


def cmd_publish(args) -> int:
    """Move a staged build to builds/ (verified) and point latest/<branch> at it."""
    cache = Path(args.cache)
    staged, final = cache / "staged" / args.build_id, cache / "builds" / args.build_id
    if verify(final)[0] is None:
        man, why = verify(staged)
        if man is None:
            print(f"::error::cannot publish {args.build_id}: {why}")
            return 1
        _publish_dir(staged, final, lambda d: verify(d)[0] is not None)
    man, why = verify(final)
    if man is None:
        print(f"::error::published build {args.build_id} does not verify: {why}")
        return 1
    os.utime(final)
    moved = ""
    if args.branch:
        # FORWARD ONLY: the pointer carries the run number that wrote it
        # (constant across re-runs of a run), so re-running an old run after
        # a newer one published does not point the branch back at the old
        # build.
        ptr = cache / "latest" / re.sub(r"[^A-Za-z0-9._-]", "_", args.branch)
        number = int(os.environ.get("GITHUB_RUN_NUMBER", "-1") or -1)
        _, have = _read_latest(ptr)
        if number >= have or number < 0:
            _atomic_write(ptr, f"{args.build_id} {number}\n")
            moved = f"; latest/{args.branch} -> {args.build_id} (run {number})"
        else:
            moved = f"; latest/{args.branch} left alone: run {have} is newer than this run {number}"
    print(f"published {args.build_id} ({man['wheel']}, source {man['source']}){moved}")
    _prune(cache)
    return 0


# --------------------------------------------------------------------------
# the deck runs: which engine builds a deck has passed with
# --------------------------------------------------------------------------

def deck_key(repo: Path, bid: str) -> str:
    """What a deck run tests of the engine: the build it installs and what it takes from the checkout.

    Parameters
    ----------
    repo : Path
        The engine checkout.
    bid : str
        The build id of the wheel the deck installs.

    Returns
    -------
    str
        sha256 (32 hex) of the build id and the git ids of ``DECK_INPUTS``
        (the requirements a deck installs, this helper, the dispatching
        workflow). The engine's own ``testing/`` and docs are NOT in it:
        a deck does not run them, so a change there needs no deck run.
    """
    parts = {"build": bid, **{rel: _object_id(repo, rel) for rel in DECK_INPUTS}}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:32]


def _deck_name(deck: str) -> str:
    """A deck repository's name as a file name."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", deck.split("/")[-1])


def _deck_record_path(cache: Path, key: str, deck: str, deck_ref: str) -> Path:
    """Where the verdict of ``deck`` at ``deck_ref`` on deck key ``key`` is recorded.

    The deck REF is part of the name because a run of a deck's feature
    branch says nothing about the deck's ``main``: keyed on the deck alone,
    one green by-hand run of a branch would stop the engine CI from ever
    dispatching ``main`` again on that engine build. The ref is quoted
    whole (``refs/heads/fix/x`` -> ``refs%2Fheads%2Ffix%2Fx``), so two refs
    never share a file.
    """
    return cache / "decks" / key / f"{_deck_name(deck)}@{urllib.parse.quote(deck_ref, safe='')}"


def cmd_deck_key(args) -> int:
    """Print the deck key of this checkout and ``--build-id`` (and hand it to later steps)."""
    key = deck_key(Path(args.repo), args.build_id)
    print(f"deck key {key} (build {args.build_id})")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"deck_key={key}\n")
    return 0


def cmd_deck_seen(args) -> int:
    """Say whether ``--deck`` has a recorded run of ``--key`` with an accepted verdict (``seen`` output).

    THE QUESTION THE DECK DISPATCH ASKS: not "did the engine change since
    the previous push" -- a cancelled or red run in between makes that the
    wrong question -- but "has a run of this deck reached an accepted
    verdict on THIS engine build". Only a deck run writes the record
    (``deck-record``), so a CI run that was cancelled, went red, or
    dispatched a deck run that never finished leaves none, and the next
    green run dispatches again. ``--deck-ref`` is the full ref the engine CI
    dispatches (``refs/heads/main``): only a run of that ref answers. A
    record of the earlier layout (deck name alone, no ref) answers for no
    ref, so it is run again. ``--accept`` (default ``success``) lists the
    verdicts that count. Always exits 0.
    """
    rec = _deck_record_path(Path(args.cache), args.key, args.deck, args.deck_ref)
    try:
        verdict = rec.read_text(encoding="utf-8").split()[0]
    except (OSError, IndexError):
        verdict = ""
    accepted = {v.strip() for v in args.accept.split(",") if v.strip()}
    seen = verdict in accepted
    print(f"{args.deck} at {args.deck_ref} on deck key {args.key}: "
          + (f"a {verdict} run is recorded -- no new run needed" if seen else
             (f"the recorded run is {verdict}, not one of {sorted(accepted)} -- run it" if verdict
              else "no run recorded -- run it")))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"seen={'true' if seen else 'false'}\n")
    return 0


def cmd_deck_record(args) -> int:
    """Record a deck run's verdict on this checkout's deck key (run by the deck workflow, at its end).

    The record names the deck ref the run tested: ``--deck-ref``, else
    ``GITHUB_REF`` -- this step runs inside the DECK's workflow, so there
    ``GITHUB_REF`` is the deck ref the run was started on (``refs/heads/main``
    when the engine CI dispatched it, the branch given when run by hand).
    Without either, nothing is recorded (the deck is dispatched again);
    exits 0 either way, so bookkeeping never changes a deck run's verdict.
    """
    deck_ref = args.deck_ref or os.environ.get("GITHUB_REF", "")
    if not deck_ref:
        print(f"::warning::{args.deck}: no deck ref (--deck-ref or GITHUB_REF); verdict not recorded")
        return 0
    key = deck_key(Path(args.repo), args.build_id)
    _atomic_write(_deck_record_path(Path(args.cache), key, args.deck, deck_ref),
                  f"{args.verdict} run {args.run or '?'} commit {args.commit or '?'} "
                  f"at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(f"recorded {args.deck} at {deck_ref}: {args.verdict} on deck key {key} (build {args.build_id})")
    return 0


# --------------------------------------------------------------------------
# the documentation fingerprint
# --------------------------------------------------------------------------

_SIGNATURE_NAMES = ("__doc__", "__signature__", "__text_signature__", "__wrapped__", "__all__")


def _py_api_text(source: str) -> str:
    """What autodoc can show of one Python module, as text: no function bodies.

    Kept: the module docstring; every module-level statement that is not a
    function or class (``__all__``, constants, aliases, imports -- an
    autodata value or a re-export can change with them); for every class
    its name, bases, keywords, decorators and docstring, and its members
    recursively; for every function its name, decorators, arguments with
    their defaults and annotations, return annotation and docstring. A
    function whose body sets ``__doc__``/``__signature__`` (a docstring or
    signature made at run time) is kept whole. Everything else in a body is
    left out, so an edit there does not change the fingerprint.
    """
    tree = ast.parse(source)
    out: list[str] = []

    def walk(body, depth):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                text = ast.unparse(node)
                if any(n in text for n in _SIGNATURE_NAMES):
                    out.append(f"{depth}|whole|{text}")
                    continue
                out.append(f"{depth}|def|{node.name}|"
                           + "|".join(ast.unparse(d) for d in node.decorator_list)
                           + f"|({ast.unparse(node.args)})->{ast.unparse(node.returns) if node.returns else ''}"
                           + f"|{ast.get_docstring(node, clean=False) or ''}")
            elif isinstance(node, ast.ClassDef):
                out.append(f"{depth}|class|{node.name}|"
                           + ",".join(ast.unparse(b) for b in node.bases) + "|"
                           + ",".join(ast.unparse(k) for k in node.keywords) + "|"
                           + "|".join(ast.unparse(d) for d in node.decorator_list)
                           + f"|{ast.get_docstring(node, clean=False) or ''}")
                walk(node.body, depth + 1)
            elif depth == 0 or isinstance(node, (ast.Assign, ast.AnnAssign)):
                out.append(f"{depth}|stmt|{ast.unparse(node)}")

    walk(tree.body, 0)
    return "\n".join(out)


# `cdef readonly` / `cdef public` attributes of an extension class are
# Python-visible, so autodoc lists them (`:members:`) and a page can name
# them; a rename must change the fingerprint.
_PYX_KEEP = re.compile(r"^\s*(@|(async\s+)?def\s|cpdef\s|class\s|cdef\s+class\s|cdef\s+(readonly|public)\s"
                       r"|property\s|__all__)")


def _pyx_api_text(source: str) -> str:
    """What autodoc can show of a Cython module, as text: signatures, decorators, strings.

    Cython is not Python, so this is line based and errs on the side of
    keeping: every decorator, ``def``/``cpdef``/``class``/``cdef class`` line
    (with continuation lines up to the closing ``:``) and every
    triple-quoted string. A body edit outside those does not count.
    """
    out, in_str, quote, continuing = [], False, "", False
    for line in source.splitlines():
        if in_str:
            out.append(line)
            if quote in line:
                in_str = False
            continue
        if continuing:
            out.append(line)
            continuing = not line.rstrip().endswith(":")
            continue
        stripped = line.strip()
        for q in ('"""', "'''"):
            if q in stripped:
                out.append(line)
                if stripped.count(q) % 2 == 1:
                    in_str, quote = True, q
                break
        else:
            if _PYX_KEEP.match(line):
                out.append(line)
                continuing = stripped.startswith(("def ", "cpdef ", "async def ")) and not stripped.endswith(":")
    return "\n".join(out)


def docs_fingerprint(repo: Path) -> tuple[str, dict]:
    """The documentation's fingerprint and its parts.

    Parts: the ``docs`` tree id (pages, conf.py, templates, static files);
    the API text of every module of the package (``_py_api_text`` /
    ``_pyx_api_text``); the versions of sphinx and the theme and Markdown
    extensions the build loads.
    """
    tid = _tree_id(repo, "docs")
    api = hashlib.sha256()
    pkg = repo / "python" / "davinci"
    for path in sorted([*pkg.rglob("*.py"), *pkg.rglob("*.pyx"), *pkg.rglob("*.pxd")]):
        rel = path.relative_to(repo).as_posix()
        if _BUILD_OUTPUTS.search(rel):
            continue
        text = path.read_text(encoding="utf-8")
        api.update(rel.encode() + b"\0")
        api.update((_py_api_text(text) if path.suffix == ".py" else _pyx_api_text(text)).encode() + b"\0")
    versions = {d: _version(d)
                for d in ("sphinx", "sphinx-rtd-theme", "myst-parser", "docutils", "markdown-it-py")}
    parts = {"docs": tid.hex() if tid else "absent", "api": api.hexdigest(), "versions": versions}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:32], parts


def cmd_docs_key(args) -> int:
    """Print the documentation fingerprint (and hand it to later steps)."""
    fp, parts = docs_fingerprint(Path(args.repo))
    print(json.dumps({"fingerprint": fp, **parts}, indent=1))
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"docs_key={fp}\n")
    return 0


def cmd_docs_hit(args) -> int:
    """Say whether a green docs build of this fingerprint is recorded; hand docs_key and docs_hit on.

    The fingerprint is ``--key`` when given, else computed from ``--repo``.
    Always exits 0: the answer is the printed line and the ``docs_hit``
    output, and a miss is not a failure.
    """
    key = args.key
    if not key:
        key, parts = docs_fingerprint(Path(args.repo))
        print(json.dumps({"fingerprint": key, **parts}, indent=1))
    rec = Path(args.cache) / "docs" / key
    hit = rec.is_file()
    if hit:
        verdict = f"HIT, green before ({rec.read_text(encoding='utf-8').strip()}): not rebuilt"
    else:
        verdict = "MISS, the documentation must be built"
    print(f"docs fingerprint {key}: {verdict}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(f"docs_key={key}\ndocs_hit={'true' if hit else 'false'}\n")
    return 0


def cmd_docs_record(args) -> int:
    """Record a green docs build of ``--key``."""
    _atomic_write(Path(args.cache) / "docs" / args.key,
                  f"commit {args.commit or '?'} at {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    print(f"recorded a green docs build of {args.key}")
    return 0


def main(argv=None) -> int:
    """Parse the subcommand and run it."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, func, *opts):
        p = sub.add_parser(name, help=func.__doc__.splitlines()[0])
        p.set_defaults(func=func)
        p.add_argument("--repo", default=".", help="the engine checkout (default: .)")
        for opt in opts:
            if opt in ("--published-only",):
                p.add_argument(opt, action="store_true")
            else:
                p.add_argument(opt, required=opt == "--cache" or (opt == "--key" and name == "docs-record"))
        return p

    add("key", cmd_key)
    add("build", cmd_build, "--cache", "--commit", "--ref")
    add("install", cmd_install, "--cache", "--venv", "--target", "--build-id", "--ref", "--published-only")
    p = add("publish", cmd_publish, "--cache", "--branch")
    p.add_argument("--build-id", required=True)
    add("docs-key", cmd_docs_key)
    add("docs-hit", cmd_docs_hit, "--cache", "--key")
    add("docs-record", cmd_docs_record, "--cache", "--key", "--commit")
    p = add("deck-key", cmd_deck_key)
    p.add_argument("--build-id", required=True)
    p = add("deck-seen", cmd_deck_seen, "--cache")
    p.add_argument("--key", required=True)
    p.add_argument("--deck", required=True)
    p.add_argument("--deck-ref", required=True, help="the full deck ref dispatched, e.g. refs/heads/main")
    p.add_argument("--accept", default="success", help="verdicts that count, comma separated")
    p = add("deck-record", cmd_deck_record, "--cache", "--commit", "--run")
    p.add_argument("--build-id", required=True)
    p.add_argument("--deck", required=True)
    p.add_argument("--deck-ref", default=None, help="the full deck ref tested (default: GITHUB_REF)")
    p.add_argument("--verdict", required=True)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
