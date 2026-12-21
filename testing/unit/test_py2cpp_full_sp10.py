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
"""ABI 1 report cache parity, private file publication, and size scaling."""

import hashlib
import json
import os
from pathlib import Path
import platform
import stat
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from davinci import _core, _kernel
from davinci.settings import settings
from davinci.writer import lyrdb_calibration as cal


pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    cal.clear_cache()
    yield
    cal.clear_cache()


def file_ref(path):
    s = os.stat(path)
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def parent_ref(path):
    parent = os.path.dirname(os.path.abspath(path)) or os.curdir
    return parent, os.stat(parent).st_dev


def key_ref(path, user, runtime):
    device = parent_ref(path)[1]
    cpus = tuple(sorted(os.sched_getaffinity(0)))
    build = file_ref(_core.__file__), file_ref(cal.__file__)
    process = getattr(os, "process_cpu_count", os.cpu_count)
    available = min(os.cpu_count() or 1, process() or 1, len(cpus) or 1)
    return (1, (platform.machine(), platform.node(), cpus, available), build,
            (sys.version_info[:3], int(runtime)), device, int(user))


def path_ref(key):
    digest = hashlib.sha256(repr(key).encode("utf-8")).hexdigest()
    return Path(tempfile.gettempdir()) / f"davinci-lyrdb-calibration-{os.getuid()}-{digest}.json", digest


def write_ref(key, record):
    path, digest = path_ref(key)
    path.write_text(json.dumps(dict(record, _key=digest), sort_keys=True), encoding="utf-8")
    path.chmod(0o600)
    return path


def read_ref(key):
    path, digest = path_ref(key)
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return None
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), encoding="utf-8") as f:
            record = json.load(f)
        if record.pop("_key", None) != digest:
            return None
        width, cap = int(record["threads"]), int(record["cap"])
        return record if 1 <= width <= cap else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def outcome(call, *args):
    try:
        return call(*args)
    except Exception as exc:
        return type(exc), str(exc)


@pytest.mark.parametrize("user,runtime", [(0, 1), (True, 8), (2**31 - 1, 2**70), (2**63, -7)])
def test_keys_and_installed_file_identity(tmp_path, monkeypatch, user, runtime):
    artifact = tmp_path / "module with 'quotes'"
    artifact.touch()
    os.utime(artifact, ns=(13, -1750000401))
    alias = tmp_path / "alias"
    alias.symlink_to(artifact)
    path = tmp_path / "hole" / ".." / "destination"
    monkeypatch.setattr(cal, "__file__", str(alias))
    assert cal._parent_device(path) == parent_ref(path)
    assert cal._file_identity(alias) == file_ref(artifact)
    key = key_ref(path, user, runtime)
    assert cal.calibration_cache_key(path, user, runtime) == key
    assert cal.calibration_cache_key(tmp_path / "other", user, runtime) == key
    disk, digest = path_ref(key)
    assert cal._cache_path(key) == (str(disk), digest)
    write_ref(key, {"threads": 1, "cap": 1, "prior": True})
    assert cal.calibrate(path, user, runtime, items=object()) == {
        "threads": 1, "cap": 1, "prior": True, "cache_hit": True}
    artifact.write_bytes(b"rebuilt")
    assert cal.calibration_cache_key(path, user, runtime) != key


@pytest.mark.parametrize("path", [None, 1.5, -1, b"nul\x00file", "nonexistent-calibration-artifact"])
def test_stat_refusals(path):
    assert outcome(cal._file_identity, path) == outcome(file_ref, path)
    assert outcome(cal._parent_device, path) == outcome(parent_ref, path)


def test_key_first_error_and_bytes_paths(tmp_path):
    path = tmp_path / "missing" / "out"
    assert outcome(cal.calibration_cache_key, path, object(), object()) == outcome(key_ref, path, object(), object())
    assert cal._parent_device(os.fsencode(tmp_path / "out")) == parent_ref(os.fsencode(tmp_path / "out"))


@pytest.mark.parametrize("record", [
    {}, {"cap": 1}, {"threads": 0, "cap": 0}, {"threads": 3, "cap": 2},
    {"threads": "2_0", "cap": " +24 ", "formatter": {"median_ns": {"20": 1}}},
    {"threads": True, "cap": 1.875, "extra": ["重复", None, True, -2**80]},
    {"threads": 2**99, "cap": 2**100}, {"threads": [], "cap": None},
    {"threads": "1", "cap": float("inf")},
])
def test_legacy_records_keep_validation_and_field_types(record):
    key = ("abi", 1)
    write_ref(key, record)
    assert outcome(cal._read_cache, key) == outcome(read_ref, key)
    assert outcome(cal._cached, key) == outcome(read_ref, key)


@pytest.mark.parametrize("raw", [b"", b"{", b'{"threads":1,}', b"null", b"[]", b'{"_key":"wrong"}', b"\xff"])
def test_bad_json_and_wrong_digests(raw):
    key = ("bad",)
    path = write_ref(key, {})
    path.write_bytes(raw)
    assert outcome(cal._read_cache, key) == outcome(read_ref, key)


@pytest.mark.parametrize("mode", [0o600, 0o400, 0o640, 0o601, 0o000])
def test_metadata_and_unknown_owner(mode):
    key = ("private",)
    path = write_ref(key, {"threads": 1, "cap": 1})
    path.chmod(mode)
    assert cal._read_cache(key) == read_ref(key)
    for uid in (os.getuid(), os.getuid() + 1):
        for kind in (stat.S_IFREG, stat.S_IFLNK, stat.S_IFIFO, stat.S_IFDIR):
            assert _kernel._sp10_private_file(kind | mode, uid) == (
                kind == stat.S_IFREG and not mode & 0o077 and uid == os.getuid())


def test_no_follow_and_atomic_replace(tmp_path):
    key = ("link",)
    record = {"threads": 2, "cap": 3, "payload": ["\n", 2**66]}
    path = write_ref(key, record)
    target = tmp_path / "private-data"
    path.rename(target)
    path.symlink_to(target)
    assert cal._read_cache(key) == read_ref(key) is None
    cal._write_cache(key, record)
    assert not path.is_symlink()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.read_bytes() == target.read_bytes()
    assert read_ref(key) == cal._read_cache(key) == record
    path.unlink()
    os.mkfifo(path, 0o600)
    assert cal._read_cache(key) == read_ref(key) is None


def test_publication_failures_and_clear_across_tempdirs(tmp_path, monkeypatch):
    key = (1,)
    record = {"threads": 1, "cap": 1}
    path, _ = path_ref(key)
    cal._write_cache(key, {"bad": object()})
    assert not path.exists()
    path.mkdir()
    cal._write_cache(key, record)
    assert path.is_dir() and not list(tmp_path.glob(".davinci-lyrdb-cache-*"))
    path.rmdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))
    cal._write_cache(key, record)
    assert cal._read_cache(key) is None
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    cal._write_cache(key, record)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(other))
    extra = write_ref((2,), record)
    untouched = other / "keep.json"
    untouched.touch()
    cal.clear_cache()
    assert not path.exists() and not extra.exists() and untouched.exists()


def test_concurrent_readers_writers_and_eviction(tmp_path):
    key = ("shared",)
    records = [{"threads": i + 1, "cap": 4, "payload": [i] * 419} for i in range(4)]
    write_ref(key, records[0])

    def round_trip(i):
        cal._write_cache(key, records[i % 4])
        return cal._read_cache(key)

    with ThreadPoolExecutor(4) as workers:
        assert all(r in records for r in workers.map(round_trip, range(48)))
    assert not list(tmp_path.glob(".davinci-lyrdb-cache-*"))
    stored = cal._cached(key)
    path_ref(key)[0].unlink()
    assert cal._cached(key) == stored
    cal.clear_cache()
    assert cal._cached(key) is None


def test_read_write_clear_overlap(tmp_path):
    key = ("overlap",)
    record = {"threads": 1, "cap": 1, "payload": [2**31 - 1] * 64}

    def run(i):
        if i % 4 == 0:
            cal.clear_cache()
        elif i % 4 == 1:
            cal._write_cache(key, record)
        elif i % 4 == 2:
            assert cal._cached(key) in (None, record)
        else:
            assert cal._read_cache(key) in (None, record)

    with ThreadPoolExecutor(4) as workers:
        list(workers.map(run, range(128)))
    cal.clear_cache()
    assert cal._cached(key) is None and not list(tmp_path.iterdir())
