#!/usr/bin/env python3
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
"""Download final GDS artifacts from IHP OpenMPW tapeout repositories.

The script queries GitHub's tree API instead of cloning whole repositories.  For
each submitted design it prefers these locations, in order:

    design_data/gds/
    gds/
    files directly in design_data/
    design_data/klayout/

Files directly in the preferred directory are treated as the final artifacts.
If there are none, the directory is searched recursively (this covers layouts
stored in directories such as ``Zipped_gds/``).  Downloads are resumable and
compressed layouts are expanded before being placed in a flat output directory.

Examples:

    # Safe default: process only TO_Sep2025.
    python3 testing/performance/download_ihp_layouts.py --output-dir /path/to/layouts

    # Inspect one repository without downloading layout data.
    python3 testing/performance/download_ihp_layouts.py --output-dir /path/to/layouts --repo TO_Sep2025 --dry-run

    # Process every configured repository.
    python3 testing/performance/download_ihp_layouts.py --output-dir /path/to/layouts --all
"""

from __future__ import annotations

import argparse
import bz2
import csv
import gzip
import hashlib
import json
import lzma
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable, Sequence


ORGANIZATION = "IHP-GmbH"
REPOSITORIES = (
    "TO_Sep2025",
    "TO_May2025",
    "TO_Nov2024",
    "TO_Dec2024",
    "TO_Apr2025",
    "TO_July2025",
    "TO_May2024",
)

LAYOUT_SUFFIXES = (".gds", ".gdsii")
SINGLE_STREAM_SUFFIXES = (".gz", ".gzip", ".bz2", ".xz", ".zz", ".zst", ".zstd")
TAR_SUFFIXES = (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz2", ".txz", ".tar")
CONTAINER_SUFFIXES = (".zip", ".7z", ".rar") + TAR_SUFFIXES
ARCHIVE_SUFFIXES = tuple(
    sorted(SINGLE_STREAM_SUFFIXES + CONTAINER_SUFFIXES, key=len, reverse=True)
)
SPLIT_ZIP_RE = re.compile(r"\.z\d{2,3}$", re.IGNORECASE)
CSV_FIELDS = ("file_name", "source_path", "size_bytes", "size_human")
COPY_CHUNK_SIZE = 4 * 1024 * 1024


class DownloadError(RuntimeError):
    """A repository could not be discovered or an artifact could not be read."""


@dataclass(frozen=True)
class TreeEntry:
    path: str
    size: int
    sha: str = ""


@dataclass(frozen=True)
class Artifact:
    project: str
    main: TreeEntry
    parts: tuple[TreeEntry, ...] = ()

    @property
    def total_download_size(self) -> int:
        return self.main.size + sum(part.size for part in self.parts)


@dataclass
class LayoutRecord:
    file_name: str
    source_path: str
    size_bytes: int
    size_human: str


@dataclass(frozen=True)
class MaterializedLayout:
    path: Path
    logical_name: str


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    raise AssertionError("unreachable")


def has_suffix(name: str, suffixes: Sequence[str]) -> bool:
    lower = name.lower()
    return any(lower.endswith(suffix) for suffix in suffixes)


def is_layout_name(name: str) -> bool:
    return has_suffix(name, LAYOUT_SUFFIXES)


def is_archive_name(name: str) -> bool:
    return has_suffix(name, ARCHIVE_SUFFIXES)


def is_split_zip_part(name: str) -> bool:
    return bool(SPLIT_ZIP_RE.search(name))


def is_candidate_name(name: str) -> bool:
    return is_layout_name(name) or is_archive_name(name) or is_split_zip_part(name)


def strip_suffix(name: str, suffixes: Sequence[str]) -> tuple[str, str] | None:
    lower = name.lower()
    for suffix in sorted(suffixes, key=len, reverse=True):
        if lower.endswith(suffix):
            return name[: -len(suffix)], suffix
    return None


def project_name(path: PurePosixPath, marker_index: int) -> str:
    if marker_index == 0:
        return "repository_root"
    return path.parts[0]


def classify_location(path_text: str) -> tuple[str, int, tuple[str, ...], tuple[str, ...]] | None:
    """Return (project, priority, root parts, relative parts) for a candidate path."""
    path = PurePosixPath(path_text)
    parts = path.parts
    lower = tuple(part.lower() for part in parts)
    if len(parts) < 2:
        return None

    for index, part in enumerate(lower[:-1]):
        if part != "design_data":
            continue
        project = project_name(path, index)
        remainder = parts[index + 1 :]
        if len(remainder) == 1:
            return project, 2, parts[: index + 1], remainder
        first = remainder[0].lower()
        if first == "gds":
            return project, 0, parts[: index + 2], remainder[1:]
        if first == "klayout":
            return project, 3, parts[: index + 2], remainder[1:]
        return None

    for index, part in enumerate(lower[:-1]):
        if part == "gds":
            return project_name(path, index), 1, parts[: index + 1], parts[index + 1 :]
    return None


def discover_artifacts(entries: Iterable[TreeEntry]) -> tuple[list[Artifact], list[str]]:
    """Select final layout artifacts from a recursive Git tree."""
    grouped: dict[str, dict[int, dict[tuple[str, ...], list[tuple[TreeEntry, tuple[str, ...]]]]]] = {}
    for entry in entries:
        if not is_candidate_name(PurePosixPath(entry.path).name):
            continue
        location = classify_location(entry.path)
        if location is None:
            continue
        project, priority, root, relative = location
        grouped.setdefault(project, {}).setdefault(priority, {}).setdefault(root, []).append(
            (entry, relative)
        )

    selected: list[tuple[str, TreeEntry]] = []
    for project, by_priority in grouped.items():
        priority = min(by_priority)
        for root_entries in by_priority[priority].values():
            direct_mains = [
                entry
                for entry, relative in root_entries
                if len(relative) == 1 and not is_split_zip_part(entry.path)
            ]
            if direct_mains:
                selected.extend((project, entry) for entry in direct_mains)
                # Split ZIP pieces must sit beside their final .zip file.
                direct_main_keys = {
                    split_zip_key(entry.path)
                    for entry in direct_mains
                    if entry.path.lower().endswith(".zip")
                }
                selected.extend(
                    (project, entry)
                    for entry, relative in root_entries
                    if len(relative) == 1
                    and is_split_zip_part(entry.path)
                    and split_zip_key(entry.path) in direct_main_keys
                )
            else:
                selected.extend((project, entry) for entry, _relative in root_entries)

    mains: list[tuple[str, TreeEntry]] = []
    parts_by_key: dict[str, list[TreeEntry]] = {}
    warnings: list[str] = []
    for project, entry in selected:
        if is_split_zip_part(entry.path):
            parts_by_key.setdefault(split_zip_key(entry.path), []).append(entry)
        else:
            mains.append((project, entry))

    artifacts: list[Artifact] = []
    main_keys: set[str] = set()
    for project, entry in sorted(mains, key=lambda item: item[1].path.lower()):
        key = split_zip_key(entry.path) if entry.path.lower().endswith(".zip") else ""
        if key:
            main_keys.add(key)
        parts = tuple(sorted(parts_by_key.get(key, ()), key=lambda item: item.path.lower()))
        artifacts.append(Artifact(project=project, main=entry, parts=parts))

    for key, parts in sorted(parts_by_key.items()):
        if key not in main_keys:
            warnings.append(
                "ignoring split ZIP part(s) with no matching .zip: "
                + ", ".join(part.path for part in parts)
            )
    return artifacts, warnings


def split_zip_key(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".zip"):
        return lower[:-4]
    match = SPLIT_ZIP_RE.search(lower)
    return lower[: match.start()] if match else lower


class GitHubClient:
    def __init__(self, token: str | None = None, retries: int = 4) -> None:
        self.token = token
        self.retries = retries
        self.api_headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "ihp-layout-downloader/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            self.api_headers["Authorization"] = f"Bearer {token}"

    def _request_json(
        self,
        url: str,
        *,
        data: dict[str, object] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, object]:
        body = None if data is None else json.dumps(data).encode("utf-8")
        request_headers = dict(self.api_headers)
        if data is not None:
            request_headers["Content-Type"] = "application/json"
        if headers:
            request_headers.update(headers)
        request = urllib.request.Request(url, data=body, headers=request_headers)
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    value = json.load(response)
                if not isinstance(value, dict):
                    raise DownloadError(f"unexpected JSON response from {url}")
                return value
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt + 1 == self.retries:
                    raise DownloadError(f"request failed for {url}: {exc}") from exc
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def repository_tree(self, organization: str, repository: str) -> tuple[str, list[TreeEntry]]:
        base = f"https://api.github.com/repos/{organization}/{repository}"
        metadata = self._request_json(base)
        default_branch = metadata.get("default_branch")
        if not isinstance(default_branch, str):
            raise DownloadError(f"GitHub did not return a default branch for {organization}/{repository}")
        encoded_branch = urllib.parse.quote(default_branch, safe="")
        branch = self._request_json(f"{base}/branches/{encoded_branch}")
        commit = branch.get("commit")
        commit_sha = commit.get("sha") if isinstance(commit, dict) else None
        if not isinstance(commit_sha, str):
            raise DownloadError(f"GitHub did not return a commit SHA for {organization}/{repository}")
        tree = self._request_json(f"{base}/git/trees/{commit_sha}?recursive=1")
        if tree.get("truncated"):
            raise DownloadError(
                f"GitHub truncated the recursive tree for {organization}/{repository}; "
                "use a GitHub token or inspect the repository manually"
            )
        raw_entries = tree.get("tree")
        if not isinstance(raw_entries, list):
            raise DownloadError(f"GitHub did not return a tree for {organization}/{repository}")
        entries: list[TreeEntry] = []
        for raw in raw_entries:
            if not isinstance(raw, dict) or raw.get("type") != "blob":
                continue
            path = raw.get("path")
            size = raw.get("size", 0)
            sha = raw.get("sha", "")
            if isinstance(path, str) and isinstance(size, int):
                entries.append(TreeEntry(path=path, size=size, sha=sha if isinstance(sha, str) else ""))
        return commit_sha, entries

    def download_entry(
        self,
        organization: str,
        repository: str,
        commit_sha: str,
        entry: TreeEntry,
        destination: Path,
    ) -> None:
        encoded_path = "/".join(
            urllib.parse.quote(part, safe="") for part in PurePosixPath(entry.path).parts
        )
        url = (
            f"https://raw.githubusercontent.com/{organization}/{repository}/"
            f"{commit_sha}/{encoded_path}"
        )
        if not destination.exists():
            self._download_url(url, destination, expected_size=entry.size)
        lfs = parse_lfs_pointer(destination)
        if lfs is not None:
            oid, size = lfs
            destination.unlink()
            self._download_lfs(organization, repository, oid, size, destination)

    def _download_lfs(
        self,
        organization: str,
        repository: str,
        oid: str,
        size: int,
        destination: Path,
    ) -> None:
        url = f"https://github.com/{organization}/{repository}.git/info/lfs/objects/batch"
        response = self._request_json(
            url,
            data={
                "operation": "download",
                "transfers": ["basic"],
                "objects": [{"oid": oid, "size": size}],
            },
            headers={"Accept": "application/vnd.git-lfs+json"},
        )
        objects = response.get("objects")
        if not isinstance(objects, list) or not objects or not isinstance(objects[0], dict):
            raise DownloadError(f"Git LFS did not return object {oid}")
        first = objects[0]
        actions = first.get("actions")
        download = actions.get("download") if isinstance(actions, dict) else None
        href = download.get("href") if isinstance(download, dict) else None
        action_headers = download.get("header", {}) if isinstance(download, dict) else {}
        if not isinstance(href, str) or not isinstance(action_headers, dict):
            error = first.get("error")
            raise DownloadError(f"Git LFS object {oid} is unavailable: {error}")
        clean_headers = {
            str(key): str(value)
            for key, value in action_headers.items()
            if isinstance(key, str) and isinstance(value, str)
        }
        self._download_url(href, destination, expected_size=size, headers=clean_headers)

    def _download_url(
        self,
        url: str,
        destination: Path,
        *,
        expected_size: int,
        headers: dict[str, str] | None = None,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        for attempt in range(self.retries):
            offset = partial.stat().st_size if partial.exists() else 0
            if expected_size and offset == expected_size:
                partial.replace(destination)
                return
            request_headers = {"User-Agent": "ihp-layout-downloader/1.0"}
            if headers:
                request_headers.update(headers)
            if offset:
                request_headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=request_headers)
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    append = offset > 0 and getattr(response, "status", None) == 206
                    mode = "ab" if append else "wb"
                    if not append:
                        offset = 0
                    with partial.open(mode) as output:
                        copied = offset
                        next_report = copied + 256 * 1024 * 1024
                        while True:
                            chunk = response.read(COPY_CHUNK_SIZE)
                            if not chunk:
                                break
                            output.write(chunk)
                            copied += len(chunk)
                            if copied >= next_report:
                                print(f"      downloaded {human_size(copied)}", flush=True)
                                next_report += 256 * 1024 * 1024
                actual_size = partial.stat().st_size
                # raw.githubusercontent.com normally returns an LFS pointer,
                # but it may also resolve it and return the large object. In
                # that case the Git tree small pointer size cannot match.
                resolved_lfs = expected_size <= 2048 < actual_size
                if expected_size and actual_size != expected_size and not resolved_lfs:
                    raise DownloadError(
                        f"downloaded size mismatch for {destination.name}: "
                        f"expected {expected_size}, got {actual_size}"
                    )
                partial.replace(destination)
                return
            except (urllib.error.URLError, TimeoutError, OSError, DownloadError) as exc:
                if attempt + 1 == self.retries:
                    raise DownloadError(f"download failed for {url}: {exc}") from exc
                print(f"      retrying download after error: {exc}", file=sys.stderr)
                time.sleep(2**attempt)


def parse_lfs_pointer(path: Path) -> tuple[str, int] | None:
    if path.stat().st_size > 2048:
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    if not text.startswith("version https://git-lfs.github.com/spec/v1\n"):
        return None
    oid_match = re.search(r"^oid sha256:([0-9a-f]{64})$", text, re.MULTILINE)
    size_match = re.search(r"^size (\d+)$", text, re.MULTILINE)
    if not oid_match or not size_match:
        raise DownloadError(f"invalid Git LFS pointer in {path}")
    return oid_match.group(1), int(size_match.group(1))


def copy_stream(source: BinaryIO, destination: BinaryIO) -> None:
    shutil.copyfileobj(source, destination, length=COPY_CHUNK_SIZE)


def safe_temp_name(directory: Path, name: str, sequence: int) -> Path:
    basename = PurePosixPath(name).name or f"artifact_{sequence}"
    return directory / f"{sequence:04d}__{basename}"


def extract_zip(path: Path, logical_name: str, staging: Path, depth: int) -> list[MaterializedLayout]:
    layouts: list[MaterializedLayout] = []
    try:
        with zipfile.ZipFile(path) as archive:
            for sequence, info in enumerate(archive.infolist()):
                if info.is_dir() or not is_candidate_name(info.filename):
                    continue
                extracted = safe_temp_name(staging, info.filename, sequence)
                with archive.open(info) as source, extracted.open("wb") as destination:
                    copy_stream(source, destination)
                layouts.extend(materialize(extracted, info.filename, staging, depth=depth + 1))
        return layouts
    except zipfile.BadZipFile:
        # Info-ZIP can read its joined split archives even when Python 3.12's
        # stricter overlap check rejects them.
        return extract_zip_with_unzip(path, logical_name, staging, depth)


def extract_zip_with_unzip(
    path: Path,
    logical_name: str,
    staging: Path,
    depth: int,
) -> list[MaterializedLayout]:
    executable = shutil.which("unzip")
    if executable is None:
        raise DownloadError(
            f"extracting the joined split ZIP {logical_name} requires the unzip command"
        )
    listing = subprocess.run(
        [executable, "-Z1", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if listing.returncode != 0:
        raise DownloadError(f"unzip could not list {logical_name}:\n{listing.stdout[-2000:]}")
    layouts: list[MaterializedLayout] = []
    for sequence, member_name in enumerate(listing.stdout.splitlines()):
        if member_name.endswith("/") or not is_candidate_name(member_name):
            continue
        extracted = safe_temp_name(staging, member_name, sequence)
        with extracted.open("wb") as destination:
            result = subprocess.run(
                [executable, "-p", str(path), member_name],
                stdout=destination,
                stderr=subprocess.PIPE,
                check=False,
            )
        if result.returncode != 0:
            extracted.unlink(missing_ok=True)
            detail = result.stderr.decode("utf-8", errors="replace")
            raise DownloadError(f"unzip could not extract {member_name}:\n{detail[-2000:]}")
        layouts.extend(materialize(extracted, member_name, staging, depth=depth + 1))
    return layouts


def extract_tar(path: Path, staging: Path, depth: int) -> list[MaterializedLayout]:
    layouts: list[MaterializedLayout] = []
    with tarfile.open(path, mode="r:*") as archive:
        for sequence, member in enumerate(archive):
            if not member.isfile() or not is_candidate_name(member.name):
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            extracted = safe_temp_name(staging, member.name, sequence)
            with source, extracted.open("wb") as destination:
                copy_stream(source, destination)
            layouts.extend(materialize(extracted, member.name, staging, depth=depth + 1))
    return layouts


def extract_external(path: Path, logical_name: str, staging: Path, depth: int) -> list[MaterializedLayout]:
    executable = shutil.which("7z") or shutil.which("7zz")
    if executable is None:
        raise DownloadError(
            f"extracting {logical_name} requires 7z/7zz (install p7zip-full and rerun)"
        )
    extraction_root = Path(tempfile.mkdtemp(prefix="external_", dir=staging))
    result = subprocess.run(
        [executable, "x", "-y", f"-o{extraction_root}", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise DownloadError(f"7z could not extract {logical_name}:\n{result.stdout[-2000:]}")
    layouts: list[MaterializedLayout] = []
    for extracted in sorted(extraction_root.rglob("*")):
        if extracted.is_file() and not extracted.is_symlink() and is_candidate_name(extracted.name):
            layouts.extend(materialize(extracted, extracted.name, staging, depth=depth + 1))
    return layouts


def materialize(
    path: Path,
    logical_name: str,
    staging: Path,
    *,
    depth: int = 0,
) -> list[MaterializedLayout]:
    if depth > 5:
        raise DownloadError(f"archive nesting is too deep at {logical_name}")
    if is_layout_name(logical_name):
        return [MaterializedLayout(path=path, logical_name=PurePosixPath(logical_name).name)]

    lower = logical_name.lower()
    stripped = strip_suffix(logical_name, SINGLE_STREAM_SUFFIXES)
    if stripped is not None:
        output_name, suffix = stripped
        output = safe_temp_name(staging, output_name, depth + 1000)
        if suffix in (".gz", ".gzip"):
            source_context = gzip.open(path, "rb")
        elif suffix == ".bz2":
            source_context = bz2.open(path, "rb")
        elif suffix == ".xz":
            source_context = lzma.open(path, "rb")
        elif suffix == ".zz":
            try:
                decompressor = zlib.decompressobj()
                with path.open("rb") as source, output.open("wb") as destination:
                    while chunk := source.read(COPY_CHUNK_SIZE):
                        destination.write(decompressor.decompress(chunk))
                    destination.write(decompressor.flush())
            except zlib.error as exc:
                raise DownloadError(f"could not decompress {logical_name}: {exc}") from exc
            return materialize(output, output_name, staging, depth=depth + 1)
        else:
            executable = shutil.which("zstd")
            if executable is None:
                raise DownloadError(f"extracting {logical_name} requires the zstd command")
            result = subprocess.run(
                [executable, "-d", "-f", "-q", "-o", str(output), str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                raise DownloadError(f"zstd could not extract {logical_name}: {result.stdout[-2000:]}")
            return materialize(output, output_name, staging, depth=depth + 1)
        with source_context as source, output.open("wb") as destination:
            copy_stream(source, destination)
        return materialize(output, output_name, staging, depth=depth + 1)

    if lower.endswith(".zip"):
        return extract_zip(path, logical_name, staging, depth)
    if has_suffix(lower, TAR_SUFFIXES):
        return extract_tar(path, staging, depth)
    if lower.endswith((".7z", ".rar")):
        return extract_external(path, logical_name, staging, depth)
    raise DownloadError(f"unsupported layout artifact: {logical_name}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(COPY_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def safe_prefix(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "layout"


class OutputCatalog:
    def __init__(self, output_directory: Path, repository: str) -> None:
        self.output_directory = output_directory
        self.csv_path = output_directory / f"{repository}_gds_listing.csv"
        self.records: list[LayoutRecord] = []
        self.by_name: dict[str, LayoutRecord | None] = {}
        self._load_existing()

    def _load_existing(self) -> None:
        if self.csv_path.exists():
            with self.csv_path.open(newline="", encoding="utf-8") as source:
                for raw in csv.DictReader(source):
                    try:
                        record = LayoutRecord(
                            file_name=raw["file_name"],
                            source_path=raw["source_path"],
                            size_bytes=int(raw["size_bytes"]),
                            size_human=raw.get("size_human") or human_size(int(raw["size_bytes"])),
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
                    path = self.output_directory / record.file_name
                    if path.is_file() and path.stat().st_size == record.size_bytes:
                        self.records.append(record)
                        self.by_name[record.file_name] = record
        for path in self.output_directory.iterdir():
            if path.is_file() and is_layout_name(path.name):
                self.by_name.setdefault(path.name, None)

    def completed(self, source_path: str) -> bool:
        return any(record.source_path == source_path for record in self.records)

    def _unique_name(self, preferred: str, source_path: str) -> str:
        stem = safe_prefix(PurePosixPath(source_path).parts[0])
        candidate = f"{stem}__{preferred}"
        sequence = 2
        while candidate in self.by_name or (self.output_directory / candidate).exists():
            candidate = f"{stem}_{sequence}__{preferred}"
            sequence += 1
        return candidate

    def add(self, layout: MaterializedLayout, source_path: str) -> tuple[str, bool]:
        preferred = PurePosixPath(layout.logical_name).name
        existing_record = self.by_name.get(preferred)
        existing_path = self.output_directory / preferred

        if preferred in self.by_name or existing_path.exists():
            if existing_path.is_file() and existing_path.stat().st_size == layout.path.stat().st_size:
                if file_sha256(existing_path) == file_sha256(layout.path):
                    layout.path.unlink()
                    if not any(
                        record.file_name == preferred and record.source_path == source_path
                        for record in self.records
                    ):
                        duplicate_record = LayoutRecord(
                            file_name=preferred,
                            source_path=source_path,
                            size_bytes=existing_path.stat().st_size,
                            size_human=human_size(existing_path.stat().st_size),
                        )
                        self.records.append(duplicate_record)
                        self.by_name[preferred] = duplicate_record
                    return preferred, False

            if existing_record is not None and existing_record.file_name == preferred:
                renamed_records = [
                    record for record in self.records if record.file_name == preferred
                ]
                renamed = self._unique_name(preferred, renamed_records[0].source_path)
                existing_path.rename(self.output_directory / renamed)
                # Reserve the bare name so every member of the collision group
                # receives a provenance prefix, including later members.
                self.by_name[preferred] = None
                for record in renamed_records:
                    record.file_name = renamed
                self.by_name[renamed] = renamed_records[0]
            preferred = self._unique_name(preferred, source_path)

        destination = self.output_directory / preferred
        layout.path.replace(destination)
        size = destination.stat().st_size
        record = LayoutRecord(
            file_name=preferred,
            source_path=source_path,
            size_bytes=size,
            size_human=human_size(size),
        )
        self.records.append(record)
        self.by_name[preferred] = record
        return preferred, True

    def write(self) -> None:
        self.output_directory.mkdir(parents=True, exist_ok=True)
        temporary = self.csv_path.with_suffix(self.csv_path.suffix + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for record in sorted(self.records, key=lambda item: item.file_name.lower()):
                writer.writerow(
                    {
                        "file_name": record.file_name,
                        "source_path": record.source_path,
                        "size_bytes": record.size_bytes,
                        "size_human": record.size_human,
                    }
                )
        temporary.replace(self.csv_path)


def combine_split_zip(main: Path, parts: Sequence[Path], staging: Path) -> Path:
    if not parts:
        return main

    numbered_parts: list[tuple[int, Path]] = []
    for part in parts:
        match = SPLIT_ZIP_RE.search(part.name)
        if match is None:
            raise DownloadError(f"unrecognized split ZIP part: {part.name}")
        numbered_parts.append((int(match.group(0)[2:]), part))
    numbered_parts.sort()
    expected_numbers = list(range(1, len(numbered_parts) + 1))
    if [number for number, _path in numbered_parts] != expected_numbers:
        raise DownloadError(f"split ZIP parts are incomplete for {main.name}")

    ordered = [path for _number, path in numbered_parts] + [main]
    combined = staging / f"combined__{main.name}"
    segment_offsets: list[int] = []
    with combined.open("wb") as destination:
        for segment in ordered:
            segment_offsets.append(destination.tell())
            with segment.open("rb") as source:
                copy_stream(source, destination)

    # ZIP split archives store disk-relative offsets in their central directory.
    # After concatenating the pieces, rewrite those few fields to global offsets
    # so Python's zipfile can stream the resulting archive normally.
    with combined.open("r+b") as archive:
        archive.seek(0, os.SEEK_END)
        archive_size = archive.tell()
        tail_size = min(archive_size, 65_557)
        archive.seek(archive_size - tail_size)
        tail = archive.read(tail_size)
        relative_eocd = tail.rfind(b"PK\x05\x06")
        if relative_eocd < 0:
            raise DownloadError(f"could not find the ZIP end record in {main.name}")
        eocd_position = archive_size - tail_size + relative_eocd
        eocd = tail[relative_eocd : relative_eocd + 22]
        if len(eocd) < 22:
            raise DownloadError(f"truncated ZIP end record in {main.name}")
        (
            _last_disk,
            central_disk,
            _entries_on_disk,
            total_entries,
            central_size,
            central_offset,
        ) = struct.unpack_from("<HHHHII", eocd, 4)
        if central_disk >= len(segment_offsets):
            raise DownloadError(f"invalid central-directory disk in {main.name}")
        global_central_offset = segment_offsets[central_disk] + central_offset

        position = global_central_offset
        for _index in range(total_entries):
            archive.seek(position)
            header = archive.read(46)
            if len(header) != 46 or header[:4] != b"PK\x01\x02":
                raise DownloadError(f"invalid central directory in {main.name}")
            name_length, extra_length, comment_length = struct.unpack_from("<HHH", header, 28)
            start_disk = struct.unpack_from("<H", header, 34)[0]
            local_offset = struct.unpack_from("<I", header, 42)[0]
            if start_disk == 0xFFFF or local_offset == 0xFFFFFFFF:
                raise DownloadError(f"ZIP64 split archives require 7z: {main.name}")
            if start_disk >= len(segment_offsets):
                raise DownloadError(f"invalid entry disk in {main.name}")
            global_local_offset = segment_offsets[start_disk] + local_offset
            if global_local_offset > 0xFFFFFFFF:
                raise DownloadError(f"joined ZIP is too large for classic offsets: {main.name}")
            archive.seek(position + 34)
            archive.write(struct.pack("<H", 0))
            archive.seek(position + 42)
            archive.write(struct.pack("<I", global_local_offset))
            position += 46 + name_length + extra_length + comment_length

        if global_central_offset > 0xFFFFFFFF:
            raise DownloadError(f"joined ZIP is too large for classic offsets: {main.name}")
        archive.seek(eocd_position + 4)
        archive.write(
            struct.pack(
                "<HHHHII",
                0,
                0,
                total_entries,
                total_entries,
                central_size,
                global_central_offset,
            )
        )
    return combined


def process_repository(
    client: GitHubClient,
    repository: str,
    output_root: Path,
    *,
    dry_run: bool,
) -> int:
    print(f"[{repository}] discovering repository tree")
    commit_sha, entries = client.repository_tree(ORGANIZATION, repository)
    artifacts, warnings = discover_artifacts(entries)
    for warning in warnings:
        print(f"  warning: {warning}", file=sys.stderr)
    total = sum(artifact.total_download_size for artifact in artifacts)
    print(f"  found {len(artifacts)} artifact(s), {human_size(total)} compressed/raw download size")
    for artifact in artifacts:
        part_note = f" + {len(artifact.parts)} split part(s)" if artifact.parts else ""
        print(f"  - {artifact.main.path} ({human_size(artifact.total_download_size)}){part_note}")
    if dry_run:
        return 0
    if not artifacts:
        print(f"  error: no layout artifacts found in {repository}", file=sys.stderr)
        return 1

    output_directory = output_root / f"{repository}_gds"
    output_directory.mkdir(parents=True, exist_ok=True)
    catalog = OutputCatalog(output_directory, repository)
    download_cache = output_directory / ".download_cache"
    download_cache.mkdir(exist_ok=True)
    failures = 0
    with tempfile.TemporaryDirectory(prefix=f"{repository}_", dir=output_directory) as temporary:
        work = Path(temporary)
        for index, artifact in enumerate(artifacts, start=1):
            source_path = artifact.main.path
            if catalog.completed(source_path):
                print(f"  [{index}/{len(artifacts)}] already complete: {source_path}")
                continue
            print(f"  [{index}/{len(artifacts)}] downloading: {source_path}")
            cache_key = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:16]
            artifact_work = work / f"artifact_{index:04d}"
            downloads = download_cache / cache_key
            staging = artifact_work / "expanded"
            downloads.mkdir(parents=True)
            staging.mkdir(parents=True)
            try:
                downloaded_parts: list[Path] = []
                for entry in (*artifact.parts, artifact.main):
                    local = downloads / PurePosixPath(entry.path).name
                    client.download_entry(ORGANIZATION, repository, commit_sha, entry, local)
                    if entry == artifact.main:
                        main_path = local
                    else:
                        downloaded_parts.append(local)
                archive_path = combine_split_zip(main_path, downloaded_parts, staging)
                layouts = materialize(archive_path, PurePosixPath(source_path).name, staging)
                if not layouts:
                    raise DownloadError("archive contained no supported GDS files")
                added = 0
                for layout in layouts:
                    name, was_added = catalog.add(layout, source_path)
                    added += int(was_added)
                    action = "saved" if was_added else "duplicate"
                    print(f"      {action}: {name}")
                catalog.write()
                print(f"      completed ({added} new layout(s))")
                shutil.rmtree(downloads, ignore_errors=True)
            except (DownloadError, OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
                failures += 1
                print(f"      error: {exc}", file=sys.stderr)
                continue
            finally:
                shutil.rmtree(artifact_work, ignore_errors=True)
    catalog.write()
    try:
        download_cache.rmdir()
    except OSError:
        pass
    print(f"  listing: {catalog.csv_path}")
    return int(failures > 0)


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--repo",
        action="append",
        choices=REPOSITORIES,
        help="repository to process (repeatable; default: TO_Sep2025)",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help="process all configured repositories",
    )
    parser.add_argument(
        "--output-dir",
        "--output-root",
        dest="output_dir",
        type=Path,
        required=True,
        help="parent directory in which each TO_<date>_gds directory is created",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show discovered artifacts without downloading or writing files",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    repositories = list(REPOSITORIES) if arguments.all else arguments.repo or ["TO_Sep2025"]
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    client = GitHubClient(token=token)
    status = 0
    for repository in repositories:
        try:
            status |= process_repository(
                client,
                repository,
                arguments.output_dir.expanduser().resolve(),
                dry_run=arguments.dry_run,
            )
        except DownloadError as exc:
            status = 1
            print(f"[{repository}] error: {exc}", file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
