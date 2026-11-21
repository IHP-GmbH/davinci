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
"""download_dataset.py -- fetch the benchmark corpus and build its tree.

ONE ENTRY POINT for the whole dataset. It reproduces the directory
layout the benchmarks expect, corpus by corpus, and each corpus is a
STAGE you can run on its own:

    <root>/
      gf180mcu/            GF180MCU shuttle designs + derived flavours
        mpw0/                40 MPW-0 caravels, .oas + .gds.gz
        mpw18h1/              4 MPW-18H1 caravels, .gds.gz
        mpw0_flat/           mpw0 flattened to a single top cell
        mpw0_fill/           mpw0 + DRC-legal dummy fill on five metals
        mpw0_flat_fill/      mpw0_fill flattened
        data_index.json      per-file download and verification record
      ihp130/
        hier/curated/        TO_<date>_gds, one per tapeout drop
      photonics/             non-Manhattan layouts, 53 public sources
      arrays/                flat polygon columns, <name>_{x,y,sizes}.npy

WHAT IT DELEGATES TO, AND WHY. Two of the stages are not reimplemented
here: `gf180mcu` runs `build_dataset.py` beside this file and `ihp130`
runs `download_ihp_layouts.py`. Both were written against the real
shuttle and tapeout services, know their quirks -- the mpw-18h1
manifest's uniform slot-001 bug, the several places a drop may keep its
final GDS -- and are already resumable. Wrapping them keeps one way to
fetch each corpus rather than two that can drift.

RESUMABLE, ALL OF IT. Anything already present and valid is skipped, so
a killed run costs only the file it was working on.

    python3 download_dataset.py <root>                       # everything
    python3 download_dataset.py <root> --corpus gf180mcu
    python3 download_dataset.py <root> --corpus photonics --jobs 8
    python3 download_dataset.py <root> --dry-run             # say, do not do

NETWORK IS ONLY THE DOWNLOAD STAGES. `arrays` derives from layouts you
already have, and the gf180 flat/fill flavours are computed locally.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFESTS = os.path.join(HERE, "manifests")

# What a photonics source_url can point at. Most are git repositories,
# but the manifest also records one plain file URL and six Zenodo
# records, so the fetcher dispatches on the URL rather than assuming.
ZENODO_RECORD = "https://zenodo.org/record"
ZENODO_API = "https://zenodo.org/api/records/"
LAYOUT_EXTS = (".gds", ".gdsii", ".oas", ".gds.gz", ".oas.gz")
# The first line of a Git LFS pointer file. A clone made without
# git-lfs leaves one of these in place of every tracked file.
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"

# The seven IHP open tapeout drops, newest first -- the same list the
# downloader accepts, repeated here so `--dry-run` can name them without
# importing it.
IHP_DROPS = ("TO_Sep2025", "TO_May2025", "TO_July2025", "TO_Apr2025",
             "TO_Dec2024", "TO_Nov2024", "TO_May2024")

CORPORA = ("gf180mcu", "ihp130", "photonics", "arrays")


def log(msg):
    """Print one progress line, unbuffered.

    Parameters
    ----------
    msg : str
        The line.
    """
    print(f"[dataset] {msg}", flush=True)


def run(cmd, dry):
    """Run a subprocess, or say what would have run.

    Parameters
    ----------
    cmd : list of str
        The command.
    dry : bool
        Report instead of running.

    Returns
    -------
    int
        Exit status; 0 when reporting.
    """
    log(" ".join(cmd))
    if dry:
        return 0
    return subprocess.call(cmd)


def stage_gf180mcu(root, jobs, dry):
    """Shuttle designs, and the flattened and filled flavours.

    Parameters
    ----------
    root : str
        Dataset root.
    jobs : int
        Concurrent derivation workers.
    dry : bool
        Report instead of running.

    Returns
    -------
    int
        Exit status.

    Notes
    -----
    `build_dataset.py` does the whole corpus including the derived
    flavours, and verifies each download against the shuttle manifest's
    published SHA-1. Its derived stages need the `klayout` pip module;
    the download stage does not.
    """
    script = os.path.join(HERE, "build_dataset.py")
    if not os.path.exists(script):
        log(f"MISSING: {script}")
        return 1
    return run([sys.executable, script, root, "--jobs", str(jobs)], dry)


def stage_ihp130(root, drops, dry):
    """The IHP SG13G2 tapeout drops, arranged as the benchmarks expect.

    Parameters
    ----------
    root : str
        Dataset root.
    drops : sequence of str
        Which drops to fetch.
    dry : bool
        Report instead of running.

    Returns
    -------
    int
        Exit status.

    Notes
    -----
    The downloader writes one ``TO_<date>_gds`` directory per drop. The
    benchmarks address them under ``ihp130/hier/curated/``, which is
    where this points it -- `basilisk`, the largest subject in the
    bench set, is in the May 2024 drop.
    """
    script = os.path.join(HERE, "download_ihp_layouts.py")
    if not os.path.exists(script):
        log(f"MISSING: {script}")
        return 1
    out = os.path.join(root, "ihp130", "hier", "curated")
    if not dry:
        os.makedirs(out, exist_ok=True)
    bad = 0
    for drop in drops:                              # loop-ok: fixed
        bad |= run([sys.executable, script, "--output-dir", out,
                    "--repo", drop], dry)
    return bad


def photonics_sources():
    """Every photonics source repository, from the committed manifest.

    Returns
    -------
    dict
        Source name to ``(url, licence, [paths])``.

    Raises
    ------
    SystemExit
        If the manifest is missing -- it is what says which files belong
        to the corpus, so there is nothing sensible to do without it.
    """
    path = os.path.join(MANIFESTS, "photonics.csv")
    if not os.path.exists(path):
        raise SystemExit(f"missing manifest: {path}")
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):              # loop-ok: fixed
            got = out.setdefault(row["source"],
                                 (row["source_url"], row["license"], []))
            got[2].append(row["path"])
    return out


def stage_photonics(root, dry):
    """Non-Manhattan layouts, from the public sources that hold them.

    Parameters
    ----------
    root : str
        Dataset root.
    dry : bool
        Report instead of running.

    Returns
    -------
    int
        Exit status.

    Notes
    -----
    NOT ONE DOWNLOAD, AND NOT ONE KIND OF SOURCE. The corpus is
    assembled from 53 separate public sources: most are git
    repositories, shallow-cloned once so the files the manifest names
    can be copied out, but one source IS a single file behind a plain
    URL and six are Zenodo records whose layouts sit inside a published
    archive. The fetcher dispatches on what the URL points at, because
    a `git clone` of a Zenodo record simply fails. The manifest is the
    definition of the corpus -- a source that has moved on since it was
    written contributes what it still has, and says what it could not.

    LICENCES DIFFER PER SOURCE and are recorded in the manifest beside
    every file. Several sources carry NO licence file at all, which
    means all rights reserved by their authors -- `--dry-run` prints the
    licence next to each source so that is a decision you make with the
    facts in front of you, before anything is fetched, rather than one
    this script makes for you.
    """
    dest = os.path.join(root, "photonics")
    sources = photonics_sources()
    log(f"{sum(len(v[2]) for v in sources.values()):,} files "
        f"from {len(sources)} sources")
    if dry:
        for name, (url, lic, paths) in sorted(sources.items()):
            log(f"  {name:<34} {len(paths):>5} files  {lic}  {url}")
        return 0
    if shutil.which("git") is None:
        log("git is required to fetch the photonics sources")
        return 1
    return _fetch_sources(dest, sources)


def _source_url(field):
    """The URL a manifest ``source_url`` field carries, without its note.

    Parameters
    ----------
    field : str
        The manifest column, which for an archived source carries a
        trailing note -- ``https://zenodo.org/records/N  (x.zip -> d/)``.

    Returns
    -------
    str
        The URL alone.
    """
    parts = field.split()
    return parts[0] if parts else ""


def _is_layout_url(url):
    """Whether a URL names a layout file rather than a repository.

    Parameters
    ----------
    url : str
        The source URL.

    Returns
    -------
    bool
        True when its path ends in a layout extension.
    """
    return urllib.parse.urlparse(url).path.lower().endswith(LAYOUT_EXTS)


def _norm(text):
    """A file name reduced to what two spellings of it share.

    Parameters
    ----------
    text : str
        A file name, or a path already joined with underscores.

    Returns
    -------
    str
        Lower case, with every character a file name can carry but a
        manifest entry cannot -- ``&`` above all -- dropped.

    Notes
    -----
    The manifest sanitised the names it recorded, and in two different
    ways: a space became an underscore (``Active Test v4.oas`` was
    written down as ``Active_Test_v4.oas``) while a character it could
    not carry was simply dropped (``TE0&TE1_Bend.gds`` as
    ``TE0TE1_Bend.gds``). Reducing both spellings the same way -- space
    to underscore FIRST, then drop -- is what lets a recorded name find
    the file it was taken from.
    """
    return re.sub(r"[^a-z0-9._-]", "", re.sub(r"\s+", "_", text.lower()))


def _present(dest, rel):
    """Whether one manifest path is already in the corpus.

    Parameters
    ----------
    dest : str
        ``<root>/photonics``.
    rel : str
        The manifest path.

    Returns
    -------
    bool
        True when the file exists and is not empty.
    """
    out = os.path.join(dest, rel)
    return os.path.exists(out) and os.path.getsize(out) > 0


def _wanted(dest, paths):
    """Split a source's manifest paths into present and still wanted.

    Parameters
    ----------
    dest : str
        ``<root>/photonics``.
    paths : list of str
        Manifest paths for one source.

    Returns
    -------
    tuple
        ``(how many are already there, {reduced name: manifest path})``.
    """
    done = 0
    want = {}
    for rel in paths:                               # loop-ok: fixed
        if _present(dest, rel):
            done += 1
        else:
            want[_norm(os.path.basename(rel))] = rel
    return done, want


def _report(name, counts):
    """Log one source's result and turn it into an exit status.

    Parameters
    ----------
    name : str
        Source name.
    counts : tuple of int
        ``(present, missing)``.

    Returns
    -------
    int
        Non-zero if the source lost files since the manifest was written.
    """
    done, miss = counts
    log(f"  {name:<34} {done:>5} present, {miss} missing")
    return 1 if miss else 0


def _fetch_sources(dest, sources):
    """Fetch every source by the kind of thing its URL points at.

    Parameters
    ----------
    dest : str
        ``<root>/photonics``.
    sources : dict
        From :func:`photonics_sources`.

    Returns
    -------
    int
        Non-zero if any source could not be fetched in full.
    """
    work = os.path.join(dest, ".sources")
    os.makedirs(work, exist_ok=True)
    bad = 0
    for name, (field, _lic, paths) in sorted(sources.items()):
        url = _source_url(field)
        if url.startswith(ZENODO_RECORD):
            bad |= _report(name, _from_zenodo(work, dest, url, paths))
        elif _is_layout_url(url):
            bad |= _report(name, _from_url(dest, url, paths))
        else:
            bad |= _from_git(work, dest, name, url, paths)
    return bad


def _from_git(work, dest, name, url, paths):
    """Shallow-clone one repository and copy the manifest's files out.

    Parameters
    ----------
    work : str
        ``<root>/photonics/.sources``, where the clones are kept.
    dest : str
        ``<root>/photonics``.
    name : str
        Source name.
    url : str
        Repository URL.
    paths : list of str
        Manifest paths, each ``<source>/<file>``.

    Returns
    -------
    int
        Non-zero if the clone failed or the source lost files.
    """
    into = os.path.join(work, name)
    if not os.path.isdir(into) and not _clone(url, into):
        log(f"  {name}: clone FAILED -- skipped")
        return 1
    return _report(name, _copy_out(into, dest, paths))


def _clone(url, into):
    """Shallow-clone once, and once more after a pause.

    Parameters
    ----------
    url : str
        Repository URL.
    into : str
        Where to put the clone.

    Returns
    -------
    bool
        True when the clone is there.

    Notes
    -----
    GitHub rate-limits bursts of unauthenticated clones from one
    address, and it does so instantly rather than slowly, so a single
    failure says nothing about whether the repository is reachable. A
    half-written clone is removed before the retry.
    """
    for attempt in (0, 1):                          # loop-ok: fixed
        if subprocess.call(["git", "clone", "--depth", "1", "--quiet",
                            url, into]) == 0:
            return True
        shutil.rmtree(into, ignore_errors=True)
        if attempt == 0:
            time.sleep(20)
    return False


def _copy_out(into, dest, paths):
    """Copy one clone's manifest files into the corpus tree.

    Parameters
    ----------
    into : str
        The clone.
    dest : str
        ``<root>/photonics``.
    paths : list of str
        Manifest paths, each ``<source>/<file>``.

    Returns
    -------
    tuple of int
        ``(present, missing)``.

    Notes
    -----
    ONE WALK PER SOURCE, not one per file: a source contributes up to
    1,367 files and the clone was being walked again for every one of
    them.
    """
    done, want = _wanted(dest, paths)
    for src, member in _walk(into):                 # loop-ok: fixed
        if not want:
            break
        key = _match(member, want)
        if key is None or _is_lfs_pointer(src):
            continue
        out = os.path.join(dest, want.pop(key))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy2(src, out)
        done += 1
    return done, len(want)


def _walk(root):
    """Every file under a clone, with its path inside the clone.

    Parameters
    ----------
    root : str
        The clone.

    Yields
    ------
    tuple of str
        ``(path, path relative to the clone with / separators)``.

    Notes
    -----
    ``.git`` is skipped: it holds no layout, and on a shallow clone it
    is most of what there is to walk.
    """
    for base, dirs, files in os.walk(root):         # loop-ok: fixed
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for name in sorted(files):                  # loop-ok: fixed
            full = os.path.join(base, name)
            yield full, os.path.relpath(full, root).replace(os.sep, "/")


def _is_lfs_pointer(path):
    """Whether a file is a Git LFS pointer rather than the layout.

    Parameters
    ----------
    path : str
        The file in the clone.

    Returns
    -------
    bool
        True when it is a pointer.

    Notes
    -----
    A clone made without git-lfs installed leaves a 130-byte text stub
    in place of every tracked file, and git reports success. Copying one
    into the corpus would put something that is not a layout where a
    layout is expected and nothing downstream would say so, so it counts
    as missing instead.
    """
    with open(path, "rb") as fh:
        return fh.read(len(LFS_POINTER)) == LFS_POINTER


def _download(url, out):
    """Stream one URL to a path, atomically.

    Parameters
    ----------
    url : str
        What to fetch.
    out : str
        Where it goes; written under a temporary name and renamed only
        once the transfer finished, so an interrupted run never leaves a
        truncated layout behind to be skipped as present.
    """
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".part"
    with urllib.request.urlopen(url, timeout=300) as src:
        with open(tmp, "wb") as fh:
            shutil.copyfileobj(src, fh, 1 << 20)
    os.replace(tmp, out)


def _from_url(dest, url, paths):
    """One source that IS a file: fetch it to the path the manifest names.

    Parameters
    ----------
    dest : str
        ``<root>/photonics``.
    url : str
        The file's URL.
    paths : list of str
        Manifest paths for this source.

    Returns
    -------
    tuple of int
        ``(present, missing)``.
    """
    done, want = _wanted(dest, paths)
    if not want:
        return done, 0
    key = _match(os.path.basename(urllib.parse.urlparse(url).path), want)
    if key is None:
        return done, len(want)
    rel = want[key]
    try:
        _download(url, os.path.join(dest, rel))
    except (urllib.error.URLError, OSError) as exc:
        log(f"    {rel}: {exc}")
        return done, len(want)
    want.pop(key)
    return done + 1, len(want)


def _from_zenodo(work, dest, url, paths):
    """One Zenodo record: its own files first, then inside its archives.

    Parameters
    ----------
    work : str
        ``<root>/photonics/.sources``, where an archive is staged.
    dest : str
        ``<root>/photonics``.
    url : str
        The record URL, ``https://zenodo.org/records/<id>``.
    paths : list of str
        Manifest paths for this source.

    Returns
    -------
    tuple of int
        ``(present, missing)``.

    Notes
    -----
    A record publishes either the layouts themselves or one archive
    holding them, and the manifest records the same flat name either
    way, so both routes are tried in that order and only the files still
    wanted reach the second.
    """
    record = url.rstrip("/").rsplit("/", 1)[-1]
    try:
        with urllib.request.urlopen(ZENODO_API + record, timeout=120) as fh:
            files = json.load(fh).get("files") or []
    except (urllib.error.URLError, OSError, ValueError) as exc:
        log(f"    record {record}: {exc}")
        return 0, len(paths)
    done, want = _wanted(dest, paths)
    archives = []
    for entry in files:                             # loop-ok: fixed
        name = entry.get("key") or ""
        href = (entry.get("links") or {}).get("self")
        if not href:
            continue
        key = _match(name, want)
        if key is not None:
            _download(href, os.path.join(dest, want.pop(key)))
            done += 1
        elif name.lower().endswith(".zip"):
            archives.append((name, href, entry.get("size") or 0))
    for key, href, size in archives:                # loop-ok: fixed
        if not want:
            break
        done += _from_zip(work, dest, record, key, href, size, want)
    return done, len(want)


def _from_zip(work, dest, record, key, href, size, want):
    """Take the wanted members out of one Zenodo archive, then drop it.

    Parameters
    ----------
    work : str
        ``<root>/photonics/.sources``.
    dest : str
        ``<root>/photonics``.
    record : str
        Zenodo record id, which names the staging directory.
    key, href : str
        Archive file name and download URL.
    size : int
        Its published size, reported before the transfer starts.
    want : dict
        Reduced name to manifest path, for the files still missing;
        every member taken is removed from it.

    Returns
    -------
    int
        How many files were extracted.

    Notes
    -----
    THE WHOLE ARCHIVE IS FETCHED. Some of these records publish two
    gigabytes for the sake of three layouts, and reaching a single
    member any cheaper would mean a ranged reader and an assumption
    about the host that the standard library will not make for us. The
    archive is staged INSIDE the dataset tree, never in the system
    temporary directory -- that is often a memory-backed filesystem, and
    a two-gigabyte write there is a machine with no memory left -- and
    it is removed as soon as its members are out, so what it costs is
    bandwidth and a transient file, never the corpus's own size.
    """
    stage = os.path.join(work, record)
    tmp = os.path.join(stage, key)
    log(f"    {key} ({size / 1e6:.0f} MB) for {len(want)} file(s)")
    got = 0
    try:
        _download(href, tmp)
        with zipfile.ZipFile(tmp) as archive:
            for member in archive.namelist():       # loop-ok: fixed
                key = _match(member, want)
                if key is None:
                    continue
                out = os.path.join(dest, want.pop(key))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with archive.open(member) as src:
                    with open(out + ".part", "wb") as fh:
                        shutil.copyfileobj(src, fh, 1 << 20)
                os.replace(out + ".part", out)
                got += 1
    except (urllib.error.URLError, OSError, zipfile.BadZipFile) as exc:
        log(f"    {key}: {exc}")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return got


def _match(member, want):
    """The reduced name one file satisfies, if any.

    Parameters
    ----------
    member : str
        The file's path inside its source -- inside the clone, or inside
        the archive -- with ``/`` separators.
    want : dict
        Reduced name to manifest path, for the files still missing.

    Returns
    -------
    str or None
        The key in `want` this file is, or None. NOTHING IS REMOVED:
        the caller decides whether it can actually use the file, and a
        Git LFS pointer must leave the name wanted.

    Notes
    -----
    THE MANIFEST RECORDS A FLATTENED PATH, NOT A FILE NAME. A source's
    ``example/gds/12.gds`` was written down as ``example_gds_12.gds``,
    so matching on the base name alone found 3 files out of 4,290. A
    file matches when ANY tail of its path parts, joined with
    underscores the same way, is a name still wanted -- the whole path
    first and the base name last, so the most specific spelling wins.
    Trying tails rather than the whole path is also what lets a source
    that wraps its content in one top directory still match.
    """
    parts = member.split("/")
    for index in range(len(parts)):                 # loop-ok: layers
        key = _norm("_".join(parts[index:]))
        if key in want:
            return key
    return None


def stage_arrays(root, spec, dry):
    """Flat polygon columns, exported from layouts you already have.

    Parameters
    ----------
    root : str
        Dataset root.
    spec : list of str
        ``name=<layout>:<layer>/<datatype>`` entries.
    dry : bool
        Report instead of running.

    Returns
    -------
    int
        Exit status.

    Notes
    -----
    THIS STAGE IS EXPLICIT ON PURPOSE. The arrays are a flat projection
    of some layer of some design, and WHICH ones produced the reference
    set was never recorded -- so this asks rather than guessing. The
    kernel benchmarks name five: `m1`, `m2` and `no1` are first
    operands, `m4` and `no2` are second, and the `no` pair is
    non-orthogonal, which is what exercises the sloped-edge paths.

    A benchmark whose arrays are absent SKIPS, naming the path it looked
    under, so a partial set is a usable state.
    """
    if not spec:
        log("arrays: nothing requested -- pass --array name=<layout>:<l>/<d>")
        log("        the bench names m1, m2, m4, no1, no2")
        return 0
    dest = os.path.join(root, "arrays")
    if not dry:
        os.makedirs(dest, exist_ok=True)
    bad = 0
    for entry in spec:                              # loop-ok: args
        bad |= _one_array(dest, entry, dry)
    return bad


def _one_array(dest, entry, dry):
    """Export one named layer to ``<name>_{x,y,sizes}.npy``.

    Parameters
    ----------
    dest : str
        ``<root>/arrays``.
    entry : str
        ``name=<layout>:<layer>/<datatype>``.
    dry : bool
        Report instead of running.

    Returns
    -------
    int
        Non-zero on a malformed entry.
    """
    try:
        name, rest = entry.split("=", 1)
        layout_path, lay = rest.rsplit(":", 1)
        num, _, dt = lay.partition("/")
    except ValueError:
        log(f"arrays: cannot read {entry!r} -- want "
            f"name=<layout>:<layer>/<datatype>")
        return 1
    log(f"arrays: {name} <- {layout_path} {num}/{dt or 0}")
    if dry:
        return 0
    return _export(dest, name, layout_path, int(num), int(dt or 0))


def _export(dest, name, layout_path, num, dt):
    """Flatten one layer and write its three columns.

    Parameters
    ----------
    dest : str
        ``<root>/arrays``.
    name : str
        Array name.
    layout_path : str
        The layout.
    num, dt : int
        The layer.

    Returns
    -------
    int
        Zero on success.
    """
    import numpy as np

    import davinci

    layout = davinci.Layout(layout_path)
    layer = layout.read_layer(num, dt)
    flat = layer.flatten()
    np.save(os.path.join(dest, f"{name}_x.npy"), np.asarray(flat.x))
    np.save(os.path.join(dest, f"{name}_y.npy"), np.asarray(flat.y))
    np.save(os.path.join(dest, f"{name}_sizes.npy"),
            np.asarray(flat.sizes).astype(np.int64))
    log(f"        {flat.size:,} polygons")
    del flat, layer
    layout._forget(num, dt, "polygon")
    return 0


def main():
    """Parse the arguments and run the requested stages."""
    ap = argparse.ArgumentParser(
        description="Fetch the benchmark corpus and build its tree.")
    ap.add_argument("root", help="dataset root to create and populate")
    ap.add_argument("--corpus", default="all",
                    help=f"comma-separated: {', '.join(CORPORA)}, or all")
    ap.add_argument("--jobs", type=int, default=2,
                    help="concurrent derivation workers (gf180mcu)")
    ap.add_argument("--drops", default=",".join(IHP_DROPS),
                    help="which IHP tapeout drops to fetch")
    ap.add_argument("--array", action="append", default=[], metavar="SPEC",
                    help="name=<layout>:<layer>/<datatype>, repeatable")
    ap.add_argument("--dry-run", action="store_true",
                    help="say what would be fetched, fetch nothing")
    args = ap.parse_args()

    want = CORPORA if args.corpus == "all" else tuple(
        c.strip() for c in args.corpus.split(","))
    unknown = [c for c in want if c not in CORPORA]
    if unknown:
        raise SystemExit(f"unknown corpus: {', '.join(unknown)}")

    root = os.path.abspath(args.root)
    log(f"root: {root}")
    bad = 0
    if "gf180mcu" in want:
        bad |= stage_gf180mcu(root, args.jobs, args.dry_run)
    if "ihp130" in want:
        bad |= stage_ihp130(root, [d.strip() for d in args.drops.split(",")],
                            args.dry_run)
    if "photonics" in want:
        bad |= stage_photonics(root, args.dry_run)
    if "arrays" in want:
        bad |= stage_arrays(root, args.array, args.dry_run)

    log("done" if not bad else "done, with failures above")
    return bad


if __name__ == "__main__":
    sys.exit(main())
