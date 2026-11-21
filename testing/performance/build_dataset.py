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
"""build_dataset.py -- download + build the GF180MCU benchmark dataset.

Recreates the full dataset layout used by the performance bench in a target
directory of your choice:

    <root>/
      gf180mcu/
        mpw0/            40 GF MPW-0 caravel designs, .oas + .gds.gz  (downloaded)
        mpw18h1/          4 GF MPW-18H1 caravel designs, .gds.gz      (downloaded)
        mpw0_flat/       mpw0 flattened to a single top cell           (derived)
        mpw0_fill/       mpw0 + DRC-legal dummy fill on all 5 metals   (derived)
        mpw0_flat_fill/  mpw0_fill flattened                           (derived)
        data_index.json  per-file download/verification record
      ihp130/
        hier/            the hierarchical IHP SG13G2 designs           (provided)
        flat_versions/   every design under hier/, flattened to
                         single-cell OASIS, tree mirrored              (derived)
      photonics/
        <source dirs>/   the photonics corpus                          (provided)
        flat_versions/   every corpus layout flattened to single-cell
                         OASIS, tree mirrored                          (derived)

Sources: the foss-eda-tools GF180MCU shuttle repositories (slot/ID/SHA-1 table
embedded below, taken from the shuttle manifests; URLs are built from the SLOT
column because the mpw-18h1 manifest LINK column carries a uniform slot-001
bug). mpw18h1 is .gds.gz-only -- the shuttle never published .oas for it.

Derived flavors reproduce the reference corpus exactly:
  mpw0_flat      = flatten(mpw0)          (all levels, pruned children)
  mpw0_fill      = gen_mixed_fill(mpw0)   (gf180 DM rules: 1um boxes at 2um
                   pitch on metal1..5 -> the /4 dummy datatypes, 2um keep-out
                   to circuit metal, 6um to fuse/marker layers, none inside
                   ndmy; fill lives in FILL_L<n>D4 cells directly under top)
  mpw0_flat_fill = flatten(mpw0_fill)

Requirements: the `klayout` binary on PATH (flatten stages; the pip
`klayout` module works as a fallback runner for _flatten_worker.py);
python3 with the pip `klayout` module for the fill stages;
gen_mixed_fill.py and _flatten_worker.py next to this script; network
access (download stage only).

The flatten stages run ONE DESIGN PER SUBPROCESS under a hard address-
space cap (--flatten-mem-gb) and a timeout (--flatten-timeout): a design
that would run the machine out of memory is killed and recorded as a
failure, and the batch carries on. Nothing is timed or profiled here --
that is the read evaluation's job (klayout_read_evaluation/).

The IHP and photonics stages are not in the default stage list because
their source trees are provided, not downloaded, and may be absent:

    python3 build_dataset.py <root> --stages ihp_flat
    python3 build_dataset.py <root> --stages photonics_flat

Usage:
    python3 build_dataset.py <root> [--jobs N] [--stages LIST]

Resumable: existing valid outputs are skipped, partial files are written to a
temp name and renamed only on success, so a killed run never leaves a truncated
design. --jobs bounds the number of concurrent flatten/fill workers (each holds
a full design in memory -- a few GB per worker on the large designs; the
default of 2 is safe on a 32 GB machine).
"""
import argparse
import base64
import gzip
import hashlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://foss-eda-tools.googlesource.com/third_party/shuttle/gf180mcu"
HERE = os.path.dirname(os.path.abspath(__file__))
GEN_FILL = os.path.join(HERE, "gen_mixed_fill.py")

# gf180 dummy-fill recipe (DM rules), identical to the reference corpus:
# 1um boxes, 1um fill-to-fill gap (pitch 2um), per-metal 2um keep-out to
# circuit shapes, 6um to fuse/marker layers, hard exclude inside ndmy.
FILL_ARGS = [
    "--size-um", "1.0", "--gap-um", "1.0",
    "--fill", "34", "0", "4", "2.0", "--fill", "36", "0", "4", "2.0",
    "--fill", "42", "0", "4", "2.0", "--fill", "46", "0", "4", "2.0",
    "--fill", "81", "0", "4", "2.0",
    "--avoid", "75", "0", "6", "--avoid", "220", "0", "6",
    "--avoid", "96", "1", "6", "--avoid", "152", "5", "6",
    "--avoid", "122", "5", "6", "--avoid", "173", "5", "6",
    "--avoid", "111", "5", "0",
]

# (slot, design id, manifest SHA-1). The SHA-1 covers the format the shuttle
# manifest's LINK column referenced: .oas for mpw0, .gds.gz for mpw18h1.
MPW0 = [
    ("001", "18006079", "d1fcfeab4d3d7e570c127cff68e0e571fa7c8f72"),
    ("002", "18000abd", "1daba046c467e91d7b742ceaa6da87f35f04f556"),
    ("003", "18001f37", "3bceb04d6545644997b3a2d28ca3a7027be7d7ae"),
    ("004", "1800f4d8", "230902d7922ffb9652cff21bb454d102c77c684b"),
    ("005", "18000aff", "f694c8df7c68b0ffbb2f046cf090520525c441dc"),
    ("006", "1800eb3d", "f4080291bae237fb175a0f150f0ac16451703337"),
    ("007", "1800a3a3", "3062c00e3d7664a374d8a74be03be55017a913a9"),
    ("008", "180056c6", "0fe9b0d5badc486d1c703bcc78fc20610e2f5452"),
    ("009", "18006f7b", "fe40495e7fb7632ef3ad424e32878fdb7288ae03"),
    ("010", "180014fb", "c74db2db557fffad2304e3e4f79dbbb5c4024933"),
    ("011", "1800b676", "8c27f6a0d40775cd9f735ca8e9940b7868928247"),
    ("012", "18004515", "4a00fdaed885a32e1eb1fb78cd65439b7354ef16"),
    ("013", "1800e91d", "be29ba59f12674037a6e0421af35bb3a951c6a37"),
    ("014", "1800c979", "5129f1b372d30bfb389c7d86f4a3475e953394de"),
    ("015", "1800679d", "193d0a34825ced08108d3c3cce0401c2f7cad074"),
    ("016", "1800bbe0", "6c69fb867e229218a6d4fb40fd39fe1240a85087"),
    ("017", "18004f9e", "86fdb1e0ed3b232866e2b06d4cfa0e17fd7dbe73"),
    ("018", "18009c7c", "741caaa5066f64de092bb24db65f49993c80a649"),
    ("019", "18007f0c", "6c9b2470d5646199025c1b65ce62dd98329f10d5"),
    ("020", "18006106", "c5cc7b3184c080ea5011dbd843ca62309daf530d"),
    ("021", "1800ead1", "2b9e3c765db9c530173dfb04f96eb7dcfde08f95"),
    ("022", "180066ad", "102eb7f2bd9d98cf6411b173806e960870ce7122"),
    ("023", "18005ff2", "444ec6924b41fd907f5d67ffcf46a5603bf6aadb"),
    ("024", "1800c301", "b83e536cf6cc4bac09cb47b05ea3e819bdd56b81"),
    ("025", "180058d2", "5b5f73fc04925156487653b98d3f0f59ac08adcd"),
    ("026", "1800b22e", "f6dcd68197ac3565969740be24114a433b13d1f4"),
    ("027", "1800105a", "fcb12fabd8aa1b0b43a3ae125b273486899fc414"),
    ("028", "1800472a", "91f49c7f4bf79a81485a28b96c5df0d9661a7eb1"),
    ("029", "18001e9a", "418f99a88fde3a04768da875d88ea8b1b69c7c21"),
    ("030", "180045d6", "a1ee4bb1bf70b5497f50ef8e64b92242f74a0a18"),
    ("031", "1800f0dd", "c972f2ee6ae2c02f47563cded7c4ee53cff10e8f"),
    ("032", "1800ff8e", "0bb57828e377765d7304b399d7d0bfb249104dd5"),
    ("033", "1800a006", "e54361281754a5262d43bcd6ee071561815eaedb"),
    ("034", "18008d82", "93f694b64897f9499fca5c898258f3b0b813ca6b"),
    ("035", "1800f330", "f3c2bd52dbcf11c933a5582b81cd2a2644e5403f"),
    ("036", "18005f3a", "453a63aeb2362945c0ca673639834a1b39c3ee99"),
    ("037", "18006e0d", "913a185b944818c7af479d9f888ba142bf336c68"),
    ("038", "18009ddb", "4a188124f2660d9bbf2da1014c916c4387ba1fe7"),
    ("039", "18008455", "efadcd32681fa4e1b1072a4671206480cb811dde"),
    ("040", "18008bb5", "95109a0401ff3aaea465f45e5a55522c9835765e"),
]
MPW18H1 = [
    ("001", "18100001", "7d6a27aad1f4c726346389ebf36dfe004c9e1d54"),
    ("002", "18100002", "c79c7c6dd24820c0dc815e186129c742a42720ed"),
    ("003", "18100003", "9a8b8563605d21e3df139e5a6ad07f036653d301"),
    ("004", "18100004", "80c0617c1bdda4b56bc4a37b9c7262025b21e993"),
]
# For these 6 mpw0 designs the manifest SHA-1 does not match the .oas the
# server actually serves (a known discrepancy in the shuttle manifest -- the
# served file is the only one available and parses fine). Reported as a
# warning, not a failure.
KNOWN_SHA1_MISMATCH = {
    "18000abd", "18001e9a", "180056c6", "18006106", "18007f0c", "1800ead1",
}
# shuttle -> (repo subpath, design table, formats to fetch, format the SHA-1 covers)
SHUTTLES = {
    "mpw0":    ("mpw-000",  MPW0,    [("oas", "oas"), ("gds", "gds.gz")], "oas"),
    "mpw18h1": ("mpw-18h1", MPW18H1, [("gds", "gds.gz")],                 "gds.gz"),
}
STAGES = ["download", "flat", "fill", "flat_fill"]
# Provided-source flatten stages; not in the default list because their
# source trees (ihp130/hier, photonics/) are provided, not downloaded.
TREE_STAGES = ["ihp_flat", "photonics_flat"]
WORKER = os.path.join(HERE, "_flatten_worker.py")
# What counts as a layout file when a tree is walked, case-insensitive.
LAYOUT_EXTS = (".gds", ".oas", ".gds.gz", ".oas.gz")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def valid_gz(path):
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except OSError:
        return False


def fetch(url, out, ext, tries=3):
    """Download one base64-encoded file from googlesource and decode it."""
    tmp = out + ".part"
    err = None
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=600) as r:
                raw = r.read()
            with open(tmp, "wb") as f:
                f.write(base64.b64decode(raw))
            if os.path.getsize(tmp) == 0:
                err = "decoded empty"
            elif ext.endswith("gz") and not valid_gz(tmp):
                err = "bad gzip"
            else:
                os.replace(tmp, out)
                return os.path.getsize(out), None
        except (urllib.error.URLError, OSError, ValueError) as e:
            err = str(e)[:120]
        if os.path.exists(tmp):
            os.remove(tmp)
        if attempt < tries:
            time.sleep(5 * attempt)
    return None, err


def stage_download(gf_root):
    index_path = os.path.join(gf_root, "data_index.json")
    index = json.load(open(index_path)) if os.path.exists(index_path) else {}
    fails = 0
    for shuttle, (spath, table, formats, sha_ext) in SHUTTLES.items():
        outdir = os.path.join(gf_root, shuttle)
        os.makedirs(outdir, exist_ok=True)
        log(f"=== download {shuttle}: {len(table)} designs ===")
        for slot, pid, ref_sha in table:
            key = f"{shuttle}/caravel_{pid}"
            rec = index.get(key, {"shuttle": shuttle, "slot": slot, "id": pid, "files": {}})
            for folder, ext in formats:
                out = os.path.join(outdir, f"caravel_{pid}.{ext}")
                if os.path.exists(out) and os.path.getsize(out) > 0 and \
                        (not ext.endswith("gz") or valid_gz(out)):
                    action = "skip"
                else:
                    url = (f"{BASE}/{spath}/slot-{slot}/+/refs/heads/main"
                           f"/tapeout/outputs/{folder}/caravel_{pid}.{ext}?format=TEXT")
                    size, err = fetch(url, out, ext)
                    if size is None:
                        rec["files"][ext] = {"path": out, "status": "fail", "error": err}
                        index[key] = rec
                        fails += 1
                        log(f"  FAIL  {key}.{ext}: {err}")
                        continue
                    action = "ok"
                entry = {"path": out, "bytes": os.path.getsize(out), "status": "ok"}
                if ext == sha_ext:
                    actual = sha1(out)
                    entry["sha1"] = actual
                    entry["sha1_verified"] = actual == ref_sha
                    if not entry["sha1_verified"]:
                        entry["expected_sha1"] = ref_sha
                        if pid in KNOWN_SHA1_MISMATCH:
                            entry["note"] = "known upstream manifest mismatch"
                        else:
                            entry["status"] = "integrity-fail"
                            fails += 1
                rec["files"][ext] = entry
                index[key] = rec
                if entry["status"] != "ok":
                    log(f"  INTEGRITY-FAIL {key}.{ext}")
                elif "note" in entry:
                    log(f"  {action:4s}  {key}.{ext} ({entry['bytes']/1e6:.1f} MB, "
                        f"sha1 differs from manifest -- known upstream mismatch)")
                else:
                    log(f"  {action:4s}  {key}.{ext} ({entry['bytes']/1e6:.1f} MB"
                        f"{', sha1 ok' if entry.get('sha1_verified') else ''})")
            json.dump(index, open(index_path, "w"), indent=1)
    return fails


def _worker_cmd(inp, out):
    """The flatten-worker invocation, and the environment it needs.

    Prefers the `klayout` binary (present wherever the read evaluation
    runs); falls back to running _flatten_worker.py under this python,
    which then needs the pip `klayout` module. Same worker file, same
    flatten, either way.
    """
    env = dict(os.environ, DV_FLATTEN_WORKER="1",
               DV_FLATTEN_SRC=inp, DV_FLATTEN_OUT=out)
    kl = shutil.which("klayout")
    if kl:
        return [kl, "-b", "-r", WORKER], env
    return [sys.executable, WORKER, inp, out], env


def _capped_run(cmd, env, mem_gb, timeout_s):
    """Run one worker under an address-space cap and a timeout.

    The cap is what keeps a huge design from taking the machine down:
    the worker dies with a nonzero exit instead, the batch records the
    failure and carries on. Returns (returncode, output tail).
    """
    def cap():
        lim = int(mem_gb * (1 << 30))
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        os.setsid()

    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         preexec_fn=cap)
    try:
        tail = (p.communicate(timeout=timeout_s)[0] or "").strip()[-300:]
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.communicate()
        return 1, f"killed: timeout after {timeout_s}s"
    return p.returncode, tail


def run_derived(kind, src_dir, dst_dir, jobs, mem_gb=20.0, timeout_s=3600):
    """Run flatten or fill over every .oas in src_dir with bounded workers."""
    os.makedirs(dst_dir, exist_ok=True)
    for stale in os.listdir(dst_dir):
        if stale.startswith(".tmp_"):
            os.remove(os.path.join(dst_dir, stale))
    names = sorted(n for n in os.listdir(src_dir)
                   if n.endswith(".oas") and not n.startswith("."))
    todo = [n for n in names if not os.path.exists(os.path.join(dst_dir, n))]
    log(f"=== {kind}: {len(todo)} to build, {len(names) - len(todo)} already present ===")

    def one(name):
        inp = os.path.join(src_dir, name)
        out = os.path.join(dst_dir, name)
        # keep the .oas extension on the temp name: the writers infer the
        # output format from it
        tmp = os.path.join(dst_dir, ".tmp_" + name)
        t0 = time.time()
        if kind == "fill":
            cmd = [sys.executable, GEN_FILL, "--in", inp, "--out", tmp] + FILL_ARGS
            r = subprocess.run(cmd, capture_output=True, text=True)
            rc = r.returncode
            tail = (r.stderr.strip() or r.stdout.strip())[-300:]
        else:
            cmd, env = _worker_cmd(inp, tmp)
            rc, tail = _capped_run(cmd, env, mem_gb, timeout_s)
        if rc != 0:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise RuntimeError(f"{name}: {tail}")
        os.replace(tmp, out)
        return name, time.time() - t0, os.path.getsize(out) / 1e6

    fails = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(one, n): n for n in todo}
        for fut in as_completed(futures):
            try:
                name, dt, mb = fut.result()
                log(f"  done  {name} ({dt:.0f}s, {mb:.0f} MB)")
            except RuntimeError as e:
                fails += 1
                log(f"  FAIL  {e}")
    return fails


def _layout_ext(name):
    """The layout extension a file name carries, or None.

    Case-insensitive, and gzip-aware: `X.GDS`, `x.gds.gz` and `x.oas`
    all match. The MATCHED extension is returned so the caller can
    strip exactly it.
    """
    low = name.lower()
    for ext in LAYOUT_EXTS:              # loop-ok: fixed
        if low.endswith(ext):
            return name[len(name) - len(ext):]
    return None


def _sweep_tmp(dst_root):
    """Remove stale .tmp_ partials a killed run left under a tree."""
    if not os.path.isdir(dst_root):
        return
    for cur, _, files in os.walk(dst_root):
        for stale in files:
            if stale.startswith(".tmp_"):
                os.remove(os.path.join(cur, stale))


def _plan_tree(src_root, dst_root):
    """Map every layout under src_root to its flat OASIS output path.

    The tree is mirrored: hier/curated/TO_x/a.gds becomes
    flat_versions/curated/TO_x/a.oas. The final layout extension is
    replaced by .oas; when two sources would land on one output name
    (a.gds beside a.oas), the later one keeps its FULL name plus .oas,
    so nothing is silently overwritten. Directories named
    flat_versions are skipped, which is what lets dst live inside src.
    """
    plan = {}
    for cur, dirs, files in os.walk(src_root):
        dirs[:] = sorted(d for d in dirs
                         if d != "flat_versions" and not d.startswith("."))
        for name in sorted(files):       # loop-ok: layers
            ext = _layout_ext(name)
            if ext is None or name.startswith("."):
                continue
            rel = os.path.relpath(os.path.join(cur, name), src_root)
            out = rel[:-len(ext)] + ".oas"
            if out in plan:
                out = rel + ".oas"
            plan[out] = os.path.join(cur, name)
    return {os.path.join(dst_root, k): v for k, v in plan.items()}


def run_flatten_tree(kind, src_root, dst_root, jobs, mem_gb, timeout_s):
    """Flatten every layout under a tree into mirrored single-cell OASIS.

    Same worker, caps and resume rules as the mpw0 flatten: existing
    outputs are skipped, partials are written to a temp name and renamed
    only on success, and each design runs in its own capped subprocess.
    """
    if not os.path.isdir(src_root):
        log(f"=== {kind}: SOURCE TREE MISSING: {src_root} ===")
        return 1
    _sweep_tmp(dst_root)
    plan = _plan_tree(src_root, dst_root)
    todo = {o: s for o, s in plan.items() if not os.path.exists(o)}
    log(f"=== {kind}: {len(todo)} to build, "
        f"{len(plan) - len(todo)} already present ===")

    def one(item):
        out, inp = item
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = os.path.join(os.path.dirname(out),
                           ".tmp_" + os.path.basename(out))
        t0 = time.time()
        cmd, env = _worker_cmd(inp, tmp)
        rc, tail = _capped_run(cmd, env, mem_gb, timeout_s)
        if rc != 0:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise RuntimeError(f"{os.path.relpath(out, dst_root)}: {tail}")
        os.replace(tmp, out)
        return (os.path.relpath(out, dst_root), time.time() - t0,
                os.path.getsize(out) / 1e6)

    fails = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(one, it): it for it in sorted(todo.items())}
        for fut in as_completed(futures):
            try:
                name, dt, mb = fut.result()
                log(f"  done  {name} ({dt:.0f}s, {mb:.0f} MB)")
            except RuntimeError as e:
                fails += 1
                log(f"  FAIL  {e}")
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", nargs="?", help="dataset root directory to create/populate")
    ap.add_argument("--jobs", type=int, default=2,
                    help="concurrent flatten/fill workers (each holds one design "
                         "in memory, a few GB on the big ones; default 2)")
    ap.add_argument("--stages", default=",".join(STAGES),
                    help=f"comma list from: {','.join(STAGES + TREE_STAGES)} "
                         f"(default: {','.join(STAGES)}, in order)")
    ap.add_argument("--flatten-mem-gb", type=float, default=20.0,
                    help="address-space cap per flatten worker, GiB; a design "
                         "over it is killed and recorded, never the machine")
    ap.add_argument("--flatten-timeout", type=int, default=3600,
                    help="seconds per flatten worker before it is killed")
    args = ap.parse_args()

    if not args.root:
        ap.error("root directory is required")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(STAGES + TREE_STAGES)
    if unknown:
        ap.error(f"unknown stage(s): {', '.join(sorted(unknown))}")
    if "fill" in stages and not os.path.exists(GEN_FILL):
        ap.error(f"gen_mixed_fill.py not found next to this script ({GEN_FILL})")
    if {"flat", "flat_fill", *TREE_STAGES} & set(stages) \
            and not os.path.exists(WORKER):
        ap.error(f"_flatten_worker.py not found next to this script ({WORKER})")

    root = os.path.abspath(args.root)
    gf = os.path.join(root, "gf180mcu")
    os.makedirs(gf, exist_ok=True)
    os.makedirs(os.path.join(root, "ihp130"), exist_ok=True)

    t0 = time.time()
    fails = 0
    if "download" in stages:
        fails += stage_download(gf)
    if "flat" in stages:
        fails += run_derived("flatten", os.path.join(gf, "mpw0"),
                             os.path.join(gf, "mpw0_flat"), args.jobs,
                             args.flatten_mem_gb, args.flatten_timeout)
    if "fill" in stages:
        fails += run_derived("fill", os.path.join(gf, "mpw0"),
                             os.path.join(gf, "mpw0_fill"), args.jobs)
    if "flat_fill" in stages:
        fails += run_derived("flatten", os.path.join(gf, "mpw0_fill"),
                             os.path.join(gf, "mpw0_flat_fill"), args.jobs,
                             args.flatten_mem_gb, args.flatten_timeout)
    if "ihp_flat" in stages:
        fails += run_flatten_tree(
            "ihp_flat", os.path.join(root, "ihp130", "hier"),
            os.path.join(root, "ihp130", "flat_versions"),
            args.jobs, args.flatten_mem_gb, args.flatten_timeout)
    if "photonics_flat" in stages:
        fails += run_flatten_tree(
            "photonics_flat", os.path.join(root, "photonics"),
            os.path.join(root, "photonics", "flat_versions"),
            args.jobs, args.flatten_mem_gb, args.flatten_timeout)
    log(f"=== DONE in {(time.time() - t0)/60:.1f} min, {fails} failure(s) ===")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
