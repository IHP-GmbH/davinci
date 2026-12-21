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
"""Build the CUDA routes' kernels for this machine's cards (routes 2 and 3).

THE BUILDER PROBES BEFORE IT BUILDS. The device lane's kernels are OpenCL
C, built at run time by an OpenCL driver for routes 1 and 5. For the CUDA
routes the same source is compiled HERE, by the CUDA toolkit's compiler,
for the exact architecture of the machine's cards, and shipped beside the
extension:

1. the compiler: ``DAVINCI_NVCC``, else ``nvcc`` of ``CUDA_HOME`` /
   ``CUDA_PATH`` / ``/usr/local/cuda``, else the one on ``PATH``;
2. the cards: ``DAVINCI_CUDA_ARCH`` when set (a list such as
   ``sm_90,sm_120``, for a build on a machine without the card), else the
   compute capability of every card the driver lists (``nvidia-smi``),
   else nvcc's own ``-arch=native``;
3. with both, the lane's two programs -- the distance checks' and the net
   joins', each the shared part plus its own, exactly as
   ``src/kernel/checks/lane/driver.cpp`` (``program_source``) assembles
   them -- become ``lane-cuda-<hash>.fatbin`` in the package, ``<hash>``
   the FNV-1a of that OpenCL source, which the run time's CUDA routes
   (``src/kernel/port/runtime/cuda_lane.cpp``) look up to load.

A machine without the compiler or without a card builds WITHOUT the CUDA
routes (OpenCL and the native kernels stay), and says so in the build
log; a compiler that refuses the kernels fails the build, as a C++ error
would. Either way the package carries the decision in ``cuda-routes.txt``
(its first line: built for which cards by which compiler, or why not).

ROUTE 3, CUDA WITH UNIFIED MEMORY (nvidia_uvm), is a decision of its own,
the record's second line (``UNIFIED_PREFIX``): built, or ``not built:
<reason>``. It runs the SAME programs as route 2 -- one fatbin per program,
named by its source, which the run time loads for either route -- so what
it needs from the build is that those programs were compiled for a card
that can run it. A child interpreter asks the CUDA driver (``libcuda``,
through ctypes, so this process never initialises CUDA) for each card's
managed memory, concurrent managed access and PAGEABLE MEMORY ACCESS (HMM:
the card reads the host's own memory), and which unified-memory entry
points the driver exports (``cuMemAdvise``, ``cuMemPrefetchAsync``, their
``_v2`` forms); the kernel module's state (``/sys/module/nvidia_uvm``,
``uvm_disable_hmm``) explains a refusal. ``DAVINCI_CUDA_UVM=1`` builds it
without asking (a build for another machine), ``0`` never builds it. The
run time checks the same facts again on the machine it runs on
(``src/kernel/port/runtime/cuda_lane.cpp``, ``unified_refusal``).

THE TRANSLATION. ``src/kernel/checks/lane/cuda_prelude.cuh`` comes first
(OpenCL C's qualifiers and builtins in CUDA's terms); then the OpenCL
source, its OpenCL-only pragmas dropped and every function definition at
the start of a line marked ``__device__`` (the source's own style: a
definition starts at column 0, everything inside is indented).
Floating-point contraction is off (``--fmad=false``), as the source's
``FP_CONTRACT OFF`` asks, so the device's float64 decisions keep their
error bounds.

A CACHE keyed by the generated source, the compiler's version, the
architectures and the options (``DAVINCI_CUDA_BUILD_CACHE``, else
``$XDG_CACHE_HOME/davinci/cuda-build``, else ``~/.cache/davinci/
cuda-build``) spares the compile of an unchanged program, as ccache does
for the C++ units.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from typing import NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
LANE = os.path.join(ENGINE, "src", "kernel", "checks", "lane")
PRELUDE = os.path.join(LANE, "cuda_prelude.cuh")

#: The raw strings of the lane's sources: (file, delimiter), as the C++ compiler reads them.
RAW_STRINGS = {"shared": ("kernel_source.cpp", "SHARED"),
               "space": ("kernel_source.cpp", "LANE"),
               "nets": ("net_kernel_source.cpp", "NETS")}

#: The package file that records what the build decided about the CUDA routes.
RECORD = "cuda-routes.txt"

#: The start of the record's line about route 3; ``built`` follows where the build built it
#: (the run time's ``kUnifiedLine`` / ``kUnifiedBuilt``, src/kernel/port/runtime/cuda_lane.cpp).
UNIFIED_PREFIX = "route 3 (cuda-uvm, unified memory):"

#: The driver entry points route 3 places its memory with: one of each pair.
UNIFIED_ENTRY_POINTS = (("cuMemAdvise_v2", "cuMemAdvise"), ("cuMemPrefetchAsync_v2", "cuMemPrefetchAsync"))

#: The child that asks the CUDA driver for the cards' unified-memory facts; one JSON object:
#: ``{"error", "driver", "entry_points", "cards": [{"name", "arch", "managed", "concurrent",
#: "pageable"}]}``.
UNIFIED_PROBE = r'''
import ctypes, json
out = {"error": "", "driver": "", "entry_points": [], "cards": []}
try:
    cuda = ctypes.CDLL("libcuda.so.1")
except OSError:
    out["error"] = "no CUDA driver (libcuda.so.1)"
else:
    names = ("cuMemAllocManaged", "cuMemAdvise_v2", "cuMemAdvise", "cuMemPrefetchAsync_v2",
             "cuMemPrefetchAsync", "cuCtxSynchronize")
    out["entry_points"] = [n for n in names if hasattr(cuda, n)]
    value = ctypes.c_int(0)
    started = cuda.cuInit(0)
    if started != 0:
        out["error"] = "no CUDA device" if started == 100 else f"the CUDA driver did not start (cuInit {started})"
    elif cuda.cuDriverGetVersion(ctypes.byref(value)) == 0 and cuda.cuDeviceGetCount(ctypes.byref(value)) == 0:
        count = value.value
        cuda.cuDriverGetVersion(ctypes.byref(value))
        out["driver"] = f"{value.value // 1000}.{value.value % 1000 // 10}"
        for ordinal in range(count):
            device, name = ctypes.c_int(0), ctypes.create_string_buffer(256)
            if cuda.cuDeviceGet(ctypes.byref(device), ordinal) != 0:
                continue
            cuda.cuDeviceGetName(name, 255, device)

            def attribute(which):
                got = ctypes.c_int(0)
                return got.value if cuda.cuDeviceGetAttribute(ctypes.byref(got), which, device) == 0 else 0
            out["cards"].append({"name": name.value.decode(errors="replace"),
                                 "arch": f"{attribute(75)}{attribute(76)}", "managed": attribute(83),
                                 "concurrent": attribute(89), "pageable": attribute(88)})
print(json.dumps(out))
'''

#: The options every program is compiled with (the architectures are added per build).
NVCC_OPTIONS = ("-fatbin", "-O3", "-std=c++17", "--fmad=false", "-DLANE_COUNTER64=1",
                "--allow-unsupported-compiler", "-x", "cu")


class Plan(NamedTuple):
    """The CUDA programs a build compiles, or why it compiles none."""

    nvcc: str
    version: str
    arch_args: tuple
    arch_text: str
    programs: tuple  # (name, hash, CUDA text)
    reason: str


def find_nvcc():
    """The CUDA toolkit's compiler, or "" when the machine has none.

    Returns
    -------
    str
        Its path.
    """
    named = os.environ.get("DAVINCI_NVCC", "").strip()
    if named:
        return named if os.access(named, os.X_OK) else ""
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and os.access(os.path.join(root, "bin", "nvcc"), os.X_OK):
            return os.path.join(root, "bin", "nvcc")
    return shutil.which("nvcc") or ""


def _run(argv):
    """One probe command's output, or "" when it fails or is missing."""
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout if done.returncode == 0 else ""


def architectures():
    """The cards' architectures to compile for, and how they were found.

    Returns
    -------
    tuple
        ``(nvcc arguments, text for the log)``; empty arguments when the
        machine lists no card.
    """
    named = os.environ.get("DAVINCI_CUDA_ARCH", "").strip()
    if named:
        found = sorted({re.sub(r"\D", "", a) for a in named.split(",") if re.sub(r"\D", "", a)}, key=int)
        how = "DAVINCI_CUDA_ARCH"
    else:
        listed = _run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
        found = sorted({line.strip().replace(".", "") for line in listed.splitlines() if line.strip()}, key=int)
        how = "the cards the driver lists"
    if found:
        args = tuple(a for n in found for a in ("-gencode", f"arch=compute_{n},code=sm_{n}"))
        return args, ", ".join(f"sm_{n}" for n in found) + f" ({how})"
    if named:
        return (), ""
    return ("-arch=native",), "native (nvcc finds the cards)"


def program_sources():
    """The lane's two OpenCL programs, as the run time assembles them.

    Returns
    -------
    dict
        ``{"space": text, "nets": text}``.

    Raises
    ------
    RuntimeError
        When a raw string is missing from its file (the sources moved).
    """
    parts = {}
    for name, (file, delimiter) in RAW_STRINGS.items():
        with open(os.path.join(LANE, file), encoding="utf-8") as handle:
            text = handle.read()
        found = re.search(r'R"' + delimiter + r"\((.*?)\)" + delimiter + '"', text, re.S)
        if not found:
            raise RuntimeError(f"the lane's raw string {delimiter} is missing from {file}")
        parts[name] = found.group(1)
    return {"space": parts["shared"] + parts["space"], "nets": parts["shared"] + parts["nets"]}


def fnv1a(text):
    """FNV-1a, 64 bits, over a text's UTF-8 bytes (the run time's own hash).

    Returns
    -------
    int
        The hash.
    """
    value = 1469598103934665603
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def cuda_text(prelude, source):
    """One program as CUDA C++: the prelude, then the source translated.

    Returns
    -------
    str
        The text nvcc compiles.
    """
    lines = []
    for line in source.split("\n"):
        stripped = line.lstrip()
        if stripped.startswith("#pragma OPENCL"):
            lines.append("")  # the compiler's line numbers stay the source's
        elif re.match(r"[A-Za-z_]", line) and not re.match(r"(typedef|__kernel)\b", line):
            lines.append("__device__ " + line)
        else:
            lines.append(line)
    return prelude + "\n#line 1 \"lane_program\"\n" + "\n".join(lines)


def plan():
    """What this build compiles for the CUDA routes.

    Returns
    -------
    Plan
        The programs and the compiler's facts, or ``reason`` when none.
    """
    nvcc = find_nvcc()
    if not nvcc:
        return Plan("", "", (), "", (), "no CUDA toolkit compiler (nvcc) found")
    version = _run([nvcc, "--version"]).strip().splitlines()
    version = version[-1] if version else ""
    arch_args, arch_text = architectures()
    if not arch_args:
        return Plan(nvcc, version, (), "", (), "DAVINCI_CUDA_ARCH names no architecture")
    with open(PRELUDE, encoding="utf-8") as handle:
        prelude = handle.read()
    programs = tuple((name, fnv1a(text), cuda_text(prelude, text))
                     for name, text in sorted(program_sources().items()))
    return Plan(nvcc, version, arch_args, arch_text, programs, "")


def unified_facts():
    """The CUDA driver's unified-memory facts of this machine's cards, and the kernel module's.

    Returns
    -------
    dict
        The probe child's answer (``UNIFIED_PROBE``) plus ``module``: whether
        ``nvidia_uvm`` is loaded and whether its HMM is switched off
        (``uvm_disable_hmm``); ``error`` says why there are no cards.
    """
    try:
        done = subprocess.run([sys.executable, "-I", "-c", UNIFIED_PROBE], capture_output=True, text=True,
                              timeout=120, check=False)
        lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
        facts = json.loads(lines[-1]) if lines else {"error": "the CUDA driver probe printed nothing"}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        facts = {"error": f"the CUDA driver probe did not run ({error})"}
    module = "/sys/module/nvidia_uvm"
    disable = ""
    try:
        with open(os.path.join(module, "parameters", "uvm_disable_hmm"), encoding="ascii") as handle:
            disable = handle.read().strip()
    except OSError:
        pass
    facts["module"] = {"loaded": os.path.isdir(module), "hmm_disabled": disable in ("Y", "1")}
    return facts


def _compiled_archs(the_plan):
    """The architectures the plan compiles for.

    Returns
    -------
    set or None
        ``{"90", "120"}``; None where nvcc picks them (``-arch=native``).
    """
    if "-arch=native" in the_plan.arch_args:
        return None
    return {m.group(1) for a in the_plan.arch_args for m in [re.search(r"code=sm_(\d+)", a)] if m}


def unified_verdict(the_plan, facts, override=""):
    """Whether this build builds route 3 (CUDA with unified memory), and the record's line.

    THE RULE (the run time applies it again: cuda_lane.cpp, ``unified_refusal``):
    route 2's programs are compiled; a card has managed memory, concurrent
    managed access and pageable memory access (HMM), and the programs are
    compiled for its architecture; the driver exports ``cuMemAdvise`` and
    ``cuMemPrefetchAsync`` (either form). ``override`` ``1`` builds it
    unasked, ``0`` never.

    Parameters
    ----------
    the_plan : Plan
        The build's plan for the CUDA routes.
    facts : dict
        ``unified_facts()`` (or a test's stand-in).
    override : str
        ``DAVINCI_CUDA_UVM``.

    Returns
    -------
    tuple
        ``(built, line)``: whether route 3 is built, and the record's line
        (``UNIFIED_PREFIX`` then ``built: ...`` or ``not built: <reason>``).
    """
    def refused(reason):
        return False, f"{UNIFIED_PREFIX} not built: {reason}"
    if not the_plan.programs:
        return refused(f"route 2's programs are not built ({the_plan.reason})")
    if override == "0":
        return refused("DAVINCI_CUDA_UVM=0")
    if override == "1":
        return True, f"{UNIFIED_PREFIX} built: DAVINCI_CUDA_UVM=1 (the cards not asked); the same programs as route 2"
    if facts.get("error"):
        return refused(f"{facts['error']}; DAVINCI_CUDA_UVM=1 builds it for another machine")
    cards = facts.get("cards") or []
    if not cards:
        return refused("the CUDA driver lists no card; DAVINCI_CUDA_UVM=1 builds it for another machine")
    module = facts.get("module") or {}
    fit = [c for c in cards if c.get("managed") and c.get("concurrent") and c.get("pageable")]
    if not fit:
        card = cards[0]
        lacks = [name for key, name in (("managed", "managed memory"), ("concurrent", "concurrent managed access"),
                                        ("pageable", "pageable memory access (HMM)")) if not card.get(key)]
        why = ("the nvidia_uvm kernel module is not loaded" if not module.get("loaded")
               else "nvidia_uvm runs with HMM off (uvm_disable_hmm)" if module.get("hmm_disabled") else "")
        return refused(f"no card has managed memory with concurrent access and reads pageable host memory "
                       f"({card.get('name', '?')}, sm_{card.get('arch', '?')}: no {', no '.join(lacks)}"
                       + (f"; {why}" if why else "") + ")")
    archs = _compiled_archs(the_plan)
    fit = [c for c in fit if archs is None or c.get("arch") in archs]
    if not fit:
        return refused("the programs are not compiled for the cards that read pageable host memory "
                       f"(compiled: {the_plan.arch_text})")
    exported = set(facts.get("entry_points") or [])
    missing = [pair[1] for pair in UNIFIED_ENTRY_POINTS if not exported.intersection(pair)]
    if missing:
        return refused(f"the CUDA driver {facts.get('driver', '')} exports no {' / '.join(missing)}")
    names = ", ".join(sorted({f"{c['name']} (sm_{c['arch']})" for c in fit}))
    return True, (f"{UNIFIED_PREFIX} built: {names} read pageable host memory with managed memory and "
                  f"concurrent access (driver {facts.get('driver', '?')}); the same programs as route 2")


def record(package_dir, decision, unified=""):
    """Write the build's decision about the CUDA routes into the package (``cuda-routes.txt``).

    Parameters
    ----------
    package_dir : str
        The built package's folder.
    decision : str
        One line: what was built, for which cards, by which compiler; or why nothing was.
    unified : str
        The line about route 3 (``unified_verdict``), written second.
    """
    os.makedirs(package_dir, exist_ok=True)
    with open(os.path.join(package_dir, RECORD), "w", encoding="utf-8") as handle:
        handle.write(decision + "\n" + (unified + "\n" if unified else ""))


def cache_folder():
    """Where compiled programs are kept between builds ("" turns the cache off).

    Returns
    -------
    str
        The folder.
    """
    named = os.environ.get("DAVINCI_CUDA_BUILD_CACHE")
    if named is not None:
        return named
    if os.environ.get("XDG_CACHE_HOME"):
        return os.path.join(os.environ["XDG_CACHE_HOME"], "davinci", "cuda-build")
    if os.environ.get("HOME"):
        return os.path.join(os.environ["HOME"], ".cache", "davinci", "cuda-build")
    return ""


def compile_program(the_plan, program, package_dir, scratch_dir):
    """Compile one program into the package (from the cache when it holds it).

    Parameters
    ----------
    the_plan : Plan
        The build's plan.
    program : tuple
        ``(name, hash, CUDA text)``.
    package_dir : str
        The built package's folder (``build_lib/davinci``).
    scratch_dir : str
        A folder for the generated source.

    Returns
    -------
    str
        The fatbin's path in the package.

    Raises
    ------
    RuntimeError
        When nvcc refuses the program (its messages included).
    """
    name, value, text = program
    target = os.path.join(package_dir, f"lane-cuda-{value:016x}.fatbin")
    os.makedirs(package_dir, exist_ok=True)
    key = hashlib.sha256("\n".join((text, the_plan.version, " ".join(the_plan.arch_args),
                                    " ".join(NVCC_OPTIONS))).encode("utf-8")).hexdigest()
    cache = cache_folder()
    cached = os.path.join(cache, key + ".fatbin") if cache and "-arch=native" not in the_plan.arch_args else ""
    if cached and os.path.isfile(cached):
        shutil.copyfile(cached, target)
        return target
    os.makedirs(scratch_dir, exist_ok=True)
    source = os.path.join(scratch_dir, f"lane_{name}.cu")
    with open(source, "w", encoding="utf-8") as handle:
        handle.write(text)
    done = subprocess.run([the_plan.nvcc, *NVCC_OPTIONS, *the_plan.arch_args, "-o", target + ".part", source],
                          capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"nvcc refused the lane's {name} program for the CUDA routes:\n"
                           + (done.stderr or done.stdout)[-6000:])
    os.replace(target + ".part", target)
    if cached:
        try:
            os.makedirs(cache, mode=0o700, exist_ok=True)
            shutil.copyfile(target, cached + ".part")
            os.replace(cached + ".part", cached)
        except OSError:
            pass  # an unwritable cache only means the next build compiles again
    return target
