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
"""Route 3, CUDA with unified memory: what the build decides and what the run time offers.

Nothing here opens a driver or compiles: the CUDA driver's answers are
stood in for (``python/_cudabuild.py``, ``unified_verdict``), so each test
pins one decision on any machine -- built where a card has managed memory
with concurrent access and reads pageable host memory (HMM) and the driver
exports the placement entry points; "not built: <reason>" otherwise. The
run time's half (``src/kernel/port/runtime/cuda_lane.cpp``) is read as
text: it applies the same rule, binds the unified-memory entry points
OPTIONALLY (an older driver still opens route 2), and loads route 3's
programs from the fatbins route 2 loads, by their source alone. Each
route's answers on a real card are ``testing/gpu/test_routes.py``.
"""
import importlib.util
import json
import os
import re
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(os.path.dirname(HERE))
PYTHON = os.path.join(ENGINE, "python")
RUNTIME = os.path.join(ENGINE, "src", "kernel", "port", "runtime", "cuda_lane.cpp")

#: The build's and the run time's decisions read with the driver stood in for: no device in any run.
pytestmark = pytest.mark.host


def _load():
    """Import python/_cudabuild.py by path (it is not part of the package).

    Returns
    -------
    module
    """
    spec = importlib.util.spec_from_file_location("_cudabuild_under_test", os.path.join(PYTHON, "_cudabuild.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cudabuild = _load()
SOURCE = open(RUNTIME, encoding="utf-8").read()

#: A plan that compiled route 2's two programs for sm_90.
PLAN = cudabuild.Plan("/usr/local/cuda/bin/nvcc", "release 13.5", ("-gencode", "arch=compute_90,code=sm_90"),
                      "sm_90 (the cards the driver lists)", (("nets", 1, ""), ("space", 2, "")), "")

#: Every entry point the probe names.
EXPORTS = ["cuMemAllocManaged", "cuMemAdvise_v2", "cuMemAdvise", "cuMemPrefetchAsync_v2", "cuMemPrefetchAsync",
           "cuCtxSynchronize"]


def _card(name="NVIDIA Test GPU", arch="90", managed=1, concurrent=1, pageable=1):
    """One card as the probe child describes it.

    Returns
    -------
    dict
    """
    return {"name": name, "arch": arch, "managed": managed, "concurrent": concurrent, "pageable": pageable}


def _facts(cards=None, exports=None, loaded=True, hmm_disabled=False, error=""):
    """The probe's answer for a machine.

    Returns
    -------
    dict
    """
    return {"error": error, "driver": "13.5", "entry_points": EXPORTS if exports is None else exports,
            "cards": [_card()] if cards is None else cards,
            "module": {"loaded": loaded, "hmm_disabled": hmm_disabled}}


def _function(name):
    """The body of one function of the run time's source, from its signature to its closing brace.

    Returns
    -------
    str
    """
    start = re.search(r"\n[A-Za-z][^\n;/]*\b" + name + r"\([^;]*?\)\s*\{", SOURCE, re.S)
    assert start, name
    end = SOURCE.index("\n}\n", start.end())
    return SOURCE[start.start():end]


def test_a_card_that_reads_host_memory_builds_route_3():
    """A card with every fact: managed, concurrent, pageable; the driver exports the hints."""
    built, line = cudabuild.unified_verdict(PLAN, _facts())
    assert built
    assert line.startswith(cudabuild.UNIFIED_PREFIX + " built: NVIDIA Test GPU (sm_90)")
    assert "the same programs as route 2" in line


@pytest.mark.parametrize("card, why", [
    (_card("NVIDIA GeForce RTX 5070 Laptop GPU", "120", pageable=0), "no pageable memory access (HMM)"),
    (_card(concurrent=0), "no concurrent managed access"),
    (_card(managed=0, concurrent=0, pageable=0), "no managed memory, no concurrent managed access, no pageable"),
])
def test_a_card_without_unified_memory_does_not(card, why):
    """A card that lacks one of the three facts: not built, and which fact it lacks."""
    built, line = cudabuild.unified_verdict(PLAN, _facts([card]))
    assert not built
    assert line.startswith(cudabuild.UNIFIED_PREFIX + " not built: no card has managed memory")
    assert why in line


@pytest.mark.parametrize("module, why", [
    ({"loaded": False}, "the nvidia_uvm kernel module is not loaded"),
    ({"loaded": True, "hmm_disabled": True}, "nvidia_uvm runs with HMM off (uvm_disable_hmm)"),
])
def test_the_kernel_module_explains_a_card_without_hmm(module, why):
    """No pageable access, and the module is absent or runs with HMM off: the record says so."""
    built, line = cudabuild.unified_verdict(PLAN, _facts([_card(pageable=0)], **module))
    assert not built and why in line


@pytest.mark.parametrize("plan_change, facts, override, why", [
    ({"programs": (), "reason": "no CUDA toolkit compiler (nvcc) found"}, _facts(), "",
     "route 2's programs are not built (no CUDA toolkit compiler (nvcc) found)"),
    ({}, _facts(error="no CUDA driver (libcuda.so.1)"), "", "no CUDA driver (libcuda.so.1); DAVINCI_CUDA_UVM=1"),
    ({}, _facts(cards=[]), "", "the CUDA driver lists no card"),
    ({}, _facts(), "0", "DAVINCI_CUDA_UVM=0"),
    ({"arch_args": ("-gencode", "arch=compute_120,code=sm_120"), "arch_text": "sm_120"}, _facts(), "",
     "the programs are not compiled for the cards that read pageable host memory (compiled: sm_120)"),
    ({}, _facts(exports=["cuMemAllocManaged", "cuMemPrefetchAsync"]), "", "exports no cuMemAdvise"),
    ({}, _facts(exports=["cuMemAllocManaged", "cuMemAdvise_v2"]), "", "exports no cuMemPrefetchAsync"),
])
def test_route_3_not_built_says_why(plan_change, facts, override, why):
    """Every refusal is "not built: <reason>" on the record's route 3 line."""
    built, line = cudabuild.unified_verdict(PLAN._replace(**plan_change), facts, override)
    assert not built
    assert line.startswith(cudabuild.UNIFIED_PREFIX + " not built: ")
    assert why in line, line


def test_the_override_and_the_older_entry_points_build_it():
    """DAVINCI_CUDA_UVM=1 builds it unasked; a driver with only the ordinal forms still has the hints."""
    assert cudabuild.unified_verdict(PLAN, {"error": "no CUDA driver (libcuda.so.1)"}, "1")[0]
    assert cudabuild.unified_verdict(PLAN, _facts(exports=["cuMemAdvise", "cuMemPrefetchAsync"]))[0]
    native = PLAN._replace(arch_args=("-arch=native",), arch_text="native (nvcc finds the cards)")
    assert cudabuild.unified_verdict(native, _facts())[0]


def test_the_record_keeps_its_first_line_and_adds_route_3(tmp_path):
    """Line 1 stays route 2's decision (what gpu_checks and test_routes read); line 2 is route 3's."""
    _built, line = cudabuild.unified_verdict(PLAN, _facts())
    cudabuild.record(str(tmp_path), "built for sm_90 by nvcc", line)
    lines = (tmp_path / cudabuild.RECORD).read_text(encoding="utf-8").splitlines()
    assert lines == ["built for sm_90 by nvcc", line]
    cudabuild.record(str(tmp_path), "not built: no CUDA toolkit compiler (nvcc) found")
    assert (tmp_path / cudabuild.RECORD).read_text(encoding="utf-8") == \
        "not built: no CUDA toolkit compiler (nvcc) found\n"


def test_the_probe_runs_in_a_child_and_reads_the_module(monkeypatch):
    """The driver is asked by a child interpreter (this process never initialises CUDA)."""
    answer = {"error": "", "driver": "13.5", "entry_points": EXPORTS, "cards": [_card()]}
    seen = []

    def run(argv, **_options):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout="noise\n" + json.dumps(answer) + "\n", stderr="")
    monkeypatch.setattr(cudabuild.subprocess, "run", run)
    facts = cudabuild.unified_facts()
    assert seen and seen[0][1:3] == ["-I", "-c"] and seen[0][3] == cudabuild.UNIFIED_PROBE
    assert facts["cards"] == [_card()] and set(facts["module"]) == {"loaded", "hmm_disabled"}
    compile(cudabuild.UNIFIED_PROBE, "UNIFIED_PROBE", "exec")
    for attribute in ("attribute(83)", "attribute(88)", "attribute(89)"):  # loop-ok: three facts
        assert attribute in cudabuild.UNIFIED_PROBE


def test_the_probe_failing_is_a_reason_not_an_error(monkeypatch):
    """A probe child that prints nothing leaves route 3 unbuilt with a reason."""
    monkeypatch.setattr(cudabuild.subprocess, "run",
                        lambda argv, **_: subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom"))
    built, line = cudabuild.unified_verdict(PLAN, cudabuild.unified_facts())
    assert not built and "the CUDA driver probe printed nothing" in line


def test_build_and_run_time_agree_on_the_record_line():
    """The run time offers route 3 where the record's line says built, as the build writes it."""
    assert f'kUnifiedLine = "{cudabuild.UNIFIED_PREFIX}"' in SOURCE
    assert f'kUnifiedBuilt = "{cudabuild.UNIFIED_PREFIX} built"' in SOURCE
    assert 'kernels_folder() + "/cuda-routes.txt"' in _function("unified_build_refusal")


def test_route_3_loads_the_programs_route_2_compiled():
    """One fatbin per program, named by its source: no route enters the lookup."""
    assert "std::vector<unsigned char> shipped_program(const std::string& source, std::string& why)" in SOURCE
    assert "shipped_program(program->source, program->log)" in _function("build_program")
    assert "route" not in _function("shipped_program")
    assert sorted(name for name, _hash, _text in PLAN.programs) == ["nets", "space"]


def test_an_older_driver_still_opens_route_2():
    """The unified-memory entry points are bound apart from the required ones, the _v2 forms first."""
    required = _function("bind_driver")
    for name in ("cuMemAdvise", "cuMemPrefetchAsync", "cuCtxSynchronize"):  # loop-ok: three names
        assert name not in required, name
    optional = _function("bind_unified")
    assert optional.index('"cuMemAdvise_v2"') < optional.index('"cuMemAdvise"')
    assert optional.index('"cuMemPrefetchAsync_v2"') < optional.index('"cuMemPrefetchAsync"')
    assert "bind_unified(r.library, d);" in _function("open_driver")


def test_the_run_time_offers_route_3_by_the_build_rule():
    """The card's three facts, the build's line and the entry points decide; refusals name the fact."""
    opening = _function("open_driver")
    for attribute in ("kAttrManagedMemory", "kAttrConcurrentManagedAccess", "kAttrPageableMemoryAccess"):  # loop-ok
        assert attribute in opening
    assert "if (refusal.empty()) card.forms.push_back(form);" in opening
    assert "card.unified = !card.forms.empty();" in opening
    rule = _function("unified_refusal")
    for why in ("no managed memory", "concurrent managed access 0", "pageable memory access 0",  # loop-ok
                "exports no cuMemAdvise / cuMemPrefetchAsync", "exports no cuCtxSynchronize"):
        assert why in rule


def test_each_form_is_a_device_measured_apart():
    """Unset, route 3 offers its four placed forms, each a device the lane measures; the variable names one."""
    forms = _function("offered_forms")
    assert "return std::vector<Form>{Form::Advised, Form::Staged, Form::Mapped, Form::System};" in forms
    for name in ("managed", "staged", "mapped", "system"):  # loop-ok: four names
        assert f'name == "{name}"' in forms
    opening = _function("open_driver")
    assert "for (const Form form : offered_forms())" in opening
    assert "for (const Form form : card.forms) r.devices.push_back({kUnifiedRoute, &card, form});" in opening
    # the form is in the device's identity and name, so each is calibrated and cached on its own
    assert '"; unified memory: " + form_name(d->form)' in _function("build_options")
    assert "return std::vector<Form>{Form::Managed};" in forms
    assert "return d.route == kUnifiedRoute && direct_form(d.form);" in _function("direct_transfers")
    assert "return form == Form::Advised || form == Form::Mapped || form == Form::System;" in _function("direct_form")


def test_mapped_and_system_are_offered_unnamed_only_on_ats_hardware():
    """Unnamed, mapped and system run only where the card reads host memory through the host's page tables."""
    assert "constexpr int kAttrPageableMemoryAccessUsesHostPageTables = 100;" in SOURCE
    assert "return form == Form::Mapped || form == Form::System;" in _function("ats_only_form")
    assert 'return !name.empty() && name != "auto";' in _function("form_named")
    opening = _function("open_driver")
    assert "const bool ats = attribute(cu::kAttrPageableMemoryAccessUsesHostPageTables) != 0;" in opening
    assert "if (refusal.empty() && ats_only_form(form) && !ats && !form_named())" in opening
    # the refusal lands before the form is kept, so a refused form is never a device
    assert opening.index("ats_only_form(form)") < opening.index("if (refusal.empty()) card.forms.push_back(form);")


def test_the_placed_forms_move_only_what_left_the_card():
    """Advised: a map takes its range home, the card gets back that range; mapped: an input stays home."""
    sending = _function("to_card")
    assert "b.kind != Kind::Managed || b.staging || b.host_side" in sending
    assert "begin = b.populated ? b.away_begin : 0;" in sending
    mapping = _function("enqueue_map_buffer")
    assert "cu::kAdviseSetPreferredLocation, cu::kDeviceCpu" in mapping
    assert "cu::kAdviseSetAccessedBy, queue->context->device->card->ordinal" in mapping
    assert "prefetch(address + offset, bytes, cu::kDeviceCpu, queue->stream)" in mapping
    # read-mostly advice is not used: the host rewrites inputs, and a write to a duplicated page faults
    assert "ReadMostly" not in SOURCE


def test_route_2_never_takes_the_unified_paths():
    """Placement, prefetch and in-place transfers act on route 3's devices only."""
    assert "queue->context->device->route != kUnifiedRoute" in _function("to_card")
    assert "queue->context->device->route == kUnifiedRoute" in _function("enqueue_map_buffer")
    assert "queue->context->device->route == kUnifiedRoute" in _function("enqueue_unmap")
    creating = _function("create_buffer")
    assert creating.index("c->device->route == kUnifiedRoute") < creating.index("d.MemAlloc(&p, bytes)")


def test_the_routes_check_measures_route_3_in_each_named_form(tmp_path, monkeypatch):
    """``routes --uvm-forms a,b``: route 2 against route 3 once per form, each form named, each cache fresh."""
    import gpu_checks  # pylint: disable=import-error  # testing/, on the path in a test run

    runs = []

    def run_capped(command, log_path, *_caps, env=None, **_options):
        runs.append((os.path.basename(log_path), env.get("DAVINCI_GPU_ROUTE"), env.get("DAVINCI_CUDA_UVM_FORM"),
                     env["DAVINCI_OPENCL_CACHE"]))
        with open(log_path, "w", encoding="utf-8") as handle:
            handle.write("space: route 2 4.7 ms\nnets: route 2 4.4 ms\ncuda-uvm: not offered: x\n")
        return {"rc": 0, "cap": "CLEAN"}
    monkeypatch.setattr(gpu_checks, "run_capped", run_capped)
    monkeypatch.delenv("DAVINCI_CUDA_UVM_FORM", raising=False)
    args = gpu_checks.parse_arguments(["routes", "--uvm-forms", "managed,advised"])
    result = gpu_checks.run_routes(args, str(tmp_path))
    assert result["verdict"] == "PASS"
    assert [r[:3] for r in runs] == [("routes.log", None, None), ("routes-uvm-managed.log", "cuda,cuda-uvm", "managed"),
                                     ("routes-uvm-advised.log", "cuda,cuda-uvm", "advised")]
    assert len({r[3] for r in runs}) == 3
