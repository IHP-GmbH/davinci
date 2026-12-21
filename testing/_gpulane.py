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
"""Which OpenCL GPU a device test run uses, and setting the lane up on it.

ONE PLACE FOR THE CHOICE, shared by ``testing/conftest.py`` (a
``--device=gpu`` run sets the lane up before any test) and
``testing/gpu_checks.py`` (which asks first whether the machine has an
OpenCL GPU at all, to tell a SKIP from a FAIL).

THE CHOICE. ``DAVINCI_OPENCL_DEVICE`` when it is set (the engine's own
selector: indices, a PCI address or part of a device's name), else the
first GPU the machine probe lists with an OpenCL view -- a discrete GPU
before an integrated one. A single named device is taken without the
speed test a production run makes (``_kernel.lane_configure``: "a single
named device bypasses the speed gate"), so the run's every call the lane
can take goes to that GPU, and the run tests the lane's answers, not the
choice of whether to use it. A CPU OpenCL device is never taken.

THE ROUTE. One card is reached by several compute routes (OpenCL, CUDA,
CUDA with unified memory), so a card's address alone names several
devices. A device test run therefore names its route as well:
``DAVINCI_GPU_ROUTE`` when it is set (``cuda`` runs the whole suite on the
CUDA route), else ``opencl``, the route the suite was written for.
"""

import os

#: The machine probe's kinds that are GPUs, in the order they are preferred.
GPU_KINDS = ("dgpu", "gpu", "igpu")


def opencl_gpus():
    """The machine's GPUs that OpenCL reaches, preferred first.

    Returns
    -------
    list of dict
        ``{"key", "name", "kind"}`` per GPU: ``key`` is the probe's
        physical key (``pci:0000:02:00.0``), which the lane's selector
        takes as it is. Discrete GPUs first, then integrated ones, each in
        the probe's order.

    Notes
    -----
    The probe (``davinci.machine.probe``) enumerates the installed device
    APIs without building anything or opening a context; about a second.
    """
    from davinci import machine

    profile = machine.probe(accelerators=True, calibrate=False)
    found = [{"key": str(d.get("key", "")), "name": str(d.get("name", "")),
              "kind": str(d.get("kind", ""))}
             for d in profile.devices
             if str(d.get("kind", "")) in GPU_KINDS
             and any(str(view).startswith("opencl:") for view in d.get("views", ()))]
    return sorted(found, key=lambda gpu: GPU_KINDS.index(gpu["kind"]))


def selector():
    """The lane selector a device test run uses.

    Returns
    -------
    tuple
        ``(selector, None)``, or ``(None, reason)`` when
        ``DAVINCI_OPENCL_DEVICE`` is unset and the machine has no OpenCL
        GPU.
    """
    given = os.environ.get("DAVINCI_OPENCL_DEVICE", "").strip()
    if given:
        return given, None
    gpus = opencl_gpus()
    if not gpus:
        return None, "the machine probe found no GPU with an OpenCL view"
    return gpus[0]["key"], None


def set_up():
    """Set the OpenCL lane of this process up on the run's GPU.

    Returns
    -------
    tuple
        ``(device, None)`` -- the lane's description of the GPU both
        operations (distance checks and net joins) run on -- or
        ``(None, reason)``: no OpenCL GPU, a selector naming no device or
        more than one, or a lane that will not build on it.

    Notes
    -----
    Once per process: the lane keeps its first configuration, and later
    calls (the route's own, the tests') return that verdict. The kernels
    are built for the device, or loaded from the binary an earlier process
    cached (``DAVINCI_OPENCL_CACHE``); the first build is a few seconds.
    The route is named for the process and its children (``opencl`` unless
    ``DAVINCI_GPU_ROUTE`` names one), so the card's address names one device.
    """
    from davinci import _kernel
    from davinci._runcontext import resolve_threads

    chosen, reason = selector()
    if chosen is None:
        return None, reason
    os.environ.setdefault("DAVINCI_GPU_ROUTE", "opencl")
    ready, reason = _kernel.lane_configure(False, selector=chosen, threads=resolve_threads(),
                                           deferred=False)
    if not ready:
        return None, f"selector {chosen!r}: {reason.strip()}"
    space, nets = _kernel.lane_device("space"), _kernel.lane_device("nets")
    if space == "cpu" or nets == "cpu":
        return None, (f"selector {chosen!r}: the lane is not on the GPU for both operations "
                      f"(space: {space}; nets: {nets}): {_kernel.lane_choice().strip()}")
    return space, None
