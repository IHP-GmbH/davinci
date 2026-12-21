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
"""Run settings, set once from Python at the start of a run.

This is the ONLY configuration surface: anything tunable is set here,
explicitly, in code the user can read. SIX DEFAULTS COME FROM THE
ENVIRONMENT when it sets them, because a deck run is a process the runner
starts and the deck does not name them: ``device`` (``DAVINCI_DEVICE``),
``gpu_distance_min_edges`` (``DAVINCI_GPU_DISTANCE_MIN_EDGES``), ``gpu``
(``DAVINCI_GPU``), ``gpu_devices`` (``DAVINCI_GPU_DEVICES``),
``max_gpu_memory_gb`` (``DAVINCI_MAX_GPU_MEMORY_GB``) and
``machine_probe`` (``DAVINCI_MACHINE_PROBE``). An assignment to the setting
still wins (a deck's auto setup assigns ``device`` from the runner's
``--device`` and passes it on to the processes it starts through
``DAVINCI_DEVICE``). Every command runs in the C++ kernels. By default
(``device = "auto"``, ``gpu = "auto"``) a run uses the machine's OpenCL GPU
wherever their device lane is measured faster and the CPU everywhere else,
with the same answers either way; ``gpu = "off"`` (or ``device = "cpu"``)
keeps every command on the host.

    import davinci
    davinci.settings.temp_dir = "/scratch/fast-disk"

    layout = davinci.Layout("chip.gds")
    ...

Why not environment variables: a run's behaviour should be visible in the
script that produced it. An env var set in one shell and not another makes two
runs of the same script disagree with nothing in the script to explain it, and
it cannot be captured alongside the result.

DIAGNOSTICS are not settings and are not here. The engine reports its
phases, sizes and memory to the standard library's logging, on the
``davinci`` logger at DEBUG level, and writes nothing to stdout of its
own:

    import logging
    logging.basicConfig(level=logging.DEBUG)

That is observability, not configuration: no amount of it changes a
result, only what gets reported about one. Note that the engine measures
its own RSS to log it, so leaving DEBUG on costs a little.

DEVELOPMENT SWITCHES are not settings either. A few kernels read an
environment variable of their own, for profiling (phase lines on stderr)
or for measuring one implementation against another; none changes an
answer, and none is a supported interface. The settings guide lists them.
"""
from __future__ import annotations

import os
import tempfile

__all__ = ["Settings", "settings"]


#: What the reader may find that the file should not have contained.
#: The ORDER IS THE C++ ENUM'S -- ``common::Finding`` -- because the
#: policies cross the boundary as ordinals, not names.
FINDINGS = ("zero_width_path", "degenerate_ring", "collinear_ring",
            "malformed_xy")

#: Nothing reported.
IGNORE = "ignore"
#: One warning per layer per kind, with the count. The default.
WARN = "warn"
#: Refuse the read.
ERROR = "error"

#: The three policies, in the order the engine numbers them.
POLICIES = (IGNORE, WARN, ERROR)


#: The device words: our own, never a vendor's or a library's.
DEVICES = ("cpu", "gpu", "auto")


def _device_value(value) -> str:
    """One device word, normalised and checked.

    Parameters
    ----------
    value : object
        ``"cpu"``, ``"gpu"`` or ``"auto"``, any case.

    Returns
    -------
    str
        The word.

    Raises
    ------
    ValueError
        For anything else -- including a vendor's own name for the gpu
        (``"cuda"``), which is not this API's word for it.
    """
    dev = str(value).strip().lower()
    if dev not in DEVICES:
        raise ValueError(
            f'settings.device must be "cpu", "gpu" or "auto", '
            f'got {value!r}')
    return dev


#: The default size from which a one-layer distance check of a GPU run on
#: the C++ route is offered to the C++ kernels' OpenCL device lane: edges
#: of the merged operand (``Settings.gpu_distance_min_edges``). The default
#: offers every nonempty call to the native measured crossover/start-up policy.
#: Explicit settings remain optional user restrictions.
GPU_DISTANCE_MIN_EDGES = 0


def _min_edges_value(given):
    """The device threshold a run's environment asks for.

    Parameters
    ----------
    given : str or None
        ``DAVINCI_GPU_DISTANCE_MIN_EDGES``: a non-negative count, or
        ``none`` for never; unset (None or empty) for the default.

    Returns
    -------
    int or None
        The threshold.

    Raises
    ------
    ValueError
        For anything else.
    """
    if given is None or not given.strip():
        return GPU_DISTANCE_MIN_EDGES
    word = given.strip().lower()
    if word == "none":
        return None
    if not word.isdigit():
        raise ValueError(
            f"DAVINCI_GPU_DISTANCE_MIN_EDGES must be a non-negative count "
            f"or 'none', got {given!r}")
    return int(word)


def _gpu_memory_value(given):
    """The per-device GPU memory ceiling a run's environment asks for.

    Parameters
    ----------
    given : str or None
        ``DAVINCI_MAX_GPU_MEMORY_GB``: a positive number of GiB; unset
        (None or empty) for no ceiling.

    Returns
    -------
    float or None
        The ceiling in GiB, or None.

    Raises
    ------
    ValueError
        For anything but a positive, finite number.
    """
    if given is None or not given.strip():
        return None
    try:
        ceiling = float(given.strip())
    except ValueError:
        ceiling = float("nan")
    if not 0.0 < ceiling < float("inf"):
        raise ValueError(
            f"DAVINCI_MAX_GPU_MEMORY_GB must be a positive number of GiB, "
            f"got {given!r}")
    return ceiling


#: The GPU switch's words (``Settings.gpu``).
GPU_SWITCHES = ("auto", "on", "off")

#: The machine probe's cache modes (``Settings.machine_probe``).
MACHINE_PROBE_MODES = ("cached", "measure", "skip")


class Settings:
    """Process-wide Davinci settings.

    Assign to the attributes directly; changes take effect for work started
    afterwards. Set them before opening a layout.
    """

    __slots__ = ("_temp_dir", "_mode", "_device",
                 "_memory_ceiling_gb", "_flat_ratio_force_flattening",
                 "_findings", "_threads", "_max_threads",
                 "_gpu_distance_min_edges") + (
                     # the machine's resources (see "machine resources" below)
                     "_gpu", "_gpu_devices", "_max_gpu_memory_gb",
                     "_machine_probe")

    def __init__(self) -> None:
        """Start from the defaults.

        Notes
        -----
        Python defaults are literal preferences or None, with device
        and probe preferences read from the environment. Unset threads
        use the compiled CPU and idle-budget decision; an unset memory
        budget leaves planning to the engine.
        """
        self._temp_dir: str | None = None
        self._mode: str = "deep"
        # THE DEVICE, read from the environment because a deck run is a
        # process the runner starts: a deck's auto setup sets
        # `DAVINCI_DEVICE` from the runner's --device for the processes it
        # starts. "auto" by default: the GPU where
        # it is measured faster, the CPU everywhere else.
        self._device: str = _device_value(
            os.environ.get("DAVINCI_DEVICE", "auto"))
        self._gpu_distance_min_edges: int | None = _min_edges_value(
            os.environ.get("DAVINCI_GPU_DISTANCE_MIN_EDGES"))
        self._memory_ceiling_gb: float | None = None
        self._threads: int | None = None
        self._max_threads: int | None = None
        self._flat_ratio_force_flattening: float = 0.9
        # One policy per FINDING, in the C++ enum's order. Warn by
        # default: a finding the user never hears about is one they
        # discover by diffing against another tool, which is the
        # expensive way to learn it.
        self._findings: list[str] = [WARN] * len(FINDINGS)
        # THE MACHINE'S RESOURCES (davinci.machine), read from the
        # environment like the device, so a runner's child
        # process inherits them without a deck edit.
        self._gpu: str = self._gpu_switch(
            os.environ.get("DAVINCI_GPU", "auto"), "DAVINCI_GPU")
        self._gpu_devices: tuple[str, ...] | None = self._device_list(
            os.environ.get("DAVINCI_GPU_DEVICES"))
        self._max_gpu_memory_gb: float | None = _gpu_memory_value(
            os.environ.get("DAVINCI_MAX_GPU_MEMORY_GB"))
        self._machine_probe: str = self._probe_mode(
            os.environ.get("DAVINCI_MACHINE_PROBE", "cached"),
            "DAVINCI_MACHINE_PROBE")

    # ---------------------------------------------------------------- temp

    @property
    def temp_dir(self) -> str | None:
        """Directory for the engine's intermediate spill files.

        ``None`` (the default) means the platform temp directory.

        Returns
        -------
        str or None
            The configured directory, or None for the platform default.

        Notes
        -----
        Worth setting deliberately: on many Linux installs the default
        temp directory is a RAM-backed tmpfs, so spilling there
        consumes the very memory the spill was meant to release. Point
        it at real storage when a run is memory-bound.
        """
        return self._temp_dir

    @temp_dir.setter
    def temp_dir(self, value: str | os.PathLike | None) -> None:
        """Set the spill directory, creating it if needed.

        Parameters
        ----------
        value : str or os.PathLike or None
            The directory, or None for the platform default.

        Raises
        ------
        ValueError
            If the path is empty, cannot be created, or is not
            writable.

        Notes
        -----
        Checked HERE rather than at first spill. A run that discovers
        its spill directory is unwritable has already done the work
        that made it need one.
        """
        if value is None:
            self._temp_dir = None
            self._push()
            return
        path = os.fspath(value)
        if not path:
            raise ValueError(
                "settings.temp_dir must be a non-empty path or None")
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as exc:
            raise ValueError(
                f"settings.temp_dir cannot be created: {path} ({exc.strerror})"
            ) from exc
        if not os.access(path, os.W_OK):
            raise ValueError(f"settings.temp_dir is not writable: {path}")
        self._temp_dir = path
        self._push()

    def resolve_temp_dir(self) -> str:
        """The directory intermediates are actually written to.

        Returns
        -------
        str
            The configured directory, or the platform default.
        """
        return self._temp_dir or tempfile.gettempdir()

    # ---------------------------------------------------------------- mode

    @property
    def mode(self) -> str:
        """The run's hierarchy semantics. ``"deep"`` is the only value.

        Returns
        -------
        str
            Always ``"deep"``: the merge runs bottom-up over the
            hierarchy and results are held per variant.

        Notes
        -----
        The setting survives with one legal value on purpose. It
        documents the decision and leaves a place for flat to return,
        and a property that refuses with a clear message is a better
        answer to a deck asking for flat than an ``AttributeError``.

        Do not confuse the flat MODE with the flat ROUTE. The engine
        still runs a top-down leg INTERNALLY when a layer is a mesh or a
        field of tiny rectangles -- that is a routing decision inside
        the deep merge, chosen per layer by the routing indicators, and
        it is not affected by this setting.
        """
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        """Refuse anything but ``"deep"``.

        Parameters
        ----------
        value : str
            The requested mode.

        Raises
        ------
        NotImplementedError
            If ``"flat"`` is requested.
        ValueError
            For any other value.

        Notes
        -----
        The refusal happens HERE rather than at the first merge. The
        setter is where the mistake is; a long read is minutes of
        reading later, and a script that sets the mode, opens a layout
        and only then discovers the mode does not exist has been given
        the answer in the wrong place.
        """
        mode = str(value).strip().lower()
        if mode == "flat":
            raise NotImplementedError(
                'settings.mode = "flat" is not supported: deep is the '
                'only mode. The engine still uses a top-down leg '
                'INTERNALLY when a layer is a mesh or a field of tiny '
                'rectangles, but that is a routing decision inside the '
                'deep merge, not a mode.')
        if mode != "deep":
            raise ValueError(
                f'settings.mode must be "deep", got {value!r}')
        self._mode = mode

    @property
    def device(self) -> str:
        """Compute device for the command layer.

        Returns
        -------
        str
            ``"auto"`` (the default), ``"cpu"`` or ``"gpu"``.

        Notes
        -----
        KLayout's knob is threads; davinci adds the device axis. Read
        when a command runs, so changing it between commands takes
        effect on the next one.

        The word is ``"gpu"``, never a vendor's name for the device: this
        is the API a deck writes against. The default is ``"auto"``, or
        ``DAVINCI_DEVICE`` when that is set.

        EVERY COMMAND ANSWERS IN THE C++ KERNELS ON EVERY DEVICE, alike,
        with the same answers. A run that may use the device (``"auto"``
        or ``"gpu"``, with :attr:`gpu` not ``"off"``) offers the work the
        kernels' OpenCL lane takes -- the one-layer distance checks from
        :attr:`gpu_distance_min_edges` edges up, and the net extraction's
        joins -- and the lane answers a call on the device only where the
        machine's measurements predict a saving; the rest runs on the host
        as on a CPU run. ``"auto"`` does that silently: on a machine
        without a usable OpenCL GPU it is a CPU run. ``"gpu"`` asks for
        the device: every eligible call goes to it, whatever the
        measurements predict (the lane's report keeps the measured device
        and CPU seconds); without one the run still computes on the host,
        and says so once in the log. ``"cpu"`` keeps every command on the
        host and never opens a device library.
        """
        return self._device

    @device.setter
    def device(self, value: str) -> None:
        """Set the compute device.

        Parameters
        ----------
        value : str
            ``"cpu"``, ``"gpu"`` or ``"auto"``.

        Raises
        ------
        ValueError
            For anything else -- including a vendor's own name for
            the gpu (``"cuda"``), which is not this API's word for it.
        """
        dev = _device_value(value)
        self._device = dev

    @property
    def gpu_distance_min_edges(self) -> int | None:
        """From what size a distance check may compute on the device.

        Returns
        -------
        int or None
            Edges of the merged operands, both layers counted; None
            keeps every distance check on the host.

        Notes
        -----
        Read on a run that may use the device (``device`` ``"auto"`` or
        ``"gpu"``, ``gpu`` not ``"off"``): a one-layer ``space`` or ``isolated`` whose
        merged operand holds at least this many edges is offered to the native
        measured crossover and run start-up policy. The default is zero: no
        fixed size cutoff. ``DAVINCI_GPU_DISTANCE_MIN_EDGES`` supplies an
        optional user restriction; ``none`` disables the lane.
        """
        return self._gpu_distance_min_edges

    @gpu_distance_min_edges.setter
    def gpu_distance_min_edges(self, value: int | None) -> None:
        """Set the device threshold of the distance checks.

        Parameters
        ----------
        value : int or None
            A non-negative edge count -- any integer type, a numpy one
            included -- or None for never.

        Raises
        ------
        ValueError
            For a negative count, a bool, or a value that is not an
            integer.
        """
        import numbers

        if value is None:
            self._gpu_distance_min_edges = None
            return
        if (isinstance(value, bool) or not isinstance(value, numbers.Integral)
                or value < 0):
            raise ValueError(
                f"settings.gpu_distance_min_edges must be a non-negative "
                f"int or None, got {value!r}")
        self._gpu_distance_min_edges = int(value)

    # -------------------------------------------------------- memory bound

    @property
    def memory_ceiling_gb(self) -> float | None:
        """Deprecated alias of :attr:`max_memory_gb` for one release.

        Returns
        -------
        float or None
            The run's memory ceiling, or None.

        Notes
        -----
        Kept without emitting a warning so existing decks remain quiet.
        New code should use ``settings.max_memory_gb``.
        """
        return self._memory_ceiling_gb

    @memory_ceiling_gb.setter
    def memory_ceiling_gb(self, value: float | None) -> None:
        """Set :attr:`max_memory_gb` through its deprecated spelling.

        Parameters
        ----------
        value : float or None
            Gigabytes, or None to go back to asking the kernel.

        Raises
        ------
        ValueError
            For a non-positive ceiling.

        Notes
        -----
        A HOST-SIDE float, and one of the sanctioned ones: it is a
        configuration scalar the user types, never a value any
        computation flows through.
        """
        self.max_memory_gb = value

    def memory_headroom(self) -> int | None:
        """Bytes still available under the ceiling.

        Returns
        -------
        int or None
            Remaining bytes, or None when no ceiling is set.

        Notes
        -----
        Measured against the run's CURRENT footprint, so a caller
        asking twice during a run gets two different answers, both of
        them correct.
        """
        if self.max_memory_gb is None:
            return None
        from davinci import _kernel

        reader = self._rss_bytes
        return _kernel._resource_headroom(self, None if reader is _DEFAULT_RSS else reader)

    # -------------------------------------------------------- work sizing

    # Thread preferences and ceilings are positive counts. Validation
    # lives here so a zero cannot silently make a worker pool stall.

    @staticmethod
    def _positive_int(name: str, value: object) -> int:
        """Coerce a setting to a positive int, or refuse.

        Parameters
        ----------
        name : str
            Setting name, for the message.
        value : object
            The value to coerce.

        Returns
        -------
        int
            The value.

        Raises
        ------
        ValueError
            If it is not positive.

        Notes
        -----
        Every slab setting shares this, because a zero or negative slab
        does not fail loudly -- it produces an empty batch loop and a
        silently empty result.
        """
        count = int(value)  # type: ignore[call-overload]
        if count <= 0:
            raise ValueError(f"settings.{name} must be a positive int, "
                             f"got {value!r}")
        return count

    # ------------------------------------------------------------- threads

    @property
    def threads(self) -> int | None:
        """How many threads the C++ kernels' shared pool may use.

        Returns
        -------
        int or None
            An explicit count, or ``None`` (the default) meaning the
            engine chooses -- see :func:`davinci.host.resolve_threads`.

        Notes
        -----
        C++ chooses one default for API commands and deck runs. Usable
        CPUs are the process affinity count limited by the cgroup v2 CPU
        quota rounded up. The service reserve is two CPUs, four from 48;
        the idle fraction is measured once over 0.2 seconds and scaled to
        usable CPUs. With ``u = min(max(1, usable - reserve), idle)``, the
        automatic team is ``max(1, u - u // 3)``. The budget is recalculated
        when usable CPUs change.

        A host application's original OpenMP team differing from usable
        CPUs is adopted and never raised. This explicit setting wins over
        that default; ``max_threads`` caps either answer.
        """
        return self._threads

    @threads.setter
    def threads(self, value: int | None) -> None:
        """Set the thread count, or restore the engine's own choice.

        Parameters
        ----------
        value : int or None
            A positive count, or ``None`` to let the engine choose.
        """
        self._threads = (None if value is None
                         else self._positive_int("threads", value))

    @property
    def flat_ratio_force_flattening(self) -> float:
        """Flatness above which a layer is flattened rather than run deep.

        Returns
        -------
        float
            The threshold; default 0.9.

        Notes
        -----
        A layer's :attr:`davinci.Layer.flatness_ratio` is its stored
        rows over the rows its flat projection would hold -- 1.0 for a
        design with no reuse, 0.001 for a cell of a thousand shapes
        placed a thousand times. STRICTLY ABOVE this threshold the
        layer flattens and the flat kernel runs on the flattened rows;
        at or below it the DEEP form runs on the stored rows. A command
        that has no deep form refuses there, by name, naming the ratio
        it refused on.

        THE THRESHOLD PICKS THE CHEAPER FORM, it does not grant
        permission: a deep form is correct at every ratio, and above
        the threshold the flat projection is within about 1.11x of the
        stored rows, so the tested flat kernels are simply the fastest
        way to the same answer.

        WHY A RATIO AND NOT A YES-OR-NO. The gate it replaces asked
        ``design_is_flat`` and refused a design that was 99% flat
        exactly as hard as one that was 0.1% flat. The ratio is also
        what BOUNDS the flatten it authorises: at 0.9 the flat form is
        at most about 1.11x the stored rows, so the cost of the
        flattening this permits is known before it starts.

        The band is ``[0.0, 1.0)``. A ratio cannot exceed 1.0 -- the
        stored rows are never more than the projection -- so a
        threshold of 1.0 would refuse every layer including a fully
        flat one, and is not a setting anyone means. 0.0 flattens
        anything with a row in it.
        """
        return self._flat_ratio_force_flattening

    @flat_ratio_force_flattening.setter
    def flat_ratio_force_flattening(self, value: float) -> None:
        """Set the flatten-or-refuse threshold.

        Parameters
        ----------
        value : float
            Flatness ratio in ``[0.0, 1.0)``.

        Raises
        ------
        ValueError
            If the value is not a real number in that band.
        """
        try:
            ratio = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"settings.flat_ratio_force_flattening must be a number in "
                f"[0.0, 1.0), got {value!r}") from None
        if not 0.0 <= ratio < 1.0:
            raise ValueError(
                f"settings.flat_ratio_force_flattening must be in "
                f"[0.0, 1.0) -- a flatness ratio never exceeds 1.0, so a "
                f"threshold of 1.0 or more refuses every layer, including a "
                f"fully flat one. Got {ratio!r}")
        self._flat_ratio_force_flattening = ratio

    # ---------------------------------------------------------- findings

    @staticmethod
    def _policy(name: str, value: object) -> str:
        """Coerce a finding policy, or refuse.

        Parameters
        ----------
        name : str
            The setting's name, for the message.
        value : object
            What the caller assigned.

        Returns
        -------
        str
            One of ``POLICIES``.

        Raises
        ------
        ValueError
            For anything else. The message LISTS the three, because a
            typo here would otherwise silence a finding the user
            believed they had turned into an error.
        """
        text = str(value).strip().lower()
        if text not in POLICIES:
            raise ValueError(
                f"settings.{name} must be one of "
                f"{', '.join(repr(p) for p in POLICIES)}, got {value!r}")
        return text

    @property
    def on_zero_width_path(self) -> str:
        """What to do when the reader finds one. Default ``"warn"``.

        Returns
        -------
        str
            ``"ignore"``, ``"warn"`` or ``"error"``.

        Notes
        -----
        A PATH of zero or negative width. There is nothing to stroke, so
        both readers drop it. Closing its centreline into a ring
        instead once gave a 101-point, 225 um path 24 slivers of
        area on a photonics subject where KLayout reports none.

        THE POLICY DOES NOT CHANGE THE GEOMETRY. What each reader
        already keeps or drops it goes on keeping or dropping; this
        decides only whether you hear about it. ``"error"`` stops the
        read by raising, and does so on the first layer that finds one.
        """
        return self._findings[0]

    @on_zero_width_path.setter
    def on_zero_width_path(self, value: str) -> None:
        """Set the policy for this finding.

        Parameters
        ----------
        value : str
            ``"ignore"``, ``"warn"`` or ``"error"``.
        """
        self._findings[0] = self._policy("on_zero_width_path", value)
        self._push()

    @property
    def on_degenerate_ring(self) -> str:
        """What to do when the reader finds one. Default ``"warn"``.

        Returns
        -------
        str
            ``"ignore"``, ``"warn"`` or ``"error"``.

        Notes
        -----
        A ring left with fewer than three points once coincident vertices
        were stripped. Not a polygon; both readers drop it.

        THE POLICY DOES NOT CHANGE THE GEOMETRY. What each reader
        already keeps or drops it goes on keeping or dropping; this
        decides only whether you hear about it. ``"error"`` stops the
        read by raising, and does so on the first layer that finds one.
        """
        return self._findings[1]

    @on_degenerate_ring.setter
    def on_degenerate_ring(self, value: str) -> None:
        """Set the policy for this finding.

        Parameters
        ----------
        value : str
            ``"ignore"``, ``"warn"`` or ``"error"``.
        """
        self._findings[1] = self._policy("on_degenerate_ring", value)
        self._push()

    @property
    def on_collinear_ring(self) -> str:
        """What to do when the reader finds one. Default ``"warn"``.

        Returns
        -------
        str
            ``"ignore"``, ``"warn"`` or ``"error"``.

        Notes
        -----
        Three or more distinct points on one line: exact integer area of
        zero. Enough points to be a polygon and no area to be one, so
        both readers drop it.

        The GDS side did not, until this diverged visibly: its only
        filter was the point count, so one design written in the two
        formats reported two different polygon counts. Worth hearing
        about because a file carrying them is usually a tool leaving
        something behind, not a design.

        THE POLICY DOES NOT CHANGE THE GEOMETRY. What each reader
        already keeps or drops it goes on keeping or dropping; this
        decides only whether you hear about it. ``"error"`` stops the
        read by raising, and does so on the first layer that finds one.
        """
        return self._findings[2]

    @on_collinear_ring.setter
    def on_collinear_ring(self, value: str) -> None:
        """Set the policy for this finding.

        Parameters
        ----------
        value : str
            ``"ignore"``, ``"warn"`` or ``"error"``.
        """
        self._findings[2] = self._policy("on_collinear_ring", value)
        self._push()

    @property
    def on_malformed_xy(self) -> str:
        """What to do when the reader finds one. Default ``"warn"``.

        Returns
        -------
        str
            ``"ignore"``, ``"warn"`` or ``"error"``.

        Notes
        -----
        An XY payload that is not a whole number of eight-byte points.
        The trailing bytes cannot be completed into a coordinate and
        are dropped; the element is kept. The file is damaged, and a
        polygon that is nearly right is the hardest wrong to trace.

        THE POLICY DOES NOT CHANGE THE GEOMETRY. What each reader
        already keeps or drops it goes on keeping or dropping; this
        decides only whether you hear about it. ``"error"`` stops the
        read by raising, and does so on the first layer that finds one.
        """
        return self._findings[3]

    @on_malformed_xy.setter
    def on_malformed_xy(self, value: str) -> None:
        """Set the policy for this finding.

        Parameters
        ----------
        value : str
            ``"ignore"``, ``"warn"`` or ``"error"``.
        """
        self._findings[3] = self._policy("on_malformed_xy", value)
        self._push()

    # ----------------------------------------------------------- ceilings

    @property
    def max_threads(self) -> int | None:
        """Hard ceiling for the C++ kernels' thread pool.

        Returns
        -------
        int or None
            The ceiling, or ``None`` (the default) to let the engine choose.

        Notes
        -----
        This is never a request. The engine may use fewer threads, and
        a pool the host application already sized is never raised to
        meet it.
        """
        return self._max_threads

    @max_threads.setter
    def max_threads(self, value: int | None) -> None:
        """Set the thread ceiling, or remove it with ``None``.

        Parameters
        ----------
        value : int or None
            A positive ceiling, or None for engine sizing.
        """
        self._max_threads = (None if value is None else
                             self._positive_int("max_threads", value))

    @property
    def max_memory_gb(self) -> float | None:
        """Hard memory ceiling for this run, in GiB.

        Returns
        -------
        float or None
            The ceiling, or ``None`` (the default) for machine headroom.

        Notes
        -----
        The ceiling bounds host slabs, resident caches and, on a gpu
        run, the VRAM allowance. Runtime checks compare it with measured
        use; an estimate alone never refuses a run.
        """
        return self._memory_ceiling_gb

    @max_memory_gb.setter
    def max_memory_gb(self, value: float | None) -> None:
        """Set the run's memory ceiling, or remove it with ``None``.

        Parameters
        ----------
        value : float or None
            Positive GiB, or None for machine headroom.
        """
        if value is None:
            self._memory_ceiling_gb = None
            return
        ceiling = float(value)
        if not ceiling > 0.0:
            raise ValueError(
                f"settings.max_memory_gb must be positive or None, "
                f"got {value!r}")
        self._memory_ceiling_gb = ceiling

    # -------------------------------------------------- machine resources

    @staticmethod
    def _gpu_switch(value: object, name: str = "settings.gpu") -> str:
        """One GPU switch word, normalised and checked.

        Parameters
        ----------
        value : object
            ``"auto"``, ``"on"`` or ``"off"``, any case.
        name : str
            What the error message calls the value.

        Returns
        -------
        str
            The lower-case word.

        Raises
        ------
        ValueError
            For anything else.
        """
        word = str(value).strip().lower()
        if word not in GPU_SWITCHES:
            raise ValueError(
                f'{name} must be "auto", "on" or "off", got {value!r}')
        return word

    @staticmethod
    def _device_list(value: object) -> tuple[str, ...] | None:
        """A device selection as a tuple of selector strings.

        Parameters
        ----------
        value : str, sequence of str, or None
            A comma-separated string or a sequence; None or an empty
            string for every usable device.

        Returns
        -------
        tuple of str or None
            The selectors, or None for every usable device.
        """
        if value is None:
            return None
        if isinstance(value, str):
            parts = [part.strip() for part in value.split(",")]
        else:
            parts = [str(part).strip() for part in value]
        parts = [part for part in parts if part]
        return tuple(parts) if parts else None

    @staticmethod
    def _probe_mode(value: object, name: str = "settings.machine_probe") -> str:
        """One machine-probe mode word, normalised and checked.

        Raises
        ------
        ValueError
            For a word other than ``cached``, ``measure`` or ``skip``.
        """
        word = str(value).strip().lower()
        if word not in MACHINE_PROBE_MODES:
            raise ValueError(
                f'{name} must be "cached", "measure" or "skip", '
                f"got {value!r}")
        return word

    @property
    def gpu(self) -> str:
        """The GPU switch: auto, on or off.

        Returns
        -------
        str
            ``"auto"`` (the default, or ``DAVINCI_GPU``), ``"on"`` or
            ``"off"``.

        Notes
        -----
        Read by ``davinci.machine.resources()`` (the machine budget the
        deep route's memory gate reads and the ``[RES]`` report prints)
        and by the device lane. ``"auto"`` uses a GPU whenever the machine
        has a usable one, where it is measured faster; ``"on"`` asks for
        one -- every eligible call goes to it, whatever the measurements
        predict (with none usable the run warns once and computes on the
        host); ``"off"`` opens no device library at all and keeps every
        command on the host, whatever :attr:`device` says. The tests and
        CI name the path they test: ``"off"`` for the CPU path, ``"on"``
        for the GPU path.
        """
        return self._gpu

    @gpu.setter
    def gpu(self, value: str) -> None:
        """Set the GPU switch.

        Parameters
        ----------
        value : str
            ``"auto"``, ``"on"`` or ``"off"``.
        """
        self._gpu = self._gpu_switch(value)

    @property
    def gpu_devices(self) -> tuple[str, ...] | None:
        """The GPUs the machine probe's budget may plan, or None for every usable one.

        Returns
        -------
        tuple of str or None
            Selectors: a device's index in the ``[RES]`` listing (``"0"``
            is the first: discrete GPUs, then integrated ones),
            its key (``"pci:0000:01:00.0"``), one of its API views
            (``"opencl:1.0"``) or a part of its name (``"5070"``).
            ``DAVINCI_GPU_DEVICES`` takes them comma-separated. This also
            restricts the eager GPU run's OpenCL lanes, unless
            ``DAVINCI_OPENCL_DEVICE`` is set. The lanes accept platform:device
            indices, PCI keys and case-insensitive name substrings, and
            measure the best device separately for space and nets.
        """
        return self._gpu_devices

    @gpu_devices.setter
    def gpu_devices(self, value) -> None:
        """Set the device selection.

        Parameters
        ----------
        value : sequence of str or str or None
            Device selectors, a comma-separated list, or None for all usable devices.
        """
        self._gpu_devices = self._device_list(value)

    @property
    def max_gpu_memory_gb(self) -> float | None:
        """Ceiling on each GPU's memory the budget may plan, in GiB.

        Returns
        -------
        float or None
            The ceiling, or ``None`` (the default, unless
            ``DAVINCI_MAX_GPU_MEMORY_GB`` names one): three quarters of
            the device's memory (an integrated device also at most half of
            the host plan, whose memory it shares).
        """
        return self._max_gpu_memory_gb

    @max_gpu_memory_gb.setter
    def max_gpu_memory_gb(self, value: float | None) -> None:
        """Set the per-device memory ceiling.

        Parameters
        ----------
        value : float or None
            Positive ceiling in GiB, or None to remove the explicit ceiling.
        """
        if value is None:
            self._max_gpu_memory_gb = None
            return
        ceiling = float(value)
        if not ceiling > 0.0:
            raise ValueError(
                f"settings.max_gpu_memory_gb must be positive or None, "
                f"got {value!r}")
        self._max_gpu_memory_gb = ceiling

    @property
    def machine_probe(self) -> str:
        """How the machine probe uses its per-machine cache.

        Returns
        -------
        str
            ``"cached"`` (the default, or ``DAVINCI_MACHINE_PROBE``):
            read the profile cached for this machine's hardware
            fingerprint, measuring and caching it when there is none;
            ``"measure"``: measure again and replace the cache;
            ``"skip"``: no calibration and no cache (the cost model then
            uses its built-in coefficients).
        """
        return self._machine_probe

    @machine_probe.setter
    def machine_probe(self, value: str) -> None:
        """Set the machine probe mode.

        Parameters
        ----------
        value : str
            ``"cached"``, ``"measure"`` or ``"skip"``.
        """
        self._machine_probe = self._probe_mode(value)

    # ------------------------------------------------------------ internal

    @staticmethod
    def _rss_bytes() -> int | None:
        """Read the process's resident bytes.

        Returns
        -------
        int or None
            Measured RSS, or None where procfs cannot answer.
        """
        from davinci import _kernel

        return _kernel._resource_rss_bytes()

    def _push(self) -> None:
        """Mirror the settings into the native engine, if it is loaded.

        Notes
        -----
        The import is deferred and failure is SILENT by design.
        Settings must be usable before the extension is built, and the
        pure-Python writers read the values from here directly rather
        than through the engine -- so a missing extension costs
        nothing.
        """
        try:
            from davinci import _core
        except Exception:
            return
        apply_fn = getattr(_core, "apply_settings", None)
        if apply_fn is not None:
            apply_fn(temp_dir=self._temp_dir or "",
                     # loop-ok: fixed
                     findings=[POLICIES.index(p)
                               for p in self._findings])

    def __repr__(self) -> str:
        """The three settings a reader most often wants to confirm.

        Returns
        -------
        str
            One line.
        """
        return (f"Settings(temp_dir={self._temp_dir!r}, "
                f"mode={self._mode!r}, device={self._device!r})")


_DEFAULT_RSS = Settings._rss_bytes

#: The process-wide instance. ``davinci.settings`` is this object.
settings = Settings()
