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
"""Connectivity declarations and interfaces to the native net kernels."""

from __future__ import annotations

import numpy as np

from davinci._command_bodies import connectivity as _bodies
from davinci import _kernel
from davinci._port_p5_cmds import (antenna_props, exact_fraction, host, interface_view,
                                   column as _column, columns as _columns)

__all__ = ["Connectivity", "AreaAndPerimeter", "area_only",
           "perimeter_only", "area_and_perimeter", "default_for",
           "evaluate_nets"]
_DEFAULT = _bodies._DEFAULT

#: ``evaluate_nets(into=...)`` checks that the accumulator's rows are this call's rings; the reads of
#: those rows that built the accumulator's whole layer to do so (a hollow answer is read from its
#: region's ring stream instead), for the tests.
MATERIALISED_ACCUMULATORS = {"reads": 0}


class AreaAndPerimeter(_bodies.AreaAndPerimeter):
    """An antenna operand: a layer and how its effective area is formed.

    ``A_eff = area_factor * A + perimeter_factor * P``, with ``A`` in
    square microns and ``P`` in microns -- the reference's
    ``DRCAreaAndPerimeter`` (_drc_engine.rb:618-634).
    """

    __slots__ = ()

    def __init__(self, layer, area_factor, perimeter_factor):
        """Bind the operand.

        Parameters
        ----------
        layer : davinci.layer.Layer
            A polygon layer registered in the connectivity.
        area_factor, perimeter_factor : int, float or Fraction
            The two factors; the perimeter's is a thickness in microns.

        Raises
        ------
        TypeError
            If the layer is not a polygon layer, or a factor is not a
            number.
        """
        from davinci.layer import Layer

        if not isinstance(layer, Layer) or \
                layer.lay_type.removesuffix("_ref") != "polygon":
            raise TypeError("an antenna operand must be a polygon layer")
        self.layer = layer
        self.area_factor = exact_fraction(area_factor, "area factor")
        self.perimeter_factor = exact_fraction(perimeter_factor,
                                               "perimeter thickness")

    def __repr__(self):
        """The deck spelling.

        Returns
        -------
        str
            The constructor that made it.
        """
        return (f"davinci.area_and_perimeter({self.layer!r}, "
                f"{self.area_factor}, {self.perimeter_factor})")


def area_only(layer):
    """``area_only(L)``: the plain area, the default an unadorned layer means.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The operand.

    Returns
    -------
    AreaAndPerimeter
        Factors ``(1, 0)``.
    """
    return AreaAndPerimeter(layer, 1, 0)


def perimeter_only(layer, thickness):
    """``perimeter_only(L, t)``: the side walls alone, ``A_eff = P * t``.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The operand.
    thickness : float
        The material thickness in microns.

    Returns
    -------
    AreaAndPerimeter
        Factors ``(0, t)``.
    """
    return AreaAndPerimeter(layer, 0, thickness)


def area_and_perimeter(layer, thickness):
    """``area_and_perimeter(L, t)``: top and side walls, ``A + P * t``.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The operand.
    thickness : float
        The material thickness in microns.

    Returns
    -------
    AreaAndPerimeter
        Factors ``(1, t)``.
    """
    return AreaAndPerimeter(layer, 1, thickness)


def _operand(spec, role):
    """One antenna operand, from a bare layer or a spec.

    Parameters
    ----------
    spec : Layer or AreaAndPerimeter
        What the deck passed.
    role : str
        ``gate`` or ``metal``, for the refusal.

    Returns
    -------
    AreaAndPerimeter
        A bare layer as ``area_only``.

    Raises
    ------
    TypeError
        For anything else -- the reference's own "Gate argument must
        be a layer" (_drc_netter.rb:707-721).
    """
    from davinci.layer import Layer

    if isinstance(spec, AreaAndPerimeter):
        return spec
    if isinstance(spec, Layer):
        return area_only(spec)
    raise TypeError(f"antenna_check: the {role} must be a polygon layer, "
                    f"or area_only / perimeter_only / area_and_perimeter "
                    f"of one, got {type(spec).__name__}")


def _diode(item, position):
    """One diode specification: a bare layer, or ``[layer, factor]``.

    Parameters
    ----------
    item : Layer or sequence
        What the deck passed after the ratio.
    position : int
        The argument's position, for the refusal.

    Returns
    -------
    tuple
        ``(layer, Fraction)``; a bare layer's factor is zero, which
        SKIPS any net the diode touches (_drc_netter.rb:836-852).

    Raises
    ------
    TypeError
        For a pair that is not ``(layer, number)``, or anything else.
        A text layer -- the reference's optional values sink -- is
        refused too: no deck site passes one.
    """
    from davinci.layer import Layer

    if isinstance(item, Layer):
        if item.lay_type.removesuffix("_ref") != "polygon":
            raise TypeError(f"antenna_check: argument {position} must be a "
                            f"polygon layer, got {item.lay_type!r}")
        return item, exact_fraction(0, "diode factor")
    if isinstance(item, (list, tuple)) and len(item) == 2 \
            and isinstance(item[0], Layer):
        return item[0], exact_fraction(item[1],
                                       f"antenna_check argument {position}")
    raise TypeError(f"antenna_check: argument {position} must be a diode "
                    f"layer or a [layer, factor] pair, got {item!r}")


def _core_of(layout):
    """The core layout object a wrapper or a layer holds.

    Parameters
    ----------
    layout : object
        A ``davinci.layout.Layout`` or the core it wraps.

    Returns
    -------
    object
        The core.
    """
    return getattr(layout, "core", layout)


def default_for(layout):
    """The connectivity a bare ``layer.nets()`` resolves.

    Parameters
    ----------
    layout : object
        The layer's layout -- the core object, or its wrapper.

    Returns
    -------
    Connectivity
        The most recently created one for that layout.

    Raises
    ------
    RuntimeError
        When none exists, which is the reference's own refusal ("No
        netlist extractor available - did you forget 'connect'
        statements?", _drc_layer.rb:5685).
    """
    found = _DEFAULT.get(id(_core_of(layout)))
    if found is None:
        raise RuntimeError(
            "nets: no connectivity exists for this layout -- create one "
            "with layout.connectivity(), declare its connect(a, b) pairs, "
            "then call nets on a layer that took part")
    return found


def _second_handle(layer, flat):
    """A spare handle over a registered layer's flat rows, or None.

    Parameters
    ----------
    layer : davinci.layer.Layer
        The registered layer, as the caller holds it.
    flat : davinci.layer.Layer
        ``layer.as_flat()``, whose rows the extraction already read (so a
        C++ route layer holds its columns).

    Returns
    -------
    davinci.layer.Layer or None
        When ``flat`` IS the caller's layer, a second handle over the same
        rows (``copy.copy``: every registry id claimed once more, the
        columns shared, no geometry copied, a few bytes per slot); None for
        a flattened view, which the connectivity owns.

    Notes
    -----
    WHY. The ``nets`` answers, the antenna and ``evaluate_nets`` read the
    flat rows after the extraction, and the caller may forget its layer in
    between: ``forget`` drops that handle's columns and claims. The spare
    keeps its own claims, so the rows stay readable while the connectivity
    keeps them -- the memory the layer held at the extraction, and nothing
    beyond it while the caller's handle lives. It is read only once that
    handle is dead (:meth:`Connectivity._live_flat`), so it never builds a
    merged view beside the caller's.
    """
    import copy

    if flat is not layer:
        return None
    return copy.copy(layer)


def _alive(layer):
    """Whether a layer was not forgotten.

    Parameters
    ----------
    layer : davinci.layer.Layer
        Any layer, a hollow C++ answer included.

    Returns
    -------
    bool
        The ``_valid`` slot read raw: a hollow layer never materialised has
        none and was never forgotten either.
    """
    try:
        return bool(object.__getattribute__(layer, "_valid"))
    except AttributeError:
        return True


def _holds_no_rows(layer):
    """Whether a registered layer holds nothing, asked without building its merge.

    Parameters
    ----------
    layer : davinci.layer.Layer
        A registered layer.

    Returns
    -------
    bool
        ``layer.size == 0``; for a cover (:mod:`davinci._cpphier_cover`)
        its own test on its stored rows and part, since counting its rows
        would merge every placed image first.
    """
    from davinci._cpphier_cover import HierCoverLayer

    if isinstance(layer, HierCoverLayer) and layer._ctable is not None:  # noqa: SLF001
        return layer.is_empty()
    return int(layer.size) == 0


class Connectivity(_bodies.Connectivity):
    """Connectivity metadata with compiled extraction and column operations."""

    __slots__ = ()

    def __init__(self, layout):
        """Bind a fresh, empty connectivity to a layout.

        Parameters
        ----------
        layout : davinci.layout.Layout
            The layout whose layers will be connected.
        """
        self._layout = layout
        self._layers = []
        self._index = {}
        self._pairs = set()
        self._globals = {}
        self._soft_pairs = set()
        self._top_level = False
        self._name_prefix = "l"
        self._texts = {}
        self._implicit = []
        self._explicit = []
        self._reset()
        _DEFAULT[id(_core_of(layout))] = self

    def _reset(self):
        """Drop the extraction; the declarations stay.

        Returns
        -------
        None
            The next ``nets`` or ``antenna_check`` extracts again.
        """
        self._flat = None
        # per layer: a second handle over its flat rows when they ARE the
        # caller's layer (_second_handle), else None
        self._spare = None
        self._labels = None
        self._n_nets = 0
        self._merged = {}
        self._deep = False
        self._copies = None
        self._torn = set()
        self._net_frame = None
        # WHICH C++ EXTRACTION MADE THE LABELS ("flat", "deep" or None), and
        # the name joins' net relabelling composed (None: no join ran) --
        # what the route needs to give a `nets` answer's flat rings their
        # nets (_answer_rings).
        self._cpp = None
        self._net_remap = None
        # THE C++ DEEP EXTRACTION's OWN DECLARATIONS (layers, pairs), and
        # an earlier one a `connect` kept to extend (_extension_base)
        self._extracted = None
        self._previous = None
        # ONE TOKEN PER EXTRACTION: the route compares net ids of two
        # `nets` answers only when both carry the same one -- ids of two
        # extractions (another connectivity, or this one re-extracted)
        # name unrelated nets.
        self._extraction = object()

    def _index_of(self, layer, where):
        """The registration index of a layer that took part.

        Parameters
        ----------
        layer : davinci.layer.Layer
            The layer.
        where : str
            The command, for the refusal.

        Returns
        -------
        int
            Its position.

        Raises
        ------
        ValueError
            If it was never named in a ``connect`` -- the reference's
            "not an original layer used in netlist extraction"
            (dbAsIfFlatRegion.cc:2008).
        """
        known = self._index.get(id(layer))
        if known is None or self._layers[known] is not layer:
            raise ValueError(f"{where}: this layer was not used in a "
                             f"connect statement of this connectivity")
        return known

    def connect(self, a, b):
        """Declare two layers electrically joined where their shapes touch.

        Parameters
        ----------
        a, b : davinci.layer.Layer
            Two polygon layers; the same layer twice declares only its
            own intra-layer connection.

        Returns
        -------
        None
            Connections accumulate; the extraction is invalidated.

        Notes
        -----
        BOTH LAYERS ARE REGISTERED AND CONNECTED TO THEMSELVES, whether
        or not they appear in any other pair, as the reference does
        for both operands of every ``connect`` (_drc_netter.rb:101-116).
        """
        ia, ib = self._register(a, "connect"), self._register(b, "connect")
        previous = self._extension_base()
        self._pairs.add((min(ia, ib), max(ia, ib)))
        self._reset()
        self._previous = previous

    def _extension_base(self):
        """The extraction a further ``connect`` may extend, or None.

        Returns
        -------
        tuple or None
            ``(layers, pairs, labels, n_nets, copies)`` of the C++ deep
            extraction now held (or of the one an earlier ``connect``
            kept, none having run since), as
            :func:`davinci.cppnets.extend_stack_nets` reads it; None when
            there is none, or when name joins or global nets rewrote its
            labels.

        Notes
        -----
        A ``connect`` only adds a pair (and maybe a layer), so the next
        extraction's nets are this one's merged through the new pair's
        touches; keeping it costs nothing new -- the labels and copies are
        held until then instead of dropped at the ``connect``.
        """
        if self._globals or self._implicit or self._explicit:
            return None
        if self._cpp != "deep" or self._extracted is None:
            return self._previous
        layers, pairs = self._extracted
        return (layers, pairs, self._labels, self._n_nets, self._copies)

    def connect_global(self, layer, name):
        """Join EVERY shape of a layer into one named global net.

        Parameters
        ----------
        layer : davinci.layer.Layer
            A polygon layer.
        name : str
            The global net's name. One name is one net: a second
            layer connected to the same name joins the same net.

        Returns
        -------
        None
            Declarations accumulate; the extraction is invalidated.

        Notes
        -----
        THE REFERENCE'S GLOBAL NET IS COMMON TO ALL CELLS and
        connects upward through implied pins; on this FLAT surface
        there is one cell, so the reading is exact and simple: after
        extraction, every component touching this layer collapses
        into one net, whatever the geometry between them. The layer is
        also self-connected, as the reference's netter connects both
        operands of every declaration.
        """
        if not isinstance(name, str) or not name:
            raise TypeError(f"connect_global needs a non-empty net "
                            f"name, got {name!r}")
        k = self._register(layer, "connect_global")
        self._pairs.add((k, k))
        self._globals.setdefault(name, set()).add(k)
        self._reset()

    def soft_connect(self, a, b):
        """Declare a SOFT connection -- joined like a hard one here.

        Parameters
        ----------
        a, b : davinci.layer.Layer
            Two polygon layers; ``b`` is the reference's "lower",
            high-ohmic side.

        Returns
        -------
        None
            Declarations accumulate.

        Notes
        -----
        NAMED GAP -- THE DIRECTIONAL MUST-CONNECT CHECK IS NOT
        IMPLEMENTED. The reference uses soft connections to REPORT
        nets that touch only through the high-ohmic layer, then joins
        them exactly as hard connections; davinci's netter has no
        error channel at all, so only the joining half exists here. A
        deck that calls soft_connect for the check gets connectivity
        and NO check -- this docstring and the user documentation both
        say so, because a silently absent check is the failure mode this
        project cares most about.
        """
        ia = self._register(a, "soft_connect")
        ib = self._register(b, "soft_connect")
        self._pairs.add((min(ia, ib), max(ia, ib)))
        self._soft_pairs.add((ia, ib))
        self._reset()

    def soft_connect_global(self, layer, name):
        """Soft-connect a layer to a named global net.

        Parameters
        ----------
        layer : davinci.layer.Layer
            A polygon layer.
        name : str
            The global net's name; the global side is the reference's
            "lower" layer.

        Returns
        -------
        None
            Declarations accumulate.

        Notes
        -----
        The same NAMED GAP as :meth:`soft_connect`: the joining half
        of the reference's semantics, none of its check.
        """
        if not isinstance(name, str) or not name:
            raise TypeError(f"soft_connect_global needs a non-empty "
                            f"net name, got {name!r}")
        k = self._register(layer, "soft_connect_global")
        self._pairs.add((k, k))
        self._globals.setdefault(name, set()).add(k)
        self._soft_pairs.add((k, -1))
        self._reset()

    def connect_implicit(self, *patterns):
        """Join same-named subnets whose label matches a glob.

        Parameters
        ----------
        *patterns : str
            One net-name glob, or a cell-name glob and a net-name
            glob. On this FLAT surface there is one cell -- the top --
            so the cell glob is matched against its name and an
            unmatched glob makes the declaration inert.

        Returns
        -------
        None
            Applied at the next extraction, cleared by
            ``clear_connections`` -- the reference's own lifecycle.

        Notes
        -----
        NAMES COME FROM LABELS. A text layer named in a ``connect``
        stamps each net it touches with its strings; subnets carrying
        one name that matches the glob then join, however far apart
        their geometry -- the reference's "must connect" nets. The
        reference warns when a top-level cell leaves them apart;
        davinci's netter has no warning channel, the same NAMED GAP as
        the soft check.
        """
        if not 1 <= len(patterns) <= 2:
            raise TypeError(f"connect_implicit takes a label pattern, "
                            f"or a cell pattern and a label pattern -- "
                            f"got {len(patterns)} arguments")
        for item in patterns:                        # loop-ok: args
            if not isinstance(item, str) or not item:
                raise TypeError(f"connect_implicit takes non-empty "
                                f"strings, got {item!r}")
        cell = patterns[0] if len(patterns) == 2 else None
        self._implicit.append((cell, patterns[-1]))
        self._reset()

    def connect_explicit(self, *args):
        """Join the LISTED net names, connected or not.

        Parameters
        ----------
        *args
            A list of net names, or a cell-name glob and the list.

        Returns
        -------
        None
            Applied at the next extraction.

        Notes
        -----
        The reference's virtual join for nets completed higher in the
        hierarchy; on the flat surface the named nets simply become
        one. Names are matched EXACTLY -- the reference passes them to
        ``join_nets``, not through the glob engine.
        """
        if len(args) == 1:
            cell, names = None, args[0]
        elif len(args) == 2:
            cell, names = args[0], args[1]
        else:
            raise TypeError(f"connect_explicit takes a name list, or a "
                            f"cell pattern and a name list -- got "
                            f"{len(args)} arguments")
        if not isinstance(names, (list, tuple)) or not names:
            raise TypeError(f"connect_explicit needs a non-empty list "
                            f"of net names, got {names!r}")
        listed = tuple(str(n)                        # loop-ok: args
                       for n in names)
        self._explicit.append((cell, listed))
        self._reset()

    def top_level(self, value):
        """Record the reference's top-level flag; nothing consumes it.

        Parameters
        ----------
        value : bool
            True for a chip top-level circuit.

        Returns
        -------
        None
            Recorded. In the reference it only decides whether the
            soft-connection must-connect findings are warnings or
            errors -- a channel davinci's netter does not have -- so
            recording it honestly is all there is to do yet.
        """
        self._top_level = bool(value)

    def name_prefix(self, prefix):
        """Record the auto-generated layer-name prefix; nothing uses it.

        Parameters
        ----------
        prefix : str
            The reference's default is ``"l"``.

        Returns
        -------
        None
            Recorded. The reference prefixes the names of
            auto-generated layers in its netlist database, which
            davinci does not build.
        """
        self._name_prefix = str(prefix)

    def clear_connections(self):
        """Forget every layer, every pair and every declaration.

        Returns
        -------
        None
            The connectivity is as new. The reference's
            ``clear_connections`` resets its pre/post-extract config
            lists too, so the global names, the soft pairs, the text
            registrations and the implicit/explicit declarations all
            go -- they are connections, not settings.
        """
        self._layers = []
        self._index = {}
        self._pairs = set()
        self._globals = {}
        self._soft_pairs = set()
        self._texts = {}
        self._implicit = []
        self._explicit = []
        self._reset()

    def cache_rule_pairs(self, enabled=True):
        """Accepted and IGNORED: davinci caches nothing by this name.

        Parameters
        ----------
        enabled : bool, optional
            Whatever the deck passes.

        Returns
        -------
        None
            No effect.

        Notes
        -----
        THE PORTED DECKS CALL THIS AND THE REFERENCE DOES NOT HAVE IT.
        KLayout 0.30.9's source tree has no ``cache_rule_pairs`` in any
        Ruby macro, C++ file or header (grep, 2026-09-04); the name is
        a spelling of the ported decks alone. The method exists so
        those lines run, and it is documented as a no-op here rather
        than silently accepting a flag nothing reads.
        """
        del enabled

    def extract(self):
        """Run the net extraction now.

        Returns
        -------
        None
            Idempotent: a second call after no ``connect`` does nothing.

        Notes
        -----
        The reference extracts lazily and has no ``extract``; the
        ported decks call one before each ``antenna_check``, so this is
        the explicit spelling of the same lazy step.
        """
        self._ensure_extracted()

    def _ensure_extracted(self):
        """Extract unless the current declarations already were.

        Returns
        -------
        None
            ``_flat`` and ``_labels`` are filled.
        """
        if self._labels is None:
            self._extract()

    def _keep_flat(self, flats):
        """Keep a flat extraction's rows per layer, with their spares.

        Parameters
        ----------
        flats : list of davinci.layer.Layer
            ``as_flat()`` of every registered layer, as the extraction read
            them.

        Returns
        -------
        None
            ``_flat`` and ``_spare`` are set (:func:`_second_handle`).
        """
        self._flat = flats
        self._spare = [_second_handle(layer, flat)   # loop-ok: layers
                       for layer, flat in zip(self._layers, flats)]

    def _live_flat(self, k):
        """Layer ``k``'s flat rows, through its spare once the caller forgot it.

        Parameters
        ----------
        k : int
            The layer's registration index.

        Returns
        -------
        davinci.layer.Layer
            ``_flat[k]`` while it lives -- every merge and selection then
            happens on the caller's own layer, as before -- else its spare.
        """
        flat = self._flat[k]
        spare = self._spare[k] if self._spare is not None else None
        return flat if spare is None or _alive(flat) else spare

    def _any_deep(self):
        """Whether any registered layer routes deep.

        Returns
        -------
        bool
            True when at least one layer's flatness ratio is at or
            below the flatten threshold -- the whole stack then
            extracts deep, because a net can cross the deep layer into
            a flat one and the walk over the combined stack answers
            both.

        Notes
        -----
        A REFERENCE RIDES THE STACK: the deep stack takes its rows with
        their own variants (:func:`davinci._port_p5_cmds.attributed_rows`),
        and ``nets`` answers a reference over the reference's own rows,
        positions preserved. The stack places whatever rows it is handed,
        not "the whole layer".
        """
        from davinci import cppnets, flatness

        any_deep = False
        for layer in self._layers:                    # loop-ok: args
            if layer._layout is None:                 # noqa: SLF001
                continue
            hollow = getattr(type(layer), "_cpp_hollow", None)
            if hollow is not None and hollow(layer):
                # a C++ route answer holding only its handle is flat, and
                # reading its slots would build its columns (a split `-`
                # answer's are its merged view) -- but a COVER is placed
                # from its stored rows by the C++ deep stack, which
                # releases the placed copies after its join; taken flat,
                # every image was concatenated and copied into columns
                # (`cpproute.rows_for_nets`) and held for the answer
                if cppnets._is_cover(layer):          # noqa: SLF001
                    any_deep = True
                continue
            if flatness.prefers_deep(layer):
                any_deep = True
        return any_deep

    def _deep_cpp(self, pairs):
        """A deep stack's nets extracted FLAT in C++.

        Parameters
        ----------
        pairs : set of tuple
            The declared connections, a self-pair per layer.

        Returns
        -------
        tuple
            ``(labels, n_nets, copies)`` in the deep extraction's form
            (:func:`davinci.cppnets.stack_nets`), every net resolved in the
            top cell.

        Raises
        ------
        NotImplementedError, OverflowError, MemoryError, ValueError
            The native validation errors of a stack that cannot be taken
            (``stack_nets(strict=True)``), propagated.

        Notes
        -----
        NET IDENTITY IS THE FLAT NETTER'S: two images of a cell-level
        shape that nothing joins are two nets, two that a strap joins are
        one, at whatever level the strap is drawn -- the reading the
        property-constrained checks are held to.
        """
        from davinci import cppnets, cpproute

        previous, self._previous = self._previous, None
        got = None
        if previous is not None and self._extends(previous, pairs):
            # a stack grown by `connect` since: only the new pairs join
            got = cppnets.extend_stack_nets(previous, self._layers, pairs)
        del previous
        if got is None:
            got = cppnets.stack_nets(self._layers, pairs, strict=True)
        cpproute.count_route("nets")
        self._extracted = (tuple(self._layers), frozenset(pairs))
        return got

    def _extends(self, previous, pairs):
        """Whether an earlier extraction's stack is a part of this one's.

        Parameters
        ----------
        previous : tuple
            As :meth:`_extension_base` answers it.
        pairs : set of tuple
            The declared connections now, a self-pair per layer.

        Returns
        -------
        bool
            True when its layers are the first ones registered now, the
            same objects, its pairs are among these, and no name join or
            global net was declared since.
        """
        layers, old_pairs = previous[0], previous[1]
        if self._globals or self._implicit or self._explicit:
            return False
        if len(layers) > len(self._layers) or not old_pairs <= pairs:
            return False
        return all(a is b for a, b in zip(layers, self._layers))  # loop-ok: layers

    def _answer_rings(self, k):
        """What a C++ extraction answers for one layer's flat rings.

        Parameters
        ----------
        k : int
            The layer's registration index.

        Returns
        -------
        callable
            ``() -> (x, y, sizes, nets)``: the layer's flat rings -- the
            copies the deep extraction holds, or the flat rows -- and the
            int64 net of each after every name join. What it reads is taken
            NOW, so a later extraction cannot change this answer's nets.
        """
        if self._cpp == "flat":
            flat, spare = self._flat[k], self._spare[k]
            labels = _column(self._labels[k])

            def flat_rings():
                """The flat rows -- the spare's once the layer was forgotten
                (:meth:`_live_flat`) -- and the net of each.

                Returns
                -------
                tuple
                    ``(x, y, sizes, nets)``.
                """
                rows = flat if spare is None or _alive(flat) else spare
                x, y, sizes, _off = rows._host_row_vertices()  # noqa: SLF001
                return x, y, sizes, labels

            return flat_rings
        lo, hi = self._copies["cbounds"][k], self._copies["cbounds"][k + 1]
        stream = self._copies["streams"].reader(k)
        comp = _column(self._copies["comp"][lo:hi])
        remap = self._net_remap

        def copy_rings():
            """The layer's copies, expanded now, and the net of each.

            Returns
            -------
            tuple
                ``(x, y, sizes, nets)``.
            """
            nets = comp if remap is None else _kernel.port_p5_gather(host(remap), host(comp))
            return (*stream(), nets)

        return copy_rings

    def _empty_nets(self, k):
        """The ``nets`` answer of a registered layer that holds no row.

        Parameters
        ----------
        k : int
            The layer's registration index; its layer has size 0.

        Returns
        -------
        Layer
            The layer's empty selection, with an empty int64 net column
            and no net-frame table -- what the extraction would answer
            for it, without running the extraction.
        """
        out = self._layers[k].select(np.zeros(0, dtype=np.int64))
        out._net = np.zeros(0, dtype=np.int64)
        out._net_frame = None
        return out

    def nets(self, layer):
        """The layer's rows, every one carrying its net id.

        Parameters
        ----------
        layer : davinci.layer.Layer
            A layer named in a ``connect`` of this connectivity.

        Returns
        -------
        Layer
            A ``polygon_ref`` over ALL of the layer's rows, with
            :attr:`Layer.net_ids` set. Its selects keep the ids, its
            ``merged()`` keeps them, and the property-constrained
            distance checks read them.

        Raises
        ------
        ValueError
            If the layer took part in no ``connect``.

        Notes
        -----
        THE ROWS ARE THE LAYER'S OWN, not merged and not split. The
        reference registers a flat layer's shapes as they are
        (``DeepShapeStore::create_from_flat``) and ``Region#nets``
        delivers those shapes with a net property; the one thing it
        may do that this does not is BREAK a very large half-Manhattan
        polygon into pieces for its hierarchical processing, which
        changes no area, no perimeter and no check.
        """
        k = self._index_of(layer, "nets")
        if self._labels is None and _holds_no_rows(self._layers[k]):
            # AN EMPTY LAYER HAS NO NETS TO ASK FOR: its answer is empty
            # whatever the other layers connect, so the extraction waits
            # for a query that needs it (the IHP deck asks the well nets
            # of designs that draw no well -- the whole stack was walked
            # for an empty answer).
            return self._empty_nets(k)
        self._ensure_extracted()
        if self._deep and k in self._torn:
            # THE FORK: a stored row of this layer takes different nets
            # in different placements, so the answer is the layer's
            # COPIES in their resolution frames, one net each -- the
            # flat partition expressed deep (_port_p5_cmds.fork_owner).
            from davinci._port_p5_cmds import fork_owner

            out = fork_owner(self._layers[k], self._copies, k,
                             self._labels[k])
        else:
            flat = self._live_flat(k)
            out = flat.select(_kernel.port_p5_components([], [], flat.size)[0])
            out._net = interface_view(self._labels[k])
        # THE NET FRAMES TRAVEL WITH THE IDS (one table per extraction,
        # shared): a deep property-constrained check reads them to tell
        # one net's copies from two images of a lower frame.
        out._net_frame = self._net_frame
        from davinci.cpproute import CppLayer

        out = CppLayer.adopt(out)
        if self._cpp is not None:
            # THE C++ ROUTE'S CHECKS READ THE FLAT RINGS the extraction
            # already holds, not this answer's rows (davinci.cppnets).
            from davinci import cppnets

            cppnets.register_answer(out, self._answer_rings(k),
                                    self._extraction)
        return out

    def __repr__(self):
        """Layers, pairs and whether the nets are extracted.

        Returns
        -------
        str
            One line.
        """
        state = (f"{self._n_nets} nets" if self._labels is not None
                 else "not extracted")
        return (f"<davinci.Connectivity layers={len(self._layers)} "
                f"pairs={len(self._pairs)} {state}>")

    def _register(self, layer, where):
        """Register polygon handles; keep the established text interface.

        Returns
        -------
        int
            Layer registration index.
        """
        from davinci.layer import Layer

        if not isinstance(layer, Layer) or layer.lay_type.removesuffix("_ref") not in ("polygon", "text"):
            raise TypeError(f"{where} takes polygon or text layers")
        if layer.lay_type.removesuffix("_ref") == "text":
            return self._register_text(layer, where)
        known = self._index.get(id(layer))
        if known is not None and self._layers[known] is layer:
            return known
        self._layers.append(layer)
        self._index[id(layer)] = len(self._layers) - 1
        return len(self._layers) - 1

    def _register_text(self, layer, where):
        """Place label points and build their marker rings in C++.

        Returns
        -------
        int
            Text layer registration index.
        """
        from davinci.placement import layout_tree, _memory_box_bytes
        from davinci.cpproute import _polygon_layer

        known = self._index.get(id(layer))
        if known is not None:
            return known
        labels = layer.text_array
        n = len(labels.x)
        indices = _kernel.port_p5_components([], [], n)[0]
        _sizes, x, y, source = layout_tree(layer._layout).expand(
            labels.x, labels.y, indices, _kernel.facade_sequence(n, value=1),
            labels.cell_trans_id, with_source=True, host=True,
            threads=1, budget=_memory_box_bytes())
        boxes = _polygon_layer(layer, *_kernel.port_p5_text_markers(x, y), clean=False)
        k = len(self._layers)
        self._layers.append(boxes)
        self._index[id(layer)] = self._index[id(boxes)] = k
        self._texts[k] = _kernel.port_p5_take_texts(labels.text, source, own=True)
        return k

    def _extract(self):
        """Extract via the existing native net join on the compiled route.

        Returns
        -------
        None
            The labels and extraction metadata are installed.
        """
        from davinci import cpproute, cppnets
        from davinci._port_p5_cmds import threads as resolve_threads

        if self._any_deep():
            return self._extract_native_deep()
        flats = [cpproute.rows_for_nets(layer).as_flat() for layer in self._layers]  # loop-ok: layers
        streams = [flat._host_row_vertices()[:3] for flat in flats]  # loop-ok: layers
        try:
            self._labels, self._n_nets = cppnets.flat_labels(streams, self._pairs, int(resolve_threads()))
        except OverflowError as exc:
            cpproute._FALLEN["nets"] += 1
            raise OverflowError(
                f"{exc}; the coordinates also exceed the 2**29 layout safety limit") from exc
        self._cpp = "flat"
        self._join_globals()
        self._join_names()
        self._keep_flat(flats)
        self._labels = _columns(self._labels)
        cpproute.count_route("nets")

    def _extract_native_deep(self):
        """Reuse the C++ placement expansion and incremental net join.

        Returns
        -------
        None
            Per-copy and stored-row labels are installed.
        """
        pairs = set(self._pairs) | {(k, k) for k in range(len(self._layers))}  # loop-ok: layers
        got = self._deep_cpp(pairs)
        self._labels, self._n_nets, self._copies = got
        self._cpp = "deep"
        bounds, torn = self._copies["bounds"], self._copies["torn"]
        self._torn = {k for k in range(len(self._layers))  # loop-ok: layers
                      if len(_kernel.port_p5_nonzero(torn[int(bounds[k]):int(bounds[k + 1])]))}
        self._flat = list(self._layers)
        self._deep = True
        self._net_frame = self._copies["net_frame"]
        self._join_globals()
        self._join_names()
        self._labels = _columns(self._labels)

    def _join_globals(self):
        """Join global net columns with the compiled forest.

        Returns
        -------
        None
            Labels and the composed remap are updated.
        """
        if not self._globals or not self._labels:
            return
        groups = [[host(self._labels[k]) for k in sorted(members)]  # loop-ok: layers
                  for _name, members in sorted(self._globals.items())]  # loop-ok: declarations
        remap = _kernel.port_p5_join_columns(self._n_nets, groups)
        self._native_remap(remap)

    def _join_names(self):
        """Join label names, globs, and explicit name lists in C++.

        Returns
        -------
        None
            Name joins rewrite complete net columns.
        """
        if not (self._implicit or self._explicit) or not self._texts:
            return
        columns = [(strings, host(self._labels[k]))  # loop-ok: text layers
                   for k, strings in sorted(self._texts.items())]
        remap = _kernel.port_p5_name_remap(
            self._n_nets, columns, self._implicit, self._explicit, str(getattr(self._layout, "top_cell", "") or ""))
        self._native_remap(remap)

    def _native_remap(self, remap):
        """Apply a compiled net-id remap to each layer buffer.

        Returns
        -------
        None
            The extraction's labels and composed mapping are rewritten.
        """
        self._net_remap = _column(remap if self._net_remap is None else
                                  _kernel.port_p5_gather(remap, host(self._net_remap)))
        self._labels = [_kernel.port_p5_gather(remap, host(lab)) for lab in self._labels]  # loop-ok: layers
        if self._copies is not None:
            self._copies["_native_remap"] = self._net_remap

    def _native_stream(self, k):
        """Read a registered layer's flat copies and their net ids.

        Returns
        -------
        tuple
            X, Y, ring sizes, and net per ring.
        """
        return self._answer_rings(k)()

    def _native_geometry(self, layer, perimeter=True):
        """Merge and measure a registered layer per net in C++.

        Returns
        -------
        tuple
            Ring stream, ring nets, and per-net area and perimeter.
        """
        k = self._index_of(layer, "nets")
        key = ("native", k, bool(perimeter))
        got = self._merged.get(key)
        if got is None:
            x, y, sizes, net = self._native_stream(k)
            got = _kernel.port_p5_net_geometry(x, y, sizes, net, self._n_nets, perimeter, own=True)
            self._merged[key] = got
        return got

    def antenna_check(self, gate, metal, ratio, *diodes):
        """Check complete net columns with compiled exact comparisons.

        The verdict reads per-net totals only (:meth:`_native_totals`: on a
        deep stack the per-component totals, as the deep route always did);
        the metal is merged per net for the VIOLATING nets alone, from their
        rows of the layer's flat answer stream. No layer is merged whole for
        this command: on a via or contact layer of millions of images that
        merge held several GiB per rule to report a few nets.

        Returns
        -------
        Layer
            The merged metal of violating nets, with report properties.
        """
        from davinci import cpproute
        from davinci.cpproute import CppLayer, _key

        g, m = _operand(gate, "gate"), _operand(metal, "metal")
        ratio = exact_fraction(ratio, "antenna_check ratio")
        specs = [_diode(item, i) for i, item in enumerate(diodes, 4)]  # loop-ok: args
        self._ensure_extracted()
        gate_totals = self._native_totals(g.layer, bool(g.perimeter_factor))
        metal_totals = self._native_totals(m.layer, bool(m.perimeter_factor))
        self._keep_native_totals(g.layer, (None, None, *gate_totals), bool(g.perimeter_factor))
        gt = (gate_totals[0], gate_totals[1], g.area_factor, g.perimeter_factor)
        mt = (metal_totals[0], metal_totals[1], m.area_factor, m.perimeter_factor)
        diode_totals = [self._native_totals(lay, False) for lay, _fac in specs]  # loop-ok: args
        dt = [(totals[0], fac) for totals, (_lay, fac) in zip(diode_totals, specs)]  # loop-ok: args
        for (lay, _fac), totals in zip(specs, diode_totals):  # loop-ok: diode layers
            self._keep_native_totals(lay, (None, None, *totals), False)
        verdict = _kernel.port_p5_antenna_verdict(ratio, gt, mt, dt, int(self._layout.dbu))
        stream, ring_net = self._violating_metal(m.layer, verdict)
        if len(ring_net) == 0:
            cpproute.count_route("antenna_check")
            zero = _kernel.port_p5_components([], [], 0)[0]
            out = CppLayer.born("polygon", m.layer, _kernel.Region.from_rings(_key(m.layer), zero, zero, zero, merge=False))
            out._net, out._net_frame = interface_view(zero), self._net_frame
            return out.select(zero)
        out = CppLayer.born("polygon", m.layer, _kernel.Region.from_rings(_key(m.layer), *stream, merge=False))
        out._net = interface_view(ring_net)
        out._net_frame = self._net_frame
        values = _kernel.port_p5_antenna_values(ratio, gt, mt, dt, int(self._layout.dbu))
        out._props = antenna_props(values, out._net)
        cpproute.count_route("antenna_check")
        return out

    def _violating_metal(self, layer, verdict):
        """Merge, per net, only the rows of a layer whose net the verdict marks.

        Parameters
        ----------
        layer : Layer
            The registered metal layer.
        verdict : numpy.ndarray
            One flag per net.

        Returns
        -------
        tuple
            ``((x, y, sizes), ring_net)``: the violating nets' merged rings in
            net order (the order :meth:`_native_geometry` gives them) and each
            ring's net.

        Notes
        -----
        One compiled call: the layer's per-net merge with the verdict as its
        net mask (``port/p5/geometry.cpp`` ``net_geometry_of``), so an
        unmarked net's rows are grouped but never merged; 1.2.0's deep route
        likewise merged only the violating components' metal.

        THE VIOLATING NETS' RINGS ARE TAKEN FIRST, at the stream's own width
        (one flag per ring, one byte per vertex), and only they are handed to
        the merge -- as 1.2.0's deep antenna took the violating components'
        rows before merging. The merge's binding widens every column it is given to an
        int64 copy, twice: handed the whole stream, GF180 caravel_1800c979's
        ANT.8 (13.7 M contacts) rose 1.2 GB for a few violating nets. The
        answer is the same: the merge skips an unflagged net's rings.
        """
        x, y, sizes, net = self._native_stream(self._index_of(layer, "antenna_check"))
        sizes, net = np.asarray(host(sizes)), np.asarray(host(net))
        keep = _kernel.facade_wanted_rows(net, host(verdict))
        if len(keep) != len(net):
            x, y, sizes, _offsets = _kernel.facade_gather_rings(host(x), host(y), sizes, keep)
            net = _kernel.facade_column(net, rows=keep)
        got = _kernel.port_p5_net_geometry(x, y, sizes, net, self._n_nets, False, own=True, wanted=verdict)
        return got[0], got[1]

    def _keep_native_totals(self, layer, geometry, perimeter):
        """Retain reusable gate and diode totals for stack extensions.

        Returns
        -------
        None
            The extraction keeps per-net integer totals.
        """
        if self._copies is None:
            return
        k = self._index_of(layer, "antenna_check")
        previous = self._copies.get("kept_totals", {}).get(k)
        if previous is not None and previous[2] and not perimeter:
            self._copies.setdefault("carried_layers", set()).add(k)
            return
        self._copies.setdefault("kept_totals", {})[k] = (
            _column(geometry[2]), _column(geometry[3]) if perimeter else None, perimeter)
        self._copies.setdefault("carried_layers", set()).add(k)

    def _native_totals(self, layer, perimeter):
        """Measure and retain per-net totals through the compiled interface.

        Returns
        -------
        tuple
            Exact integer area and boundary length per net.

        Notes
        -----
        A deep stack measures the layer's copies per component
        (:func:`davinci._port_p5_cmds.component_totals`); a flat one sweeps
        its rows per net (:func:`davinci._port_p5_cmds.swept_totals`) and
        merges them per net only where the sweep declines or no perimeter
        is wanted.
        """
        from davinci._port_p5_cmds import component_totals, swept_totals

        k = self._index_of(layer, "evaluate_nets")
        key = ("totals", k, perimeter)
        got = self._merged.get(key)
        if got is not None:
            return got
        kept = self._copies.setdefault("kept_totals", {}) if self._deep else {}
        previous = kept.get(k)
        if previous is not None and (previous[2] or not perimeter):
            got = (host(previous[0]), _kernel.facade_sequence(self._n_nets)
                   if previous[1] is None else host(previous[1]))
        elif self._deep:
            got = component_totals(
                self._copies, k, self._n_nets, self._copies["comp"], perimeter=perimeter)
            got = host(got[0]), host(got[1])
            kept[k] = _column(got[0]), _column(got[1]) if perimeter else None, perimeter
        else:
            x, y, sizes, net = self._native_stream(k)
            got = (swept_totals(x, y, sizes, net, self._n_nets, True)
                   if perimeter else None)
            if got is None:
                got = self._native_geometry(layer, perimeter)[2:]
        self._merged[key] = _columns(got)
        return got

    def _native_primary(self, layer, perimeter=False):
        """Keep primary rings in stable geometric order across extractions.

        Returns
        -------
        tuple
            Merged rings, their net ids, and per-net totals.
        """
        from davinci._port_p5_cmds import _HOLD_PRIMARY

        k = self._index_of(layer, "evaluate_nets")
        held = (self._copies.get("primary_rings", {}).get(k)
                if self._deep and _HOLD_PRIMARY[0] else None)
        if held is None:
            stream, net, _area, _boundary = self._native_geometry(layer, False)
            order = _kernel.port_p5_ring_order(*stream, _kernel.facade_sequence(len(net)))
            stream = _kernel.port_p5_take_rings(*stream, order)
            net = _kernel.port_p5_gather(net, order)
            held = {"stream": _columns(stream), "net": _column(net),
                    "area": _column(_kernel.port_p5_ring_areas(*stream))}
            if self._deep:
                plan = self._copies["plan"]
                held["ctid"] = _column(_kernel.facade_sequence(len(net), value=int(plan["ident"][int(plan["top"])])))
                if _HOLD_PRIMARY[0]:
                    self._copies.setdefault("primary_rings", {})[k] = held
        totals = self._native_totals(layer, perimeter)
        if self._deep:
            self._copies.setdefault("carried_layers", set()).add(k)
        return held["stream"], host(held["net"]), *totals

    def _native_written(self, written, size, into):
        """Wrap compiled columns and accumulate property names.

        Returns
        -------
        Props or None
            Fresh output properties; the accumulator is read only.
        """
        from davinci.props import Props

        if not written and (into is None or into._props is None):
            return None
        # the store is native (davinci.props): its columns are written
        # through put(), never through the read-only _cols / _kinds views
        out = into._props.copy() if into is not None and into._props is not None else Props(size)
        for name, column in written.items():  # loop-ok: properties
            out.put(name, column)
        return out

    def _native_program(self, program, primary, secondary, variables):
        """Provide per-net totals to the compiled expression evaluator.

        Returns
        -------
        tuple
            Primary geometry, its net ids, written columns and skipped rows.
        """
        perimeter = "perimeter" in program.source
        stream, net, area, boundary = self._native_primary(primary, perimeter)
        totals = {str(name): self._native_totals(layer, perimeter)  # loop-ok: layers
                  for name, layer in secondary.items()}
        from davinci.expressions import ExpressionError

        try:
            written, skipped = _kernel.port_p5_evaluate_nets(
                program.tree, net, area, boundary, totals, int(self._layout.dbu), variables)
        except ValueError as exc:
            raise ExpressionError(str(exc)) from exc
        return stream, net, written, skipped

    def evaluate_nets(self, primary_layer, secondary_layers, expression,
                      variables=None, into=None):
        """Execute a net program and accumulate its output properties in C++.

        Returns
        -------
        Layer
            Primary rings with compiled property columns.
        """
        from davinci import cpproute
        from davinci.cpproute import CppLayer, _key
        from davinci.expressions import compile_expression

        if not isinstance(secondary_layers, dict):
            raise TypeError("evaluate_nets takes its secondary layers as a dict of names to layers")
        program = compile_expression(expression)
        self._index_of(primary_layer, "evaluate_nets primary")
        for name, layer in secondary_layers.items():  # loop-ok: layers
            self._index_of(layer, f"evaluate_nets {name!r}")
        self._ensure_extracted()
        stream, net, written, skipped = self._native_program(program, primary_layer, secondary_layers, variables)
        has_skip = len(_kernel.port_p5_nonzero(skipped)) > 0
        if into is not None:
            if has_skip:
                raise NotImplementedError("evaluate_nets: a program that skips cannot be given an into= accumulator")
            # 1.2.0's `_same_rings` (_command_bodies/connectivity.py:2034-2047 at 7e98fa4d): vertex for
            # vertex, on the rows the accumulator holds. An earlier answer here is hollow -- its rows are
            # its region's ring stream (`_cpp_rings`, the very stream it would be materialised from) --
            # so they are read there, not by building the whole layer (`_polygon_layer` / `_owner_over`)
            # once per evaluation (MATERIALISED_ACCUMULATORS counts the reads that still build it).
            if isinstance(into, CppLayer) and into._cpp_hollow():
                held = into._cpp_rings()
            else:
                MATERIALISED_ACCUMULATORS["reads"] += 1
                held = into._host_row_vertices()[:3]
            if not _kernel.port_p5_same_rings(held, stream):
                raise ValueError("evaluate_nets into=: an accumulator must be an earlier answer over the SAME primary")
        out = CppLayer.born("polygon", primary_layer, _kernel.Region.from_rings(_key(primary_layer), *stream, merge=False))
        out._net, out._net_frame = interface_view(net), self._net_frame
        out._props = self._native_written(written, len(net), into)
        cpproute.count_route("evaluate_nets")
        return out.select(_kernel.port_p5_keep_rows(skipped)) if has_skip else out


def evaluate_nets(primary_layer, secondary_layers, expression,
                  variables=None, into=None):
    """Run one expression per net, on the layout's own connectivity.

    Parameters
    ----------
    primary_layer : Layer
        The layer whose shapes come out.
    secondary_layers : dict
        Name to layer, readable in the expression as ``area(name)``.
    expression : str
        The program.
    variables : dict, optional
        Values the program may name.
    into : Layer, optional
        An earlier answer whose columns the new answer carries; read,
        never modified -- re-bind the result.

    Returns
    -------
    Layer
        As :meth:`Connectivity.evaluate_nets`.

    Notes
    -----
    A MODULE NAME BECAUSE THE REFERENCE HAS ONE. Its ``evaluate_nets``
    is a Netter and engine function, not a layer method
    (``_drc_netter.rb:893``, ``_drc_engine.rb:2499``), and IHP's
    antenna deck writes it bare -- ``evaluate_nets(gate, {...}, ...)``
    -- beside its bare ``connect``. So does this.
    """
    return default_for(primary_layer.layout).evaluate_nets(
        primary_layer, secondary_layers, expression, variables, into)
