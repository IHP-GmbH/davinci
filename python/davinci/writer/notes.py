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
"""Text values beside a marker's geometry: the ``notes=`` of an output.

WHAT A NOTE IS. A ``.lyrdb`` item holds a list of VALUES, and only the
first has to be a shape. The reference decks put text after the
geometry -- what a density window measured, an antenna ratio -- and
KLayout's marker browser shows those lines stacked under the marker. A
note here is one such line: one ``<value>text: '...'</value>`` after
the geometry, escaped exactly as the reference's writer escapes it.

THE ARGUMENT IS RESOLVED ON THE HOST, ONCE, AT OUTPUT. ``notes=`` on
``Layer.output`` / ``Report.add_output`` takes, per row of the layer:

    None            no text at all -- also how a deck SUPPRESSES the
                    default block a density result would carry
    DEFAULT         whatever the layer carries: the density block when
                    its properties hold one, otherwise its properties
                    as the reference's tagged values (below), otherwise
                    nothing
    a str           the name of a STRING property column; a row whose
                    value is absent gets no note
    a sequence      one sequence of str per row of the layer -- or, for
                    a one-row output, the row's lines themselves

A callable is refused: a note's text is never made by Python code per
row. ``notes_format=`` (beside ``notes=``, never with it) writes one
line per row from the row's own values, filled in C++: a printf-style
format whose every placeholder names its value, ``%(name)<flags><width>
.<precision><conversion>`` as Python's ``%`` spells a named value --
flags ``-+ #0``; ``d`` and ``i`` write a number's integer part, ``f F e
E g G`` a number, ``s`` text; ``%%`` is a percent sign. A name is, in
this order: a property column of the layer; ``row``, the row's position
in the layer; or a measure of the row's geometry in microns --
``left``, ``bottom``, ``right``, ``top`` (its box) on every kind, plus
``area`` (um^2) on polygons, ``length`` on edges and ``distance`` on
edge pairs (the shortest distance between the pair's edges, 0 where
they touch). A row whose named property is absent gets no note.

``rows=`` subsets the notes exactly as it subsets the geometry, and a
count that matches neither the layer nor the subset raises: a note
that lands on the wrong marker is worse than none.

TAGGED VALUES ARE THE REFERENCE'S OWN SPELLING OF A SHAPE'S PROPERTIES.
KLayout writes every user property of a marker's shape into the item
as ``<value>[#name] float: 34</value>`` or ``<value>[#name] text:
'...'</value>`` -- an antenna marker's ratio and areas, a deck's
``put``/``evaluate`` values (measured on its 0.30.9 reports of the
antenna cases, 2026-09-17). A layer's :class:`davinci.props.Props`
columns are written that way under ``DEFAULT``: a number as ``%.12g``,
a string escaped as the text values are, an absent value (NaN, None)
left out of its row. THE ORDER IS THE STORE'S NAME ORDER. The
reference's is its property-id order, which is allocation order and
differed between its own two runs of the baked cases (``max_ratio,
ratio, ametal, agate`` on one, ``agate, ametal, ratio, max_ratio`` on
the other), so no reader can depend on it and this writer keeps one
deterministic order instead. Such a note travels to the writer as
VERBATIM bytes (kind 1) beside the escaped text notes (kind 0).

PACKED FLAT for the writer: every note's UTF-8 bytes back to back, an
offset per note, an offset per item. Building that is column work over
external string sequences in the compiled interface; C++ builds the columns.
"""

from __future__ import annotations

from types import SimpleNamespace

from davinci._kernel import ReadColumnSlot

__all__ = ["DEFAULT", "NoteFormat", "PackedNotes", "note_format", "output_notes",
           "pack_lists", "pack_grid", "tagged_values"]

DENSITY_NAMES = ("density_num2", "density_den2")


class _Default:
    """The ``notes=`` value meaning "whatever the layer carries"."""

    __slots__ = ()

    def __repr__(self):
        """Spell the sentinel by its public name.

        Returns
        -------
        str
            ``"NOTES_DEFAULT"``.
        """
        return "NOTES_DEFAULT"


DEFAULT = _Default()


class NoteFormat:
    """A ``notes_format=`` argument, parsed and checked once.

    Attributes
    ----------
    spec : str
        The format as given.
    names : list of str
        Each placeholder's name, in the order written.
    """

    __slots__ = ("spec", "names")

    def __init__(self, spec):
        """Parse the format in C++.

        Parameters
        ----------
        spec : str
            A printf-style line whose every placeholder names its
            value (see the module docstring).

        Raises
        ------
        TypeError
            If ``spec`` is not a str.
        ValueError
            If a placeholder is not well formed; the message names it.
        """
        if not isinstance(spec, str):
            raise TypeError(f"notes_format takes a str, not {type(spec).__name__}")
        from davinci._kernel import facade_note_format_fields

        self.spec = spec
        self.names = facade_note_format_fields(spec)[0]


def note_format(notes, notes_format):
    """Fold an output's ``notes_format=`` into its ``notes=``.

    Parameters
    ----------
    notes : object
        The ``notes=`` argument.
    notes_format : str or None
        The ``notes_format=`` argument.

    Returns
    -------
    object
        ``notes`` when no format is given, else the parsed
        :class:`NoteFormat`.

    Raises
    ------
    TypeError
        If both are given, or the format is not a str.
    ValueError
        If a placeholder is not well formed.
    """
    if notes_format is None:
        return notes
    if notes is not DEFAULT:
        raise TypeError("notes= and notes_format= both give a marker's text; pass one of them")
    return NoteFormat(notes_format)


class PackedNotes:
    """Notes in the writer's flat form.

    Attributes
    ----------
    text : numpy.ndarray
        uint8, every note's UTF-8 bytes back to back.
    note_off : numpy.ndarray
        uint64, ``n_note + 1`` offsets into ``text``.
    item_off : numpy.ndarray
        uint64, ``n_item + 1`` offsets into the notes.
    kind : numpy.ndarray or None
        uint8 per note: 0 a text value, escaped and wrapped as
        ``text: '...'`` by the writer; 1 a VERBATIM value, written
        between ``<value>`` and ``</value>`` as it is -- the tagged
        property values. None means every note is text.
    count : int
        How many items the notes describe.
    """

    __slots__ = ("_text", "_note_off", "_item_off", "_kind", "count")

    text = ReadColumnSlot("_text")
    note_off = ReadColumnSlot("_note_off")
    item_off = ReadColumnSlot("_item_off")
    kind = ReadColumnSlot("_kind")

    @classmethod
    def _from_columns(cls, text, note_off, item_off, kind=None):
        """Retain the native packer's checked column handles.

        Returns
        -------
        PackedNotes
            Density notes in window order.
        """
        out = cls.__new__(cls)
        out._text, out._note_off, out._item_off, out._kind = text, note_off, item_off, kind
        out.count = len(item_off) - 1
        return out

    def _writer_fields(self):
        """Use the current public header after an export or column replacement.

        Returns
        -------
        object
            Writer columns with their storage pinned through the report call.
        """
        from davinci._kernel import _slot_argument

        return SimpleNamespace(text=_slot_argument(self._text), note_off=_slot_argument(self._note_off),
                               item_off=_slot_argument(self._item_off), kind=_slot_argument(self._kind))

    def __init__(self, text, note_off, item_off, kind=None):
        """Hold the arrays.

        Parameters
        ----------
        text, note_off, item_off : numpy.ndarray
        kind : numpy.ndarray, optional
            uint8 per note; omitted for all-text notes.
        """
        from davinci._kernel import facade_note_buffer

        self.text = facade_note_buffer(text, "uint8")
        self.note_off = facade_note_buffer(note_off, "uint64")
        self.item_off = facade_note_buffer(item_off, "uint64")
        self.kind = (None if kind is None
                     else facade_note_buffer(kind, "uint8"))
        self.count = int(self.item_off.size) - 1


def pack_lists(per_item):
    """Pack one sequence of str per item.

    Parameters
    ----------
    per_item : sequence of sequence of str
        The notes, item by item; an empty sequence is an item with none.

    Returns
    -------
    PackedNotes
        The flat form.

    Raises
    ------
    TypeError
        If an item is not a sequence of str.
    """
    from davinci._kernel import facade_pack_lists

    return PackedNotes(*facade_pack_lists(per_item))


def pack_grid(lines):
    """Pack a rectangular block of lines, the same count per item.

    Parameters
    ----------
    lines : numpy.ndarray
        ``(n_item, n_line)`` array of str.

    Returns
    -------
    PackedNotes
        The flat form.
    """
    return pack_lists(lines)


def _positions(rows, size):
    """The written rows as host positions within the layer.

    Parameters
    ----------
    rows : array-like or None
        The caller's ``rows=``.
    size : int
        The layer's row count.

    Returns
    -------
    numpy.ndarray or None
        int64 positions, or None for every row.
    """
    from davinci._port_p8_cmds import report_rows

    return report_rows(rows, size)


def _from_column(layer, name, sel):
    """One note per row from a STRING property column.

    Parameters
    ----------
    layer : Layer
        The receiver; its ``_props`` carries the column.
    name : str
        The property name.
    sel : numpy.ndarray or None
        The written positions.

    Returns
    -------
    list of list of str
        One line for a row that carries a value, none otherwise.

    Raises
    ------
    ValueError
        If the layer carries no such property.
    TypeError
        If the column holds numbers.
    """
    from davinci._kernel import facade_store_note_column

    props = getattr(layer, "_props", None)
    if props is None or name not in props.names():
        raise ValueError(f"notes name the property {name!r}, which the layer does not carry")
    if props.kind(name) != "string":
        raise TypeError(f"notes from a property need a STRING column; {name!r} holds numbers")
    return PackedNotes(*facade_store_note_column(props, name, sel))


def _from_sequence(notes, size, sel, n_written):
    """The notes from a sequence, subset like the geometry.

    Parameters
    ----------
    notes : sequence
        Per-row sequences of str, or one row's lines.
    size : int
        The layer's row count.
    sel : numpy.ndarray or None
        The written positions.
    n_written : int
        How many rows are written.

    Returns
    -------
    list
        One sequence of str per written row.

    Raises
    ------
    ValueError
        If the count matches neither the layer nor the subset.
    """
    from davinci._kernel import facade_sequence_notes

    return PackedNotes(*facade_sequence_notes(notes, size, sel, n_written))


def _escape_text(value):
    """A text value's body as the reference's writer spells it.

    Parameters
    ----------
    value : str

    Returns
    -------
    bytes
        The twin of the C++ ``escape_rdb_text_into`` (lyrdb_dump.cpp),
        applied here because a tagged text value is packed VERBATIM,
        tag and all, and only this side knows where the tag ends:
        backslash and quote take a backslash; tab, newline and return
        their letter; ``&``, ``<``, ``>`` their entities; every other
        byte below 0x20, 0x7f and every byte from 0x80 up three octal
        digits -- one escape per UTF-8 byte.
    """
    from davinci._kernel import facade_escape_note

    return facade_escape_note(value)


def tagged_values(props, sel):
    """A layer's properties as the reference's tagged item values.

    Parameters
    ----------
    props : davinci.props.Props
        The layer's store.
    sel : numpy.ndarray or None
        The written rows, or None for every row.

    Returns
    -------
    PackedNotes or None
        One ``[#name] float: <%.12g>`` or ``[#name] text: '...'`` note
        per present value of every written row, names in the store's
        order; None when the store is empty.

    Notes
    -----
    A GRID, ROW-MAJOR. One object column per name holds the note of
    every row (None where the row carries no value); read row by row
    the grid is the item order, and the notes per item are the count
    of what is not None. No python loop walks the rows.
    """
    from davinci._kernel import facade_store_notes

    names = props.names()
    if not names:
        return None
    arrays = facade_store_notes(props, names, sel)
    return None if arrays[0].size == 0 else PackedNotes(*arrays)


def _default(layer, sel, dbu, arrays):
    """The block a layer carries by itself, or nothing.

    Parameters
    ----------
    layer : Layer
    sel : numpy.ndarray or None
    dbu : int
    arrays : tuple or None

    Returns
    -------
    PackedNotes or None
        The density block when the properties hold one and the
        geometry's boxes are at hand; otherwise the properties as
        tagged values; otherwise nothing.
    """
    props = getattr(layer, "_props", None)
    if props is None or not props:
        return None
    if set(DENSITY_NAMES) <= set(props.names()):
        if arrays is None:
            return None
        from davinci.writer.density_notes import (_local_density_notes,
                                                  polygon_boxes)
        boxes = polygon_boxes(arrays, _native=True)
        if boxes[0].size == 0:
            return None
        from davinci._kernel import facade_props

        sub = props if sel is None else facade_props(props, sel)
        return PackedNotes._from_columns(*_local_density_notes(sub, boxes, int(dbu), packed=True))
    return tagged_values(props, sel)


def output_notes(layer, rows, notes, dbu, arrays=None):
    """Resolve an output's ``notes=`` into the writer's flat form.

    Parameters
    ----------
    layer : Layer
        The receiver handed to the output.
    rows : array-like or None
        The caller's ``rows=``, positions within ``layer``.
    notes : object
        The ``notes=`` argument, in any of the forms the module
        docstring lists.
    dbu : int
        Database units per micron, for the default block.
    arrays : tuple, optional
        ``(cells, ring_off, vert_off, xs, ys)`` when the geometry
        written is polygons; the default block reads its window boxes
        off them.

    Returns
    -------
    PackedNotes or None
        None when nothing is to be written.

    Raises
    ------
    TypeError
        For a form the module does not take: a callable among them.
    """
    if notes is None:
        return None
    size = int(layer.size)
    sel = _positions(rows, size)
    n_written = size if sel is None else int(sel.size)
    if notes is DEFAULT:
        return _default(layer, sel, dbu, arrays)
    if isinstance(notes, str):
        return _from_column(layer, notes, sel)
    if isinstance(notes, NoteFormat):
        from davinci._kernel import facade_format_notes

        return PackedNotes(*facade_format_notes(layer, notes.spec, sel, int(dbu)))
    if callable(notes):
        raise TypeError("notes take None, a property name or a sequence; a callable is not taken -- "
                        "write the line with notes_format=")
    if isinstance(notes, (bytes, bytearray)):
        raise TypeError("notes are str, not bytes")
    try:
        seq = list(notes)
    except TypeError:
        raise TypeError(f"notes take None, a property name or a sequence, "
                        f"not {type(notes).__name__}") from None
    from davinci._kernel import _facade_admitted_notes

    return PackedNotes(*_facade_admitted_notes(seq, size, sel, n_written))
