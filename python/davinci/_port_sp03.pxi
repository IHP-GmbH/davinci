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
"""Text column admission, live string exports and row selection."""

import fnmatch as _label_patterns
cdef object _standard_fnmatchcase = _label_patterns.fnmatchcase


cdef P8Column _text_view(raw, list held) except *:
    if isinstance(raw, _PinnedColumn):
        _admit_export(<_PinnedColumn>raw)
    cdef P8Column view = _array_view(raw, held)
    if view.type < 0:
        return _p8_column(_store_export(raw), held)
    return view


cdef object _text_gather(table, name, index):
    cdef list held = []
    cdef P8Column column = _text_view(_array_raw(table, name), held)
    cdef P8Column rows
    cdef bint selected = index is not None
    if selected:
        rows = _text_view(index, held)
    cdef shared_ptr[P8Buffer] result
    with nogil:
        result = p8_convert(column, column.type, rows, selected)
    return _p3_handle(buffer_span(result))


def _text_reference(table, rows):
    from davinci.arrays import TextArray
    index = _array_assigned(rows) if type(rows) is np.ndarray else rows
    return TextArray(_text_gather(table, "cell_trans_id", index), _text_gather(table, "x", index),
                     _text_gather(table, "y", index), _SelectedLabelSource(table, index))


cdef class _SelectedLabelSource:
    """A reference observes its base and index until its first string read."""

    def __init__(self, base, index):
        self.base, self.index = base, index

    cdef bint admit(self) except -1:
        if self.pin is not None:
            return True
        if not (type(self.index) is np.ndarray or isinstance(self.index, (_PinnedColumn, _RecordColumn))):
            return False
        cdef _PinnedLabels pin = _pinned_source(self.base)
        if pin is None:
            return False
        cdef list held = []
        cdef P8Column rows = _text_view(self.index, held)
        # Endian conversion of an external index can release the lock.
        if self.pin is None:
            self.view.bind(pin.labels[0])
            self.view.select(rows)
            self.pin = pin
        return True

    def __call__(self):
        if self.admit():
            return self.view.export_strings()
        # Read the list before the index, as a base accessor may edit both.
        words = self.base.text
        rows = self.index if type(self.index) is _P3Column else _store_export(self.index)
        return facade_strings(words, rows)


def _bind_text_columns(table, cls, variants, x, y, strings):
    """Publish the variant first, then both converted coordinates."""
    if (type(table) is cls and type(cls.cell_trans_id) is _TableColumnSlot and
            type(cls.x) is _TableColumnSlot and type(cls.y) is _TableColumnSlot):
        table.cell_trans_id = _array_admit(variants)
        table.x, table.y = _array_admit(x), _array_admit(y)
    else:
        table.cell_trans_id = _array_public_column(variants)
        table.x, table.y = _array_public_column(x), _array_public_column(y)
    table._strings = strings
    table._text_cache = None


def _export_text(table):
    """Keep the producer's actual object, including any edits made by its caller."""
    if table._text_cache is None:
        table._text_cache = table._strings()
    return table._text_cache


def _matching_text_rows(array, want, glob, bint discard):
    import fnmatch
    from davinci.arrays.text import TextArray, _text_property

    cdef _PinnedLabels source
    cdef _SelectedLabelSource subset
    cdef Sp03TextTable table
    cdef Sp03TextTable* view = NULL
    if (type(array) is TextArray and TextArray.text is _text_property and
            type(glob) is bool and (want is None or type(want) is str) and
            (want is None or not glob or fnmatch.__dict__.get("fnmatchcase") is _standard_fnmatchcase)):
        source = _pinned_source(array)
        if source is not None:
            table.bind(source.labels[0])
            view = &table
        elif array._text_cache is None and type(array._strings) is _SelectedLabelSource:
            subset = array._strings
            if subset.admit():
                view = &subset.view
    if view == NULL:
        strings = array.text
    if glob and want is not None and ("{" in want or "}" in want):
        raise ValueError(f"texts: {want!r} uses the reference's brace "
                         "alternation, which davinci does not implement -- "
                         "spell the alternatives as separate calls")
    cdef bint use_glob
    cdef string pattern
    cdef int64_t count
    cdef vector[int64_t] rows
    cdef int64_t[::1] positions
    if want is None:
        count = view.size() if view != NULL else len(strings)
        if discard:
            return None
        result = np.empty(count, dtype=np.int64)
        positions = result
        if count:
            with nogil:
                p2_sequence(&positions[0], count)
        return result
    use_glob = glob
    if view == NULL:
        rows = sp03_export_rows(strings, want, fnmatch, use_glob, discard)
    else:
        if use_glob and view.size():
            # Compilation (including warnings promoted to errors) occurs only
            # when the original predicate is first reached.
            fnmatch.fnmatchcase("", want)
        if not discard:
            pattern = want.encode("utf8", "surrogatepass")
            with nogil:
                rows = view.matching(pattern, use_glob)
    return None if discard else _take64(rows)
