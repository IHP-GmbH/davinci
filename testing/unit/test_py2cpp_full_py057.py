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
"""Name declarations, routing preferences, stack extension and flat handle lifetime."""

from fnmatch import fnmatchcase

import numpy as np
import pytest

import _cmdnets as cn
import davinci
from davinci import _kernel, cppnets, flatness
from test_cmd_connect_more import TestConnectImplicitExplicit as _Labels

pytestmark = pytest.mark.host


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(davinci.settings, "device", "cpu")
    monkeypatch.setattr(davinci.settings, "threads", 1)


def _named(words, implicit, explicit, top):
    labels = list(range(len(words)))

    def join(selected):
        ids = {labels[i] for i in selected}
        if ids:
            labels[:] = [min(ids) if i in ids else i for i in labels]
    for cell, pattern in implicit:
        if cell is None or fnmatchcase(top, str(cell)):
            for word in set(words):
                if fnmatchcase(word, pattern):
                    join([i for i, value in enumerate(words) if value == word])
    for cell, names in explicit:
        if cell is None or fnmatchcase(top, str(cell)):
            join([i for i, value in enumerate(words) if value in names])
    return labels


def _bar_words(metal, labels):
    x, _, sizes, _ = metal.row_vertices()
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    texts = list(zip(labels.text_array.x, labels.text_array.text))
    words = []
    for start, size in zip(starts, sizes):
        bar = x[start:start + size]
        lo, hi = min(bar), max(bar)
        words.append(next(word for pos, word in texts if lo <= pos <= hi))
    return words


def test_name_binding_and_clear(tmp_path):
    layout, metal, labels = _Labels._with_labels(tmp_path, "names")
    words = _bar_words(metal, labels)
    netter = layout.connectivity()
    for patterns, args in [([], []), ([(None, "V*")], []),
                           ([("absent", "*")], [(None, ["CLK", "VDD", "CLK"])]),
                           ([("*", "missing")], [("missing", ["VDD"]), ("*", ["CLK"])])]:
        netter.clear_connections()
        netter.connect(metal, labels)
        for cell, pattern in patterns:
            netter.connect_implicit(*((cell, pattern) if cell is not None else (pattern,)))
        for cell, names in args:
            netter.connect_explicit(*((cell, names) if cell is not None else (names,)))
        expected = _named(words, patterns, args, layout.top_cell)
        np.testing.assert_array_equal(netter.nets(metal).net_ids, expected)
        token = netter._extraction
        netter.extract()
        assert netter._extraction is token
    netter.soft_connect_global(metal, "G")
    assert netter._soft_pairs == {(0, -1)}
    np.testing.assert_array_equal(netter.nets(metal).net_ids, np.zeros(len(words), dtype=np.int64))


@pytest.mark.parametrize("method,args,expected", [
    ("connect_implicit", (), "connect_implicit takes a label pattern, or a cell pattern and a label pattern -- got 0 arguments"),
    ("connect_implicit", (None, ""), "connect_implicit takes non-empty strings, got None"),
    ("connect_implicit", ("*", ""), "connect_implicit takes non-empty strings, got ''"),
    ("connect_explicit", (1, None, ""), "connect_explicit takes a name list, or a cell pattern and a name list -- got 3 arguments"),
    ("connect_explicit", (object(), []), "connect_explicit needs a non-empty list of net names, got []"),
    ("soft_connect_global", (None, ""), "soft_connect_global needs a non-empty net name, got ''")])
def test_declaration_refusals(tmp_path, method, args, expected):
    conn = cn.opened(str(tmp_path)).connectivity()
    token = conn._extraction
    with pytest.raises(TypeError) as error:
        getattr(conn, method)(*args)
    assert type(error.value) is TypeError and str(error.value) == expected
    assert conn._extraction is token


def test_cell_pattern_is_converted_at_extraction(tmp_path):
    layout, metal, labels = _Labels._with_labels(tmp_path, "deferred")
    events = []

    class Cell:
        def __str__(self):
            events.append("cell")
            return "*"

    conn = layout.connectivity()
    conn.connect(metal, labels)
    conn.connect_explicit(Cell(), ["VDD"])
    assert events == []
    got = conn.nets(metal).net_ids
    assert events == ["cell"]
    np.testing.assert_array_equal(got, _named(_bar_words(metal, labels), [], [("*", ["VDD"])], "TOP"))


def test_first_implicit_encoding_error_precedes_deferred_explicit_cell(tmp_path):
    layout, metal, labels = _Labels._with_labels(tmp_path, "encoding")
    calls = []

    class Cell:
        def __str__(self):
            calls.append("cell")
            raise ValueError("bad explicit cell")

    conn = layout.connectivity()
    conn.connect(metal, labels)
    conn.connect_explicit(Cell(), ["VDD"])
    bad = chr(0xD800)
    conn.connect_implicit(bad)
    with pytest.raises(UnicodeEncodeError) as reference:
        bad.encode("utf-8")
    with pytest.raises(UnicodeEncodeError) as actual:
        conn.extract()
    assert type(actual.value) is type(reference.value) and str(actual.value) == str(reference.value)
    assert calls == []


def test_earlier_deep_preference_still_visits_later_layer(tmp_path, monkeypatch):
    layout = cn.opened(str(tmp_path))
    a, b, _ = cn.layers(layout)
    conn = layout.connectivity()
    conn.connect(a, b)
    events = []

    def prefer(layer):
        events.append(layer)
        if layer is b:
            raise LookupError("second preference")
        return True

    monkeypatch.setattr(flatness, "prefers_deep", prefer)
    with pytest.raises(LookupError, match="^second preference$"):
        conn.extract()
    assert events == [a, b] and conn._labels is None


def test_previous_prefix_and_fallback(tmp_path, monkeypatch):
    layout = cn.opened(str(tmp_path))
    a, b, c = cn.layers(layout)
    netter = layout.connectivity()
    monkeypatch.setattr(flatness, "prefers_deep", lambda _: True)
    netter.connect(a, b)
    netter.extract()
    previous = netter._extension_base()
    netter.connect(b, c)
    pairs = _kernel._stack_declarations(netter)

    def expected(old):
        layers, links = old[:2]
        return (len(layers) <= len(netter._layers) and set(links) <= set(pairs)
                and all(x is y for x, y in zip(layers, netter._layers)))

    for before in [previous, ((b, a), previous[1]), ((), previous[1])]:
        assert netter._extends(before, pairs) == expected(before)
    calls = []
    monkeypatch.setattr(cppnets, "extend_stack_nets", lambda *_: calls.append("extend"))
    netter.extract()
    assert calls == ["extend"] and netter._previous is None
    netter.connect_implicit("V*")
    assert netter._extension_base() is None and not netter._extends(previous, pairs)


def test_flat_spare_after_forget(tmp_path):
    layout = cn.opened(str(tmp_path))
    a = cn.layers(layout)[2].sized(0)
    netter = layout.connectivity()
    netter.connect(a, a)
    netter.extract()
    expected = tuple(np.array(v, copy=True) for v in a._host_row_vertices()[:3])
    saved = netter._live_flat(0)
    assert saved is netter._flat[0]
    assert a.forget()
    live = netter._live_flat(0)
    assert live is (netter._spare[0] if saved is a else saved)
    for got, want in zip(live._host_row_vertices(), expected):
        np.testing.assert_array_equal(got, want)
    assert netter.nets(a).net_ids.tolist() == [0]
