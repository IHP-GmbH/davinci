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
"""Registered selection and ring handoff: the native paths against the 67173255 bodies.

The selection's row composition, a reference's flatten and the drawn edges run natively; the
preserved base bodies (``_select_rows``, ``_flatten_reference``, ``_rings_to_layer``) are not reached
by any public path. Each oracle below is the 67173255 body, copied verbatim.
"""

from copy import deepcopy

import numpy as np
import pytest

import davinci
from davinci._command_bodies import builders as builder_bodies
from davinci._command_bodies import layer as layer_bodies
from test_cpproute_distance import write_scene


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """The distance differentials' scene: boxes, slopes and a holed ring."""
    return write_scene(str(tmp_path_factory.mktemp("sp05") / "scene.gds"))


@pytest.fixture
def unreached(monkeypatch):
    """Make every preserved base body fail if a public path reaches it."""
    def refuse(*args, **kwargs):
        raise AssertionError("a preserved base body ran")

    monkeypatch.setattr(layer_bodies, "_select_rows", refuse)
    monkeypatch.setattr(layer_bodies, "_flatten_reference", refuse)
    monkeypatch.setattr(builder_bodies.PolygonBuildMixin, "_rings_to_layer", refuse)


def base_select_rows(layer, rows):
    """67173255 ``_command_bodies/layer.py:26-55``, verbatim."""
    from davinci import _kernel
    from davinci._hostforms import host_check_rings
    if layer._index_ref is None:
        base_id = layer._require_registered()
        within = host_check_rings(rows, layer.size, "select")
        return base_id, within, within
    within = host_check_rings(rows, int(layer._index_ref.shape[0]), "select")
    index = _kernel.facade_column(layer._index_ref, "int64", rows=within)
    return layer._ref_base_id, within, index


def base_flatten_rows(layer):
    """The stream 67173255's ``_flatten_reference`` handed ``from_rings`` (lines 92-95), and its props."""
    x, y, sizes, _ = layer.row_vertices()
    return (np.asarray(x), np.asarray(y), np.asarray(sizes)), deepcopy(layer._props)


def rows_of(layer):
    """A layer's rows as plain lists, for exact comparison."""
    return [np.asarray(column).tolist() for column in layer.row_vertices()[:3]]


def owner_rows(owner, index):
    """The owner's rings at the given positions, gathered in order."""
    x, y, sizes, offsets = (np.asarray(c) for c in owner.row_vertices())
    picked = [(x[offsets[i]:offsets[i + 1]], y[offsets[i]:offsets[i + 1]], sizes[i]) for i in index]
    return [np.concatenate([p[0] for p in picked]).tolist() if picked else [],
            np.concatenate([p[1] for p in picked]).tolist() if picked else [],
            [int(p[2]) for p in picked]]


@pytest.mark.parametrize("number", [1, 3])
@pytest.mark.parametrize("rows", [[], [0], [0, 2], [1, 2, 3]])
def test_a_selection_composes_onto_its_owner_as_the_base_did(scene, number, rows, unreached):
    owner = davinci.Layout(scene).read_layer(number, 0)
    _, within, index = base_select_rows(owner, [r for r in rows if r < owner.size])
    assert np.asarray(within).tolist() == np.asarray(index).tolist()
    first = owner.select(list(range(owner.size))[::2])
    for receiver in (owner, first):
        wanted = [r for r in rows if r < receiver.size]
        got = receiver.select(wanted)
        assert got.size == len(wanted)
        assert rows_of(got) == owner_rows(receiver, wanted)


def base_checked_rows(rows, size, where):
    """67173255 ``_port_p8_cmds.py:857-880``, verbatim: the public select's first check."""
    import numpy as np

    from davinci import _kernel

    if isinstance(rows, (list, tuple)) and not rows:
        return _kernel.facade_sequence(0)
    raw = np.asarray(rows.cpu().numpy() if hasattr(rows, "cpu") else rows)
    if raw.ndim != 1:
        species = "a 1-D index array" if where == "output" else "a one-dimensional index array"
        raise ValueError(f"{where}: rows must be {species}")
    if raw.size == 0 and where == "select":
        return _kernel.facade_sequence(0)
    if raw.dtype.kind not in "iu" or (where == "select" and raw.dtype.name == "uint64"):
        raise TypeError(f"{where}: rows must use an integer dtype (integer index positions)")
    try:
        return _kernel.facade_checked_rows(raw, size)
    except (IndexError, OverflowError) as exc:
        raise ValueError("rows must lie inside the layer") from exc


@pytest.mark.parametrize("bad", [[-1], [10**6], [[0]], [0.5], np.array([1], np.uint64)])
def test_a_refused_selection_keeps_the_base_error(scene, bad):
    owner = davinci.Layout(scene).read_layer(1, 0)
    with pytest.raises((TypeError, ValueError, IndexError)) as want:
        base_checked_rows(bad, owner.size, "select")
    with pytest.raises(type(want.value)) as got:
        owner.select(bad)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("number", [1, 3])
def test_a_flat_reference_flattens_to_its_own_rows(scene, number, unreached):
    owner = davinci.Layout(scene).read_layer(number, 0)
    reference = owner.select([0] if owner.size else [])
    (x, y, sizes), props = base_flatten_rows(reference)
    flat = reference.flatten()
    assert rows_of(flat) == [x.tolist(), y.tolist(), sizes.tolist()]
    assert flat._lay_type == "polygon" and (props is None) == (flat._props is None)


@pytest.mark.parametrize("number", [1, 3, 99])
def test_the_drawn_edges_are_the_base_answer(scene, number, unreached):
    from davinci._native_builders import drawn_edges

    layer = davinci.Layout(scene).read_layer(number, 0)
    got = layer.edges()
    want = drawn_edges(layer)[1:]
    assert len(got) == 4
    for column, expected in zip(got, want):
        column, expected = np.asarray(column), np.asarray(expected)
        assert column.dtype == expected.dtype and column.tolist() == expected.tolist()
    if layer.size:
        assert np.asarray(got[0]).dtype in (np.int32, np.int64)


def test_generated_rings_register_without_the_base_handoff(scene, unreached):
    owner = davinci.Layout(scene).read_layer(1, 0)
    x, y, sizes, _ = owner.row_vertices()
    built = type(owner).from_rings(owner, np.asarray(x), np.asarray(y), np.asarray(sizes))
    assert built.size == owner.size and rows_of(built) == rows_of(owner)
