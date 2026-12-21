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
"""The placed labels, the kept flatten plan and the compose against the reference bodies (67173255).

``host_flatten_labels`` gathered the labels' points and owners in NumPy-side calls and expanded
them through the placement tree; it now places them in one native call (``_place_label_points``,
ported earlier), and ``flatten_labels`` refuses through ``_require_label_placement`` with the
base's text. The ``layer.py`` bodies of this package are interface: ``_plan_at_run_width`` tests
one column's width, ``keep_plan`` sets a slot, ``Layer.multiplicity`` caches one native answer,
``Layer._flatten_plan`` builds the plan once and keeps it, ``Layer._flatten_compose`` expands the
rows through the native tree. Each body is compared with its 67173255 body, copied verbatim, on
labelled fixtures (labels outside the drawn frame, a label-only cell, labels off the quarter
turn, two tops), the row subsets they are asked for, and hierarchical reads.
"""
import numpy as np
import pytest

from davinci import _kernel, flatness
from davinci.layout import Layout

pytestmark = pytest.mark.usefixtures("layouts")


def base_host_flatten_labels(layer, rows):
    """``host_flatten_labels`` at 67173255, verbatim."""
    from davinci.layout import design_is_flat
    from davinci.placement import _host_column, can_flatten_natively, layout_tree
    arr = layer.text_array
    idx = np.asarray(rows, dtype=np.int64)
    px = _kernel.facade_numpy_take(arr.x, idx)
    py = _kernel.facade_numpy_take(arr.y, idx)
    n = int(idx.shape[0])
    source = _kernel.facade_sequence(n, increment=True)
    if layer._layout is None or design_is_flat(layer._layout) or not n:
        return px, py, source
    if not can_flatten_natively(layer._layout):
        return None
    owner = _kernel.facade_numpy_take(_host_column(arr.cell_trans_id), idx, "uint32")
    sizes = _kernel.facade_sequence(n, value=1)
    _sizes, qx, qy, src = layout_tree(layer._layout).expand(
        np.ascontiguousarray(px), np.ascontiguousarray(py), source,
        sizes, np.ascontiguousarray(owner), with_source=True, host=True)
    return qx, qy, src


def base_flatten_compose(self, plan, memory_slab=None, device=None, with_source=False):
    """``Layer._flatten_compose`` at 67173255, verbatim."""
    from davinci._kernel import facade_column
    from davinci.placement import _memory_box_bytes, layout_tree
    from davinci.settings import settings

    self._at_run_width()
    x, y, sizes, offsets = self._host_row_vertices()
    answer = layout_tree(self._layout).expand(
        x, y, offsets[:-1], sizes, self.polygon_array.cell_trans_id,
        with_source=with_source, threads=settings.threads or 1, host=True,
        budget=_memory_box_bytes())
    return tuple(facade_column(c) for c in answer)  # loop-ok: output columns


def columns(found):
    return None if found is None else [np.asarray(c).tolist() for c in found]  # loop-ok: three columns


def outcome(call, *args):
    """A call's placed columns, or its error's class and text (a row the chosen top never reaches)."""
    try:
        return columns(call(*args))
    except Exception as failure:  # the refusals compared, class and text
        return "raised", type(failure).__name__, str(failure)


LABELLED = (("labelled_extent", "TOP"), ("labelled_extent", "OTHER"), ("label_only_cell", "TOP"),
            ("labelled_skew", None), ("skew_sub_tops", "PIN"), ("skew_sub_tops", "TOP"))


@pytest.mark.parametrize("name, top", LABELLED)
def test_the_placed_labels_match_the_reference(layouts, name, top):
    layout = Layout(layouts[name], top_cell=top) if top else Layout(layouts[name])
    for lay, texttype in layout.core.label_layers:  # loop-ok: label layers
        labels = layout.read_labels(int(lay), int(texttype))
        n = int(labels.text_array.x.size)
        for rows in (list(range(n)), list(range(n))[::-1], [], list(range(0, n, 2))):  # loop-ok: row sets
            want = outcome(base_host_flatten_labels, labels, rows)
            assert outcome(flatness.host_flatten_labels, labels, rows) == want, (name, top, lay, texttype, rows)
            assert outcome(flatness.flatten_labels, labels, rows) == want


@pytest.mark.parametrize("name, top, label_layer, placed", [
    ("labelled_extent", "TOP", (5, 0), [(950, 1300)]), ("labelled_extent", "TOP", (63, 63), [(-200, 1050)]),
    ("labelled_extent", "OTHER", (5, 0), [(-5000, -5000)]), ("labelled_extent", "OTHER", (63, 63), []),
    ("skew_sub_tops", "PIN", (5, 0), [(-40, 400), (1000, 0)])])
def test_a_label_the_chosen_top_never_places_has_no_image(layouts, name, top, label_layer, placed):
    labels = Layout(layouts[name], top_cell=top).read_labels(*label_layer)
    n = int(labels.text_array.x.size)
    px, py, src = flatness.flatten_labels(labels, np.arange(n, dtype=np.int64))
    assert sorted(zip(np.asarray(px).tolist(), np.asarray(py).tolist())) == placed
    assert len(np.asarray(src)) == len(placed) and all(0 <= s < n for s in np.asarray(src).tolist())


@pytest.mark.parametrize("name", ["hier", "nest", "mirrorall", "twins", "skew", "frac_mag", "flat"])
def test_the_plan_multiplicity_and_compose_match_the_reference(layouts, name):
    from davinci.layer import _plan_at_run_width, keep_plan

    layout = Layout(layouts[name])
    for lay, dt in layout.core.layers:  # loop-ok: layers
        layer = layout.read_layer(int(lay), int(dt))
        plan = layer._flatten_plan()
        assert layer._flatten_plan() is plan  # built once, kept
        assert _plan_at_run_width(plan, layer._layout) is plan
        assert _plan_at_run_width(None, layer._layout) is None
        keep_plan(layer, None)
        assert layer._plan is None
        assert layer._flatten_plan() is not plan  # rebuilt once cleared
        mult = layer.multiplicity  # a property: cached on the layer
        assert layer.multiplicity is mult and mult.dtype == np.int64
        for with_source in (False, True):  # loop-ok: both forms
            got = layer._flatten_compose(plan, with_source=with_source)
            want = base_flatten_compose(layer, plan, with_source=with_source)
            assert [np.asarray(c).tolist() for c in got] == [np.asarray(c).tolist() for c in want]  # loop-ok
