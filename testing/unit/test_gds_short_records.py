# Copyright (C) 2026 Davinci contributors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""Short scalar payloads retain state; incomplete libraries are still refused.

Empty records and records missing only their final byte must both be safe.
The short record is repeated just before ENDSTR to exercise the end of the
cell walk. Without ENDSTR/ENDLIB the public open refuses the file before
decoding; exact allocation-end reads are covered by the standalone check.
"""

import struct

import numpy as np
import pytest

import _gdsgen as gds
import davinci

pytestmark = pytest.mark.host

SCALARS = (
    (gds.LAYER, 2), (gds.DATATYPE, 2), (gds.BOXTYPE, 2),
    (gds.PATHTYPE, 2), (gds.WIDTH, 4),
    (gds.BGNEXTN, 4), (gds.ENDEXTN, 4),
)
SHORT_SCALARS = [(record, size) for record, width in SCALARS
                 for size in range(width)]


def _short(record, size):
    """Make an exact payload length, including odd malformed lengths."""
    return struct.pack(">HH", 4 + size, record) + b"\xff" * size


def _path(short=b""):
    """A nonzero path with distinct layer, type, width and extensions."""
    return (gds.rec(gds.PATH)
            + gds.rec(gds.LAYER, gds.i2(7))
            + gds.rec(gds.DATATYPE, gds.i2(3))
            + gds.rec(gds.WIDTH, gds.i4(20))
            + gds.rec(gds.PATHTYPE, gds.i2(4))
            + gds.rec(gds.BGNEXTN, gds.i4(6))
            + gds.rec(gds.ENDEXTN, gds.i4(8))
            + short + gds._xy([(0, 0), (100, 0)]) + gds.rec(gds.ENDEL))


def _body(record, short=b""):
    """Two distant shapes force a sparse footprint for the grid probe."""
    if record == gds.BOXTYPE:
        first = (gds.rec(gds.BOX) + gds.rec(gds.LAYER, gds.i2(7))
                 + gds.rec(gds.BOXTYPE, gds.i2(3)) + short
                 + gds._xy([(0, 0), (100, 0), (100, 20), (0, 20), (0, 0)])
                 + gds.rec(gds.ENDEL))
    else:
        first = _path(short)
    distant = [(1000, 1000), (1010, 1000), (1010, 1010), (1000, 1010)]
    return first + gds.boundary(7, 3, distant)


def _open(tmp_path, name, body):
    """Write and open a complete one-cell library through the public API."""
    path = tmp_path / name
    path.write_bytes(gds.library(gds.structure("TOP", body)))
    return davinci.Layout(str(path))


@pytest.mark.parametrize("record,size", SHORT_SCALARS)
def test_short_geometry_fields_retain_the_previous_value(tmp_path, record, size):
    """Reading across a short field would corrupt its key or path outline."""
    short = _short(record, size)
    layout = _open(tmp_path, "short.gds", _body(record, short) + short)
    clean = _open(tmp_path, "clean.gds", _body(record))
    got = layout.read_layer(7, 3)
    expected = clean.read_layer(7, 3)
    assert got.size == expected.size == 2
    for index in range(2):
        np.testing.assert_array_equal(got.vertices_of(index), expected.vertices_of(index))


@pytest.mark.parametrize("record", [gds.LAYER, gds.TEXTTYPE])
@pytest.mark.parametrize("size", [0, 1])
def test_short_text_fields_retain_the_previous_value(tmp_path, record, size):
    """A damaged duplicate field must keep the label's layer and texttype."""
    short = _short(record, size)
    body = (gds.rec(gds.TEXT) + gds.rec(gds.LAYER, gds.i2(9))
            + gds.rec(gds.TEXTTYPE, gds.i2(5)) + short
            + gds._xy([(12, 34)]) + gds.rec(gds.STRING, b"label")
            + gds.rec(gds.ENDEL) + gds.rec(gds.TEXT) + short)
    layout = _open(tmp_path, "text.gds", body)
    labels = layout.read_labels(9, 5)
    assert labels.size == 1
    assert labels.text_array.text == ["label"]
    np.testing.assert_array_equal(labels.text_array.x, [12])
    np.testing.assert_array_equal(labels.text_array.y, [34])


@pytest.mark.parametrize("record", [gds.LAYER, gds.WIDTH])
def test_a_short_field_at_file_end_is_refused_as_an_incomplete_library(tmp_path, record):
    """A terminal length-four record cannot bypass the existing EOF refusal."""
    path = tmp_path / "unfinished.gds"
    complete = gds.library(gds.structure("TOP", _body(record)))
    # Remove ENDSTR and ENDLIB, leaving the empty scalar as the last record.
    path.write_bytes(complete[:-8] + _short(record, 0))
    with pytest.raises(RuntimeError, match="truncated GDS"):
        davinci.Layout(str(path))


@pytest.mark.parametrize("record,size", SHORT_SCALARS)
def test_short_fields_preserve_the_probe_occupancy_grid(tmp_path, record, size):
    """Two sparse shapes force the probe to walk scalar fields into a grid."""
    from davinci._core import PlacementTree

    short = _short(record, size)
    layout = _open(tmp_path, "grid_short.gds", _body(record, short) + short)
    clean = _open(tmp_path, "grid_clean.gds", _body(record))
    tree = PlacementTree(layout.core)
    clean_tree = PlacementTree(clean.core)
    options = dict(layer_keys=[(7 << 16) | 3], reaches_dbu=[0, 20],
                   fill_min=0.5, large_share=0.0, sprawl_extent=1, grid_tiles=64)
    got = tree.neighbour_checks(**options)
    expected = clean_tree.neighbour_checks(**options)
    assert got["grids"] == expected["grids"] == 1
    assert got["grid_shapes"] == expected["grid_shapes"] == 2
    for name in got:
        if name != "seconds":
            np.testing.assert_array_equal(got[name], expected[name])
