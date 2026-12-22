# SPDX-License-Identifier: GPL-3.0-or-later
"""The layers of the technology: the only file that knows layer numbers."""

#: name -> (GDS layer, GDS datatype)
LAYERS = {
    "metal1": (8, 0),
    "via1": (19, 0),
}


def read_layers(layout):
    """Read every layer once, merged. A layer the design does not use is empty."""
    return {name: layout.read_layer(*numbers).merged() for name, numbers in LAYERS.items()}
