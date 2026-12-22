# SPDX-License-Identifier: GPL-3.0-or-later
"""Via1 rules."""


def run(layers, values):
    """Check the via1 table."""
    metal1 = layers["metal1"]
    via1 = layers["via1"]

    # V1.a: minimum space
    value = values["V1.a"]
    via1.space(value).output("V1.a", f"Min. via1 space: {value} um")

    # V1.b: metal1 must enclose via1. The first check finds a thin enclosure, the second a via
    # outside the metal, which has no metal edge around it to measure.
    value = values["V1.b"]
    text = f"Min. metal1 enclosure of via1: {value} um"
    via1.enclosed(metal1, value).output("V1.b", text)
    (via1 - metal1).output("V1.b", text)
