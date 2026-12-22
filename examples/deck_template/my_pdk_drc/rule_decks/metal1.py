# SPDX-License-Identifier: GPL-3.0-or-later
"""Metal1 rules."""


def run(layers, values):
    """Check the metal1 table."""
    metal1 = layers["metal1"]

    # M1.a: minimum width
    value = values["M1.a"]
    metal1.width(value).output("M1.a", f"Min. metal1 width: {value} um")

    # M1.b: minimum space or notch
    value = values["M1.b"]
    metal1.space(value).output("M1.b", f"Min. metal1 space or notch: {value} um")
