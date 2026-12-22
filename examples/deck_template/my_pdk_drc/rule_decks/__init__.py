# SPDX-License-Identifier: GPL-3.0-or-later
"""The rule tables. Add a new table here, and the runner finds it."""
from . import metal1, via1

#: name for --table -> module with a run(layers, values) function
TABLES = {
    "metal1": metal1,
    "via1": via1,
}
