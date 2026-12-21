# Davinci
# Copyright (C) 2026  Davinci Authors
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
"""The engine's version -- the ONE place it is written.

`pyproject.toml` reads it for the package metadata (``[tool.setuptools.dynamic]``),
`davinci.__version__` re-exports it, and the documentation's ``conf.py`` reads
this file as text. A release changes this line and nothing else, plus the
matching dated section in ``docs/changelog.rst``.

The string is a PEP 440 version with SemVer meaning: MAJOR.MINOR.PATCH, where
MAJOR changes when a documented command, setting or report format changes
incompatibly, MINOR when commands or settings are added, PATCH for fixes only.
Pre-releases are ``X.Y.ZrcN``; development builds between releases are
``X.Y.Z.devN`` (always below the release they lead to).

This module must stay a single literal assignment: setuptools reads it without
importing the package (which would need the compiled extensions).
"""
__version__ = "1.4.0"
