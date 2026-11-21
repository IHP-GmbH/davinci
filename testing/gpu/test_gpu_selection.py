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
"""The selection rule for the OpenCL device proofs.

The GPU tree is ignored in a CPU run. Tests elsewhere marked ``gpu``
are deselected, so neither group adds skipped tests to the CPU run.
"""


class TestTheSelectionRule:
    """What ``--device`` does to collection, asserted not assumed."""

    def test_this_tree_only_runs_on_the_device(self, request,
                                               on_the_gpu):
        """The gpu tree is IGNORED in a cpu run, not skipped."""
        assert request.config.getoption("--device") == "gpu"

    def test_the_gpu_marker_is_declared(self, request):
        """An undeclared marker would be a typo pytest accepts.

        ``--strict-markers`` is in pytest.ini, so this is belt and
        braces -- but the marker is the whole mechanism.
        """
        markers = request.config.getini("markers")
        assert any(m.startswith("gpu:") for m in markers)

    def test_the_run_is_really_set_to_the_gpu(self, on_the_gpu):
        from davinci.settings import settings

        assert settings.device == "gpu"
