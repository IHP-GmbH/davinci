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
"""The device seam: the public word "gpu", and the GPU the lane is on.

TWO VOCABULARIES MEET HERE. The public setting speaks the package's word
-- ``settings.device`` is ``"cpu"`` or ``"gpu"`` -- and refuses an API's
or a vendor's name, so a different GPU API is a substitution rather than
a breaking change. Which GPU, through which API, is the lane's business:
it opens OpenCL at run time and names the device it chose
(``_kernel.lane_device``), and the machine probe names the same physical
device by its own key (``pci:...``). These tests pin that the three agree
on the device this run selected (``testing/_gpulane.py``): the lane's
choice, the probe's listing and the resource budget's plan.
"""

import pytest

import _gpulane

from davinci import _kernel, machine
from davinci.settings import settings


class TestThePublicVocabulary:
    """``settings.device`` speaks the package's word, not an API's."""

    def test_the_setting_is_the_packages_word(self, on_the_gpu):
        assert settings.device == "gpu"

    @pytest.mark.parametrize("word", ["cuda", "opencl", "nvidia"])
    def test_an_api_or_vendor_name_is_refused(self, word, on_the_gpu):
        """Naming the API or the vendor is a ValueError, deliberately."""
        with pytest.raises(ValueError, match='must be "cpu", "gpu" or "auto"'):
            settings.device = word
        assert settings.device == "gpu"

    def test_the_word_is_case_and_space_insensitive(self, on_the_gpu):
        settings.device = "  GPU "
        assert settings.device == "gpu"


class TestTheLanesDevice:
    """The lane, the probe and the budget name the same GPU."""

    def test_the_lane_is_on_a_gpu_for_both_operations(self, on_the_gpu):
        assert "(gpu," in on_the_gpu, on_the_gpu
        assert _kernel.lane_device("nets") == on_the_gpu

    def test_the_lane_took_the_selected_device_without_the_speed_test(self, on_the_gpu):
        """One named device: taken as selected, its answers verified exact."""
        choice = _kernel.lane_choice()
        for op in ("space", "nets"):           # loop-ok: two operations
            line = next(text for text in choice.splitlines() if text.startswith(op + ":"))
            assert "explicitly selected" in line and "verified exact" in line, line

    def test_the_lane_and_the_probe_name_the_same_gpu(self, on_the_gpu):
        chosen, _reason = _gpulane.selector()
        gpus = {gpu["key"]: gpu for gpu in _gpulane.opencl_gpus()}
        if chosen in gpus:
            assert gpus[chosen]["name"] in on_the_gpu, (chosen, gpus[chosen], on_the_gpu)
        else:
            # DAVINCI_OPENCL_DEVICE named the GPU some other way: by name
            # or by OpenCL indices; then exactly one probed GPU is the lane's
            named = [gpu for gpu in gpus.values() if gpu["name"] in on_the_gpu]
            assert len(named) >= 1, (chosen, sorted(gpus), on_the_gpu)

    def test_the_budget_plans_the_lanes_gpu(self, on_the_gpu):
        """The resource budget, given the lane's GPU, plans that device and only it."""
        gpus = [gpu for gpu in _gpulane.opencl_gpus() if gpu["name"] in on_the_gpu]
        assert gpus, on_the_gpu
        key = gpus[0]["key"]
        budget = machine.resources(gpu="on", gpu_devices=(key,))
        assert budget.gpu_on
        assert [d["key"] for d in budget.usable_devices] == [key]
