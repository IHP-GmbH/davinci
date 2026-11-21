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
"""The finding policies: what the reader says when a file is not clean.

FOUR THINGS A READ CAN FIND that the file should not have contained, and
every one of them PARSES. That is what makes them worth a policy rather
than an exception: a malformed record refuses on its own, but a
zero-width path, a two-point ring and a collinear triangle are all
well-formed statements of geometry that encloses no area.

    settings.on_zero_width_path   a PATH with nothing to stroke
    settings.on_degenerate_ring   under three points once deduplicated
    settings.on_collinear_ring    three or more points, exact area zero
    settings.on_malformed_xy      an XY that is not whole points

    "ignore"  nothing reported
    "warn"    one line per layer per kind, with the count -- the default
    "error"   the read stops

THE POLICY DOES NOT CHANGE THE GEOMETRY. What each reader already keeps
or drops it goes on keeping or dropping; the policy decides only whether
anybody hears about it. That separation is asserted here, because a
setting that quietly changed what was read would be a far larger thing
than a setting that changes what is printed.
"""

import pytest

from davinci.settings import (ERROR, FINDINGS, IGNORE, POLICIES, WARN,
                              settings)

ATTRS = [f"on_{name}" for name in FINDINGS]


@pytest.fixture
def clean():
    """Restore every policy afterwards.

    Yields
    ------
    None
        The settings object is process-wide, so a test that changed one
        and did not put it back would decide the next test's behaviour.
    """
    before = {a: getattr(settings, a) for a in ATTRS}
    yield
    for a, v in before.items():
        setattr(settings, a, v)


class TestVocabulary:
    """The three words, and the four things they apply to."""

    def test_four_findings(self):
        assert len(FINDINGS) == 4

    def test_the_order_is_the_engine_s(self):
        """It crosses the boundary as an ORDINAL, not a name.

        ``apply_settings`` sends a list indexed by ``common::Finding``,
        so reordering this tuple silently reassigns every policy to the
        wrong finding. Nothing else would notice.
        """
        assert FINDINGS == ("zero_width_path", "degenerate_ring",
                            "collinear_ring", "malformed_xy")

    def test_three_policies_in_engine_order(self):
        assert POLICIES == (IGNORE, WARN, ERROR)
        assert POLICIES.index(IGNORE) == 0
        assert POLICIES.index(WARN) == 1
        assert POLICIES.index(ERROR) == 2

    def test_every_finding_has_a_setting(self):
        for attr in ATTRS:
            assert hasattr(settings, attr)


class TestDefaults:
    """Warn, on all four."""

    @pytest.mark.parametrize("attr", ATTRS)
    def test_default_is_warn(self, attr):
        """Silence is how a difference against another tool becomes a
        week of hunting; refusing outright would make a corpus with one
        stray centreline unreadable. Warn is the only default that is
        neither."""
        assert getattr(settings, attr) == WARN


class TestAssignment:
    """Setting one, and refusing a value that is not a policy."""

    @pytest.mark.parametrize("attr", ATTRS)
    @pytest.mark.parametrize("policy", POLICIES)
    def test_every_pairing_is_accepted(self, clean, attr, policy):
        setattr(settings, attr, policy)
        assert getattr(settings, attr) == policy

    @pytest.mark.parametrize("attr", ATTRS)
    def test_case_and_padding_are_forgiven(self, clean, attr):
        setattr(settings, attr, "  ERROR  ")
        assert getattr(settings, attr) == ERROR

    @pytest.mark.parametrize("attr", ATTRS)
    def test_an_unknown_policy_refuses(self, clean, attr):
        """And the message LISTS the three.

        A typo that silently did nothing would leave the user believing
        they had turned a finding into an error when they had not --
        which is worse than the finding.
        """
        with pytest.raises(ValueError) as caught:
            setattr(settings, attr, "silent")
        text = str(caught.value)
        assert attr in text
        for p in POLICIES:
            assert repr(p) in text

    @pytest.mark.parametrize("bad", [None, 1, True, "", "warning", "errors"])
    def test_near_misses_refuse(self, clean, bad):
        with pytest.raises(ValueError):
            settings.on_zero_width_path = bad

    def test_the_four_are_independent(self, clean):
        """One policy per finding, not one for all of them."""
        settings.on_zero_width_path = IGNORE
        settings.on_collinear_ring = ERROR
        assert settings.on_zero_width_path == IGNORE
        assert settings.on_collinear_ring == ERROR
        assert settings.on_degenerate_ring == WARN
        assert settings.on_malformed_xy == WARN


class TestItReachesTheEngine:
    """Assignment must push, or the setting is decoration."""

    def test_setting_one_pushes(self, clean, monkeypatch):
        """``_push`` mirrors into the native engine on every assignment.

        Without it a policy set after the extension loaded would apply
        to nothing, and the failure would be invisible: the read would
        simply behave as it did before.
        """
        # Settings uses __slots__, so the instance cannot take a stand-in
        # attribute; the CLASS can. Patching there also proves the call
        # goes through the normal method rather than a bound copy.
        seen = []
        monkeypatch.setattr(type(settings), "_push",
                            lambda self: seen.append(1))
        settings.on_collinear_ring = ERROR
        assert seen == [1]

    def test_the_ordinals_are_what_cross(self, clean, monkeypatch):
        """Names stay on this side of the boundary.

        The engine numbers its enum; sending strings would mean a second
        copy of the mapping in the binding, and two copies of a mapping
        is how they drift.
        """
        import davinci._core as core

        captured = {}
        monkeypatch.setattr(
            core, "apply_settings",
            lambda **kw: captured.update(kw), raising=False)
        settings.on_zero_width_path = IGNORE
        settings.on_malformed_xy = ERROR
        assert captured["findings"] == [0, 1, 1, 2]

    def test_a_missing_extension_costs_nothing(self, clean, monkeypatch):
        """Settings must be usable before the engine is built."""
        import davinci._core as core

        monkeypatch.delattr(core, "apply_settings", raising=False)
        settings.on_degenerate_ring = IGNORE
        assert settings.on_degenerate_ring == IGNORE


@pytest.mark.usefixtures("layouts")
class TestAgainstRealFindings:
    """The fixtures that actually contain each finding.

    ``degenerate.gds`` was built for exactly this: a two-point ring, a
    one-point ring, a ring of identical points, a collinear triple and a
    zero-width path, all in one cell. ``odd_xy.gds`` carries an XY of
    twenty bytes -- two points and four left over.
    """

    def test_ignore_reads_without_complaint(self, clean, opened):
        settings.on_zero_width_path = IGNORE
        settings.on_degenerate_ring = IGNORE
        assert opened("degenerate").read_layer(2, 0).size == 0

    def test_warn_reads_and_still_answers(self, clean, opened):
        """A warning is not a refusal: the geometry that survived is
        still returned, and the count is still right."""
        settings.on_zero_width_path = WARN
        assert opened("degenerate").read_layer(1, 4).size == 1

    def test_error_stops_the_read(self, clean, opened):
        """The zero-width path on 2/0 is the only thing on that layer."""
        settings.on_zero_width_path = ERROR
        with pytest.raises(RuntimeError, match="zero_width_path"):
            opened("degenerate").read_layer(2, 0)

    def test_the_error_names_the_setting_that_caused_it(self, clean, opened):
        """So the message carries its own way out."""
        settings.on_degenerate_ring = ERROR
        with pytest.raises(RuntimeError) as caught:
            opened("degenerate").read_layer(1, 0)
        text = str(caught.value)
        assert "on_degenerate_ring" in text
        assert "warn" in text and "ignore" in text

    def test_a_clean_layer_never_raises(self, clean, opened):
        """Error is a policy on FINDINGS, not on reading.

        Turning all four to error must leave a well-formed layout
        completely readable -- otherwise the setting is unusable on
        anything but a corpus nobody has.
        """
        for attr in ATTRS:
            setattr(settings, attr, ERROR)
        assert opened("hier").read_layer(8, 0).size > 0

    def test_only_the_finding_that_fired_is_reported(self, clean, opened):
        """Erroring on one finding must not error on another's layer."""
        settings.on_malformed_xy = ERROR
        settings.on_zero_width_path = IGNORE
        assert opened("degenerate").read_layer(2, 0).size == 0

    def test_the_collinear_finding_fires(self, clean, opened):
        """Counted on BOTH sides, so the policy fires on either format.

        It was worth counting on both even while they disagreed about
        what to do with the ring -- that is how the disagreement became
        reportable rather than surfacing as an unexplained polygon-count
        difference between two spellings of one design.
        """
        settings.on_collinear_ring = ERROR
        with pytest.raises(RuntimeError, match="collinear_ring"):
            opened("degenerate").read_layer(1, 3)

    def test_the_two_readers_agree_about_it(self, clean, opened):
        """One design, two formats, one polygon count.

        The regression this settles: the GDS reader kept a zero-area
        ring and the OASIS reader dropped it, silently, with nothing but
        a cross-format comparison able to notice.
        """
        settings.on_collinear_ring = IGNORE
        assert opened("degenerate").read_layer(1, 3).size == 0
        assert opened("oas_degenerate").read_layer(3, 0).size == 0
