/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include <cstdint>
#include <string>

// Process-wide run settings.
//
// THE ENGINE READS NO ENVIRONMENT VARIABLES. Every value here is set
// explicitly, from Python, before a run starts -- see python/davinci/
// settings.py, which is the user-facing surface and mirrors itself here
// through _core.apply_settings().
//
// The reason is reproducibility: a run's behaviour must be visible in the
// script that produced it. An environment variable set in one shell and not
// another makes two runs of the same script disagree, with nothing in the
// script to explain why, and it cannot be recorded next to the result.
//
// This is also why there are no behaviour switches. Where two
// implementations of the same operation once existed behind a flag, the
// faster one was kept and the flag deleted.

namespace davinci::common {

// Directory for intermediate spill files. Empty means "ask the platform".
//
// Worth setting deliberately: the platform temp directory is a RAM-backed
// tmpfs on many Linux installs, so spilling there consumes the memory the
// spill exists to release.
[[nodiscard]] const std::string& temp_dir();
void set_temp_dir(std::string path);

// ------------------------------------------------------------- findings
//
// WHAT THE READER FOUND THAT THE FILE SHOULD NOT HAVE CONTAINED.
//
// Every one of these parses. That is what makes them worth a policy: a
// malformed record refuses on its own, but a zero-width path, a
// two-point ring and a collinear triangle are all well-formed
// statements of geometry that encloses no area. A reader that carries
// them forward invents shapes; a reader that drops them in silence
// leaves a user comparing against a tool that kept them with no idea
// why the answers differ. Neither is a decision this engine should make
// on the user's behalf, so it is one they set.
enum class Finding : uint8_t {
    // A PATH of zero or negative width. There is nothing to stroke.
    ZeroWidthPath = 0,
    // A ring left with fewer than three points once coincident vertices
    // were stripped. Not a polygon.
    DegenerateRing = 1,
    // Three or more distinct points, all on one line: exact integer area
    // of zero. A polygon by point count and not by area.
    CollinearRing = 2,
    // An XY payload that is not a whole number of eight-byte points. The
    // trailing bytes cannot be completed into a coordinate and are
    // dropped; the element is kept.
    MalformedXy = 3,
    Count = 4
};

// WHAT TO DO ABOUT ONE. The handling of the geometry does not change --
// what each reader already keeps or drops, it goes on keeping or
// dropping. This decides only whether the user hears about it.
enum class Policy : uint8_t {
    // Say nothing. For a corpus known to contain these, where the lines
    // would drown the ones that matter.
    Ignore = 0,
    // One warning per layer per kind, with the count. The default,
    // because silence is how a difference against another tool becomes
    // a week of hunting.
    Warn = 1,
    // Refuse the read. For a flow where the input is supposed to be
    // clean and a finding means something upstream is broken.
    Error = 2
};

[[nodiscard]] Policy policy(Finding finding);

// A set_policy(Finding, Policy) used to sit beside this. It had no
// caller, and it wrote the same global as the integer setter below by a
// different route -- with one fewer range check. Two setters for one
// array is one too many.

// The setter, in integers, for the binding layer. Cython would
// otherwise have to redeclare both enumerations and keep their values in
// step by hand -- two more places for the mapping to drift. Out-of-range
// values are ignored rather than clamped: the python side validates, so
// anything arriving here wrong is a binding bug, and silently applying a
// neighbouring policy would hide it.
void set_finding_policy(int finding, int how);

// The finding's name as the settings surface spells it -- used in the
// message so the line names the switch that silences it.
[[nodiscard]] const char* finding_name(Finding finding);

} // namespace davinci::common
