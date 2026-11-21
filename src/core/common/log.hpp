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

// Permanent run log.
//
// This is PRODUCT OUTPUT, not instrumentation: it reports what the engine
// read, unconditionally, on every run. There is no verbosity switch, because
// there are no switches -- a line that only appears when a flag is set is a
// line nobody sees when it matters.
//
// It goes to STDERR so that a script capturing engine output on stdout is
// unaffected.

namespace davinci::log {

void info(const std::string& message);

// THREE LEVELS, AND THE DIFFERENCE IS WHAT HAPPENED, not how bad it
// sounds:
//
//   info   the engine read something and is telling you what. Every run
//          produces these; they are product output.
//   warn   the engine read something it should not have had to -- a file
//          saying something it cannot mean, geometry enclosing no area,
//          a record not holding what it claimed -- AND CARRIED ON. The
//          result is usable and may not be what the author intended.
//   error  the run is not continuing. Emitted immediately before the
//          throw, so the reason is on the stream even when the exception
//          is swallowed higher up.
//
// All three go to STDERR, tagged, so a script can grep for the tag
// rather than parse prose. There is still no verbosity switch: a line
// that only appears when a flag is set is a line nobody sees when it
// matters.
void warn(const std::string& message);
void error(const std::string& message);

// Digit-grouped integer ("10,277,443"). Read counts are large enough that
// ungrouped digits are genuinely hard to compare at a glance.
[[nodiscard]] std::string count(uint64_t value);

} // namespace davinci::log
