// Davinci
// Copyright (C) 2026  Davinci Authors
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//
// Compile-time debug/diagnostic switch for the davinci C++ core.
//
// Diagnostic output (timing, tiling maps, progress, memory notes) is emitted
// ONLY when the extension is compiled with -DDAVINCI_DEBUG. setup.py adds that
// flag automatically when the environment variable DAVINCI_DEBUG is set at build
// time -- so the switch is decided in the *compilation process*. Without it, the
// macros below expand to nothing and cost zero at runtime.
//
// Usage:
//   #include "common/debug.hpp"
//   DAVINCI_DBG(std::cerr << "[tiling] grid " << nx << "x" << ny << "\n");
//   DAVINCI_DBGF("[Tiling] Grid: %d x %d tiles\n", nx, ny);   // printf-style
//   #if DAVINCI_DEBUG_ENABLED
//       ... expensive diagnostic-only computation ...
//   #endif
#pragma once

#ifdef DAVINCI_DEBUG
#  include <cstdio>
#  define DAVINCI_DEBUG_ENABLED 1
#  define DAVINCI_DBG(stmt)  do { stmt; } while (0)
#  define DAVINCI_DBGF(...)  do { std::printf(__VA_ARGS__); } while (0)
#else
#  define DAVINCI_DEBUG_ENABLED 0
#  define DAVINCI_DBG(stmt)  do { } while (0)
#  define DAVINCI_DBGF(...)  do { } while (0)
#endif
