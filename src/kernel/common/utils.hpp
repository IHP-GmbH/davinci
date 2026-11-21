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
#include "common/debug.hpp"
#include <fstream>
#include <string>
#include <unistd.h>

namespace davinci::debug {
    inline size_t get_current_rss_kb() {
        std::ifstream status("/proc/self/status");
        std::string line;
        while (std::getline(status, line)) {
            if (line.substr(0, 6) == "VmRSS:") {
                size_t first_digit = line.find_first_of("0123456789");
                size_t last_digit = line.find_last_of("0123456789");
                return std::stoul(line.substr(first_digit, last_digit - first_digit + 1));
            }
        }
        return 0;
    }

    inline void log_mem(const std::string& label) {
        DAVINCI_DBGF("[MEM-DEBUG] %-35s : %10.2f MB\n",
               label.c_str(),
               get_current_rss_kb() / 1024.0);
    }
}