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

// The validated cache directory must survive a rename and symlink substitution.
#include "checks/lane/cache.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>

// Replace the validated pathname and publish through the retained handle. O(one file).
int main(int argc, char** argv) {
    using namespace davinci::checks::lane;
    assert(argc == 2);
    const std::string root = argv[1], path = root + "/cache", moved = root + "/moved", other = root + "/other";
    std::string why;
    auto directory = prepare_cache(path, why);
    assert(directory);
    std::filesystem::create_directory(other);
    chmod(other.c_str(), 0777);
    std::filesystem::rename(path, moved);
    std::filesystem::create_directory_symlink(other, path);
#ifdef TEST_OLD_CACHE_API
    const bool written = write_private_cache(path + "/result", "answer");
#else
    const bool written = write_private_cache(directory, "result", "answer");
#endif
    const bool redirected = std::filesystem::exists(other + "/result");
    std::cerr << "written=" << written << " redirected=" << redirected << std::endl;
    assert(written && !redirected && std::filesystem::exists(moved + "/result"));
}
