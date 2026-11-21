// SPDX-License-Identifier: GPL-3.0-or-later
// This program is free software under version 3 or later of the GNU General Public License.
// It is distributed without any warranty; see <https://www.gnu.org/licenses/>.
#pragma once
#include <cstdio>
#include <string>
#include <vector>
#include <unistd.h>

namespace davinci::machine::detail {
// Publish complete text using an exclusively created sibling file; unlink only our own file on failure.
inline bool publish_file(const std::string& path, const std::string& text) {
    std::string pattern = path + ".tmp.XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    const int fd = ::mkstemp(name.data());
    if (fd < 0) return false;
    std::FILE* file = ::fdopen(fd, "wb");
    if (!file) { ::close(fd); ::unlink(name.data()); return false; }
    const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    const bool closed = std::fclose(file) == 0;
    if (!written || !closed || ::rename(name.data(), path.c_str()) != 0) {
        ::unlink(name.data());
        return false;
    }
    return true;
}
}  // namespace davinci::machine::detail
