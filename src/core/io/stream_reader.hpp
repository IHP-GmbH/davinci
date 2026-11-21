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
#include <string>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace davinci::io {

    // HOW THE OPEN HOLDS THE LAYOUT'S BYTES -- the layout image.
    //   Stream  the probe streams the file (a .gz is inflated by it), then
    //           the reader maps a plain file and inflates a .gz again: the
    //           behaviour before the image existed;
    //   Map     the reader maps a plain file (inflates a .gz) FIRST and the
    //           probe walks those bytes: one inflate, no buffered pass;
    //   Copy    as Map, but a plain file is read whole into memory the
    //           process owns (one sequential read) instead of mapped.
    // A process-wide setting, read at each open; the planner chooses it per
    // run from the machine and the file.
    enum class ImageMode : uint8_t { Stream = 0, Map = 1, Copy = 2 };
    void set_image_mode(ImageMode mode) noexcept;
    [[nodiscard]] ImageMode image_mode() noexcept;

    // WHICH IMAGE ONE OPEN SHOULD USE, from the run's own budget -- no fixed
    // share. A compressed file is inflated whole into owned memory in every
    // mode, so Map (inflate once, probe the inflated bytes) is never worse:
    // always Map. A plain file's mapping keeps every page the probe touches
    // resident for the run (measured: basilisk 1.73 GB, max RSS 0.9 GB
    // streamed, 2.5 GB mapped), so it is charged against the budget like any
    // other resident bytes: Map when `file_bytes` fits in `free_bytes` (the
    // run's ceiling less its reserve and the plan's predicted peak), Stream
    // otherwise. Copy is never chosen here (it measured slower than Map at
    // the same memory); it stays a switch. O(1).
    [[nodiscard]] ImageMode choose_image_mode(uint64_t file_bytes, bool compressed,
                                              uint64_t free_bytes) noexcept;

    class StreamReader {
        private:
            uint8_t* m_data = nullptr;
            size_t m_size = 0;
            bool m_is_mmap = false;
            int m_fd = -1;
            std::vector<uint8_t> m_owned_data;

            void release() noexcept;
        public:
            // A .gz is inflated whole into owned memory; a plain file is
            // mapped, or -- `copy` -- read whole into owned memory.
            explicit StreamReader(const std::string& file_path, bool copy = false);
            // Whether the bytes are a mapping of the file (else owned).
            [[nodiscard]] bool mapped() const noexcept { return m_is_mmap; }
            ~StreamReader();

            // Non-copyable
            StreamReader(const StreamReader&) = delete;
            StreamReader& operator=(const StreamReader&) = delete;
            
            // Move-constructible
            // Non-movable: it is only ever held by shared_ptr or
            // unique_ptr, so the handle moves and the object does not.
            StreamReader(StreamReader&&) = delete;
            StreamReader& operator=(StreamReader&&) = delete;

            [[nodiscard]] const uint8_t* data() const;
            [[nodiscard]] size_t size() const;




    };
}
