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
    
    class StreamReader {
        private:
            uint8_t* m_data = nullptr;
            size_t m_size = 0;
            bool m_is_mmap = false;
            int m_fd = -1;
            std::vector<uint8_t> m_owned_data;

            void release() noexcept;
        public:
            explicit StreamReader(const std::string& file_path);
            ~StreamReader();

            // Non-copyable
            StreamReader(const StreamReader&) = delete;
            StreamReader& operator=(const StreamReader&) = delete;
            
            // Move-constructible
            StreamReader(StreamReader&& other) noexcept;
            StreamReader& operator=(StreamReader&& other) noexcept;

            [[nodiscard]] const uint8_t* data() const;
            [[nodiscard]] size_t size() const;

    };
}