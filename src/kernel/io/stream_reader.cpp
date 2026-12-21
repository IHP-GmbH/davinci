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

#include <io/stream_reader.hpp>
#include <io/gzip_utils.hpp>
#include <stdexcept>
#include <cstdio>
#include <fcntl.h>
#include <memory>
#include <utility>

#if defined(__unix__) || defined(__APPLE__) || defined(__linux__)
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
    #define HAS_MMAP 1
#else
    #define HAS_MMAP 0
#endif

namespace davinci::io {

    StreamReader::StreamReader(const std::string& filepath) {
        if (has_gzip_magic(filepath)) {
            m_owned_data = inflate_gzip_file(filepath);
            m_size = m_owned_data.size();
            m_data = m_owned_data.empty() ? nullptr : m_owned_data.data();
            return;
        }

        struct FileCloser {
            void operator()(FILE* file) const noexcept {
                if (file != nullptr) fclose(file);
            }
        };
        using FileHandle = std::unique_ptr<FILE, FileCloser>;
        FileHandle fp(fopen(filepath.c_str(), "rb"));
        if (!fp) throw std::runtime_error("StreamReader: Failed to open " + filepath);
        if (fseek(fp.get(), 0, SEEK_END) != 0) {
            throw std::runtime_error("StreamReader: Failed to seek " + filepath);
        }
        const long file_size = ftell(fp.get());
        if (file_size < 0) {
            throw std::runtime_error("StreamReader: Failed to determine size of " + filepath);
        }
        m_size = static_cast<size_t>(file_size);
        rewind(fp.get());

#if HAS_MMAP
        fp.reset();
        m_fd = open(filepath.c_str(), O_RDONLY | O_CLOEXEC);
        if (m_fd != -1 && m_size > 0) {
            void* mapped = mmap(nullptr, m_size, PROT_READ, MAP_PRIVATE, m_fd, 0);
            if (mapped != MAP_FAILED) {
                m_data = static_cast<uint8_t*>(mapped);
                m_is_mmap = true;
                // The mapping holds the file (or the in-memory cache), not the
                // descriptor: closed here, a reader kept alive costs no
                // descriptor (src/core/io/stream_reader.cpp says why).
                close(m_fd);
                m_fd = -1;
                return;
            }
        }
        if (m_fd != -1) {
            close(m_fd);
            m_fd = -1;
        }
        // Fallback to standard read if mmap fails
        fp.reset(fopen(filepath.c_str(), "rb"));
        if (!fp) throw std::runtime_error("StreamReader: Failed to reopen " + filepath);
#endif

        m_owned_data.resize(m_size);
        if (m_size > 0 && fread(m_owned_data.data(), 1, m_size, fp.get()) != m_size) {
            throw std::runtime_error("StreamReader: Failed to read content");
        }
        m_data = m_owned_data.empty() ? nullptr : m_owned_data.data();
    }

    StreamReader::~StreamReader() {
        release();
    }

    void StreamReader::release() noexcept {
#if HAS_MMAP
        if (m_is_mmap && m_data != nullptr && m_size > 0) {
            munmap(m_data, m_size);
        }
        if (m_fd != -1) {
            close(m_fd);
        }
#endif
        m_owned_data.clear();
        m_data = nullptr;
        m_size = 0;
        m_is_mmap = false;
        m_fd = -1;
    }

    StreamReader::StreamReader(StreamReader&& other) noexcept 
        : m_data(std::exchange(other.m_data, nullptr)),
          m_size(std::exchange(other.m_size, 0)),
          m_is_mmap(std::exchange(other.m_is_mmap, false)),
          m_fd(std::exchange(other.m_fd, -1)),
          m_owned_data(std::move(other.m_owned_data)) {
        if (!m_is_mmap) {
            m_data = m_owned_data.empty() ? nullptr : m_owned_data.data();
        }
    }

    StreamReader& StreamReader::operator=(StreamReader&& other) noexcept {
        if (this != &other) {
            release();
            m_data = std::exchange(other.m_data, nullptr);
            m_size = std::exchange(other.m_size, 0);
            m_is_mmap = std::exchange(other.m_is_mmap, false);
            m_fd = std::exchange(other.m_fd, -1);
            m_owned_data = std::move(other.m_owned_data);
            if (!m_is_mmap) {
                m_data = m_owned_data.empty() ? nullptr : m_owned_data.data();
            }
        }
        return *this;
    }

    const uint8_t* StreamReader::data() const { return m_data; }
    size_t StreamReader::size() const { return m_size; }
}