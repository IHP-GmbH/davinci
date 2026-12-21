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
#include <algorithm>
#include <atomic>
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

    namespace {
        std::atomic<uint8_t> g_image_mode {static_cast<uint8_t>(ImageMode::Stream)};
    }

    void set_image_mode(ImageMode mode) noexcept {
        g_image_mode.store(static_cast<uint8_t>(mode));
    }

    ImageMode image_mode() noexcept {
        return static_cast<ImageMode>(g_image_mode.load());
    }

    ImageMode choose_image_mode(uint64_t file_bytes, bool compressed,
                                uint64_t free_bytes) noexcept {
        if (compressed) return ImageMode::Map;
        return file_bytes <= free_bytes ? ImageMode::Map : ImageMode::Stream;
    }

    StreamReader::StreamReader(const std::string& filepath, bool copy) {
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
        // A forced copy skips the mapping and reads with `fp`, still open.
        if (!copy) {
        fp.reset();
        m_fd = open(filepath.c_str(), O_RDONLY | O_CLOEXEC);
        if (m_fd != -1 && m_size > 0) {
            void* mapped = mmap(nullptr, m_size, PROT_READ, MAP_PRIVATE, m_fd, 0);
            if (mapped != MAP_FAILED) {
                m_data = static_cast<uint8_t*>(mapped);
                m_is_mmap = true;
#if defined(MADV_SEQUENTIAL)
                (void)madvise(mapped, m_size, MADV_SEQUENTIAL);
#endif
                // THE MAPPING HOLDS THE FILE, NOT THE DESCRIPTOR (POSIX mmap:
                // closing it does not unmap). Kept open, every layout alive in
                // the process held one descriptor for its whole life, so a
                // process holding a few hundred layouts (a test worker, a
                // long session) ran out of RLIMIT_NOFILE (EMFILE) while the
                // in-memory caches still had their half of it.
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
        }
#endif

        // One sequential read of the whole file into owned memory.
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

    // The move constructor and move assignment were here. Nothing moved
    // a StreamReader: every construction site is a make_shared or a
    // make_unique, so the object is reached through the pointer and the
    // handle is what moves. Removing them makes the type non-movable,
    // which is a compile error for anyone who needs it back -- not a
    // silent copy.

    const uint8_t* StreamReader::data() const { return m_data; }
    size_t StreamReader::size() const { return m_size; }

}
