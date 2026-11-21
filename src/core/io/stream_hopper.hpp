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

#include <sys/stat.h>
#include <zlib.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// A forward cursor over a layout file, compressed or not.
//
// zlib's gzFile reads a PLAIN file transparently as well as a gzipped one, so
// .gds/.oas and their .gz forms share this single path -- no branch, no second
// implementation to keep in step. Memory is the 32 KiB inflate window plus one
// buffer, whatever the file's size: nothing is ever held.
//
// The cost of compression shows up in skip(): a plain file seeks past a
// payload, a gzipped one must inflate and discard it, because a deflate stream
// cannot be seeked. That is inherent, not an implementation choice -- and it
// is why seekable() exists, so a caller can choose a different strategy rather
// than silently paying for a seek that is really a decompress.
//
// Both probes use this. It lives here because the GDS probe and the OASIS
// probe want exactly the same cursor and differ only in the grammar above it.

namespace davinci::io {

struct GzCloser {
    void operator()(gzFile fp) const noexcept { if (fp) gzclose(fp); }
};

class StreamHopper {
public:
    // Default for a DENSE walk -- one that reads most of what it passes, like
    // the GDS probe scanning XY payloads. A walk that reads a few bytes and
    // then hops a long way wants a SMALL buffer instead: every refill pulls a
    // whole buffer, so a large one turns a seek-past-a-CBLOCK into a read of
    // the block. The OASIS probe passes 8 KiB for exactly that reason, and it
    // is the difference between reading 13.6 MB of a 15 MB file and 1.6 MB.
    static constexpr size_t kDenseBufferBytes = 1u << 20;   // 1 MiB
    static constexpr size_t kHoppingBufferBytes = 1u << 13; // 8 KiB

    explicit StreamHopper(const std::string& path,
                          const char* who = "probe",
                          size_t buffer_bytes = kDenseBufferBytes)
        : m_fp(gzopen(path.c_str(), "rb")), m_buffer_bytes(buffer_bytes) {
        if (!m_fp) {
            throw std::runtime_error(std::string(who) + ": cannot open " + path);
        }
        gzbuffer(m_fp.get(), 256u * 1024u);
        m_buffer.resize(m_buffer_bytes);
        m_seekable = !gzdirect(m_fp.get()) ? false : true;
        // A plain file's size is the hard end of every read, skip and seek;
        // a compressed one's is not known without inflating it, and there
        // the reads themselves stop at the end.
        if (m_seekable) {
            struct stat info {};
            if (stat(path.c_str(), &info) == 0 && info.st_size >= 0) {
                m_size = static_cast<uint64_t>(info.st_size);
            }
        }
    }

    // True when a backward seek is cheap -- i.e. the file is NOT compressed.
    // gzdirect() reports that the stream is being read verbatim.
    [[nodiscard]] bool seekable() const noexcept { return m_seekable; }

    // Bytes left between the cursor and the end of a plain file, or
    // kUnknownSize for a compressed one. A caller about to allocate for a
    // length the file declares checks it against this first.
    static constexpr uint64_t kUnknownSize = UINT64_MAX;
    [[nodiscard]] uint64_t bytes_remaining() const noexcept {
        if (m_size == kUnknownSize) return kUnknownSize;
        return m_position >= m_size ? 0 : m_size - m_position;
    }

    // Read exactly `n` bytes into `dst`. Returns false at end of file (the
    // bytes before it are consumed).
    bool read_exact(void* dst, size_t n) {
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (m_head == m_tail) {
                // BOTH ends reset before the refill: a failed refill used to
                // leave the previous buffer's end in place behind a head of
                // zero, so the next read replayed the buffer from its start
                // -- a walk at end of file re-read the file forever.
                m_head = m_tail = 0;
                if (m_eof) return false;
                const int got = gzread(m_fp.get(), m_buffer.data(),
                                       static_cast<unsigned>(m_buffer_bytes));
                if (got <= 0) {
                    m_eof = true;
                    return false;
                }
                m_tail = static_cast<size_t>(got);
                m_bytes_pulled += m_tail;
            }
            const size_t take = std::min(n, m_tail - m_head);
            std::memcpy(out, m_buffer.data() + m_head, take);
            m_head += take;
            out += take;
            n -= take;
            m_position += take;
        }
        return true;
    }

    [[nodiscard]] bool read_byte(uint8_t& out) { return read_exact(&out, 1); }

    // Skip `n` bytes. Consumes from the buffer first, then seeks -- so a large
    // payload costs a seek on a plain file, never a read.
    //
    // Returns false, with the cursor unmoved, for a skip that would end past
    // a plain file's end or that the seek offset type cannot hold. The second
    // matters on its own: the seek is relative and signed, so a count of 2^63
    // or more read from a file used to become a BACKWARD seek, and a walk
    // that re-read the same record from there never ended.
    bool skip(uint64_t n) {
        const size_t buffered = m_tail - m_head;
        if (n <= buffered) {
            m_head += static_cast<size_t>(n);
            m_position += n;
            return true;
        }
        if (n > kMaxSeekOffset || n > bytes_remaining()) return false;
        n -= buffered;
        m_position += buffered;
        m_head = m_tail = 0;
        if (gzseek(m_fp.get(), static_cast<z_off_t>(n), SEEK_CUR) < 0) {
            return false;
        }
        m_position += n;
        return true;
    }

    // Absolute seek. On a compressed stream this re-inflates from the start
    // when it has to go backwards, so callers should check seekable() first.
    // An offset past a plain file's end, or beyond the seek offset type, is
    // refused (false) before anything moves.
    bool seek_to(uint64_t offset) {
        if (offset > kMaxSeekOffset ||
            (m_size != kUnknownSize && offset > m_size)) {
            return false;
        }
        m_head = m_tail = 0;
        if (gzseek(m_fp.get(), static_cast<z_off_t>(offset), SEEK_SET) < 0) {
            return false;
        }
        m_position = offset;
        m_eof = false;
        return true;
    }

    [[nodiscard]] uint64_t position() const noexcept { return m_position; }

    // Bytes actually pulled from the file. NOT the same as position(): a skip
    // on a plain file seeks, so it advances the position without reading, and
    // reporting position() as "bytes read" would claim the probe read the
    // whole file when it read a fraction of it.
    [[nodiscard]] uint64_t bytes_pulled() const noexcept {
        return m_bytes_pulled;
    }

private:
    // The largest offset a seek can be handed without changing sign.
    static constexpr uint64_t kMaxSeekOffset =
        static_cast<uint64_t>(std::numeric_limits<z_off_t>::max());

    std::unique_ptr<std::remove_pointer_t<gzFile>, GzCloser> m_fp;
    std::vector<uint8_t> m_buffer;
    size_t m_buffer_bytes = kDenseBufferBytes;
    size_t m_head = 0;
    size_t m_tail = 0;
    uint64_t m_position = 0;
    uint64_t m_bytes_pulled = 0;
    uint64_t m_size = kUnknownSize;
    bool m_seekable = true;
    // Set once a refill finds nothing; cleared by a seek. zlib is not asked
    // again after it has said the stream ended.
    bool m_eof = false;
};

} // namespace davinci::io
