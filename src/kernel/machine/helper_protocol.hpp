// SPDX-License-Identifier: GPL-3.0-or-later
// This program is free software under version 3 or later of the GNU General Public License.
// It is distributed without any warranty; see <https://www.gnu.org/licenses/>.
#pragma once
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include "machine/machine_profile.hpp"

namespace davinci::machine::detail {
// A local, same-image protocol; only scalar values and length-delimited arrays cross exec.
class TaskWriter {
    std::size_t limit_;
public:
    std::string data;
    // Set the total request bound before copying any caller array.
    explicit TaskWriter(std::size_t limit=1u<<20) : limit_(limit) {}
    // Append checked bytes, refusing oversized requests before reading the source.
    void bytes(const void* p,std::size_t n) {
        if(n>limit_-data.size()) throw std::length_error("helper request exceeds allowance");
        if(n) data.append(static_cast<const char*>(p),n);
    }
    // Scalars contain no ownership or process-relative addresses.
    template<class T> void scalar(const T& value) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        bytes(&value,sizeof(value));
    }
    // Encode a bounded string with its byte length.
    void text(const std::string& value) {scalar(value.size());bytes(value.data(),value.size());}
    // Encode an array after checked multiplication and before any input access.
    template<class T> void array(const T* p,std::size_t n) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        if(n>(limit_-data.size())/sizeof(T)) throw std::length_error("helper array exceeds allowance");
        scalar(n);bytes(p,n*sizeof(T));
    }
};

// Decode into owned, aligned storage; malformed sizes cannot allocate beyond the request.
class TaskReader {
    const std::string& data_;
    std::size_t at_=0;
public:
    // Borrow the bounded request for this decoder's lifetime.
    explicit TaskReader(const std::string& data) : data_(data) {}
    // Read exactly one field without unaligned typed access.
    void bytes(void* p,std::size_t n) {
        if(n>data_.size()-at_) throw std::invalid_argument("truncated helper request");
        if(n) std::memcpy(p,data_.data()+at_,n);
        at_+=n;
    }
    // Recover a fixed-width value from the same executable image.
    template<class T> T scalar() {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        T value{};bytes(&value,sizeof(value));return value;
    }
    // Recover a string only after checking the remaining request extent.
    std::string text() {
        const auto n=scalar<std::size_t>();
        if(n>data_.size()-at_) throw std::invalid_argument("invalid helper string");
        std::string value(data_.data()+at_,n);at_+=n;return value;
    }
    // Recover an aligned array only after checking its complete byte extent.
    template<class T> std::vector<T> array() {
        const auto n=scalar<std::size_t>();
        if(n>(data_.size()-at_)/sizeof(T)) throw std::invalid_argument("invalid helper array");
        std::vector<T> value(n);bytes(value.data(),n*sizeof(T));return value;
    }
    // Reject trailing fields rather than silently accepting a different protocol.
    void finish() const {if(at_!=data_.size()) throw std::invalid_argument("trailing helper data");}
};

// Preserve enumeration/calibration selection without transporting cache-writing configuration.
inline void write_probe_options(TaskWriter& w,const ProbeOptions& o) {
    w.text(o.fs_root);w.scalar(o.calibration_bytes);
    w.scalar(o.disabled_apis.size());for(const auto& value:o.disabled_apis)w.text(value);
    w.scalar(o.library_overrides.size());for(const auto& value:o.library_overrides)w.text(value);
}

// Decode bounded API selections; each list has a small independent count ceiling.
inline ProbeOptions read_probe_options(TaskReader& r) {
    ProbeOptions o;o.fs_root=r.text();o.calibration_bytes=r.scalar<std::int64_t>();
    auto count=r.scalar<std::size_t>();if(count>256)throw std::invalid_argument("too many disabled APIs");
    while(count--)o.disabled_apis.push_back(r.text());
    count=r.scalar<std::size_t>();if(count>256)throw std::invalid_argument("too many library overrides");
    while(count--)o.library_overrides.push_back(r.text());
    return o;
}
} // namespace davinci::machine::detail
