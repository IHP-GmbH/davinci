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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace davinci::hierarchy {

enum class OwnerType : uint8_t { CoreLayer, KernelColumn, CoreLayout };

// Embed this in the allocation containing the columns. A shared_ptr alias
// to this member owns the entire allocation, even after the store detaches it.
struct OwnerGeneration {
    const OwnerType type;
    std::atomic<uint64_t> generation;
    const uint16_t layer = 0;
    const uint16_t datatype = 0;
};

class OwnerToken {
public:
    OwnerToken() = default;
    explicit OwnerToken(std::shared_ptr<const OwnerGeneration> owner)
        : owner_(std::move(owner)) {
        if (!owner_) throw std::invalid_argument("native column has no owner");
        generation_ = owner_->generation.load();
    }

    // Release can race with the check. A successful pin keeps exactly the
    // checked storage alive through the worker's use, in either order.
    [[nodiscard]] std::shared_ptr<const OwnerGeneration> pin() const {
        if (!owner_) throw std::runtime_error("native column has no owner");
        if (generation_ != owner_->generation.load()) {
            if (owner_->type == OwnerType::CoreLayer) {
                throw std::runtime_error(
                    "layer " + std::to_string(owner_->layer) + "/" +
                    std::to_string(owner_->datatype) + " has been forgotten -- "
                    "its arrays viewed engine memory that is now released. Read "
                    "it again to get a live layer.");
            }
            throw std::runtime_error("native column has been released");
        }
        return owner_;
    }

private:
    std::shared_ptr<const OwnerGeneration> owner_;
    uint64_t generation_ = 0;
};

// An admitted text export keeps the read's immutable string vector alive,
// including uses of the exported TextArray after the table is detached.
class TextColumn {
public:
    TextColumn() = default;
    TextColumn(const OwnerToken& owner, const std::vector<std::string>& words)
        : words_(owner.pin(), &words) {}
    const std::vector<std::string>* data() const noexcept { return words_.get(); }

private:
    std::shared_ptr<const std::vector<std::string>> words_;
};

enum class ColumnKind : uint8_t { Int32, Int64, UInt8, Bool, UInt32, Float64, UInt64, Int8, Int16, UInt16 };

// Type names of the typed memoryview consumers and corresponding buffer formats.
struct ColumnFormat {
    const char* name;
    const char* buffer_name;
};
inline ColumnFormat column_format(ColumnKind kind) {
    switch (kind) {
        case ColumnKind::Int8:    return {"int8_t", "signed char"};
        case ColumnKind::Int16:   return {"int16_t", "short"};
        case ColumnKind::UInt16:  return {"uint16_t", "unsigned short"};
        case ColumnKind::Int32:   return {"int32_t", "int"};
        case ColumnKind::Int64:   return {"int64_t", "long long"};
        case ColumnKind::UInt8:   return {"uint8_t", "unsigned char"};
        case ColumnKind::Bool:    return {"bool", "bool"};
        case ColumnKind::UInt32:  return {"uint32_t", "unsigned int"};
        case ColumnKind::Float64: return {"double", "double"};
        case ColumnKind::UInt64:  return {"uint64_t", "unsigned long long"};
    }
    throw std::invalid_argument("expected a one-dimensional numeric column");
}

struct CheckedView {
    const void* data = nullptr;
    ColumnKind kind = ColumnKind::UInt8;
    size_t width = 1;
    size_t length = 0;
    std::ptrdiff_t stride = 1;  // elements
    bool writable = false;

private:
    friend class TypedSpan;
    std::shared_ptr<const OwnerGeneration> owner_;
};

class TypedSpan {
public:
    // Producers supply the physical array held by owner. Derive the logical
    // length and start from its extent, including for a reverse stride.
    template <typename T>
    static TypedSpan from_buffer(OwnerToken owner, std::span<T> storage,
                                 std::ptrdiff_t stride = 1) {
        if (!stride) throw std::invalid_argument("slice step cannot be zero");
        if (storage.size() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(T)) {
            throw std::overflow_error("buffer size overflow");
        }
        TypedSpan span;
        span.owner_ = std::move(owner);
        if (!storage.empty()) {
            const size_t step = stride < 0 ? size_t{0} - static_cast<size_t>(stride)
                                           : static_cast<size_t>(stride);
            span.data_ = stride < 0 ? &storage.back() : storage.data();
            span.length_ = 1 + (storage.size() - 1) / step;
        }
        span.kind_ = kind_of(static_cast<std::remove_const_t<T>*>(nullptr));
        span.width_ = sizeof(T);
        span.stride_ = stride;
        span.writable_ = !std::is_const_v<T>;
        return span;
    }

    // A completed result has a fixed address and cannot be detached. Retain its
    // allocation through the shared pointer, with a permanently live generation.
    template <OwnerType Kind, typename Owner, typename T>
    static TypedSpan from_result(const std::shared_ptr<Owner>& allocation, std::span<T> values) {
        static const OwnerGeneration generation{Kind, 1};
        return from_buffer(OwnerToken(std::shared_ptr<const OwnerGeneration>(allocation, &generation)), values);
    }

    template <typename T>
    static TypedSpan from_column(OwnerToken owner, std::vector<T>& values) {
        return from_buffer(std::move(owner), std::span<T>(values));
    }

    // Boolean result masks use one byte per flag so they can be moved and exported.
    static TypedSpan from_flags(OwnerToken owner, std::vector<uint8_t>& flags) {
        auto span = from_column(std::move(owner), flags);
        span.kind_ = ColumnKind::Bool;
        return span;
    }

    static TypedSpan broadcast(OwnerToken owner, const int64_t& value, size_t length) {
        auto out = from_buffer(std::move(owner), std::span(&value, 1));
        out.stride_ = 0;
        out.length_ = length;
        return out;
    }

    [[nodiscard]] ColumnKind kind() const noexcept { return kind_; }
    [[nodiscard]] size_t width() const noexcept { return width_; }
    [[nodiscard]] size_t length() const noexcept { return length_; }

    // Keep the allocation and its generation when a CSR consumer omits the sentinel.
    [[nodiscard]] TypedSpan prefix(size_t count) const {
        if (count > length_) throw std::out_of_range("column row out of range");
        auto out = *this;
        out.length_ = count;
        return out;
    }

    [[nodiscard]] CheckedView view(ColumnKind expected, size_t width,
                                   int64_t first, int64_t count) const {
        CheckedView result;
        result.owner_ = owner_.pin();
        if (kind_ != expected) {
            throw std::invalid_argument(std::string("Buffer dtype mismatch, expected '") +
                column_format(expected).name + "' but got '" +
                column_format(kind_).buffer_name + "'");
        }
        if (width_ != width) {
            const auto bytes = [](size_t n) {
                return std::to_string(n) + (n > 1 ? " bytes" : " byte");
            };
            throw std::invalid_argument("Item size of buffer (" + bytes(width_) +
                ") does not match size of '" + column_format(expected).name +
                "' (" + bytes(width) + ")");
        }
        if (first < 0 || count < 0 || static_cast<uint64_t>(first) > length_ ||
            static_cast<uint64_t>(count) > length_ - first) {
            throw std::out_of_range("column row out of range");
        }
        // The logical end of a non-unit stride can lie outside the physical
        // array. An empty end slice never needs that pointer.
        if (data_ && (static_cast<uint64_t>(first) < length_ || stride_ == 1)) {
            result.data = static_cast<const std::byte*>(data_) +
                first * stride_ * static_cast<std::ptrdiff_t>(width_);
        }
        result.kind = kind_;
        result.width = width_;
        result.length = static_cast<size_t>(count);
        result.stride = stride_;
        result.writable = writable_;
        return result;
    }

private:
    static ColumnKind kind_of(int8_t*) { return ColumnKind::Int8; }
    static ColumnKind kind_of(int16_t*) { return ColumnKind::Int16; }
    static ColumnKind kind_of(uint16_t*) { return ColumnKind::UInt16; }
    static ColumnKind kind_of(int32_t*) { return ColumnKind::Int32; }
    static ColumnKind kind_of(int64_t*) { return ColumnKind::Int64; }
    static ColumnKind kind_of(uint8_t*) { return ColumnKind::UInt8; }
    static ColumnKind kind_of(bool*) { return ColumnKind::Bool; }
    static ColumnKind kind_of(uint32_t*) { return ColumnKind::UInt32; }
    static ColumnKind kind_of(uint64_t*) { return ColumnKind::UInt64; }
    static ColumnKind kind_of(double*) { return ColumnKind::Float64; }

    OwnerToken owner_;
    const void* data_ = nullptr;
    ColumnKind kind_ = ColumnKind::UInt8;
    size_t width_ = 1;
    size_t length_ = 0;
    std::ptrdiff_t stride_ = 1;
    bool writable_ = false;
};

} // namespace davinci::hierarchy
