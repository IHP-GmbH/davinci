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

// THE MACHINE PROFILE ASSEMBLED: the probe's orchestration (live part, cache, enumeration,
// grouping, calibration), the profile's JSON form (the cache file and what the binding
// returns), and the run log's line.

#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <limits>
#include <stdexcept>
#include <utility>

#include "machine/machine_profile.hpp"
#include "machine/math.hpp"
#include "machine/atomic_file.hpp"
#include "machine/probe_detail.hpp"
#include "machine/resources.hpp"

namespace davinci::machine {

namespace {

// ------------------------------------------------------------------ a small JSON tree

// One JSON value. Preserve integral text separately from finite floating values.
struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::int64_t integer = 0;
    bool integral = false;
    std::string text;
    std::vector<Json> items;
    std::vector<std::pair<std::string, Json>> fields;

    // The member `key` of an object, or nullptr.
    const Json* get(const std::string& key) const {
        for (const auto& [name, value] : fields) {
            if (name == key) {
                return &value;
            }
        }
        return nullptr;
    }
};

// A recursive-descent reader of the JSON this file writes (and any well-formed JSON), at most
// 64 levels deep.
class JsonReader {
public:
    // Borrow text for the reader lifetime; parsing never mutates it.
    explicit JsonReader(const std::string& text) : text_(text) {}

    // Reads the whole text into `value`; false (with `error`) on malformed text.
    bool read(Json& value, std::string& error) {
        if (!value_at(value, 0)) {
            error = error_.empty() ? "malformed JSON" : error_;
            return false;
        }
        skip_space();
        if (at_ != text_.size()) {
            error = "trailing text after the JSON value";
            return false;
        }
        return true;
    }

private:
    // Advance over whitespace without passing the end of the input.
    void skip_space() {
        while (at_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[at_]))) {
            ++at_;
        }
    }

    // Consume a complete literal only when its bytes match.
    bool literal(const char* word) {
        const std::size_t length = std::char_traits<char>::length(word);
        if (text_.compare(at_, length, word) != 0) {
            return false;
        }
        at_ += length;
        return true;
    }

    // Appends code point `cp` to `out` as UTF-8.
    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xc0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xe0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        } else {
            out += static_cast<char>(0xf0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            out += static_cast<char>(0x80 | (cp & 0x3f));
        }
    }

    // Read four hexadecimal digits into a code point, or reject malformed text.
    bool hex4(std::uint32_t& cp) {
        if (at_ + 4 > text_.size()) {
            return false;
        }
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[at_++];
            cp <<= 4;
            if (c >= '0' && c <= '9') {
                cp |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                cp |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                cp |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                return false;
            }
        }
        return true;
    }

    // Decode one quoted string, rejecting unescaped controls and incomplete escapes.
    bool string_at(std::string& out) {
        if (at_ >= text_.size() || text_[at_] != '"') {
            return false;
        }
        ++at_;
        while (at_ < text_.size()) {
            const char c = text_[at_++];
            if (c == '"') {
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                return false;
            }
            if (c != '\\') {
                out += c;
                continue;
            }
            if (at_ >= text_.size()) {
                return false;
            }
            const char escape = text_[at_++];
            switch (escape) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    std::uint32_t cp = 0;
                    if (!hex4(cp)) {
                        return false;
                    }
                    if (cp >= 0xd800 && cp < 0xdc00 && literal("\\u")) {
                        std::uint32_t low = 0;
                        if (!hex4(low) || low < 0xdc00 || low >= 0xe000) {
                            return false;
                        }
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    // Read a finite number without converting a fractional/exponent value to an integer.
    bool number_at(Json& value) {
        const std::size_t start = at_;
        bool integral = true;
        if (at_ < text_.size() && text_[at_] == '-') {
            ++at_;
        }
        while (at_ < text_.size()) {
            const char c = text_[at_];
            if (std::isdigit(static_cast<unsigned char>(c))) {
                ++at_;
            } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                integral = false;
                ++at_;
            } else {
                break;
            }
        }
        const std::string body = text_.substr(start, at_ - start);
        if (body.empty() || body == "-") {
            return false;
        }
        char* stop = nullptr;
        value.type = Json::Type::Number;
        errno = 0;
        value.number = std::strtod(body.c_str(), &stop);
        if (stop == nullptr || *stop != '\0' || errno == ERANGE || !std::isfinite(value.number)) {
            return false;
        }
        value.integral = integral;
        if (integral) {
            errno = 0;
            value.integer = std::strtoll(body.c_str(), &stop, 10);
            if (errno == ERANGE || *stop != '\0') return false;
        }
        return true;
    }

    // Parse one value with a bounded nesting depth and reject malformed structure.
    bool value_at(Json& value, int depth) {
        if (depth > 64) {
            error_ = "JSON nested too deeply";
            return false;
        }
        skip_space();
        if (at_ >= text_.size()) {
            return false;
        }
        const char c = text_[at_];
        if (c == '{') {
            ++at_;
            value.type = Json::Type::Object;
            skip_space();
            if (at_ < text_.size() && text_[at_] == '}') {
                ++at_;
                return true;
            }
            while (true) {
                skip_space();
                std::string key;
                if (!string_at(key)) {
                    return false;
                }
                skip_space();
                if (at_ >= text_.size() || text_[at_] != ':') {
                    return false;
                }
                ++at_;
                Json member;
                if (!value_at(member, depth + 1)) {
                    return false;
                }
                value.fields.emplace_back(std::move(key), std::move(member));
                skip_space();
                if (at_ < text_.size() && text_[at_] == ',') {
                    ++at_;
                    continue;
                }
                if (at_ < text_.size() && text_[at_] == '}') {
                    ++at_;
                    return true;
                }
                return false;
            }
        }
        if (c == '[') {
            ++at_;
            value.type = Json::Type::Array;
            skip_space();
            if (at_ < text_.size() && text_[at_] == ']') {
                ++at_;
                return true;
            }
            while (true) {
                Json item;
                if (!value_at(item, depth + 1)) {
                    return false;
                }
                value.items.push_back(std::move(item));
                skip_space();
                if (at_ < text_.size() && text_[at_] == ',') {
                    ++at_;
                    continue;
                }
                if (at_ < text_.size() && text_[at_] == ']') {
                    ++at_;
                    return true;
                }
                return false;
            }
        }
        if (c == '"') {
            value.type = Json::Type::String;
            return string_at(value.text);
        }
        if (literal("true")) {
            value.type = Json::Type::Bool;
            value.boolean = true;
            return true;
        }
        if (literal("false")) {
            value.type = Json::Type::Bool;
            return true;
        }
        if (literal("null")) {
            value.type = Json::Type::Null;
            return true;
        }
        return number_at(value);
    }

    const std::string& text_;
    std::size_t at_ = 0;
    std::string error_;
};

// Writes JSON with two-space indentation, one member per line.
class JsonWriter {
public:
    // Move the completed serialization to its caller.
    std::string take() { return std::move(out_); }

    // Start a JSON object and track its separator state.
    void open_object(const char* key = nullptr) { open(key, '{'); }
    // Start a JSON array and track its separator state.
    void open_array(const char* key = nullptr) { open(key, '['); }
    // Finish the current object with consistent indentation.
    void close_object() { close('}'); }
    // Finish the current array with consistent indentation.
    void close_array() { close(']'); }

    // Append a named scalar, escaping strings and normalizing non-finite output.
    void field(const char* key, const std::string& value) {
        prefix(key);
        quote(value);
    }
    // Append a named scalar, escaping strings and normalizing non-finite output.
    void field(const char* key, const char* value) { field(key, std::string(value)); }
    // Append a named scalar, escaping strings and normalizing non-finite output.
    void field(const char* key, bool value) {
        prefix(key);
        out_ += value ? "true" : "false";
    }
    // Append a named scalar, escaping strings and normalizing non-finite output.
    void field(const char* key, std::int64_t value) {
        prefix(key);
        out_ += std::to_string(value);
    }
    // Append a named scalar, escaping strings and normalizing non-finite output.
    void field(const char* key, int value) { field(key, static_cast<std::int64_t>(value)); }
    // Append a named scalar, escaping strings and normalizing non-finite output.
    void field(const char* key, std::uint32_t value) { field(key, static_cast<std::int64_t>(value)); }
    // Append a named scalar, escaping strings and normalizing non-finite output.
    void field(const char* key, double value) {
        prefix(key);
        if (!std::isfinite(value)) {
            out_ += "0";
            return;
        }
        char text[40];
        std::snprintf(text, sizeof(text), "%.6g", value);
        out_ += text;
    }
    // Append an escaped string array item.
    void item(const std::string& value) {
        prefix(nullptr);
        quote(value);
    }

private:
    // Indent at the current container depth.
    void newline() {
        out_ += '\n';
        out_.append(2 * first_.size(), ' ');
    }
    // Emit a separator and optional escaped object key.
    void prefix(const char* key) {
        if (!first_.empty()) {
            if (!first_.back()) {
                out_ += ',';
            }
            first_.back() = false;
            newline();
        }
        if (key != nullptr) {
            quote(key);
            out_ += ": ";
        }
    }
    // Open a container after its optional key.
    void open(const char* key, char bracket) {
        prefix(key);
        out_ += bracket;
        first_.push_back(true);
    }
    // Close the current container and restore the enclosing depth.
    void close(char bracket) {
        const bool empty = first_.back();
        first_.pop_back();
        if (!empty) {
            newline();
        }
        out_ += bracket;
    }
    // Escape string bytes into a quoted JSON value.
    void quote(const std::string& value) {
        out_ += '"';
        for (const char c : value) {
            const auto byte = static_cast<unsigned char>(c);
            if (c == '"' || c == '\\') {
                out_ += '\\';
                out_ += c;
            } else if (byte < 0x20) {
                char escaped[8];
                std::snprintf(escaped, sizeof(escaped), "\\u%04x", byte);
                out_ += escaped;
            } else {
                out_ += c;
            }
        }
        out_ += '"';
    }

    std::string out_;
    std::vector<bool> first_;
};

// Read a string field or return an empty string.
std::string get_text(const Json* object, const char* key) {
    const Json* value = object != nullptr ? object->get(key) : nullptr;
    return value != nullptr && value->type == Json::Type::String ? value->text : "";
}
// Convert only requested integer fields; reject fractional or unrepresentable values.
std::int64_t get_integer(const Json* object, const char* key, std::int64_t fallback = 0) {
    const Json* value = object != nullptr ? object->get(key) : nullptr;
    if (value == nullptr) return fallback;
    if (value->type != Json::Type::Number) throw std::runtime_error("integer field has wrong type");
    if (value->integral) return value->integer;
    const double n = value->number;
    if (n < -9223372036854775808.0 || n >= 9223372036854775808.0 || std::trunc(n) != n)
        throw std::runtime_error("integer field is fractional or out of range");
    return static_cast<std::int64_t>(n);
}
// Read a finite numeric field or return zero.
double get_number(const Json* object, const char* key) {
    const Json* value = object != nullptr ? object->get(key) : nullptr;
    return value != nullptr && value->type == Json::Type::Number ? value->number : 0.0;
}
// Read a Boolean field; missing values are false.
bool get_bool(const Json* object, const char* key) {
    const Json* value = object != nullptr ? object->get(key) : nullptr;
    return value != nullptr && value->type == Json::Type::Bool && value->boolean;
}
// Borrow an array field or return null when absent.
const Json* get_array(const Json* object, const char* key) {
    const Json* value = object != nullptr ? object->get(key) : nullptr;
    return value != nullptr && value->type == Json::Type::Array ? value : nullptr;
}

// ------------------------------------------------------------------ the cache

// The cache directory the options name (see ProbeOptions::cache_dir), or "" when caching is off.
std::string cache_directory(const ProbeOptions& options) {
    if (!options.cache_dir.empty()) {
        return options.cache_dir;
    }
    if (const char* named = std::getenv("DAVINCI_MACHINE_CACHE")) {
        return named;  // "" turns the cache off
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] == '/') {
        return std::string(xdg) + "/davinci/machine";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] == '/') {
        return std::string(home) + "/.cache/davinci/machine";
    }
    return "";
}

// Create missing cache directories with owner-only access; false on failure.
bool make_directories(const std::string& path) {
    std::string partial;
    std::size_t at = 0;
    while (at != std::string::npos) {
        at = path.find('/', at + 1);
        partial = path.substr(0, at);
        if (partial.empty()) {
            continue;
        }
        if (::mkdir(partial.c_str(), 0700) != 0 && errno != EEXIST) {
            return false;
        }
    }
    return true;
}

// Writes `text` to `path` through a temporary file in the same directory and a rename, so a
// concurrent reader sees either the old file or the whole new one.
bool write_atomically(const std::string& path, const std::string& text) {
    return detail::publish_file(path, text);
}

// ------------------------------------------------------------------ grouping helpers

// The kind a PCI device without any API view is listed as.
DeviceKind kind_of_bare(const SysfsDevice& device) {
    if ((device.class_code >> 16) == 0x12 || (device.class_code >> 8) == 0x0b40) {
        return DeviceKind::Npu;
    }
    if (device.vendor_id == 0x10de || device.vendor_id == 0x1002) {
        return DeviceKind::DiscreteGpu;
    }
    if (device.vendor_id == 0x8086) {
        return DeviceKind::IntegratedGpu;
    }
    return DeviceKind::Other;
}

// Format a byte count in GiB for diagnostics.
std::string gib(std::int64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", static_cast<double>(bytes) / static_cast<double>(1ll << 30));
    return text;
}

}  // namespace

// Merge only stable physical identities; unresolved views stay separate and cannot be routed persistently.
std::vector<PhysicalDevice> group_devices(std::vector<AcceleratorRecord>& records,
                                          const std::vector<SysfsDevice>& sysfs) {
    std::vector<PhysicalDevice> groups;
    std::map<std::string, std::size_t> by_key;
    const auto group_for = [&](const std::string& key) -> PhysicalDevice& {
        const auto found = by_key.find(key);
        if (found != by_key.end()) {
            return groups[found->second];
        }
        by_key.emplace(key, groups.size());
        groups.push_back(PhysicalDevice{});
        groups.back().key = key;
        return groups.back();
    };
    // Only an API-supplied PCI address proves this view's physical identity.
    const auto pci_of = [](const AcceleratorRecord& record) { return record.pci_address; };
    // Order: the views that can name their PCI device first, so a name-matched view finds them.
    std::vector<std::size_t> order(records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return (records[a].vendor_id != 0) > (records[b].vendor_id != 0);
    });
    for (const std::size_t index : order) {
        AcceleratorRecord& record = records[index];
        std::string key;
        if (record.kind == DeviceKind::CpuDevice) {
            key = "host";
        } else if (const std::string pci = pci_of(record); !pci.empty()) {
            key = "pci:" + pci;
        } else if (record.physical.compare(0, 5, "uuid:") == 0) {
            key = record.physical;
        } else {
            // A session-local listing key is explicitly ineligible for persistent routing.
            key = "unresolved:" + record.api + ":" + std::to_string(index);
        }
        PhysicalDevice& group = group_for(key);
        record.physical = key;
        group.views.push_back(record.id);
        if (group.views.size() == 1 || (group.kind == DeviceKind::Other && record.kind != DeviceKind::Other)) {
            group.kind = record.kind;
        }
        if (group.name.empty() || (record.api == "cuda" || record.api == "level_zero")) {
            group.name = key == "host" ? "host CPU" : record.name;
        }
        if (group.vendor_id == 0) {
            group.vendor_id = record.vendor_id;
        }
        group.memory_bytes = std::max(group.memory_bytes, record.memory_bytes);
    }
    // The PCI compute devices no API reaches are listed too (a device without a runtime) --
    // NPUs and the GPU makers' displays, not a virtual machine's or a server board's
    // framebuffer (kind Other), which computes nothing.
    for (const SysfsDevice& device : sysfs) {
        const std::string key = device.pci_address.empty() ? "unresolved:accel:" + device.accel_node : "pci:" + device.pci_address;
        if (by_key.count(key) != 0 || kind_of_bare(device) == DeviceKind::Other) {
            continue;
        }
        PhysicalDevice& group = group_for(key);
        group.kind = kind_of_bare(device);
        group.vendor_id = device.vendor_id;
        group.name = device.driver.empty() ? "no driver" : "driver " + device.driver;
    }
    return groups;
}

static void write_profile_apis(JsonWriter& w, const MachineProfile& p, const char* key) {
    w.open_array(key);
    for (const ApiStatus& a : p.apis) {
        w.open_object();
        w.field("api", a.api);
        w.field("library", a.library);
        w.field("state", api_state_name(a.state));
        w.field("reason", a.reason);
        w.field("devices", a.devices);
        w.field("seconds", a.seconds);
        w.close_object();
    }
    w.close_array();
}

static void write_profile_accelerators(JsonWriter& w, const MachineProfile& p, const char* key) {
    w.open_array(key);
    for (const AcceleratorRecord& r : p.accelerators) {
        w.open_object();
        w.field("api", r.api);
        w.field("runtime_platform", static_cast<std::int64_t>(r.runtime_platform));
        w.field("runtime_device", static_cast<std::int64_t>(r.runtime_device));
        w.field("id", r.id);
        w.field("platform_name", r.platform_name);
        w.field("kind", kind_name(r.kind));
        w.field("vendor", r.vendor);
        w.field("vendor_id", r.vendor_id);
        w.field("device_id", r.device_id);
        w.field("name", r.name);
        w.field("driver_version", r.driver_version);
        w.field("api_version", r.api_version);
        w.field("memory_bytes", r.memory_bytes);
        w.field("max_alloc_bytes", r.max_alloc_bytes);
        w.field("compute_units", r.compute_units);
        w.field("clock_mhz", r.clock_mhz);
        w.field("int64_ok", r.int64_ok);
        w.field("fp64_ok", r.fp64_ok);
        w.field("unified_memory", r.unified_memory);
        w.field("pci_address", r.pci_address);
        w.field("physical", r.physical);
        w.field("max_work_group", r.max_work_group);
        w.field("local_memory_bytes", r.local_memory_bytes);
        w.field("preferred_int_width", r.preferred_int_width);
        w.field("native_int_width", r.native_int_width);
        w.field("preferred_long_width", r.preferred_long_width);
        w.field("native_long_width", r.native_long_width);
        w.field("compute_capability", r.compute_capability);
        w.field("warp_size", r.warp_size);
        w.field("pageable_memory_access", r.pageable_memory_access);
        w.field("managed_memory", r.managed_memory);
        w.field("concurrent_managed_access", r.concurrent_managed_access);
        w.close_object();
    }
    w.close_array();
}

static void write_profile_devices(JsonWriter& w, const MachineProfile& p, const char* key) {
    w.open_array(key);
    for (const PhysicalDevice& d : p.devices) {
        w.open_object();
        w.field("key", d.key);
        w.field("kind", kind_name(d.kind));
        w.field("name", d.name);
        w.field("vendor_id", d.vendor_id);
        w.field("memory_bytes", d.memory_bytes);
        w.open_array("views");
        for (const std::string& v : d.views) {
            w.item(v);
        }
        w.close_array();
        w.close_object();
    }
    w.close_array();
}

std::string profile_section_json(const MachineProfile& p, const std::string& field) {
    JsonWriter w;
    if (field == "apis") write_profile_apis(w, p, nullptr);
    else if (field == "accelerators") write_profile_accelerators(w, p, nullptr);
    else if (field == "devices") write_profile_devices(w, p, nullptr);
    else throw std::invalid_argument("unknown resource record field: " + field);
    return w.take();
}

// Serialize the complete profile or resource record without retaining references.
std::string to_json(const MachineProfile& p) {
    JsonWriter w;
    w.open_object();
    w.field("schema", p.schema);
    w.field("fingerprint", p.fingerprint);
    w.field("hostname", p.hostname);
    w.field("kernel_release", p.kernel_release);
    w.field("engine_version", p.engine_version);
    w.field("source", p.source);
    w.field("probe_seconds", p.probe_seconds);
    w.field("cache_path", p.cache_path);
    w.field("cache_note", p.cache_note);
    w.open_object("cpu");
    w.field("model", p.cpu.model);
    w.field("architecture", p.cpu.architecture);
    w.field("online_cpus", p.cpu.online_cpus);
    w.field("affinity_cpus", p.cpu.affinity_cpus);
    w.field("cgroup_cpu_limit", p.cpu.cgroup_cpu_limit);
    w.field("usable_threads", p.cpu.usable_threads);
    w.field("usable_cores", p.cpu.usable_cores);
    w.field("threads_per_core", p.cpu.threads_per_core);
    w.field("simd", simd_name(p.cpu.simd));
    w.open_array("features");
    for (const std::string& f : p.cpu.features) {
        w.item(f);
    }
    w.close_array();
    w.field("l1d_bytes", p.cpu.l1d_bytes);
    w.field("l2_bytes", p.cpu.l2_bytes);
    w.field("l3_bytes", p.cpu.l3_bytes);
    w.field("numa_nodes", p.cpu.numa_nodes);
    w.close_object();
    w.open_object("memory");
    w.field("total_bytes", p.memory.total_bytes);
    w.field("available_bytes", p.memory.available_bytes);
    w.field("swap_total_bytes", p.memory.swap_total_bytes);
    w.field("swap_free_bytes", p.memory.swap_free_bytes);
    w.field("cgroup_limit_bytes", p.memory.cgroup_limit_bytes);
    w.field("cgroup_used_bytes", p.memory.cgroup_used_bytes);
    w.field("process_resident_bytes", p.memory.process_resident_bytes);
    w.field("usable_bytes", p.memory.usable_bytes);
    w.field("transparent_huge_pages", p.memory.transparent_huge_pages);
    w.close_object();
    w.open_array("sysfs_devices");
    for (const SysfsDevice& d : p.sysfs_devices) {
        w.open_object();
        w.field("pci_address", d.pci_address);
        w.field("vendor_id", d.vendor_id);
        w.field("device_id", d.device_id);
        w.field("class_code", d.class_code);
        w.field("driver", d.driver);
        w.field("driver_version", d.driver_version);
        w.field("accel_node", d.accel_node);
        w.close_object();
    }
    w.close_array();
    w.field("accelerators_probed", p.accelerators_probed);
    write_profile_apis(w, p, "apis");
    write_profile_accelerators(w, p, "accelerators");
    write_profile_devices(w, p, "devices");
    w.open_object("cpu_calibration");
    w.field("measured", p.cpu_calibration.measured);
    w.field("copy_gbps_one", p.cpu_calibration.copy_gbps_one);
    w.field("copy_gbps_all", p.cpu_calibration.copy_gbps_all);
    w.field("sort_mkeys_one", p.cpu_calibration.sort_mkeys_one);
    w.field("pair_test_mpairs_one", p.cpu_calibration.pair_test_mpairs_one);
    w.field("union_find_mops_one", p.cpu_calibration.union_find_mops_one);
    w.field("seconds", p.cpu_calibration.seconds);
    w.close_object();
    w.open_array("device_calibrations");
    for (const DeviceCalibration& c : p.device_calibrations) {
        w.open_object();
        w.field("view", c.view);
        w.field("measured", c.measured);
        w.field("reason", c.reason);
        w.field("setup_seconds", c.setup_seconds);
        w.field("launch_us", c.launch_us);
        w.field("h2d_gbps", c.h2d_gbps);
        w.field("d2h_gbps", c.d2h_gbps);
        w.field("int64_gops", c.int64_gops);
        w.field("exact", c.exact);
        w.field("seconds", c.seconds);
        w.close_object();
    }
    w.close_array();
    w.close_object();
    return w.take() + "\n";
}

// Parse cache records transactionally; malformed numeric fields leave the destination unchanged.
bool from_json(const std::string& text, MachineProfile& profile, std::string& error) try {
    Json root;
    if (!JsonReader(text).read(root, error)) {
        return false;
    }
    if (root.type != Json::Type::Object) {
        error = "the profile is not a JSON object";
        return false;
    }
    MachineProfile p;
    if (get_integer(&root, "schema", -1) != p.schema) {
        error = "a profile of another schema";
        return false;
    }
    p.fingerprint = get_text(&root, "fingerprint");
    p.hostname = get_text(&root, "hostname");
    p.kernel_release = get_text(&root, "kernel_release");
    p.engine_version = get_text(&root, "engine_version");
    p.source = get_text(&root, "source");
    p.probe_seconds = get_number(&root, "probe_seconds");
    p.cache_path = get_text(&root, "cache_path");
    p.cache_note = get_text(&root, "cache_note");
    const Json* cpu = root.get("cpu");
    p.cpu.model = get_text(cpu, "model");
    p.cpu.architecture = get_text(cpu, "architecture");
    p.cpu.online_cpus = static_cast<int>(get_integer(cpu, "online_cpus"));
    p.cpu.affinity_cpus = static_cast<int>(get_integer(cpu, "affinity_cpus"));
    p.cpu.cgroup_cpu_limit = get_number(cpu, "cgroup_cpu_limit");
    p.cpu.usable_threads = static_cast<int>(get_integer(cpu, "usable_threads"));
    p.cpu.usable_cores = static_cast<int>(get_integer(cpu, "usable_cores"));
    p.cpu.threads_per_core = static_cast<int>(get_integer(cpu, "threads_per_core", 1));
    p.cpu.simd = simd_from_name(get_text(cpu, "simd"));
    if (const Json* features = get_array(cpu, "features")) {
        for (const Json& f : features->items) {
            p.cpu.features.push_back(f.text);
        }
    }
    p.cpu.l1d_bytes = get_integer(cpu, "l1d_bytes");
    p.cpu.l2_bytes = get_integer(cpu, "l2_bytes");
    p.cpu.l3_bytes = get_integer(cpu, "l3_bytes");
    p.cpu.numa_nodes = static_cast<int>(get_integer(cpu, "numa_nodes", 1));
    const Json* memory = root.get("memory");
    p.memory.total_bytes = get_integer(memory, "total_bytes");
    p.memory.available_bytes = get_integer(memory, "available_bytes");
    p.memory.swap_total_bytes = get_integer(memory, "swap_total_bytes");
    p.memory.swap_free_bytes = get_integer(memory, "swap_free_bytes");
    p.memory.cgroup_limit_bytes = get_integer(memory, "cgroup_limit_bytes", -1);
    p.memory.cgroup_used_bytes = get_integer(memory, "cgroup_used_bytes", -1);
    p.memory.process_resident_bytes = get_integer(memory, "process_resident_bytes");
    p.memory.usable_bytes = get_integer(memory, "usable_bytes");
    p.memory.transparent_huge_pages = get_text(memory, "transparent_huge_pages");
    if (const Json* list = get_array(&root, "sysfs_devices")) {
        for (const Json& item : list->items) {
            SysfsDevice d;
            d.pci_address = get_text(&item, "pci_address");
            d.vendor_id = static_cast<std::uint32_t>(get_integer(&item, "vendor_id"));
            d.device_id = static_cast<std::uint32_t>(get_integer(&item, "device_id"));
            d.class_code = static_cast<std::uint32_t>(get_integer(&item, "class_code"));
            d.driver = get_text(&item, "driver");
            d.driver_version = get_text(&item, "driver_version");
            d.accel_node = get_text(&item, "accel_node");
            p.sysfs_devices.push_back(d);
        }
    }
    p.accelerators_probed = get_bool(&root, "accelerators_probed");
    if (const Json* list = get_array(&root, "apis")) {
        for (const Json& item : list->items) {
            ApiStatus a;
            a.api = get_text(&item, "api");
            a.library = get_text(&item, "library");
            a.state = api_state_from_name(get_text(&item, "state"));
            a.reason = get_text(&item, "reason");
            a.devices = static_cast<int>(get_integer(&item, "devices"));
            a.seconds = get_number(&item, "seconds");
            p.apis.push_back(a);
        }
    }
    if (const Json* list = get_array(&root, "accelerators")) {
        for (const Json& item : list->items) {
            AcceleratorRecord r;
            r.api = get_text(&item, "api");
            r.runtime_platform = static_cast<unsigned>(get_integer(&item, "runtime_platform"));
            r.runtime_device = static_cast<unsigned>(get_integer(&item, "runtime_device"));
            r.id = get_text(&item, "id");
            r.platform_name = get_text(&item, "platform_name");
            r.kind = kind_from_name(get_text(&item, "kind"));
            r.vendor = get_text(&item, "vendor");
            r.vendor_id = static_cast<std::uint32_t>(get_integer(&item, "vendor_id"));
            r.device_id = static_cast<std::uint32_t>(get_integer(&item, "device_id"));
            r.name = get_text(&item, "name");
            r.driver_version = get_text(&item, "driver_version");
            r.api_version = get_text(&item, "api_version");
            r.memory_bytes = get_integer(&item, "memory_bytes");
            r.max_alloc_bytes = get_integer(&item, "max_alloc_bytes");
            r.compute_units = static_cast<int>(get_integer(&item, "compute_units"));
            r.clock_mhz = static_cast<int>(get_integer(&item, "clock_mhz"));
            r.int64_ok = get_bool(&item, "int64_ok");
            r.fp64_ok = get_bool(&item, "fp64_ok");
            r.unified_memory = get_bool(&item, "unified_memory");
            r.pci_address = get_text(&item, "pci_address");
            r.physical = get_text(&item, "physical");
            r.max_work_group = get_integer(&item, "max_work_group");
            r.local_memory_bytes = get_integer(&item, "local_memory_bytes");
            r.preferred_int_width = static_cast<int>(get_integer(&item, "preferred_int_width"));
            r.native_int_width = static_cast<int>(get_integer(&item, "native_int_width"));
            r.preferred_long_width = static_cast<int>(get_integer(&item, "preferred_long_width"));
            r.native_long_width = static_cast<int>(get_integer(&item, "native_long_width"));
            r.compute_capability = get_text(&item, "compute_capability");
            r.warp_size = static_cast<int>(get_integer(&item, "warp_size"));
            r.pageable_memory_access = static_cast<int>(get_integer(&item, "pageable_memory_access"));
            r.managed_memory = static_cast<int>(get_integer(&item, "managed_memory"));
            r.concurrent_managed_access = static_cast<int>(get_integer(&item, "concurrent_managed_access"));
            p.accelerators.push_back(r);
        }
    }
    if (const Json* list = get_array(&root, "devices")) {
        for (const Json& item : list->items) {
            PhysicalDevice d;
            d.key = get_text(&item, "key");
            d.kind = kind_from_name(get_text(&item, "kind"));
            d.name = get_text(&item, "name");
            d.vendor_id = static_cast<std::uint32_t>(get_integer(&item, "vendor_id"));
            d.memory_bytes = get_integer(&item, "memory_bytes");
            if (const Json* views = get_array(&item, "views")) {
                for (const Json& v : views->items) {
                    d.views.push_back(v.text);
                }
            }
            p.devices.push_back(d);
        }
    }
    const Json* cal = root.get("cpu_calibration");
    p.cpu_calibration.measured = get_bool(cal, "measured");
    p.cpu_calibration.copy_gbps_one = get_number(cal, "copy_gbps_one");
    p.cpu_calibration.copy_gbps_all = get_number(cal, "copy_gbps_all");
    p.cpu_calibration.sort_mkeys_one = get_number(cal, "sort_mkeys_one");
    p.cpu_calibration.pair_test_mpairs_one = get_number(cal, "pair_test_mpairs_one");
    p.cpu_calibration.union_find_mops_one = get_number(cal, "union_find_mops_one");
    p.cpu_calibration.seconds = get_number(cal, "seconds");
    if (const Json* list = get_array(&root, "device_calibrations")) {
        for (const Json& item : list->items) {
            DeviceCalibration c;
            c.view = get_text(&item, "view");
            c.measured = get_bool(&item, "measured");
            c.reason = get_text(&item, "reason");
            c.setup_seconds = get_number(&item, "setup_seconds");
            c.launch_us = get_number(&item, "launch_us");
            c.h2d_gbps = get_number(&item, "h2d_gbps");
            c.d2h_gbps = get_number(&item, "d2h_gbps");
            c.int64_gops = get_number(&item, "int64_gops");
            c.exact = get_bool(&item, "exact");
            c.seconds = get_number(&item, "seconds");
            p.device_calibrations.push_back(c);
        }
    }
    profile = std::move(p);
    return true;
} catch (const std::exception& e) {
    error = e.what();
    return false;
}


static void write_budget_devices(JsonWriter& w, const ResourceBudget& b, const char* key) {
    w.open_array(key);
    for (const DeviceBudget& d : b.devices) {
        w.open_object();
        w.field("key", d.key);
        w.field("kind", kind_name(d.kind));
        w.field("name", d.name);
        w.field("usable", d.usable);
        w.field("reason", d.reason);
        w.field("route", d.route);
        w.open_array("views");
        for (const std::string& v : d.views) {
            w.item(v);
        }
        w.close_array();
        w.field("memory_bytes", d.memory_bytes);
        w.field("budget_bytes", d.budget_bytes);
        w.field("shares_host_memory", d.shares_host_memory);
        w.field("queues", d.queues);
        w.open_object("calibration");
        w.field("measured", d.calibration.measured);
        w.field("launch_us", d.calibration.launch_us);
        w.field("h2d_gbps", d.calibration.h2d_gbps);
        w.field("d2h_gbps", d.calibration.d2h_gbps);
        w.field("int64_gops", d.calibration.int64_gops);
        w.field("exact", d.calibration.exact);
        w.close_object();
        w.close_object();
    }
    w.close_array();
}

static void write_budget_warnings(JsonWriter& w, const ResourceBudget& b, const char* key) {
    w.open_array(key);
    for (const std::string& warning : b.warnings) {
        w.item(warning);
    }
    w.close_array();
}

std::string budget_section_json(const ResourceBudget& b, const std::string& field) {
    JsonWriter w;
    if (field == "devices") write_budget_devices(w, b, nullptr);
    else if (field == "warnings") write_budget_warnings(w, b, nullptr);
    else throw std::invalid_argument("unknown resource record field: " + field);
    return w.take();
}

// Serialize the complete profile or resource record without retaining references.
std::string to_json(const ResourceBudget& b) {
    JsonWriter w;
    w.open_object();
    w.field("mode", b.mode);
    w.field("threads", b.threads);
    w.field("host_bytes", b.host_bytes);
    w.field("reserve_bytes", b.reserve_bytes);
    w.field("plan_bytes", b.plan_bytes);
    w.field("gpu_on", b.gpu_on);
    w.field("gpu_reason", b.gpu_reason);
    write_budget_devices(w, b, "devices");
    write_budget_warnings(w, b, "warnings");
    w.close_object();
    return w.take() + "\n";
}

std::string to_json(const RunPlan& plan) {
    JsonWriter w;
    w.open_object();
    w.field("tables", plan.tables);
    w.field("threads", plan.threads);
    w.field("threads_per_table", plan.threads_per_table);
    w.field("memory_bytes", plan.memory_bytes);
    w.field("gpu", plan.gpu);
    w.field("gpu_route", plan.gpu_route);
    w.field("gpu_bytes", plan.gpu_bytes);
    w.field("gpu_compute_units", plan.gpu_compute_units);
    w.field("gpu_processes", plan.gpu_processes);
    w.open_array("npus");
    for (const std::string& name : plan.npus) w.item(name);
    w.close_array();
    w.field("line", plan.line);
    w.close_object();
    return w.take() + "\n";
}

// Parse cache records transactionally; malformed numeric fields leave the destination unchanged.
bool math::parse_costs_json(const std::string& text, std::vector<math::FormCost>& costs, std::string& error) try {
    Json root;
    if (!JsonReader(text).read(root, error)) {
        return false;
    }
    if (root.type != Json::Type::Array) {
        error = "the costs are not a JSON array";
        return false;
    }
    std::vector<math::FormCost> out;
    for (const Json& item : root.items) {
        math::FormCost c;
        if (!math::op_from_name(get_text(&item, "op"), c.op)) {
            error = "an unknown operation: " + get_text(&item, "op");
            return false;
        }
        c.backend = get_text(&item, "backend");
        c.device_key = get_text(&item, "device_key");
        c.measured = get_bool(&item, "measured");
        c.exact = get_bool(&item, "exact");
        c.fixed_s = get_number(&item, "fixed_s");
        c.per_item_s = get_number(&item, "per_item_s");
        c.small_items = get_integer(&item, "small_items");
        c.large_items = get_integer(&item, "large_items");
        c.small_s = get_number(&item, "small_s");
        c.large_s = get_number(&item, "large_s");
        c.note = get_text(&item, "note");
        out.push_back(c);
    }
    costs = std::move(out);
    return true;
} catch (const std::exception& e) {
    error = e.what();
    return false;
}


// Refresh volatile CPU and memory limits while preserving stable device information.
void refresh_live(MachineProfile& profile, const ProbeOptions& options) {
    profile.cpu = read_cpu(options.fs_root, options.affinity_override);
    profile.memory = read_memory(options.fs_root);
}

// Probe host resources and isolate optional runtime work; failed calibration remains ineligible.
MachineProfile probe_machine(const ProbeOptions& options) {
    const double began = detail::now_seconds();
    MachineProfile profile;
    refresh_live(profile, options);
    profile.sysfs_devices = read_sysfs_devices(options.fs_root);
    profile.engine_version = options.engine_version;
    struct utsname names {};
    if (::uname(&names) == 0) {
        profile.hostname = names.nodename;
        profile.kernel_release = names.release;
    }
    profile.fingerprint = hardware_fingerprint(profile.cpu, profile.memory, profile.sysfs_devices, options);

    const bool use_cache = options.cache_mode != "skip";
    const std::string directory = use_cache ? cache_directory(options) : "";
    if (!directory.empty()) {
        profile.cache_path = directory + "/" + profile.fingerprint + ".json";
    } else {
        profile.cache_note = use_cache ? "no cache directory (DAVINCI_MACHINE_CACHE is empty or HOME is unset)"
                                       : "cache skipped";
    }

    // A matching cache file supplies the stable part.
    bool from_cache = false;
    if (options.cache_mode == "cached" && !profile.cache_path.empty()) {
        if (const auto text = detail::read_file("", profile.cache_path, 8u << 20)) {
            MachineProfile cached;
            std::string error;
            if (!from_json(*text, cached, error)) {
                profile.cache_note = "cache unreadable: " + error;
            } else if (cached.fingerprint != profile.fingerprint) {
                profile.cache_note = "cache of another fingerprint";
            } else if (options.accelerators && !cached.accelerators_probed) {
                profile.cache_note = "cache made with accelerators off";
            } else if (options.calibrate && !cached.cpu_calibration.measured) {
                profile.cache_note = "cache not calibrated";
            } else if (options.accelerators && !detail::opencl_cache_matches(cached.accelerators, options)) {
                profile.cache_note = "OpenCL identities or drivers changed; remeasuring";
            } else {
                from_cache = true;
                profile.cpu_calibration = cached.cpu_calibration;
                if (options.accelerators) {
                    profile.accelerators_probed = true;
                    profile.apis = cached.apis;
                    profile.accelerators = cached.accelerators;
                    profile.devices = cached.devices;
                    profile.device_calibrations = cached.device_calibrations;
                }
                profile.source = "cached";
            }
        } else {
            profile.cache_note = "no cache file yet";
        }
    }

    if (!from_cache) {
        if (options.accelerators) {
            profile.accelerators_probed = true;
            detail::enumerate_opencl(options, profile.apis, profile.accelerators);
            detail::enumerate_level_zero(options, profile.apis, profile.accelerators);
            detail::enumerate_cuda(options, profile.apis, profile.accelerators);
            detail::enumerate_vulkan(options, profile.apis, profile.accelerators);
            detail::enumerate_openvino(options, profile.apis, profile.accelerators);
        }
        profile.devices = group_devices(profile.accelerators, profile.sysfs_devices);
        const bool calibrate = options.calibrate && use_cache;
        if (calibrate) {
            const auto headroom = std::max<std::int64_t>(0,profile.memory.usable_bytes-profile.memory.process_resident_bytes);
            profile.cpu_calibration = detail::calibrate_cpu(profile.cpu.usable_threads,
                std::min(options.calibration_bytes,headroom/2));
            if (!profile.cpu_calibration.measured) profile.cache_note = "host calibration skipped: insufficient allowance or helper failure";
            const double calibration_began = detail::now_seconds();
            for (const AcceleratorRecord& record : profile.accelerators) {
                if (detail::now_seconds() - calibration_began > 5.0) break;
                if (record.api != "opencl" || record.physical.compare(0, 11, "unresolved:") == 0) {
                    continue;
                }
                if (record.kind == DeviceKind::CpuDevice && !options.calibrate_cpu_devices) {
                    continue;
                }
                profile.device_calibrations.push_back(detail::calibrate_opencl_view(record, options));
            }
        }
        profile.source = calibrate ? "measured" : "probed";
        if (calibrate && !profile.cache_path.empty()) {
            if (!make_directories(directory)) {
                profile.cache_note = "cannot make the cache directory " + directory;
            } else if (!write_atomically(profile.cache_path, to_json(profile))) {
                profile.cache_note = "cannot write the cache file";
            }
        }
    }
    if (!options.accelerators) {
        profile.apis.clear();
        for (const char* api : {"opencl", "level_zero", "cuda", "vulkan", "openvino"}) {
            ApiStatus status;
            status.api = api;
            status.state = ApiState::Skipped;
            status.reason = "accelerators off";
            profile.apis.push_back(status);
        }
    }
    profile.probe_seconds = detail::now_seconds() - began;
    return profile;
}

// Format one diagnostic summary without altering the profile.
std::string log_line(const MachineProfile& p) {
    std::string line = "[MACHINE] cpu=" + p.cpu.model + " threads=" + std::to_string(p.cpu.usable_threads) + "/" +
                       std::to_string(p.cpu.online_cpus) + " cores=" + std::to_string(p.cpu.usable_cores) +
                       " simd=" + simd_name(p.cpu.simd) + " mem=" + gib(p.memory.usable_bytes) + "/" +
                       gib(p.memory.total_bytes) + " GiB cgroup=" +
                       (p.memory.cgroup_limit_bytes >= 0 ? gib(p.memory.cgroup_limit_bytes) + " GiB" : "none") +
                       " devices=[";
    bool first = true;
    for (const PhysicalDevice& d : p.devices) {
        std::string apis;
        for (const std::string& view : d.views) {
            const std::string api = view.substr(0, view.find(':'));
            if (apis.find(api) == std::string::npos) {
                apis += (apis.empty() ? "" : "+") + api;
            }
        }
        // The host's own device views (an OpenCL or Vulkan implementation on the CPU) print as
        // "cpu:host:<apis>"; the host's memory is already on the line.
        if (d.key == "host") {
            line += (first ? "" : ", ") + std::string("cpu:host:") + apis;
        } else {
            line += (first ? "" : ", ") + std::string(kind_name(d.kind)) + ":" + d.name + ":" + gib(d.memory_bytes) +
                    ":" + (apis.empty() ? "no-runtime" : apis);
        }
        first = false;
    }
    char tail[64];
    std::snprintf(tail, sizeof(tail), "] (%s in %.3f s)", p.source.c_str(), p.probe_seconds);
    return line + tail;
}

}  // namespace davinci::machine
