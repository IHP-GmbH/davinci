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

// Verify ordinary address-space limits and the caller's driver exception.
#include "machine/isolated_call.hpp"
#include <cassert>
#include <iostream>

using namespace davinci::machine::detail;

// Successful and crash/output-limit requests have only a hang guard.
constexpr int hang_guard_ms = 600000;

// A driver can reserve 32 GiB and SharedHelperMemory leaves both memory limits alone.
// Runs after exec with a small transport grant; O(four mappings, only one page touched).
std::string check_driver_limits() {
    struct rlimit address{}, data{}, cpu{}, during{}, after{};
    if (getrlimit(RLIMIT_AS, &address) || address.rlim_cur != RLIM_INFINITY) return "unexpected address ceiling";
    if (getrlimit(RLIMIT_DATA, &data) || data.rlim_cur != RLIM_INFINITY) return "unexpected data ceiling";
    if (getrlimit(RLIMIT_CPU, &cpu) || cpu.rlim_cur == RLIM_INFINITY) return "missing CPU limit";
    const std::size_t reserved_bytes = std::size_t{32} << 30;
    void* reserved = mmap(nullptr, reserved_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reserved == MAP_FAILED) return "virtual reservation refused";
    void* small = mmap(nullptr, 16u << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (small == MAP_FAILED) return "small writable allocation refused";
    static_cast<char*>(small)[0] = 1;
    {
        SharedHelperMemory shared(reserved_bytes);
        if (getrlimit(RLIMIT_AS, &during) || during.rlim_cur != address.rlim_cur) return "address ceiling changed";
        if (getrlimit(RLIMIT_DATA, &during) || during.rlim_cur != data.rlim_cur) return "data ceiling changed";
    }
    if (getrlimit(RLIMIT_AS, &after) || after.rlim_cur != address.rlim_cur) return "address ceiling changed after reservation";
    if (getrlimit(RLIMIT_DATA, &after) || after.rlim_cur != data.rlim_cur) return "data ceiling changed after reservation";
    munmap(small, 16u << 20);
    munmap(reserved, reserved_bytes);
    return "driver virtual reservation allowed; no memory ceiling";
}

// An ordinary helper refuses large private allocations and charges shared-device grants.
// With 128 MiB less retained transport, the soft ceiling is restored after reservation; O(mmap).
std::string check_host_limits() {
    struct rlimit address{}, reduced{}, restored{}, cpu{};
    if (getrlimit(RLIMIT_AS, &address) || address.rlim_cur > (128u << 20) || address.rlim_cur < (126u << 20))
        return "wrong address limit";
    if (getrlimit(RLIMIT_CPU, &cpu) || cpu.rlim_cur == RLIM_INFINITY) return "missing CPU limit";
    {
        SharedHelperMemory shared(32u << 20);
        if (getrlimit(RLIMIT_AS, &reduced) || reduced.rlim_cur != address.rlim_cur - (32u << 20))
            return "shared reservation not charged";
    }
    if (getrlimit(RLIMIT_AS, &restored) || restored.rlim_cur != address.rlim_cur) return "limit not restored";
    void* large = mmap(nullptr, 512u << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (large != MAP_FAILED) { munmap(large, 512u << 20); return "private allocation escaped"; }
    return "ordinary private allocation refused";
}

// Shared and grow-down mappings count against RLIMIT_AS even before their pages are touched.
// Input selects the mapping kind and whether to test reservation admission; O(40 MiB or refused mmap).
std::string mapping_task(const std::string& kind) {
    const int flags = MAP_ANONYMOUS | (kind.find("shared") != std::string::npos ? MAP_SHARED : MAP_PRIVATE | MAP_GROWSDOWN);
    const std::size_t bytes = (kind.find("admission") != std::string::npos ? 40u : 96u) << 20;
    void* memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (memory == MAP_FAILED) return "refused";
    for (std::size_t i = 0; i < bytes; i += 4096) static_cast<volatile char*>(memory)[i] = 1;
    bool refused = false;
    try { SharedHelperMemory shared(32u << 20); } catch (...) { refused = true; }
    munmap(memory, bytes);
    return refused ? "reservation refused" : "escaped";
}

// Exercise ordinary mappings under a 64 MiB total grant; O(one bounded helper).
int mapping_test(const std::string& mode) {
    std::string output, reason;
    const bool ok = isolated_request(mapping_task, mode, output, reason, 4096, hang_guard_ms, 64u << 20);
    std::cerr << mode << ": " << output << " " << reason << std::endl;
    assert(ok && output == (mode.find("admission") != std::string::npos ? "reservation refused" : "refused"));
    return 0;
}

// Both helper policies retain crash isolation, deadlines and bounded output; O(six helpers).
void check_isolation(bool driver) {
    std::string output, reason;
    assert(!isolated_text(+[]() -> std::string { ::raise(SIGSEGV); return "unreachable"; },
                          output, reason, 4096, hang_guard_ms, 128u << 20, driver, driver));
    assert(output.empty() && reason == "helper terminated by signal " + std::to_string(SIGSEGV));
    assert(!isolated_text(+[]() -> std::string { for (;;) ::pause(); },
                          output, reason, 4096, 50, 128u << 20, driver, driver));
    assert(output.empty() && reason == "helper deadline exceeded");
    assert(!isolated_text(+[]() -> std::string { return std::string(8192, 'x'); },
                          output, reason, 4096, hang_guard_ms, 128u << 20, driver, driver));
    assert(output.empty() && reason == "helper failed with status 122");
}

// Exercise ordinary limits and unbounded driver reservations, plus their failure isolation.
// O(eight bounded child executions); mapping mode runs just its requested case.
int main(int argc, char** argv) {
    if (argc > 1) return mapping_test(argv[1]);
    std::string output, reason;
    const bool driver_ok = isolated_text(check_driver_limits, output, reason, 4096, hang_guard_ms, 128u << 20, true, true);
    std::cerr << output << " " << reason << std::endl;
    assert(driver_ok && output == "driver virtual reservation allowed; no memory ceiling");
    std::cout << output << std::endl;
    const bool host_ok = isolated_text(check_host_limits, output, reason, 4096, hang_guard_ms, 128u << 20);
    std::cerr << output << " " << reason << std::endl;
    assert(host_ok && output == "ordinary private allocation refused");
    check_isolation(false);
    check_isolation(true);
}
