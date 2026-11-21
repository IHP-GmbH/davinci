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

// Verify the deadline owns the helper's process group, including a forked descendant.
#include "machine/isolated_call.hpp"
#include <cassert>
#include <fstream>
#include <iostream>

using namespace davinci::machine::detail;

// Publish both PIDs before sleeping; the parent uses a subreaper only for test cleanup.
// Input is a private scratch filename; O(two processes until the wall deadline).
std::string sleeping_family(const std::string& path) {
    const auto child = ::fork();
    if (child < 0) return "fork refused";
    if (child == 0) { for (;;) ::pause(); }
    std::ofstream file(path + ".part");
    file << ::getpid() << ' ' << child << std::endl;
    file.close();
    assert(::rename((path + ".part").c_str(), path.c_str()) == 0);
    for (;;) ::pause();
}

// Arm a supplied deadline only after both PIDs are published; assert the kill, not elapsed time.
int main(int argc, char** argv) {
    assert(argc == 2);
    assert(::prctl(PR_SET_CHILD_SUBREAPER, 1) == 0);
    std::string output, reason;
    test_timing::readiness_file = argv[1];
    const bool ok = isolated_request(sleeping_family, argv[1], output, reason, 4096, 50, 64u << 20, true, true);
    test_timing::readiness_file.clear();
    pid_t helper = 0, child = 0;
    std::ifstream file(argv[1]);
    file >> helper >> child;
    // Reap the helper before its descendant: adoption can lag the transport cleanup under load.
    int helper_status = 0;
    pid_t helper_reaped;
    do { helper_reaped = ::waitpid(helper, &helper_status, 0); } while (helper_reaped < 0 && errno == EINTR);
    assert(helper_reaped == helper || (helper_reaped < 0 && errno == ECHILD));
    int status = 0;
    // Reaping has a hang guard; a failed group kill still gets explicit cleanup.
    const auto guard = std::chrono::steady_clock::now() + std::chrono::seconds(600);
    pid_t reaped = 0;
    while (child > 0 && std::chrono::steady_clock::now() < guard) {
        reaped = ::waitpid(child, &status, WNOHANG);
        if (reaped == child || (reaped < 0 && errno != EINTR)) break;
        ::poll(nullptr, 0, 10);
    }
    if (child > 0 && reaped != child) { ::kill(child, SIGKILL); ::waitpid(child, nullptr, 0); }
    std::cerr << "accepted=" << ok << " output=" << output << " reason=" << reason
              << " helper=" << helper << " grandchild=" << child << " reaped=" << reaped
              << " status=" << status << std::endl;
    assert(!ok && output.empty() && reason == "helper deadline exceeded");
    assert(helper > 0 && child > 0 && reaped == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
    assert(::kill(helper, 0) == -1 && errno == ESRCH);
    assert(isolated_text(+[]() -> std::string { return "next request"; }, output, reason, 4096, 600000, 64u << 20, true, true));
    assert(output == "next request");
}
