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

// Fork while enumeration holds an internal driver lock; O(one bounded child).
#include "checks/lane/lane.hpp"
#include <cassert>
#include <dlfcn.h>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

// With an unopened runtime the child configures; with a loaded runtime it stays off.
// Pipes deterministically hold enumeration across fork; O(configuration plus child wait).
int main(int argc, char** argv) {
    using namespace davinci::checks::lane;
    int entered[2], release[2];
    assert(pipe(entered) == 0 && pipe(release) == 0);
    std::thread worker;
    const bool loaded = argc > 1;
    const bool external = loaded && std::string(argv[1]) == "external";
    if (loaded) {
        const auto pipes = std::to_string(entered[1]) + ":" + std::to_string(release[0]);
        setenv("TEST_ENUMERATION_PIPES", pipes.c_str(), 1);
        if (external) {
            void* library = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
            assert(library);
            auto enumerate = reinterpret_cast<int(*)(unsigned, void*, unsigned*)>(dlsym(library, "clGetPlatformIDs"));
            assert(enumerate);
            worker = std::thread([enumerate] { unsigned count = 0; enumerate(0, nullptr, &count); });
        } else worker = std::thread([] { std::string why; configure_ops(true, "", 1, why); });
        char byte;
        assert(read(entered[0], &byte, 1) == 1);
    }
    const auto child = fork();
    assert(child >= 0);
    if (child == 0) {
        alarm(600);
        unsetenv("TEST_ENUMERATION_PIPES");
        assert(!ready());
        if (loaded && !external) assert(choice_report().find("a forked child does not reopen it") != std::string::npos);
        std::string why;
        const bool ok = configure_ops(true, "", 1, why);
        std::cerr << "child ready=" << ok << " " << why << std::endl;
        if (loaded) {
            assert(!ok && why.find("the OpenCL driver was loaded before this process was forked; a forked child does not reopen it") != std::string::npos);
            assert(choice_report() == why && !ready(Op::Space) && !ready(Op::Nets));
        } else assert(ok && ready());
        _exit(0);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child);
    std::cerr << "child status=" << status << std::endl;
    if (loaded) {
        unsetenv("TEST_ENUMERATION_PIPES");
        char bytes[4]{};
        assert(write(release[1], bytes, sizeof(bytes)) == sizeof(bytes));
        worker.join();
    }
    assert(status == 0);
}
