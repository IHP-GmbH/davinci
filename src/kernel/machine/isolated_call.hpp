// SPDX-License-Identifier: GPL-3.0-or-later
// This program is free software under version 3 or later of the GNU General Public License.
// It is distributed without any warranty; see <https://www.gnu.org/licenses/>.
#pragma once
#include <algorithm>
#include <array>
#include <mutex>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <exception>
#include <stdexcept>
#include <cstdlib>
#include <vector>
#include <type_traits>
#include <dlfcn.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <cstddef>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace davinci::machine::detail {
inline thread_local bool in_helper = false;
inline thread_local bool driver_helper = false;
// A helper that loads a device driver is bounded in time and isolated from crashes,
// not in memory: a vendor driver reserves large virtual ranges (more than 12 GiB for
// one GPU driver), and enumerating or calibrating a device allocates little.
// The caller chooses this exception; ordinary helpers retain the RLIMIT_AS ceiling.
// At most two live helpers; a killed process awaiting kernel completion retains its slot.
struct HelperSlot { pid_t pending = 0; bool busy = false; bool device = false; };
inline std::mutex helper_slots_mutex;
inline std::array<HelperSlot,2> helper_slots{};

// THE STACK OF A HELPER'S OPENMP THREADS. An ordinary helper's address-space ceiling holds every
// thread's stack, and the inherited default (the shell's stack limit, often 8 MiB) would let a
// many-core team exhaust a small ceiling before any work ran ("thread creation failed"). Ordinary
// helpers therefore start with OMP_STACKSIZE at this size (the kernels a helper runs recurse
// shallowly), and a caller sizes the ceiling with helper_team_bytes for the team it will use.
inline constexpr std::uint64_t kHelperThreadStackBytes = 2u << 20;
// Address space one helper needs for an OpenMP team of `threads`: each worker's stack, its guard
// page and thread-local storage (1 MiB is a generous allowance for the last two). O(1).
// Address space of the helper's image before any task runs: the interpreter executable, the
// engine's extension and their libraries (measured 38 MB on a 48-thread server; allowance 64 MiB).
inline constexpr std::uint64_t kHelperImageBytes = 64u << 20;
inline std::uint64_t helper_team_bytes(int threads) {
    return static_cast<std::uint64_t>(threads > 1 ? threads - 1 : 0) * (kHelperThreadStackBytes + (1u << 20));
}

// Own one slot and child; never block destruction on an uninterruptible runtime syscall.
struct HelperOwner {
    std::size_t slot;
    pid_t pid = -1;
    int fd = -1;
    int request_fd = -1;
    int write_fd = -1;
    bool reaped = false;
    // Reserve cleanup ownership before any fallible parent allocation.
    explicit HelperOwner(std::size_t index) : slot(index) {}
    // Kill abnormal work and defer reaping while retaining its bounded-capacity slot.
    ~HelperOwner() {
        if(fd>=0) ::close(fd);
        if(request_fd>=0) ::close(request_fd);
        if(write_fd>=0) ::close(write_fd);
        if(pid>0 && !reaped) {
            ::kill(-pid,SIGKILL); ::kill(pid,SIGKILL);
            int status=0;
            for(int attempt=0;attempt<10 && !reaped;++attempt) {
                const auto result=::waitpid(pid,&status,WNOHANG);
                reaped=result==pid || (result<0 && errno==ECHILD);
                if(!reaped) ::poll(nullptr,0,1);
            }
        }
        std::lock_guard<std::mutex> lock(helper_slots_mutex);
        helper_slots[slot].busy=false;
        helper_slots[slot].pending=pid>0 && !reaped ? pid : 0;
    }
};

// Transfer a bounded byte sequence; an interrupted syscall does not truncate the protocol.
inline bool helper_write(int fd, const void* data, std::size_t bytes) {
    const auto* p=static_cast<const char*>(data);
    while(bytes) {
        auto n=::write(fd,p,bytes);
        if(n<0 && errno==EINTR) continue;
        if(n<=0) return false;
        p+=n; bytes-=static_cast<std::size_t>(n);
    }
    return true;
}

// Keep one address space per admitted helper: runtime threads are allowed, subprocesses are not.
// Returning ENOSYS for the extensible clone interface makes thread libraries use checked clone.
inline bool helper_threads_only() {
    const sock_filter filter[]={
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,nr)),
#ifdef SYS_fork
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_fork,0,1),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ERRNO|EPERM),
#endif
#ifdef SYS_vfork
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_vfork,0,1),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ERRNO|EPERM),
#endif
#ifdef SYS_clone3
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_clone3,0,1),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ERRNO|ENOSYS),
#endif
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,SYS_clone,0,4),
        BPF_STMT(BPF_LD|BPF_W|BPF_ABS,offsetof(struct seccomp_data,args[0])),
        BPF_STMT(BPF_ALU|BPF_AND|BPF_K,CLONE_THREAD|CLONE_VM),
        BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K,CLONE_THREAD|CLONE_VM,1,0),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ERRNO|EPERM),
        BPF_STMT(BPF_RET|BPF_K,SECCOMP_RET_ALLOW)
    };
    const sock_fprog program{static_cast<unsigned short>(sizeof(filter)/sizeof(filter[0])),const_cast<sock_filter*>(filter)};
    return ::prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)==0 && ::prctl(PR_SET_SECCOMP,SECCOMP_MODE_FILTER,&program)==0;
}

// Re-enter only the image which supplied the bounded task, before application initialization.
// exec discards every parent mapping and parallel-runtime lock. The environment carries only
// image-relative code identity and inherited protocol descriptors; inputs contain no pointers.
__attribute__((constructor(101))) static void helper_entry() {
    const char* spec=std::getenv("DAVINCI_MACHINE_TASK");
    if(!spec) return;
    unsigned long long dev=0,ino=0,offset=0,cap=0,output_cap=0;
    int input_fd=-1,output_fd=-1,timeout=0,kind=0;
    if(std::sscanf(spec,"%llu:%llu:%llu:%llu:%llu:%d:%d:%d:%d",
                   &dev,&ino,&offset,&cap,&output_cap,&input_fd,&output_fd,&timeout,&kind)!=9) return;
    Dl_info image{}; struct stat st{};
    if(!::dladdr(reinterpret_cast<void*>(&helper_entry),&image) ||
       ::stat(image.dli_fname,&st) || dev!=static_cast<unsigned long long>(st.st_dev) ||
       ino!=static_cast<unsigned long long>(st.st_ino)) return;
    ::unsetenv("DAVINCI_MACHINE_TASK");
    in_helper=true;
    driver_helper=(kind & 2) != 0;
    if(!driver_helper && !helper_threads_only()) ::_exit(121);
    struct rlimit limit{0,0};
    ::setrlimit(RLIMIT_CORE,&limit);
    limit={static_cast<rlim_t>((timeout+999)/1000+1),static_cast<rlim_t>((timeout+999)/1000+1)};
    if(::setrlimit(RLIMIT_CPU,&limit)) ::_exit(121);
    // The ordinary helper limit is absolute, including loader, stacks, allocator arenas and inputs.
    // Sanitizer runtimes create shadow mappings lazily, including during thread startup.
    // Their diagnostic builds cannot enforce a virtual-memory ceiling; ordinary builds and
    // separate ordinary regressions establish the production memory contract.
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    struct rlimit inherited{};
    if(!driver_helper && ::getrlimit(RLIMIT_AS,&inherited)) ::_exit(121);
    limit={std::min<rlim_t>(inherited.rlim_cur,cap),inherited.rlim_max};
    if(!driver_helper && ::setrlimit(RLIMIT_AS,&limit)) ::_exit(121);
#endif
    try {
        struct stat request{};
        if(::fstat(input_fd,&request) || request.st_size<0 ||
           static_cast<unsigned long long>(request.st_size)>cap) ::_exit(122);
        std::string input(static_cast<std::size_t>(request.st_size),'\0');
        std::size_t have=0;
        while(have<input.size()) {
            auto n=::pread(input_fd,input.data()+have,input.size()-have,have);
            if(n<0 && errno==EINTR) continue;
            if(n<=0) ::_exit(123);
            have+=static_cast<std::size_t>(n);
        }
        ::close(input_fd);
        const auto address=reinterpret_cast<std::uintptr_t>(image.dli_fbase)+offset;
        const std::string result=(kind & 1) ? reinterpret_cast<std::string(*)(const std::string&)>(address)(input)
                                      : reinterpret_cast<std::string(*)()>(address)();
        if(result.size()>output_cap) ::_exit(122);
        const std::uint64_t size=result.size();
        if(!helper_write(output_fd,&size,sizeof(size)) || !helper_write(output_fd,result.data(),result.size())) ::_exit(123);
        ::close(output_fd); ::_exit(0);
    } catch(...) {::_exit(124);}
}

// Run a pointer-free task in a fresh image with bounded transport, admission and a parent deadline.
inline bool isolated_request_address(void* entry, bool with_input, const std::string& input,
                   std::string& output, std::string& why,
                   std::size_t transport_limit = 8u << 20, int timeout_ms = 5000,
                   std::uint64_t allocation_limit = 256u << 20, bool device = false, bool loads_device_driver = false) try {
    output.clear();
    allocation_limit=std::min<std::uint64_t>(allocation_limit,512u<<20);
    if(timeout_ms<=0 || input.size()>allocation_limit/4 ||
       transport_limit>(64u<<20)) {why="invalid helper allowance or protocol bounds";return false;}
    // Parent request storage, its sealed file and complete output copies remain live alongside the child.
    const auto retained=static_cast<std::uint64_t>(input.capacity())+input.size()+transport_limit*3+(1u<<20);
    if(retained>=allocation_limit) {why="helper input exceeds host allowance";return false;}
    const auto child_cap=allocation_limit-retained;
    Dl_info image{};struct stat image_stat{},executable_stat{};
    if(!::dladdr(entry,&image) || ::stat(image.dli_fname,&image_stat) || ::stat("/proc/self/exe",&executable_stat)) {
        why="helper image is unavailable";return false;
    }
    std::size_t slot=helper_slots.size();
    const auto admission_began = std::chrono::steady_clock::now();
    do {
        std::lock_guard<std::mutex> lock(helper_slots_mutex);
        bool device_busy = false;
        for(std::size_t i=0;i<helper_slots.size();++i) {
            auto& entry=helper_slots[i];
            if(entry.pending) {
                int status=0;
                const auto done=::waitpid(entry.pending,&status,WNOHANG);
                if(done==entry.pending || (done<0 && errno==ECHILD)) entry.pending=0;
            }
            if(!entry.busy && !entry.pending && slot==helper_slots.size()) slot=i;
            device_busy |= entry.device && (entry.busy || entry.pending);
        }
        if (device && device_busy) slot=helper_slots.size();
        if(slot!=helper_slots.size()) {
            helper_slots[slot].busy=true;
            helper_slots[slot].device=device;
            break;
        }
        // Admission waits are bounded too; unreaped children keep their device grant.
        if(std::chrono::steady_clock::now()-admission_began >= std::chrono::milliseconds(timeout_ms)) break;
        // Release the registry lock before waiting for the next admission attempt.
    } while ((::poll(nullptr,0,1), true));
    if(slot==helper_slots.size()) {why="helper capacity is busy";return false;}
    HelperOwner owner(slot);
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) { why = "helper pipe failed"; return false; }
    owner.fd=fds[0];owner.write_fd=fds[1];
    const int request_fd=::memfd_create("machine-request",MFD_CLOEXEC|MFD_ALLOW_SEALING);
    if(request_fd<0) {why="helper request file failed";return false;}
    owner.request_fd=request_fd;
    if(!helper_write(request_fd,input.data(),input.size()) ||
       ::fcntl(request_fd,F_ADD_SEALS,F_SEAL_WRITE|F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL)<0) {
        why="helper request sealing failed";return false;
    }
    // Only these two descriptors lose close-on-exec in the child; concurrent requests stay private.
    const int request_number=request_fd,response_number=fds[1];
    const auto offset=reinterpret_cast<std::uintptr_t>(entry)-reinterpret_cast<std::uintptr_t>(image.dli_fbase);
    const std::string spec="DAVINCI_MACHINE_TASK="+std::to_string(image_stat.st_dev)+":"+
        std::to_string(image_stat.st_ino)+":"+std::to_string(offset)+":"+std::to_string(child_cap)+":"+
        std::to_string(transport_limit)+":"+std::to_string(request_number)+":"+std::to_string(response_number)+":"+
        std::to_string(timeout_ms)+":"+std::to_string((with_input ? 1 : 0) | (loads_device_driver ? 2 : 0));
    std::vector<std::string> environment;
    std::string preload;
    std::string tunables;
    for(char** e=::environ;*e;++e) {
        if(std::strncmp(*e,"DAVINCI_MACHINE_TASK=",21)==0) continue;
        if(std::strncmp(*e,"LD_PRELOAD=",11)==0) {preload=std::string(*e+11);continue;}
        if(!loads_device_driver && std::strncmp(*e,"OMP_STACKSIZE=",14)==0) continue;
        if(!loads_device_driver && std::strncmp(*e,"MALLOC_ARENA_MAX=",17)==0) continue;
        if(!loads_device_driver && std::strncmp(*e,"GLIBC_TUNABLES=",15)==0) {tunables=std::string(*e+15);continue;}
        environment.emplace_back(*e);
    }
    // Bounded OpenMP stacks inside the ceiling (see kHelperThreadStackBytes); driver helpers
    // have no ceiling and keep the caller's setting.
    if(!loads_device_driver) environment.push_back("OMP_STACKSIZE="+std::to_string(kHelperThreadStackBytes>>10)+"K");
    // ONE MALLOC ARENA: glibc gives every thread that allocates an arena of its own and
    // reserves 64 MiB of address space for each (HEAP_MAX_SIZE), which the ceiling counts
    // although no page of it is touched. The CPU calibration's OpenMP team -- one thread per
    // CPU -- then ran out of the 512 MiB ceiling on a 48-CPU host at the eighth thread, and
    // libgomp ended the helper ("Thread creation failed: Resource temporarily unavailable")
    // on every run, so the calibration answered its fallback. The threads share the main
    // arena instead; what they allocate is the same. Both spellings, for every glibc.
    if(!loads_device_driver) {
        environment.push_back("MALLOC_ARENA_MAX=1");
        environment.push_back("GLIBC_TUNABLES="+(tunables.empty() ? std::string() : tunables+":")+"glibc.malloc.arena_max=1");
    } else if(!tunables.empty()) {
        environment.push_back("GLIBC_TUNABLES="+tunables);
    }
    if(image_stat.st_dev!=executable_stat.st_dev || image_stat.st_ino!=executable_stat.st_ino) {
        if(std::strpbrk(image.dli_fname," :\t\n")) {
            why="helper image path cannot be preloaded";return false;
        }
        preload=std::string(image.dli_fname)+(preload.empty() ? "" : ":"+preload);
    }
#if defined(__SANITIZE_ADDRESS__)
    if(!preload.empty()) {
        Dl_info runtime{};
        if(::dladdr(::dlsym(RTLD_DEFAULT,"__asan_init"),&runtime)) preload=std::string(runtime.dli_fname)+":"+preload;
    }
#endif
    if(!preload.empty()) environment.push_back("LD_PRELOAD="+preload);
    environment.push_back(spec);
    std::vector<char*> env;for(auto& value:environment) env.push_back(value.data());env.push_back(nullptr);
    char executable[]="/proc/self/exe";char* argv[]={executable,nullptr};
    struct rlimit address_limit{};
    if(!loads_device_driver && ::getrlimit(RLIMIT_AS,&address_limit)) {why="helper resource limit query failed";return false;}
    address_limit.rlim_cur=std::min<rlim_t>(address_limit.rlim_cur,child_cap);
    address_limit.rlim_max=address_limit.rlim_cur;
    const auto began=std::chrono::steady_clock::now();
    const pid_t pid=::fork();
    if(pid==0) {
        // Only descriptor/resource syscalls and exec are permitted in the inherited process.
        // Bound ordinary helpers before loader constructors; driver helpers have no memory ceiling.
        // Driver subprocesses stay in this group so the deadline kills the whole family.
        ::setpgid(0,0);
        if(!loads_device_driver && !helper_threads_only()) ::_exit(121);
        struct rlimit core{0,0};::setrlimit(RLIMIT_CORE,&core);
        struct rlimit cpu{static_cast<rlim_t>((timeout_ms+999)/1000+1),static_cast<rlim_t>((timeout_ms+999)/1000+1)};
        if(::setrlimit(RLIMIT_CPU,&cpu)) ::_exit(121);
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
        if(!loads_device_driver && ::setrlimit(RLIMIT_AS,&address_limit)) ::_exit(121);
#endif
        ::close(fds[0]);
        if(::fcntl(request_fd,F_SETFD,0)<0 || ::fcntl(fds[1],F_SETFD,0)<0) ::_exit(123);
        ::execve(executable,argv,env.data());
        ::_exit(125);
    }
    owner.pid=pid;
    ::close(request_fd);owner.request_fd=-1;::close(fds[1]);owner.write_fd=-1;
    if(pid<0) {why="helper exec fork failed";return false;}
    ::setpgid(pid,pid);
    ::fcntl(fds[0],F_SETFL,O_NONBLOCK);
    int status = 0;
    bool exited = false, eof = false, failed = false;
    std::string wire;
    while (!exited || !eof) {
        if (std::chrono::steady_clock::now()-began >= std::chrono::milliseconds(timeout_ms)) {
            why="helper deadline exceeded"; failed=true; break;
        }
        char chunk[8192];
        const auto n=::read(fds[0],chunk,sizeof(chunk));
        if(n>0) {
            if(static_cast<std::size_t>(n)>transport_limit+sizeof(std::uint64_t)-wire.size()) {
                why="helper output exceeds transport bound"; failed=true; break;
            }
            wire.append(chunk,static_cast<std::size_t>(n));
        } else if(n==0) eof=true;
        else if(errno!=EINTR && errno!=EAGAIN) {why="helper read failed";failed=true;break;}
        if(!exited) {
            const auto waited=::waitpid(pid,&status,WNOHANG);
            if(waited==pid) {exited=true;owner.reaped=true;}
            else if(waited<0 && errno!=EINTR) {why="helper wait failed";failed=true;break;}
        }
        if(exited && (!WIFEXITED(status) || WEXITSTATUS(status)!=0)) {
            why=WIFSIGNALED(status) ? "helper terminated by signal " + std::to_string(WTERMSIG(status)) :
                "helper failed with status " + std::to_string(WEXITSTATUS(status));
            failed=true;break;
        }
        if(n<=0 && (!exited || !eof)) {struct pollfd p{fds[0],POLLIN,0};::poll(&p,1,10);}
    }
    ::close(fds[0]); owner.fd=-1;
    if(failed) {::kill(-pid,SIGKILL);::kill(pid,SIGKILL);}
    if(failed) return false;
    std::uint64_t size=0;
    if(wire.size()<sizeof(size)) {why="helper output has no length";return false;}
    std::memcpy(&size,wire.data(),sizeof(size));
    if(size>transport_limit || size!=wire.size()-sizeof(size)) {why="invalid helper output length";return false;}
    output.assign(wire.data()+sizeof(size),static_cast<std::size_t>(size));
    return true;
} catch (const std::exception& error) {
    output.clear();
    try {why=error.what();} catch (...) {}
    return false;
} catch (...) {
    output.clear();
    try {why="helper transport failed";} catch (...) {}
    return false;
}
// Reserve shared-device pages outside the helper's mappings by reducing its remaining address space.
// The prior total ceiling is restored only after the runtime has released those pages.
// In a driver helper this is a no-op: there is no memory ceiling to lower.
class SharedHelperMemory {
    struct rlimit previous_{};
    bool changed_=false;
public:
    // Refuse a reservation if already mapped helper storage plus the device grant exceeds the cap.
    explicit SharedHelperMemory(std::uint64_t bytes) {
        if(!bytes || driver_helper)return;
        if(!in_helper || ::getrlimit(RLIMIT_AS,&previous_))throw std::runtime_error("missing helper memory ceiling");
        unsigned long long pages=0;
        if(auto* f=std::fopen("/proc/self/statm","r")) {
            if(std::fscanf(f,"%llu",&pages)!=1)pages=0;
            std::fclose(f);
        }
        const auto page_size=static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
        if(!pages || bytes>previous_.rlim_cur || pages> (previous_.rlim_cur-bytes)/page_size)
            throw std::runtime_error("shared device and helper exceed total allowance");
        auto reduced=previous_;reduced.rlim_cur-=bytes;
        if(::setrlimit(RLIMIT_AS,&reduced))throw std::runtime_error("shared helper reservation failed");
        changed_=true;
    }
    // Restore the enclosing helper's allocation ceiling after device cleanup.
    ~SharedHelperMemory() {if(changed_)::setrlimit(RLIMIT_AS,&previous_);}
    // Reservations have one lexical owner.
    SharedHelperMemory(const SharedHelperMemory&)=delete;
    // A live reservation cannot be replaced.
    SharedHelperMemory& operator=(const SharedHelperMemory&)=delete;
};

// Dispatch a serialized task; nested calls keep the enclosing image and its memory policy.
inline bool isolated_request(std::string (*body)(const std::string&), const std::string& input,
                   std::string& output, std::string& why, std::size_t transport_limit=8u<<20,
                   int timeout_ms=5000, std::uint64_t allocation_limit=256u<<20, bool device=false,bool loads_device_driver=false) {
    if(in_helper) {
        try {output=body(input);if(output.size()<=transport_limit)return true;}
        catch(const std::exception& e) {why=e.what();}
        catch(...) {why="nested helper failed";}
        output.clear();return false;
    }
    return isolated_request_address(reinterpret_cast<void*>(body),true,input,output,why,
                                    transport_limit,timeout_ms,allocation_limit,device,loads_device_driver);
}

// Stateless callbacks are re-created by exec; capturing callbacks cannot transport inherited pointers.
template<class F>
bool isolated_text(F body,std::string& output,std::string& why,std::size_t transport_limit=8u<<20,
                   int timeout_ms=5000,std::uint64_t allocation_limit=256u<<20,bool device=false,bool loads_device_driver=false) {
    if(in_helper) {
        try {output=body();if(output.size()<=transport_limit)return true;}
        catch(const std::exception& error) {why=error.what();}
        catch(...) {why="nested helper failed";}
        output.clear();return false;
    }
    if constexpr(std::is_convertible_v<F,std::string(*)()>) {
        return isolated_request_address(reinterpret_cast<void*>(static_cast<std::string(*)()>(body)),false,"",
                                        output,why,transport_limit,timeout_ms,allocation_limit,device,loads_device_driver);
    } else {
        output.clear();why="helper requires a serialized request";return false;
    }
}
}  // namespace davinci::machine::detail
