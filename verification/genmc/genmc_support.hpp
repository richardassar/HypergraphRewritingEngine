#pragma once

// Glue every GenMC harness in this directory needs, kept in one place so a harness reads as the
// property it checks and nothing else.
//
// __dso_handle is emitted by clang whenever a translation unit registers a static object's
// destructor through __cxa_atexit. The symbol is normally supplied by the C runtime startup
// files, which GenMC's interpreter does not load -- it runs the module's IR directly -- so the
// address cannot be resolved and the interpreter aborts before the first thread starts. Defining
// it here gives the registration something to name. Nothing reads the value: GenMC terminates the
// program at the end of main rather than running atexit handlers.

extern "C" {
void* __dso_handle = nullptr;
}

#include <cstddef>
#include <new>

// ALIGNED ALLOCATION. Types the engine over-aligns to a cache line -- the map entry arrays, the
// per-worker blocks -- compile to operator new[](size_t, align_val_t), which GenMC does not
// implement. The unaligned operator new satisfies it: alignment beyond the natural alignment of the
// object exists to keep two workers' writes off one cache line, and the checker has no cache lines.
// The natural alignment atomics DO require comes with the allocation either way. The shim calls
// operator new because GenMC models the C++ allocation functions. run.sh compiles against the
// system stdlib.h, whose malloc the interpreter does not know, so a direct malloc call reaches it
// as an unknown external function.
//
// ZERO IS CLAMPED TO ONE. The standard requires operator new(0) to return a distinct non-null
// pointer, and GenMC's address allocator refuses a zero-size request outright (an internal check,
// not a diagnostic). One byte satisfies both: the pointer is distinct, and nothing reads it,
// because a zero-size object has nothing to read.
void* operator new(std::size_t n, std::align_val_t) { return ::operator new(n ? n : 1); }
void* operator new[](std::size_t n, std::align_val_t) { return ::operator new(n ? n : 1); }
void operator delete(void* p, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::operator delete(p); }
