#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

namespace nemo {

inline void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

#define CUDA_CHECK(expr) ::nemo::cuda_check((expr), #expr)

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

inline void event_sync_spin(cudaEvent_t ev) {
    cudaError_t e;
    while ((e = cudaEventQuery(ev)) == cudaErrorNotReady) cpu_relax();
    cuda_check(e, "event_sync_spin");
}

inline void stream_sync_spin(cudaStream_t st) {
    cudaError_t e;
    while ((e = cudaStreamQuery(st)) == cudaErrorNotReady) cpu_relax();
    cuda_check(e, "stream_sync_spin");
}

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace nemo
