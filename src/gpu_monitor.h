#ifndef GPU_MONITOR_H
#define GPU_MONITOR_H

#include <string>
#include <vector>
#include <cstdint>

struct GpuInfo {
    int index;
    std::string name;
    uint64_t total_mem;     // bytes
    uint64_t used_mem;      // bytes
    uint64_t free_mem;      // bytes
    float util_pct;         // 0-100
    float temp_c;           // Celsius
    float power_w;          // Watts
    int sm_arch;            // 61=Pascal, 86=Ampere
};

struct ExpertRoute {
    int layer_id;
    int expert_id;          // 0-255 (256 totali, 8 routed + 1 shared)
    int target_gpu;         // 0=P40, 1=RTX3050
    float confidence;       // 0.0-1.0
    bool is_shared;
};

struct GpuBalance {
    GpuInfo primary;        // P40
    GpuInfo secondary;      // RTX3050
    float primary_load;     // 0-1 fraction of usable VRAM
    float secondary_load;   // 0-1 fraction of usable VRAM
    uint64_t migratable_mem; // bytes that could be moved
};

// Inizializza NVML, restituisce 0 su successo
int nvml_init();

// Ottiene info tutte le GPU CUDA
std::vector<GpuInfo> get_all_gpus();

// Ottiene info singola GPU per index
GpuInfo get_gpu_info(int index);

// Calcola bilanciamento VRAM tra le due GPU
GpuBalance compute_balance();

// Libera risorse NVML
void nvml_shutdown();

#endif // GPU_MONITOR_H
