#include "gpu_monitor.h"
#include <nvidia-ml.h>
#include <iostream>
#include <stdexcept>
#include <algorithm>

static nvmlDevice_t g_devices[4] = {nullptr};
static int g_device_count = 0;

int nvml_init() {
    nvmlReturn_t ret = nvmlInit();
    if (ret != NVML_SUCCESS) {
        std::cerr << "NVML init failed: " << nvmlErrorString(ret) << std::endl;
        return -1;
    }

    unsigned int count = 0;
    ret = nvmlDeviceGetCount(&count);
    if (ret != NVML_SUCCESS || count == 0) {
        std::cerr << "No NVIDIA devices found" << std::endl;
        return -1;
    }

    g_device_count = std::min((int)count, 4);
    for (unsigned int i = 0; i < count && i < 4; i++) {
        ret = nvmlDeviceGetHandleByIndex(i, &g_devices[i]);
        if (ret != NVML_SUCCESS) {
            std::cerr << "Failed to get handle for GPU " << i << std::endl;
            return -1;
        }
    }
    return 0;
}

static int get_sm_arch(nvmlDevice_t dev) {
    int arch = 0;
    nvmlReturn_t ret;

    int minor = 0;
    ret = nvmlDeviceGetCudaComputeCapability(dev, &arch, &minor);
    if (ret == NVML_SUCCESS) {
        return arch;
    }

    // Fallback: identifica per nome
    char name[96] = {0};
    nvmlDeviceGetName(dev, name, sizeof(name));
    std::string n(name);
    if (n.find("RTX 3050") != std::string::npos || n.find("RTX 30") != std::string::npos) {
        return 86; // Ampere
    }
    if (n.find("Tesla P40") != std::string::npos) {
        return 61; // Pascal
    }
    return 0;
}

GpuInfo get_gpu_info(int index) {
    GpuInfo info{};
    info.index = index;

    nvmlDevice_t dev = g_devices[index];
    if (!dev) {
        throw std::runtime_error("GPU device not initialized at index " + std::to_string(index));
    }

    // Nome
    char name[96] = {0};
    nvmlDeviceGetName(dev, name, sizeof(name));
    info.name = name;

    // Memoria
    nvmlMemory_t mem;
    nvmlDeviceGetMemoryInfo(dev, &mem);
    info.total_mem = mem.total;
    info.used_mem = mem.used;
    info.free_mem = mem.free;

    // Utilizzo
    nvmlUtil_t util;
    nvmlDeviceGetUtilizationRates(dev, &util);
    info.util_pct = (float)util.gpu;

    // Temperatura
    unsigned int temp = 0;
    nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp);
    info.temp_c = (float)temp;

    // Potenza (questo header NVML usa uint64_t* in milliwatt)
    uint64_t power_mw = 0;
    nvmlDeviceGetPowerUsage(dev, &power_mw);
    info.power_w = static_cast<float>(power_mw) / 1000.0f;

    // SM arch
    info.sm_arch = get_sm_arch(dev);

    return info;
}

std::vector<GpuInfo> get_all_gpus() {
    std::vector<GpuInfo> result;
    for (int i = 0; i < g_device_count; i++) {
        result.push_back(get_gpu_info(i));
    }
    return result;
}

GpuBalance compute_balance() {
    GpuBalance balance{};

    // Identifica P40 (index 0 con PCI_BUS_ID) e RTX3050 (index 1)
    // In configurazione attuale: 0=P40, 1=RTX3050
    balance.primary = get_gpu_info(0);
    balance.secondary = get_gpu_info(1);

    // Calcola carico come frazione di VRAM utilizzabile
    // P40: usa ~1.5 GB per sistema CUDA, RTX3050: usa ~1 GB per Xorg
    float usable_primary = (float)(balance.primary.total_mem - 1.5 * 1024 * 1024 * 1024);
    float usable_secondary = (float)(balance.secondary.total_mem - 1.0 * 1024 * 1024 * 1024);

    if (usable_primary > 0) {
        balance.primary_load = (float)(balance.primary.used_mem) / usable_primary;
    }
    if (usable_secondary > 0) {
        balance.secondary_load = (float)(balance.secondary.used_mem) / usable_secondary;
    }

    // Calcola memoria migrabile: se una GPU è >90% e l'altra <50%,
    // stimiamo quanto possiamo spostare
    balance.migratable_mem = 0;
    if (balance.primary_load > 0.90 && balance.secondary_load < 0.50) {
        float headroom = 0.50 - balance.secondary_load;
        balance.migratable_mem = (uint64_t)(usable_secondary * headroom);
    }

    return balance;
}

void nvml_shutdown() {
    for (int i = 0; i < g_device_count; i++) {
        g_devices[i] = nullptr;
    }
    g_device_count = 0;
    nvmlShutdown();
}
