#pragma once
/* Minimal nvidia-ml.h stub — symbols used by gpu_monitor.cpp */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum nvmlReturn_enum {
    NVML_SUCCESS                   = 0,
    NVML_ERROR_UNINITIALIZED       = 1,
    NVML_ERROR_INVALID_ARGUMENT    = 2,
    NVML_ERROR_NOT_SUPPORTED       = 3,
    NVML_ERROR_NO_PERMISSION       = 4,
    NVML_ERROR_ALREADY_INITIALIZED = 5,
    NVML_ERROR_NOT_FOUND           = 6,
    NVML_ERROR_INSUFFICIENT_SIZE   = 7,
    NVML_ERROR_INSUFFICIENT_POWER  = 8,
    NVML_ERROR_DRIVER_NOT_LOADED   = 9,
    NVML_ERROR_TIMEOUT             = 10,
    NVML_ERROR_UNKNOWN             = 999,
} nvmlReturn_t;

typedef enum nvmlTemperatureSensors_enum {
    NVML_TEMPERATURE_GPU = 0,
} nvmlTemperatureSensors_t;

struct nvmlDevice_st;
typedef struct nvmlDevice_st* nvmlDevice_t;

typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct nvmlUtilization_st {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

typedef nvmlUtilization_t nvmlUtil_t;

nvmlReturn_t  nvmlInit(void);
nvmlReturn_t  nvmlShutdown(void);
const char*   nvmlErrorString(nvmlReturn_t result);
nvmlReturn_t  nvmlDeviceGetCount(unsigned int* count);
nvmlReturn_t  nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t* device);
nvmlReturn_t  nvmlDeviceGetName(nvmlDevice_t device, char* name, unsigned int length);
nvmlReturn_t  nvmlDeviceGetTemperature(nvmlDevice_t device, nvmlTemperatureSensors_t sensor, unsigned int* temp);
nvmlReturn_t  nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t* memory);
nvmlReturn_t  nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t* utilization);
nvmlReturn_t  nvmlDeviceGetPowerUsage(nvmlDevice_t device, uint64_t* power);
nvmlReturn_t  nvmlDeviceGetCudaComputeCapability(nvmlDevice_t device, int* major, int* minor);

#ifdef __cplusplus
}
#endif
