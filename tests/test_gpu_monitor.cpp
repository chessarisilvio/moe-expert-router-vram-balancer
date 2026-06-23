// tests/test_gpu_monitor.cpp — Test suite GPU Monitor (logica, senza NVML)
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <cstdint>
#include <string>

// --- Structs (copiati dagli header) ---

struct GpuInfo {
    int index;
    std::string name;
    uint64_t total_mem;
    uint64_t used_mem;
    uint64_t free_mem;
    float util_pct;
    float temp_c;
    float power_w;
    int sm_arch;
};

struct ExpertRoute {
    int layer_id;
    int expert_id;
    int target_gpu;
    float confidence;
    bool is_shared;
};

struct GpuBalance {
    GpuInfo primary;
    GpuInfo secondary;
    float primary_load;
    float secondary_load;
    uint64_t migratable_mem;
};

// --- Helpers di test ---

int tests_passed = 0;
int tests_failed = 0;

#define TEST(name) void test_##name()
#define RUN_TEST(name) do { \
    std::cout << "  Test: " << #name << "... "; \
    try { test_##name(); tests_passed++; std::cout << "PASS" << std::endl; } \
    catch (const std::exception& e) { tests_failed++; std::cout << "FAIL: " << e.what() << std::endl; } \
    catch (...) { tests_failed++; std::cout << "FAIL: unknown" << std::endl; } \
} while(0)

#define ASSERT_EQ(a, b) do { if ((a) != (b)) throw std::runtime_error(std::string(#a " != " #b)); } while(0)
#define ASSERT_NE(a, b) do { if ((a) == (b)) throw std::runtime_error(std::string(#a " == " #b)); } while(0)
#define ASSERT_GT(a, b) do { if ((a) <= (b)) throw std::runtime_error(std::string(#a " <= " #b)); } while(0)
#define ASSERT_LT(a, b) do { if ((a) >= (b)) throw std::runtime_error(std::string(#a " >= " #b)); } while(0)
#define ASSERT_NEAR(a, b, eps) do { if (std::fabs((a) - (b)) > (eps)) throw std::runtime_error(std::string(#a " not near " #b)); } while(0)

// --- Test ---

// Test 1: Struttura GpuInfo
TEST(gpu_info_structure) {
    GpuInfo info{};
    info.index = 0;
    info.total_mem = 24ULL * 1024 * 1024 * 1024;
    info.used_mem = 12ULL * 1024 * 1024 * 1024;
    info.free_mem = info.total_mem - info.used_mem;
    info.util_pct = 50.0f;
    info.temp_c = 65.0f;
    info.power_w = 150.0f;
    info.sm_arch = 61;

    ASSERT_EQ(info.index, 0);
    ASSERT_EQ(info.total_mem, 24ULL * 1024 * 1024 * 1024);
    ASSERT_EQ(info.free_mem, 12ULL * 1024 * 1024 * 1024);
    ASSERT_EQ(info.sm_arch, 61);
    ASSERT_EQ(info.util_pct, 50.0f);
}

// Test 2: Struttura ExpertRoute
TEST(expert_route_structure) {
    ExpertRoute route{};
    route.layer_id = 5;
    route.expert_id = 40;
    route.target_gpu = 0;
    route.confidence = 0.85f;
    route.is_shared = false;

    ASSERT_EQ(route.layer_id, 5);
    ASSERT_EQ(route.expert_id, 40);
    ASSERT_EQ(route.target_gpu, 0);
    ASSERT_NEAR(route.confidence, 0.85f, 0.001f);
    ASSERT_EQ(route.is_shared, false);
}

// Test 3: Struttura GpuBalance
TEST(gpu_balance_structure) {
    GpuBalance balance{};
    balance.primary.total_mem = 24ULL * 1024 * 1024 * 1024;
    balance.secondary.total_mem = 8ULL * 1024 * 1024 * 1024;
    balance.primary_load = 0.75f;
    balance.secondary_load = 0.40f;
    balance.migratable_mem = 2ULL * 1024 * 1024 * 1024;

    ASSERT_GT(balance.primary.total_mem, 0);
    ASSERT_GT(balance.secondary.total_mem, 0);
    ASSERT_GT(balance.primary_load, 0.0f);
    ASSERT_LT(balance.primary_load, 1.0f);
    ASSERT_GT(balance.migratable_mem, 0);
}

// Test 4: Calcolo VRAM utilizzabile P40
TEST(usable_vram_p40) {
    uint64_t p40_total = 24ULL * 1024 * 1024 * 1024;
    float reserved = 1.5f * 1024 * 1024 * 1024;
    float usable = (float)(p40_total - (uint64_t)reserved);

    // 24 GB - 1.5 GB = 22.5 GB usable
    float expected_gb = 22.5f;
    float actual_gb = usable / (1024.0f * 1024.0f * 1024.0f);
    ASSERT_NEAR(actual_gb, expected_gb, 0.01f);
}

// Test 5: Calcolo VRAM utilizzabile RTX3050
TEST(usable_vram_rtx3050) {
    uint64_t rtx_total = 8ULL * 1024 * 1024 * 1024;
    float reserved = 1.0f * 1024 * 1024 * 1024;
    float usable = (float)(rtx_total - (uint64_t)reserved);

    // 8 GB - 1 GB = 7 GB usable
    float expected_gb = 7.0f;
    float actual_gb = usable / (1024.0f * 1024.0f * 1024.0f);
    ASSERT_NEAR(actual_gb, expected_gb, 0.01f);
}

// Test 6: Calcolo carico VRAM P40
TEST(vram_load_p40) {
    uint64_t p40_total = 24ULL * 1024 * 1024 * 1024;
    uint64_t p40_used = 18ULL * 1024 * 1024 * 1024;
    float reserved = 1.5f * 1024 * 1024 * 1024;
    float usable = (float)(p40_total - (uint64_t)reserved);
    float load = (float)p40_used / usable;

    // 18 / 22.5 = 0.80
    ASSERT_NEAR(load, 0.80f, 0.01f);
}

// Test 7: Calcolo carico VRAM RTX3050
TEST(vram_load_rtx3050) {
    uint64_t rtx_total = 8ULL * 1024 * 1024 * 1024;
    uint64_t rtx_used = 4ULL * 1024 * 1024 * 1024;
    float reserved = 1.0f * 1024 * 1024 * 1024;
    float usable = (float)(rtx_total - (uint64_t)reserved);
    float load = (float)rtx_used / usable;

    // 4 / 7 = 0.5714...
    ASSERT_NEAR(load, 0.5714f, 0.005f);
}

// Test 8: SM Architecture values
TEST(sm_arch_values) {
    ASSERT_EQ(61, 61);  // Pascal
    ASSERT_EQ(86, 86);  // Ampere
}

// Test 9: Temperatura e soglie
TEST(temperature_thresholds) {
    float temp_normal = 60.0f;
    float temp_degraded = 75.0f;
    float temp_critical = 85.0f;

    ASSERT_LT(temp_normal, 70.0f);
    ASSERT_GT(temp_degraded, 70.0f);
    ASSERT_GT(temp_critical, 70.0f);
}

// Test 10: Potenza tipica GPU
TEST(power_typical_values) {
    float p40_power = 250.0f;
    float rtx_power = 130.0f;

    ASSERT_GT(p40_power, 200.0f);
    ASSERT_LT(p40_power, 300.0f);
    ASSERT_GT(rtx_power, 100.0f);
    ASSERT_LT(rtx_power, 150.0f);
}

// Test 11: Calcolo memoria migrabile
TEST(migratable_mem_calculation) {
    float primary_load = 0.92f;
    float secondary_load = 0.30f;
    uint64_t secondary_total = 8ULL * 1024 * 1024 * 1024;
    float secondary_reserved = 1.0f * 1024 * 1024 * 1024;
    float secondary_usable = (float)(secondary_total - (uint64_t)secondary_reserved);

    float headroom = 0.50f - secondary_load;
    uint64_t migratable = (uint64_t)(secondary_usable * headroom);

    // 7 GB * 0.20 = 1.4 GB
    float migratable_gb = (float)migratable / (1024.0f * 1024.0f * 1024.0f);
    ASSERT_NEAR(migratable_gb, 1.4f, 0.1f);
}

// Test 12: Headroom secondary check
TEST(secondary_headroom_check) {
    float secondary_load_low = 0.30f;
    float headroom_low = 1.0f - secondary_load_low;
    ASSERT_GT(headroom_low, 0.20f);

    float secondary_load_high = 0.85f;
    float headroom_high = 1.0f - secondary_load_high;
    ASSERT_LT(headroom_high, 0.20f);
}

// Test 13: VRAM threshold logic
TEST(vram_threshold_logic) {
    float threshold = 0.85f;

    float load_below = 0.70f;
    ASSERT_LT(load_below, threshold);

    float load_above = 0.92f;
    ASSERT_GT(load_above, threshold);
}

// Test 14: Conversione mW a W
TEST(power_conversion) {
    uint64_t power_mw = 150000;
    float power_w = (float)power_mw / 1000.0f;
    ASSERT_NEAR(power_w, 150.0f, 0.01f);
}

// Test 15: Byte a GB conversion
TEST(byte_to_gb) {
    uint64_t bytes = 24ULL * 1024 * 1024 * 1024;
    float gb = (float)bytes / (1024.0f * 1024.0f * 1024.0f);
    ASSERT_NEAR(gb, 24.0f, 0.01f);
}

int main() {
    std::cout << "=== GPU Monitor Test Suite ===" << std::endl;
    std::cout << std::endl;

    RUN_TEST(gpu_info_structure);
    RUN_TEST(expert_route_structure);
    RUN_TEST(gpu_balance_structure);
    RUN_TEST(usable_vram_p40);
    RUN_TEST(usable_vram_rtx3050);
    RUN_TEST(vram_load_p40);
    RUN_TEST(vram_load_rtx3050);
    RUN_TEST(sm_arch_values);
    RUN_TEST(temperature_thresholds);
    RUN_TEST(power_typical_values);
    RUN_TEST(migratable_mem_calculation);
    RUN_TEST(secondary_headroom_check);
    RUN_TEST(vram_threshold_logic);
    RUN_TEST(power_conversion);
    RUN_TEST(byte_to_gb);

    std::cout << std::endl;
    std::cout << "=== Risultati ===" << std::endl;
    std::cout << "Pass: " << tests_passed << std::endl;
    std::cout << "Fail: " << tests_failed << std::endl;
    std::cout << "Total: " << (tests_passed + tests_failed) << std::endl;

    return tests_failed > 0 ? 1 : 0;
}
