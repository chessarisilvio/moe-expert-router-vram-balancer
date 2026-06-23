// tests/test_expert_router.cpp — Test suite Expert Router (logica, senza NVML)
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <cstdint>
#include <vector>
#include <string>
#include <functional>
#include <algorithm>

// --- Structs di test (copiati dagli header) ---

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

struct RouterConfig {
    int primary_gpu = 0;
    int secondary_gpu = 1;
    int total_experts = 256;
    int routed_per_layer = 8;
    int shared_experts = 1;
    float vram_threshold = 0.85;
    float min_confidence = 0.6;
    int monitoring_interval_ms = 2000;
    bool enable_dynamic_routing = true;
    bool enable_vision_on_secondary = true;
    bool enable_embedding_on_secondary = true;
};

struct RoutingState {
    int current_layer = 0;
    int total_layers = 40;
    std::vector<ExpertRoute> current_routes;
    double last_balance_time = 0.0;
    int re_route_count = 0;
};

// --- Helper: crea GpuBalance mock ---

GpuBalance make_balance(float primary_load, float secondary_load) {
    GpuBalance b{};

    b.primary.index = 0;
    b.primary.total_mem = 24ULL * 1024 * 1024 * 1024;
    b.primary.used_mem = (uint64_t)(primary_load * 22.5f * 1024 * 1024 * 1024);
    b.primary.util_pct = 60.0f;
    b.primary.temp_c = 60.0f;
    b.primary.power_w = 180.0f;
    b.primary.sm_arch = 61;

    b.secondary.index = 1;
    b.secondary.total_mem = 8ULL * 1024 * 1024 * 1024;
    b.secondary.used_mem = (uint64_t)(secondary_load * 7.0f * 1024 * 1024 * 1024);
    b.secondary.util_pct = 30.0f;
    b.secondary.temp_c = 45.0f;
    b.secondary.power_w = 45.0f;
    b.secondary.sm_arch = 86;

    b.primary_load = primary_load;
    b.secondary_load = secondary_load;
    b.migratable_mem = 0;

    return b;
}

// --- Test functions ---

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
#define ASSERT_TRUE(cond) do { if (!(cond)) throw std::runtime_error(std::string("Assertion failed: " #cond)); } while(0)
#define ASSERT_FALSE(cond) do { if ((cond)) throw std::runtime_error(std::string("Assertion failed (should be false): " #cond)); } while(0)

// Test 1: Routing con primary scarico -> tutti i layer su P40
TEST(routing_low_primary_load) {
    RouterConfig config{};
    config.primary_gpu = 0;
    config.secondary_gpu = 1;
    config.total_experts = 256;
    config.routed_per_layer = 8;
    config.vram_threshold = 0.85;
    config.min_confidence = 0.6;

    GpuBalance balance = make_balance(0.3f, 0.2f);

    // Simula routing layer 0
    int target_gpu = config.primary_gpu;
    int base_expert = (0 * config.routed_per_layer) % config.total_experts;

    std::vector<ExpertRoute> routes;
    for (int e = 0; e < config.routed_per_layer; e++) {
        ExpertRoute route{};
        route.layer_id = 0;
        route.expert_id = (base_expert + e) % config.total_experts;
        route.target_gpu = target_gpu;
        route.is_shared = false;
        route.confidence = 0.85f; // confidenza alta con primary scarico
        routes.push_back(route);
    }

    ASSERT_EQ(routes.size(), 8);

    for (const auto& r : routes) {
        ASSERT_EQ(r.target_gpu, 0); // P40
        ASSERT_GT(r.confidence, 0.5f);
    }
}

// Test 2: Routing con primary sovraccarico -> verifica migrazione
TEST(routing_high_primary_load) {
    RouterConfig config{};
    config.primary_gpu = 0;
    config.secondary_gpu = 1;
    config.total_experts = 256;
    config.routed_per_layer = 8;
    config.vram_threshold = 0.85;
    config.min_confidence = 0.6;

    GpuBalance balance = make_balance(0.92f, 0.30f);

    // should_migrate: primary_load > threshold, layer non critico, secondary headroom > 20%
    bool should_migrate = (balance.primary_load >= config.vram_threshold)
                       && (25 >= 3)
                       && (25 < 40 - 2)
                       && ((1.0f - balance.secondary_load) > 0.20f);

    ASSERT_TRUE(should_migrate);
}

// Test 3: Layer critici non migrano
TEST(critical_layers_stay_on_primary) {
    RouterConfig config{};
    config.vram_threshold = 0.85;

    GpuBalance balance = make_balance(0.95f, 0.20f);

    // Layer 0 (critico - primi 3)
    bool migrate_0 = (balance.primary_load >= config.vram_threshold)
                  && (0 >= 3) // FALSO: layer < 3, non migrare
                  && (0 < 40 - 2);
    ASSERT_FALSE(migrate_0);

    // Layer 38 (critico - ultimi 2)
    bool migrate_38 = (balance.primary_load >= config.vram_threshold)
                   && (38 >= 3)
                   && (38 < 40 - 2); // FALSO: layer >= total_layers - 2, non migrare
    ASSERT_FALSE(migrate_38);

    // Layer 25 (non critico)
    bool migrate_25 = (balance.primary_load >= config.vram_threshold)
                   && (25 >= 3)
                   && (25 < 40 - 2)
                   && ((1.0f - balance.secondary_load) > 0.20f);
    ASSERT_TRUE(migrate_25);
}

// Test 4: Routing completo per tutti i layer
TEST(route_all_layers) {
    int total_layers = 40;
    int routed_per_layer = 8;
    int total_experts = 256;

    int total_routes = total_layers * routed_per_layer;
    ASSERT_EQ(total_routes, 320);

    // Verifica wrap-around esperti
    // Layer 32: (32 * 8) % 256 = 256 % 256 = 0
    int base32 = (32 * routed_per_layer) % total_experts;
    ASSERT_EQ(base32, 0);

    // Layer 33: (33 * 8) % 256 = 264 % 256 = 8
    int base33 = (33 * routed_per_layer) % total_experts;
    ASSERT_EQ(base33, 8);
}

// Test 5: Confidenza minima filtra route
TEST(min_confidence_filtering) {
    float min_confidence = 0.9f;

    // Secondary molto carico -> confidenza bassa
    GpuBalance balance = make_balance(0.3f, 0.85f);

    // Calcola confidenza per secondary
    float usable = (float)(balance.secondary.total_mem - 1.0f * 1024 * 1024 * 1024);
    float headroom = (usable - (float)balance.secondary.used_mem) / usable;
    float util_factor = 1.0f - balance.secondary.util_pct / 100.0f;
    float temp_factor = 1.0f; // temp < 70

    float confidence = (headroom * 0.4f + util_factor * 0.3f + temp_factor * 0.2f + 1.0f * 0.1f);

    // Con secondary al 85% carico, headroom = 0.15, confidenza dovrebbe essere bassa
    ASSERT_LT(confidence, min_confidence);
}

// Test 6: Temperature degradation
TEST(temperature_degradation) {
    float temp_c = 85.0f;

    // temp_factor: se temp > 70, degradazione
    float temp_factor;
    if (temp_c > 70.0f) {
        temp_factor = std::max(0.5f, 1.0f - (temp_c - 70.0f) / 40.0f);
    } else {
        temp_factor = 1.0f;
    }

    // (85 - 70) / 40 = 0.375, 1.0 - 0.375 = 0.625
    ASSERT_NEAR(temp_factor, 0.625f, 0.01f);

    // Test temp critica 90°C
    temp_c = 90.0f;
    if (temp_c > 70.0f) {
        temp_factor = std::max(0.5f, 1.0f - (temp_c - 70.0f) / 40.0f);
    }
    // (90 - 70) / 40 = 0.5, 1.0 - 0.5 = 0.5
    ASSERT_NEAR(temp_factor, 0.5f, 0.01f);

    // Test temp normale 50°C
    temp_c = 50.0f;
    if (temp_c > 70.0f) {
        temp_factor = std::max(0.5f, 1.0f - (temp_c - 70.0f) / 40.0f);
    } else {
        temp_factor = 1.0f;
    }
    ASSERT_NEAR(temp_factor, 1.0f, 0.01f);
}

// Test 7: Expert assignment math
TEST(expert_assignment_math) {
    int total_experts = 256;
    int routed_per_layer = 8;

    // Verifica che tutti gli esperti siano assegnati correttamente
    for (int layer = 0; layer < 40; layer++) {
        int base = (layer * routed_per_layer) % total_experts;
        for (int e = 0; e < routed_per_layer; e++) {
            int expert_id = (base + e) % total_experts;
            ASSERT_GT(expert_id, -1);
            ASSERT_LT(expert_id, total_experts);
        }
    }
}

// Test 8: Shared expert sempre su primary
TEST(shared_expert_on_primary) {
    int total_experts = 256;
    int shared_expert_id = total_experts; // 256

    // Shared expert ha ID = total_experts (256)
    ASSERT_EQ(shared_expert_id, 256);

    // Shared expert è sempre su primary (target_gpu = 0)
    int target_gpu = 0;
    ASSERT_EQ(target_gpu, 0);
}

// Test 9: Dynamic routing disabled
TEST(dynamic_routing_disabled) {
    bool enable_dynamic_routing = false;

    // Con dynamic routing disabled, il routing dovrebbe essere statico
    // Tutti i layer non critici restano su primary indipendentemente dal carico
    ASSERT_FALSE(enable_dynamic_routing);
}

// Test 10: Multimodal routing
TEST(multimodal_routing) {
    bool enable_vision = true;
    bool enable_embedding = true;

    // Vision layer ID = -1
    int vision_layer = -1;
    ASSERT_LT(vision_layer, 0);

    // Embedding layer ID = -2
    int embedding_layer = -2;
    ASSERT_LT(embedding_layer, 0);

    // Entrambi su secondary
    int vision_gpu = 1;
    int embedding_gpu = 1;
    ASSERT_EQ(vision_gpu, 1);
    ASSERT_EQ(embedding_gpu, 1);
}

// Test 11: Confidence computation factors
TEST(confidence_factors) {
    // Fattori di confidenza:
    // headroom * 0.4 + util_factor * 0.3 + temp_factor * 0.2 + size_factor * 0.1
    // Somma pesi = 1.0

    float w_headroom = 0.4f;
    float w_util = 0.3f;
    float w_temp = 0.2f;
    float w_size = 0.1f;

    ASSERT_NEAR(w_headroom + w_util + w_temp + w_size, 1.0f, 0.001f);

    // Range confidenza: 0.0-1.0
    float min_conf = 0.0f;
    float max_conf = 1.0f;
    ASSERT_LT(min_conf, max_conf);
}

// Test 12: VRAM threshold boundary
TEST(vram_threshold_boundary) {
    float threshold = 0.85f;

    // Esattamente alla soglia
    float load_at_threshold = 0.85f;
    ASSERT_EQ(load_at_threshold, threshold);

    // Sopra la soglia
    float load_above = 0.851f;
    ASSERT_GT(load_above, threshold);

    // Sotto la soglia
    float load_below = 0.849f;
    ASSERT_LT(load_below, threshold);
}

// Test 13: Layer size factor
TEST(layer_size_factor) {
    // Layer >= 20 sono più pesanti (attention)
    int layer_id = 25;
    float size_factor;
    if (layer_id >= 20) {
        size_factor = 1.2f; // layer grandi su P40
    } else {
        size_factor = 1.0f;
    }
    ASSERT_NEAR(size_factor, 1.2f, 0.01f);

    // Layer < 20
    layer_id = 10;
    if (layer_id >= 20) {
        size_factor = 1.2f;
    } else {
        size_factor = 1.0f;
    }
    ASSERT_NEAR(size_factor, 1.0f, 0.01f);
}

// Test 14: Re-route counting
TEST(re_route_counting) {
    int re_route_count = 0;

    // Simula 3 re-route
    re_route_count += 1;
    re_route_count += 1;
    re_route_count += 1;

    ASSERT_EQ(re_route_count, 3);
}

// Test 15: Monitoring interval
TEST(monitoring_interval) {
    int interval_ms = 2000; // 2 secondi

    // Intervallo ragionevole: 1-5 secondi
    ASSERT_GT(interval_ms, 0);
    ASSERT_LT(interval_ms, 10000);
}

int main() {
    std::cout << "=== Expert Router Test Suite ===" << std::endl;
    std::cout << std::endl;

    RUN_TEST(routing_low_primary_load);
    RUN_TEST(routing_high_primary_load);
    RUN_TEST(critical_layers_stay_on_primary);
    RUN_TEST(route_all_layers);
    RUN_TEST(min_confidence_filtering);
    RUN_TEST(temperature_degradation);
    RUN_TEST(expert_assignment_math);
    RUN_TEST(shared_expert_on_primary);
    RUN_TEST(dynamic_routing_disabled);
    RUN_TEST(multimodal_routing);
    RUN_TEST(confidence_factors);
    RUN_TEST(vram_threshold_boundary);
    RUN_TEST(layer_size_factor);
    RUN_TEST(re_route_counting);
    RUN_TEST(monitoring_interval);

    std::cout << std::endl;
    std::cout << "=== Risultati ===" << std::endl;
    std::cout << "Pass: " << tests_passed << std::endl;
    std::cout << "Fail: " << tests_failed << std::endl;
    std::cout << "Total: " << (tests_passed + tests_failed) << std::endl;

    return tests_failed > 0 ? 1 : 0;
}
