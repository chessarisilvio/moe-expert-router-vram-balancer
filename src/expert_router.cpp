#include "expert_router.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <sstream>
#include <iomanip>

ExpertRouter::ExpertRouter(const RouterConfig& config)
    : config_(config), state_{} {
    state_.total_layers = 40; // Qwen3.6-35B architecture
}

ExpertRouter::~ExpertRouter() = default;

int ExpertRouter::init() {
    // NVML già inizializzato da main() — qui solo setup router
    std::cout << "ExpertRouter initialized: "
              << "primary=GPU" << config_.primary_gpu
              << ", secondary=GPU" << config_.secondary_gpu
              << std::endl;
    return 0;
}

float ExpertRouter::compute_confidence(int layer_id, int target_gpu, const GpuBalance& balance) {
    const GpuInfo& gpu = (target_gpu == config_.primary_gpu) ? balance.primary : balance.secondary;

    // Fattori di confidenza:
    // 1. VRAM headroom disponibile
    float usable = (float)(gpu.total_mem - (target_gpu == config_.primary_gpu ? 1.5 : 1.0) * 1024 * 1024 * 1024);
    float headroom = (usable - (float)gpu.used_mem) / usable;

    // 2. Utilizzo corrente GPU (meno carico = più confidenza)
    float util_factor = 1.0f - gpu.util_pct / 100.0f;

    // 3. Temperatura (degradazione se > 70°C)
    float temp_factor = 1.0f;
    if (gpu.temp_c > 70.0f) {
        temp_factor = std::max(0.5f, 1.0f - (gpu.temp_c - 70.0f) / 40.0f);
    }

    // 4. Dimensione layer (layer grandi su GPU con più VRAM)
    float size_factor = 1.0f;
    if (layer_id >= 20) {
        // Layer superiori (attention) sono più pesanti
        size_factor = (target_gpu == config_.primary_gpu) ? 1.2f : 0.8f;
    }

    float confidence = (headroom * 0.4f + util_factor * 0.3f + temp_factor * 0.2f + size_factor * 0.1f);
    return std::clamp(confidence, 0.0f, 1.0f);
}

bool ExpertRouter::should_migrate(int layer_id, const GpuBalance& balance) {
    // Migra se:
    // 1. Primary è > threshold VRAM
    // 2. Secondary ha headroom sufficiente
    // 3. Layer non è critico (non nei primi 3 o ultimi 2)
    if (balance.primary_load < config_.vram_threshold) {
        return false;
    }

    // Non migrare layer critici
    if (layer_id < 3 || layer_id >= state_.total_layers - 2) {
        return false;
    }

    // Secondary deve avere almeno 20% headroom
    float secondary_headroom = 1.0f - balance.secondary_load;
    return secondary_headroom > 0.20f;
}

void ExpertRouter::assign_moe_layers(const GpuBalance& balance) {
    state_.current_routes.clear();

    for (int layer = 0; layer < state_.total_layers; layer++) {
        // Determina GPU target per questo layer
        int target_gpu = config_.primary_gpu;

        // Se primary è sovraccarico e layer non critico, valuta migration
        if (should_migrate(layer, balance)) {
            float conf = compute_confidence(layer, config_.secondary_gpu, balance);
            if (conf >= config_.min_confidence) {
                target_gpu = config_.secondary_gpu;
            }
        }

        // Assegna 8 esperti routed + 1 shared
        int base_expert = (layer * config_.routed_per_layer) % config_.total_experts;

        for (int e = 0; e < config_.routed_per_layer; e++) {
            ExpertRoute route{};
            route.layer_id = layer;
            route.expert_id = (base_expert + e) % config_.total_experts;
            route.target_gpu = target_gpu;
            route.is_shared = false;
            route.confidence = compute_confidence(layer, target_gpu, balance);

            if (route.confidence >= config_.min_confidence) {
                state_.current_routes.push_back(route);
                if (route_cb_) {
                    route_cb_(route);
                }
            }
        }

        // Shared expert — sempre su primary (P40) per coerenza
        ExpertRoute shared{};
        shared.layer_id = layer;
        shared.expert_id = config_.total_experts; // indice shared
        shared.target_gpu = config_.primary_gpu;
        shared.is_shared = true;
        shared.confidence = compute_confidence(layer, config_.primary_gpu, balance);
        state_.current_routes.push_back(shared);
    }
}

void ExpertRouter::assign_multimodal_tasks(const GpuBalance& /*balance*/) {
    if (!config_.enable_vision_on_secondary && !config_.enable_embedding_on_secondary) {
        return;
    }

    // Embedding e vision vanno sulla secondary (RTX3050)
    // per liberare VRAM sulla P40 per i layer MoE
    if (config_.enable_vision_on_secondary) {
        ExpertRoute vision{};
        vision.layer_id = -1; // -1 = non-layer task
        vision.expert_id = -1;
        vision.target_gpu = config_.secondary_gpu;
        vision.is_shared = false;
        vision.confidence = 1.0f;
        state_.current_routes.push_back(vision);
    }

    if (config_.enable_embedding_on_secondary) {
        ExpertRoute embedding{};
        embedding.layer_id = -2; // -2 = embedding task
        embedding.expert_id = -1;
        embedding.target_gpu = config_.secondary_gpu;
        embedding.is_shared = false;
        embedding.confidence = 1.0f;
        state_.current_routes.push_back(embedding);
    }
}

std::vector<ExpertRoute> ExpertRouter::route_layer(int layer_id, const GpuBalance& balance) {
    std::lock_guard<std::mutex> lock(mutex_);

    state_.current_layer = layer_id;
    state_.current_routes.clear();

    int target_gpu = config_.primary_gpu;

    if (should_migrate(layer_id, balance)) {
        float conf = compute_confidence(layer_id, config_.secondary_gpu, balance);
        if (conf >= config_.min_confidence) {
            target_gpu = config_.secondary_gpu;
            state_.re_route_count++;
        }
    }

    int base_expert = (layer_id * config_.routed_per_layer) % config_.total_experts;

    for (int e = 0; e < config_.routed_per_layer; e++) {
        ExpertRoute route{};
        route.layer_id = layer_id;
        route.expert_id = (base_expert + e) % config_.total_experts;
        route.target_gpu = target_gpu;
        route.is_shared = false;
        route.confidence = compute_confidence(layer_id, target_gpu, balance);
        state_.current_routes.push_back(route);
    }

    // Shared expert
    ExpertRoute shared{};
    shared.layer_id = layer_id;
    shared.expert_id = config_.total_experts;
    shared.target_gpu = config_.primary_gpu;
    shared.is_shared = true;
    shared.confidence = compute_confidence(layer_id, config_.primary_gpu, balance);
    state_.current_routes.push_back(shared);

    return state_.current_routes;
}

std::vector<ExpertRoute> ExpertRouter::route_all_layers(const GpuBalance& balance) {
    std::lock_guard<std::mutex> lock(mutex_);

    assign_moe_layers(balance);
    assign_multimodal_tasks(balance);

    state_.last_balance_time = 0.0;
    return state_.current_routes;
}

void ExpertRouter::update_config(const RouterConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = config;
    std::cout << "Router config updated: threshold=" << config_.vram_threshold
              << ", min_confidence=" << config_.min_confidence << std::endl;
}

void ExpertRouter::on_route(const RouteCallback& cb) {
    std::lock_guard<std::mutex> lock(mutex_);
    route_cb_ = cb;
}

void ExpertRouter::log_state() const {
    std::ostringstream oss;
    oss << "=== Router State ===\n"
        << "  Layer: " << state_.current_layer << "/" << state_.total_layers << "\n"
        << "  Routes: " << state_.current_routes.size() << "\n"
        << "  Re-routes: " << state_.re_route_count << "\n"
        << "  Config: threshold=" << config_.vram_threshold
        << ", min_conf=" << config_.min_confidence
        << ", dynamic=" << (config_.enable_dynamic_routing ? "on" : "off")
        << "\n";

    // Conta per GPU
    int p40_routes = 0, rtx_routes = 0;
    for (const auto& r : state_.current_routes) {
        if (r.target_gpu == config_.primary_gpu) p40_routes++;
        else rtx_routes++;
    }
    oss << "  P40 routes: " << p40_routes << "\n"
        << "  RTX3050 routes: " << rtx_routes << "\n";

    std::cout << oss.str();
}
