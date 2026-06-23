#ifndef EXPERT_ROUTER_H
#define EXPERT_ROUTER_H

#include "gpu_monitor.h"
#include <map>
#include <memory>
#include <mutex>
#include <functional>

// Configurazione del router
struct RouterConfig {
    int primary_gpu = 0;        // P40 index
    int secondary_gpu = 1;      // RTX3050 index
    int total_experts = 256;    // 256 esperti totali
    int routed_per_layer = 8;   // 8 esperti routed per layer
    int shared_experts = 1;     // 1 shared expert
    float vram_threshold = 0.85; // soglia attivazione bilanciamento
    float min_confidence = 0.6;  // soglia minima confidenza routing
    int monitoring_interval_ms = 2000; // intervallo monitoraggio
    bool enable_dynamic_routing = true;
    bool enable_vision_on_secondary = true;
    bool enable_embedding_on_secondary = true;
};

// Stato del routing
struct RoutingState {
    int current_layer = 0;
    int total_layers = 40;      // Qwen3.6-35B ha 40 layer
    std::vector<ExpertRoute> current_routes;
    double last_balance_time = 0.0;
    int re_route_count = 0;
};

// Callback per notifiche di routing
using RouteCallback = std::function<void(const ExpertRoute&)>;

class ExpertRouter {
public:
    explicit ExpertRouter(const RouterConfig& config);
    ~ExpertRouter();

    // Inizializza il router con le GPU
    int init();

    // Calcola routing per un layer specifico
    std::vector<ExpertRoute> route_layer(int layer_id, const GpuBalance& balance);

    // Routing completo per tutti i layer
    std::vector<ExpertRoute> route_all_layers(const GpuBalance& balance);

    // Aggiorna configurazione runtime
    void update_config(const RouterConfig& config);

    // Registra callback per notifiche
    void on_route(const RouteCallback& cb);

    // Ottiene stato corrente
    const RoutingState& get_state() const { return state_; }

    // Log stato routing
    void log_state() const;

private:
    RouterConfig config_;
    RoutingState state_;
    RouteCallback route_cb_;
    std::mutex mutex_;

    // Assegna layer MoE alle GPU
    void assign_moe_layers(const GpuBalance& balance);

    // Assegna embedding/vision alla secondary
    void assign_multimodal_tasks(const GpuBalance& balance);

    // Calcola confidenza routing basata su VRAM disponibile
    float compute_confidence(int layer_id, int target_gpu, const GpuBalance& balance);

    // Determina se un layer deve essere migrato
    bool should_migrate(int layer_id, const GpuBalance& balance);
};

#endif // EXPERT_ROUTER_H
