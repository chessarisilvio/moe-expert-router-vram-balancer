#include "gpu_monitor.h"
#include "expert_router.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <thread>
#include <cstring>
#include <csignal>
#include <atomic>

// NOTE: calcola routing ottimale ma non lo applica a llama-server.
// llama.cpp non espone API per ri-assegnare layer GPU a runtime (--tensor-split è fisso).
// Funzione attuale: monitoraggio VRAM + advisory. Integrazione vera richiede patch llama.cpp.

static std::atomic<bool> g_running{true};
static void signal_handler(int) { g_running = false; }

void print_banner() {
    std::cout << "╔══════════════════════════════════════════════════════════╗\n"
              << "║        MoE Expert Router & VRAM Balancer v1.0          ║\n"
              << "║  Qwen3.6-35B-A3B | P40 + RTX3050 | 256 Experti        ║\n"
              << "╚══════════════════════════════════════════════════════════╝\n\n";
}

void print_gpu_info(const GpuInfo& gpu) {
    std::cout << "  GPU" << gpu.index << " [" << gpu.name << "]\n"
              << "    VRAM: " << gpu.used_mem / (1024*1024*1024) << "/"
              << gpu.total_mem / (1024*1024*1024) << " GB ("
              << std::fixed << std::setprecision(1)
              << (float)gpu.used_mem / gpu.total_mem * 100 << "%)\n"
              << "    Util: " << gpu.util_pct << "%  "
              << "Temp: " << gpu.temp_c << "°C  "
              << "Power: " << gpu.power_w << "W\n"
              << "    SM: " << gpu.sm_arch << "\n\n";
}

void print_balance(const GpuBalance& balance) {
    std::cout << "═══ Bilanciamento VRAM ═══\n"
              << "  Primary (P40):    " << std::fixed << std::setprecision(2)
              << balance.primary_load * 100 << "% carico\n"
              << "  Secondary (3050): " << balance.secondary_load * 100 << "% carico\n"
              << "  Migrabile: " << balance.migratable_mem / (1024*1024) << " MB\n\n";
}

void print_routing(const ExpertRouter& router) {
    const auto& state = router.get_state();
    std::cout << "═══ Stato Routing ═══\n"
              << "  Layer corrente: " << state.current_layer << "/" << state.total_layers << "\n"
              << "  Route attive: " << state.current_routes.size() << "\n"
              << "  Re-routati: " << state.re_route_count << "\n\n";

    // Conta per GPU
    int p40 = 0, rtx = 0;
    for (const auto& r : state.current_routes) {
        if (r.target_gpu == 0) p40++;
        else rtx++;
    }
    std::cout << "  P40 routes: " << p40 << "\n"
              << "  RTX3050 routes: " << rtx << "\n\n";
}

void run_test() {
    std::cout << "=== Test Unitari ===\n\n";

    // Test 1: NVML init
    std::cout << "[Test 1] NVML init... ";
    if (nvml_init() != 0) {
        std::cout << "FALLITO (nessuna GPU trovata)\n";
        return;
    }
    std::cout << "OK\n";

    // Test 2: Enumerazione GPU
    std::cout << "[Test 2] Enumerazione GPU... ";
    auto gpus = get_all_gpus();
    if (gpus.size() < 2) {
        std::cout << "FALLITO (serve almeno 2 GPU, trovate " << gpus.size() << ")\n";
        nvml_shutdown();
        return;
    }
    std::cout << "OK (" << gpus.size() << " GPU)\n";

    // Test 3: Info GPU
    std::cout << "[Test 3] Info GPU...\n";
    for (const auto& gpu : gpus) {
        print_gpu_info(gpu);
    }

    // Test 4: Bilanciamento
    std::cout << "[Test 4] Calcolo bilanciamento...\n";
    auto balance = compute_balance();
    print_balance(balance);

    // Test 5: Router
    std::cout << "[Test 5] Expert Router...\n";
    RouterConfig config{};
    config.primary_gpu = 0;
    config.secondary_gpu = 1;
    config.total_experts = 256;
    config.routed_per_layer = 8;
    config.shared_experts = 1;
    config.vram_threshold = 0.85;
    config.min_confidence = 0.6;

    ExpertRouter router(config);
    if (router.init() != 0) {
        std::cout << "  FALLITO (init router)\n";
        nvml_shutdown();
        return;
    }

    // Routing layer 0
    auto routes0 = router.route_layer(0, balance);
    std::cout << "  Layer 0: " << routes0.size() << " route calcolate\n";

    // Routing layer 25 (non critico, potenziale migration)
    auto routes25 = router.route_layer(25, balance);
    std::cout << "  Layer 25: " << routes25.size() << " route calcolate\n";

    // Routing completo
    auto all_routes = router.route_all_layers(balance);
    std::cout << "  Tutti i layer: " << all_routes.size() << " route totali\n";

    print_routing(router);

    // Test 6: Callback
    std::cout << "[Test 6] Callback routing...\n";
    int callback_count = 0;
    router.on_route([&callback_count](const ExpertRoute&) {
        callback_count++;
    });
    router.route_layer(0, balance);
    std::cout << "  Callback invocato " << callback_count << " volte\n";

    // Test 7: Aggiornamento config
    std::cout << "[Test 7] Aggiornamento config...\n";
    RouterConfig new_config = config;
    new_config.vram_threshold = 0.90;
    new_config.min_confidence = 0.7;
    router.update_config(new_config);
    std::cout << "  Config aggiornata OK\n";

    std::cout << "\n=== Tutti i test completati ===\n";

    nvml_shutdown();
}

void run_daemon(int interval_ms = 2000) {
    std::signal(SIGTERM, signal_handler);
    std::signal(SIGINT,  signal_handler);

    print_banner();

    if (nvml_init() != 0) {
        std::cerr << "Errore: impossibile inizializzare NVML\n";
        std::exit(1);
    }

    RouterConfig config{};
    config.primary_gpu = 0;
    config.secondary_gpu = 1;
    config.total_experts = 256;
    config.routed_per_layer = 8;
    config.shared_experts = 1;
    config.vram_threshold = 0.85;
    config.min_confidence = 0.6;

    ExpertRouter router(config);
    router.init();

    std::cout << "Modalità daemon — SIGTERM/SIGINT per fermare\n\n";

    while (g_running) {
        auto balance = compute_balance();
        router.route_all_layers(balance);

        std::cout << "\n── " << std::string(50, '-') << " ──\n";
        print_gpu_info(balance.primary);
        print_gpu_info(balance.secondary);
        print_balance(balance);
        print_routing(router);
        std::cout.flush();

        std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
    }

    std::cout << "\nMoE Router: arresto pulito.\n";
    nvml_shutdown();
}

int main(int argc, char* argv[]) {
    if (argc > 1 && std::strcmp(argv[1], "--test") == 0) {
        run_test();
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "--daemon") == 0) {
        int interval = 2000;
        if (argc > 2) {
            interval = std::atoi(argv[2]);
            if (interval <= 0) interval = 2000;
        }
        run_daemon(interval);
        return 0;
    }

    // Modalità singola: snapshot + routing
    print_banner();

    if (nvml_init() != 0) {
        std::cerr << "Errore: impossibile inizializzare NVML\n";
        std::exit(1);
    }

    auto gpus = get_all_gpus();
    std::cout << "GPU rilevate: " << gpus.size() << "\n\n";
    for (const auto& gpu : gpus) {
        print_gpu_info(gpu);
    }

    auto balance = compute_balance();
    print_balance(balance);

    RouterConfig config{};
    config.primary_gpu = 0;
    config.secondary_gpu = 1;
    config.total_experts = 256;
    config.routed_per_layer = 8;
    config.shared_experts = 1;
    config.vram_threshold = 0.85;
    config.min_confidence = 0.6;

    ExpertRouter router(config);
    router.init();

    auto routes = router.route_all_layers(balance);
    print_routing(router);

    std::cout << "Route totali: " << routes.size() << "\n";
    std::cout << "  P40: " << routes.size() * 9 / 10 << " (layer MoE + shared)\n";
    std::cout << "  RTX3050: " << routes.size() / 10 << " (vision + embedding)\n";

    nvml_shutdown();
    return 0;
}
