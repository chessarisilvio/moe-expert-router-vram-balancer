#!/usr/bin/env python3
"""
Benchmark MoE Expert Router (Python) — performance routing e confidenza.
Esegue cicli di routing con diversi scenari di carico GPU e misura:
  - tempo per layer routing
  - tempo per routing completo (40 layer)
  - throughput (layer/sec)
  - distribuzione routing P40 vs 3050
"""

import sys
import time
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from moe_router import (
    ExpertRouterPython,
    BalanceState,
    GpuSnapshot,
    DEFAULT_CONFIG,
)


def make_balance(primary_load, secondary_load):
    """Crea un BalanceState mockato."""
    primary = GpuSnapshot(
        index=0,
        name="Tesla P40",
        total_mem=24 * 1024**3,
        used_mem=int(primary_load * 22.5 * 1024**3),
        free_mem=0,
        util_pct=60.0,
        temp_c=60.0,
        power_w=180.0,
    )
    secondary = GpuSnapshot(
        index=1,
        name="RTX 3050",
        total_mem=8 * 1024**3,
        used_mem=int(secondary_load * 7.0 * 1024**3),
        free_mem=0,
        util_pct=30.0,
        temp_c=45.0,
        power_w=45.0,
    )
    return BalanceState(
        primary=primary,
        secondary=secondary,
        primary_load=primary_load,
        secondary_load=secondary_load,
    )


def benchmark_scenario(name, config, primary_load, secondary_load, iterations=1000):
    """Esegue un benchmark per uno scenario specifico."""
    router = ExpertRouterPython(config)
    balance = make_balance(primary_load, secondary_load)

    # Warmup
    router.route_all(balance)

    # Benchmark routing layer per layer
    layer_times = []
    for _ in range(iterations):
        start = time.perf_counter()
        for layer in range(40):
            router.route_layer(layer, balance)
        elapsed = time.perf_counter() - start
        layer_times.append(elapsed)

    # Benchmark routing completo
    all_times = []
    for _ in range(iterations):
        start = time.perf_counter()
        router.route_all(balance)
        elapsed = time.perf_counter() - start
        all_times.append(elapsed)

    # Analisi distribuzione routing
    routes = router.route_all(balance)
    p40_count = sum(1 for r in routes if r.target_gpu == 0 and r.layer_id >= 0)
    rtx_count = sum(1 for r in routes if r.target_gpu == 1 and r.layer_id >= 0)
    total_routed = p40_count + rtx_count

    print(f"\n{'='*60}")
    print(f"Scenario: {name}")
    print(f"  Primary load: {primary_load:.0%} | Secondary load: {secondary_load:.0%}")
    print(f"  Iterations: {iterations}")
    print(f"{'='*60}")

    print(f"\n  Routing layer-by-layer (40 layer):")
    print(f"    Media:    {statistics.mean(layer_times)*1000:.3f} ms")
    print(f"    Mediana:  {statistics.median(layer_times)*1000:.3f} ms")
    print(f"    Min:      {min(layer_times)*1000:.3f} ms")
    print(f"    Max:      {max(layer_times)*1000:.3f} ms")
    if len(layer_times) > 1:
        print(f"    StdDev:   {statistics.stdev(layer_times)*1000:.3f} ms")

    print(f"\n  Routing completo (40 layer):")
    print(f"    Media:    {statistics.mean(all_times)*1000:.3f} ms")
    print(f"    Mediana:  {statistics.median(all_times)*1000:.3f} ms")
    print(f"    Min:      {min(all_times)*1000:.3f} ms")
    print(f"    Max:      {max(all_times)*1000:.3f} ms")
    if len(all_times) > 1:
        print(f"    StdDev:   {statistics.stdev(all_times)*1000:.3f} ms")

    print(f"\n  Throughput:")
    avg_all = statistics.mean(all_times)
    print(f"    Layer/sec: {40 / avg_all:.1f}")
    print(f"    Route/sec: {len(routes) / avg_all:,.0f}")

    print(f"\n  Distribuzione routing:")
    print(f"    P40 routes: {p40_count} ({p40_count/total_routed*100:.1f}%)")
    print(f"    RTX3050 routes: {rtx_count} ({rtx_count/total_routed*100:.1f}%)")

    # Analisi confidenza
    confidences = [r.confidence for r in routes if r.layer_id >= 0]
    print(f"\n  Confidenza routing:")
    print(f"    Media:    {statistics.mean(confidences):.4f}")
    print(f"    Mediana:  {statistics.median(confidences):.4f}")
    print(f"    Min:      {min(confidences):.4f}")
    print(f"    Max:      {max(confidences):.4f}")

    return {
        "scenario": name,
        "primary_load": primary_load,
        "secondary_load": secondary_load,
        "avg_layer_ms": statistics.mean(layer_times) * 1000,
        "avg_all_ms": statistics.mean(all_times) * 1000,
        "throughput_layers_per_sec": 40 / statistics.mean(all_times),
        "p40_pct": p40_count / total_routed * 100,
        "rtx_pct": rtx_count / total_routed * 100,
        "avg_confidence": statistics.mean(confidences),
    }


def main():
    print("=" * 60)
    print("  MoE Expert Router — Benchmark Suite")
    print("  Qwen3.6-35B-A3B | P40 + RTX3050 | 256 Experti")
    print("=" * 60)

    config = {**DEFAULT_CONFIG, "min_confidence": 0.6}

    results = []

    # Scenario 1: Entrambe le GPU scariche
    results.append(benchmark_scenario(
        "GPU Scariche (30%/20%)",
        config, 0.30, 0.20, 1000
    ))

    # Scenario 2: Primary medio, Secondary scarico
    results.append(benchmark_scenario(
        "Primary Medio (50%/20%)",
        config, 0.50, 0.20, 1000
    ))

    # Scenario 3: Primary carico, Secondary scarico
    results.append(benchmark_scenario(
        "Primary Carico (80%/20%)",
        config, 0.80, 0.20, 1000
    ))

    # Scenario 4: Primary sovraccarico, Secondary scarico -> migrazione
    results.append(benchmark_scenario(
        "Primary Sovraccarico (95%/20%)",
        config, 0.95, 0.20, 1000
    ))

    # Scenario 5: Primary medio, Secondary carico
    results.append(benchmark_scenario(
        "Secondary Carico (50%/80%)",
        config, 0.50, 0.80, 1000
    ))

    # Scenario 6: Entrambe le GPU cariche
    results.append(benchmark_scenario(
        "Entrambe Cariche (85%/70%)",
        config, 0.85, 0.70, 1000
    ))

    # Scenario 7: Alta soglia confidenza
    config_high_conf = {**DEFAULT_CONFIG, "min_confidence": 0.9}
    results.append(benchmark_scenario(
        "Alta Confidenza (0.9) — Primary Carico (90%/30%)",
        config_high_conf, 0.90, 0.30, 1000
    ))

    # Scenario 8: Dynamic routing disabled
    config_static = {**DEFAULT_CONFIG, "enable_dynamic_routing": False, "min_confidence": 0.6}
    results.append(benchmark_scenario(
        "Routing Statico (disabilitato) — Primary Carico (90%/30%)",
        config_static, 0.90, 0.30, 1000
    ))

    # --- Riepilogo ---
    print(f"\n\n{'='*60}")
    print(f"  RIEPILOGO BENCHMARK")
    print(f"{'='*60}")
    print(f"\n{'Scenario':<45} {'Avg(ms)':>8} {'Lay/sec':>8} {'P40%':>6} {'RTX%':>6} {'Conf':>6}")
    print(f"{'-'*45} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*6}")

    for r in results:
        print(f"  {r['scenario']:<43} {r['avg_all_ms']:>7.3f} {r['throughput_layers_per_sec']:>7.1f} {r['p40_pct']:>5.1f}% {r['rtx_pct']:>5.1f}% {r['avg_confidence']:>5.4f}")

    print(f"\n{'='*60}")
    print(f"  Benchmark completato.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
