# MoE Expert Router & VRAM Balancer

**ID**: 202605292235-01 | **Categoria**: ottimizzazione | **Stato**: **Completato**

Monitora VRAM e carico CUDA su P40+RTX3050, instradando dinamicamente i layer MoE del Qwen3.6-35B-A3B sulla P40 e i task multimodali (vision/embedding) sulla RTX 3050.

---

## Architettura

Il progetto fornisce **due implementazioni complementari** dello stesso router:

| Componente | Linguaggio | Scopo |
|---|---|---|
| `gpu_monitor` (C++) | C++17 + NVML | Monitoraggio hardware in tempo reale (VRAM, temperatura, potenza, SM arch) |
| `expert_router` (C++) | C++17 | Routing layer MoE con scoring basato su VRAM, utilizzazione, temperatura |
| `moe_router.py` (Python) | Python 3.12 | Orchestratore Python con NVML ctypes, configurazione JSON, integrazione openclaw |

### Flusso dati

```
NVML → GpuInfo → GpuBalance → ExpertRouter → ExpertRoute[] → JSON/STDOUT
```

1. **Raccolta dati GPU** via NVML (CUDA compute capability, memoria, temperatura, potenza)
2. **Calcolo bilanciamento** VRAM utilizzabile (P40: 24-1.5=22.5 GB, 3050: 8-1=7 GB)
3. **Routing layer-by-layer** — per ogni layer dei 40 del Qwen3.6-35B:
   - Calcola confidenza per P40 e 3050 (VRAM headroom 40%, util 30%, temp 20%, size 10%)
   - Se primary_load > 85% e secondary_headroom > 20% → valuta migrazione layer
   - Layer critici (primi 3 e ultimi 2) non migrano mai
4. **Output** — JSON con routing completo + statistiche distribuzione

### Algoritmo di confidenza

```
confidence = headroom*0.4 + (1-util/100)*0.3 + temp_factor*0.2 + size_factor*0.1
```

- **headroom**: frazione di VRAM libera (sottrae 1.5 GB per P40, 1 GB per 3050)
- **util_factor**: 1 - utilizzazione GPU corrente
- **temp_factor**: degrada da 1.0 a 0.5 tra 70°C e 110°C
- **size_factor**: layer >= 20 (attention superiori) favoriscono P40 (1.2x)

### Configurazione

Parametri principali (default):

| Parametro | Default | Descrizione |
|---|---|---|
| `total_experts` | 256 | Numero totale esperti MoE |
| `routed_per_layer` | 8 | Expert routed per layer |
| `shared_experts` | 1 | Expert condivisi |
| `vram_threshold` | 0.85 | Soglia attivazione bilanciamento |
| `min_confidence` | 0.6 | Soglia minima per routing |
| `monitoring_interval_ms` | 2000 | Intervallo monitoraggio |

---

## Installazione

### Requisiti

- NVIDIA driver con NVML (già presente su Ubuntu 24.04)
- `libnvidia-ml` (linkato automaticamente)
- g++ con supporto C++17
- Python 3.12 (per la versione Python e i test)

### Compilazione

```bash
cd moe-expert-router-vram-balancer
make clean && make
```

Output: `build/moe_router` (binario C++), `build/test_gpu_monitor`, `build/test_expert_router`

### Dipendenze

- **C++**: `-lnvidia-ml` (NVML system library)
- **Python**: zero dipendenze esterne (NVML via ctypes)

---

## Uso

### Binario C++

```bash
# Modalità normale — mostra info GPU + routing
./build/moe_router

# Modalità test — esegue test suite
./build/moe_router --test

# Modalità JSON — output routing in JSON
./build/moe_router --json

# Modalità batch — routing completo con output strutturato
./build/moe_router --batch
```

### Python

```bash
# Esegui l'orchestratore Python
python3 src/moe_router.py

# Con configurazione custom
python3 src/moe_router.py --config config/router.json

# Modalità JSON
python3 src/moe_router.py --json
```

### Test unitari

```bash
# C++
make test
./build/test_gpu_monitor
./build/test_expert_router

# Python
python3 tests/test_moe_router.py
```

### Benchmark

```bash
python3 tests/benchmark_moe_router.py
```

Esegue routing su 4 scenari di carico (1000 iterazioni ciascuno):
- P40 scarico / 3050 scarico
- P40 carico / 3050 scarico
- P40 carico / 3050 carico
- P40 sovraccarico / 3050 scarico

---

## Esempi

### Scenario: P40 al 90% VRAM, 3050 al 30%

```
═══ Bilanciamento VRAM ═══
  Primary (P40):    90.00% carico
  Secondary (3050): 30.00% carico
  Migrabile: 2048 MB

═══ Routing Layer 25 ═══
  Layer 25 → GPU 1 (RTX3050) [confidence=0.72]
  Layer 26 → GPU 0 (P40) [confidence=0.85]
  Layer 27 → GPU 1 (RTX3050) [confidence=0.68]
```

### Scenario: P40 al 60% VRAM, 3050 al 30%

```
═══ Bilanciamento VRAM ═══
  Primary (P40):    60.00% carico
  Secondary (3050): 30.00% carico
  Migrabile: 0 MB

═══ Routing Layer 25 ═══
  Layer 25 → GPU 0 (P40) [confidence=0.91]
  Layer 26 → GPU 0 (P40) [confidence=0.93]
  Layer 27 → GPU 0 (P40) [confidence=0.89]
```

---

## Stato

**Completato il 2026-05-30**

### File del progetto

| File | Descrizione |
|---|---|
| `src/gpu_monitor.h` | Header — struct GpuInfo, ExpertRoute, GpuBalance |
| `src/gpu_monitor.cpp` | Implementazione C++ NVML — init, get_gpu_info, compute_balance |
| `src/expert_router.h` | Header — RouterConfig, RoutingState, ExpertRouter class |
| `src/expert_router.cpp` | Implementazione C++ routing — confidence scoring, migration |
| `src/main.cpp` | Entry point — CLI, test suite, modalità JSON/batch |
| `src/moe_router.py` | Orchestratore Python — NVML ctypes, config JSON, integrazione |
| `Makefile` | Compilazione C++ — target moe_router, test, clean |
| `tests/test_gpu_monitor.cpp` | Test C++ — strutture, calcolo VRAM, bilanciamento |
| `tests/test_expert_router.cpp` | Test C++ — routing low/high load, migration, confidence |
| `tests/test_moe_router.py` | Test Python — ExpertRoute, BalanceState, routing logic |
| `tests/benchmark_moe_router.py` | Benchmark — 4 scenari, 1000 iterazioni, throughput |
| `TASK.md` | Task originale con piano sotto-task |

### Architettura target

- **Primary GPU**: NVIDIA Tesla P40 (24 GB, sm_61 Pascal) — layer MoE Qwen3.6-35B
- **Secondary GPU**: NVIDIA RTX 3050 (8 GB, sm_86 Ampere) — vision/embedding/multimodal
- **Modello**: Qwen3.6-35B-A3B (40 layer, 256 esperti, 8 routed + 1 shared)
- **Quantizzazione**: UD-Q4_K_XL (22.4 GB) / Q3_K_M (16.6 GB)
