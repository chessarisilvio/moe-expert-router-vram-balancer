# Piano: Dynamic Layer Migration patch per llama.cpp
_Da completare dopo installazione RTX 3090 — prerequisito: ≥2 GB VRAM libera per migrazione_

---

## Perché ora non è fattibile

Con P40 (372 MB free) e RTX 3050 (630 MB free), un singolo layer del 35B pesa ~581 MB.
Non esiste headroom fisico per spostare anche un solo layer tra GPU.

Con RTX 3090 (24 GB) + P40 (24 GB):
- Headroom stimato: ~3–5 GB liberi su entrambe le GPU con 35B in split 50/50
- Layer migrabile in ~200–400 ms via CUDA peer-to-peer (NVLink non presente, PCIe gen3)

---

## Test da eseguire appena arriva la 3090

### 1. Baseline split statico (prima di qualsiasi patch)

```bash
# Avvia con split ottimale calcolato da smart-split
smart-split --model 35b --ctx 65536 --format info

# Lancia benchmark con entrambe le GPU
SPLIT=$(smart-split --model 35b --ctx 65536 --format tensor-split)
llama-bench -m /opt/modelli-ai/qwen3.6-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  --tensor-split "$SPLIT" -ngl 99 -n 128 -p 512 -r 5

# Target atteso: >50 tok/s (vs 42.6 su singola P40)
```

### 2. Test MoE Router con headroom reale

```bash
# Avvia moe_router --daemon e verifica che "Migrabile" sia > 0
./build/moe_router --daemon 2000

# Output atteso (con 3090+P40):
#   Primary (P40):    52.3% carico
#   Secondary (3090): 48.7% carico
#   Migrabile: 2340 MB     ← questo numero deve essere > 0
```

### 3. Implementare la patch llama.cpp

**File da modificare:** `llama-mtp/src/llama-model.cpp`

**Punto di intervento:** funzione `load_tensors()`, subito dopo il loop:
```cpp
for (int il = 0; il < n_layer; ++il) {
    pimpl->dev_layer[il] = get_layer_buft_list(il);
}
```

**Approccio:**

#### Step A — Aggiungere endpoint HTTP al server
In `examples/server/server.cpp`, aggiungere:

```
POST /v1/routing/migrate
Body: { "layer_start": 30, "layer_end": 35, "target_gpu": 1 }
Response: { "migrated": 5, "duration_ms": 380 }
```

#### Step B — Implementare la migrazione in llama-model.cpp
```cpp
// Nuova funzione pubblica
int llama_model_migrate_layers(
    llama_model* model,
    int layer_start,
    int layer_end,
    int target_gpu_index
) {
    // 1. Attendi che nessuna inferenza sia in corso (lock su ctx)
    // 2. Per ogni layer in [start, end]:
    //    a. Alloca nuovo buffer sul device target
    //    b. cudaMemcpyPeer(dst, dst_dev, src, src_dev, size)
    //    c. Aggiorna pimpl->dev_layer[il].dev
    //    d. Libera vecchio buffer
    // 3. Invalida il compute graph (force rebuild)
    // 4. Return numero di layer migrati
}
```

#### Step C — Integrare con MoE Router
Nel daemon `run_daemon()` in `main.cpp`:
```cpp
// Quando Migrabile > soglia (es. 1 GB) e squilibrio > 15%:
if (balance.migratable_mem > 1024*1024*1024 &&
    std::abs(balance.primary_load - balance.secondary_load) > 0.15) {

    // Calcola quanti layer spostare
    int layers_to_move = estimate_layers_to_balance(balance, config);

    // Chiama endpoint server
    http_post("http://127.0.0.1:8090/v1/routing/migrate", {
        "layer_start": config.total_layers - layers_to_move,
        "layer_end":   config.total_layers,
        "target_gpu":  1
    });
}
```

---

## Stima impatto performance

| Scenario | Config | tok/s atteso |
|----------|--------|-------------|
| Baseline attuale | 35B solo P40, ctx=65K | 42.6 |
| Split statico 3090+P40 | --tensor-split 0.5,0.5 | 55–65 (stima) |
| Split statico + ctx esteso | --tensor-split 0.5,0.5 ctx=131K | 50–58 |
| Split dinamico (post-patch) | ribilanciamento automatico | +5–10% vs statico |

---

## Complessità implementativa

| Step | Righe C++ | Difficoltà | Prerequisito |
|------|-----------|------------|--------------|
| A: endpoint HTTP | ~150 | bassa | server.cpp familiare |
| B: migrazione CUDA | ~400 | alta | NVML + ggml backend internals |
| C: integrazione router | ~80 | bassa | endpoint A pronto |
| Test + stabilizzazione | — | media | B stabile |

**Stima totale: 3–5 giorni** (con P40+3090 disponibili per testing)

---

## Note architetturali critiche

1. **KV cache**: la KV cache è allocata separatamente dai pesi, e il suo backend segue
   il layer assignment. Dopo la migrazione di un layer, anche la KV cache corrispondente
   deve essere migrata — altrimenti si generano cache miss cross-GPU costosi.

2. **ggml compute graph**: llama.cpp costruisce il graph una volta e lo riesegue.
   Dopo la migrazione i tensor hanno un backend diverso → il graph va invalidato e
   ricostruito. La prima inferenza post-migrazione sarà più lenta (~2–3 secondi).

3. **CUDA peer-to-peer**: P40 (sm_61) e RTX 3090 (sm_86) sono su PCIe gen3 (non NVLink).
   Throughput P2P stimato: ~8–12 GB/s. Migrazione di 5 layer (~2.9 GB) = ~250–360 ms.

4. **Atomicità**: la migrazione deve avvenire tra due token (non mid-inference).
   Usare il lock del context (`llama_context::mutex` o equivalente) per garantire questo.
