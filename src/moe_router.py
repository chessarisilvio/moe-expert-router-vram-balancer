#!/usr/bin/env python3
"""
MoE Expert Router & VRAM Balancer — Orchestratore Python

Monitora VRAM e carico CUDA su P40+RTX3050, instradando dinamicamente
i layer MoE del Qwen3.6-35B-A3B e i task multimodali.

Integrazione:
  - Backend locale per openclaw/ai-dashboard (localhost:9191 proxy)
  - Watchdog systemd per fallback automatico
  - CUDA_DEVICE_ORDER=PCI_BUS_ID per GPU ordering stabile
"""

import ctypes
import ctypes.util
import json
import logging
import os
import signal
import sys
import time
import threading
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------

CONFIG_PATH = Path(__file__).parent.parent / "config" / "router.json"

DEFAULT_CONFIG = {
    "primary_gpu": 0,
    "secondary_gpu": 1,
    "total_experts": 256,
    "routed_per_layer": 8,
    "shared_experts": 1,
    "vram_threshold": 0.85,
    "min_confidence": 0.6,
    "monitoring_interval_ms": 2000,
    "enable_dynamic_routing": True,
    "enable_vision_on_secondary": True,
    "enable_embedding_on_secondary": True,
    "log_level": "INFO",
    "log_file": None,
}

# ---------------------------------------------------------------------------
# Log
# ---------------------------------------------------------------------------

logger = logging.getLogger("moe_router")


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format=fmt, handlers=handlers)

# ---------------------------------------------------------------------------
# NVML wrapper (ctypes — nessun pip install necessario)
# ---------------------------------------------------------------------------

class NvmlError(Exception):
    pass


class NvmlLib:
    """Wrapper ctypes su libnvidia-ml.so — zero dipendenze esterne."""

    _instance = None

    def __init__(self):
        lib_name = ctypes.util.find_library("nvidia-ml")
        if not lib_name:
            # Fallback percorso comune
            lib_name = "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1"
        try:
            self.lib = ctypes.CDLL(lib_name)
        except OSError as e:
            raise NvmlError(f"Impossibile caricare libnvidia-ml: {e}")

        # nvmlInit
        self.lib.nvmlInit.restype = ctypes.c_int
        # nvmlShutdown
        self.lib.nvmlShutdown.restype = ctypes.c_int
        # nvmlDeviceGetCount
        self.lib.nvmlDeviceGetCount.restype = ctypes.c_int
        self.lib.nvmlDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        # nvmlDeviceGetHandleByIndex
        self.lib.nvmlDeviceGetHandleByIndex.restype = ctypes.c_int
        self.lib.nvmlDeviceGetHandleByIndex.argtypes = [
            ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
        ]
        # nvmlDeviceGetName
        self.lib.nvmlDeviceGetName.restype = ctypes.c_int
        self.lib.nvmlDeviceGetName.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint
        ]
        # nvmlDeviceGetMemoryInfo
        self.lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        self.lib.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p  # struct pointer
        ]
        # nvmlDeviceGetUtilizationRates
        self.lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
        self.lib.nvmlDeviceGetUtilizationRates.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p
        ]
        # nvmlDeviceGetTemperature
        self.lib.nvmlDeviceGetTemperature.restype = ctypes.c_int
        self.lib.nvmlDeviceGetTemperature.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)
        ]
        # nvmlDeviceGetPowerUsage
        self.lib.nvmlDeviceGetPowerUsage.restype = ctypes.c_int
        self.lib.nvmlDeviceGetPowerUsage.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)
        ]
        # nvmlErrorString
        self.lib.nvmlErrorString.restype = ctypes.c_char_p
        self.lib.nvmlErrorString.argtypes = [ctypes.c_int]

    @staticmethod
    def get_instance() -> "NvmlLib":
        if NvmlLib._instance is None:
            NvmlLib._instance = NvmlLib()
        return NvmlLib._instance

    def error_str(self, ret: int) -> str:
        return self.lib.nvmlErrorString(ret).decode("utf-8")

    def check(self, ret: int):
        if ret != 0:
            raise NvmlError(self.error_str(ret))


# Structs NVML
class NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


class NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class GpuRole(Enum):
    PRIMARY = "primary"      # P40 — MoE layers
    SECONDARY = "secondary"  # RTX3050 — embedding/vision


@dataclass
class GpuSnapshot:
    index: int
    name: str
    total_mem: int          # bytes
    used_mem: int           # bytes
    free_mem: int           # bytes
    util_pct: float         # 0-100
    temp_c: float
    power_w: float
    role: GpuRole = GpuRole.PRIMARY

    @property
    def usable_mem(self) -> int:
        """VRAM disponibile dopo overhead di sistema."""
        if self.role == GpuRole.PRIMARY:
            return self.total_mem - int(1.5 * 1024**3)
        return self.total_mem - int(1.0 * 1024**3)

    @property
    def load(self) -> float:
        """Frazione di VRAM utilizzabile occupata."""
        usable = self.usable_mem
        if usable <= 0:
            return 1.0
        return self.used_mem / usable


@dataclass
class ExpertRoute:
    layer_id: int
    expert_id: int
    target_gpu: int
    confidence: float
    is_shared: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BalanceState:
    primary: GpuSnapshot
    secondary: GpuSnapshot
    primary_load: float
    secondary_load: float
    migratable_mem: int = 0


# ---------------------------------------------------------------------------
# NVML GPU reader
# ---------------------------------------------------------------------------

class GpuReader:
    """Legge snapshot GPU da NVML."""

    def __init__(self, nvml: NvmlLib):
        self.nvml = nvml
        self._handles = {}

    def enumerate(self) -> dict[int, int]:
        """Restituisce {index: pci_bus_id} per ogni GPU."""
        count = ctypes.c_uint(0)
        self.nvml.check(self.nvml.lib.nvmlDeviceGetCount(ctypes.byref(count)))

        mapping = {}
        for i in range(count.value):
            handle = ctypes.c_void_p()
            self.nvml.check(
                self.nvml.lib.nvmlDeviceGetHandleByIndex(i, ctypes.byref(handle))
            )
            self._handles[i] = handle
            mapping[i] = i  # semplificato: index = pci order
        return mapping

    def snapshot(self, index: int) -> GpuSnapshot:
        handle = self._handles.get(index)
        if handle is None:
            raise NvmlError(f"GPU {index} non trovata")

        # Nome
        name_buf = ctypes.create_string_buffer(96)
        self.nvml.check(
            self.nvml.lib.nvmlDeviceGetName(handle, name_buf, 96)
        )
        name = name_buf.value.decode("utf-8")

        # Memoria
        mem = NvmlMemory()
        self.nvml.check(
            self.nvml.lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem))
        )

        # Utilizzo
        util = NvmlUtilization()
        self.nvml.check(
            self.nvml.lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util))
        )

        # Temperatura
        temp = ctypes.c_uint(0)
        self.nvml.check(
            self.nvml.lib.nvmlDeviceGetTemperature(
                handle, 0, ctypes.byref(temp)  # 0 = NVML_TEMPERATURE_GPU
            )
        )

        # Potenza
        power = ctypes.c_uint64(0)
        self.nvml.check(
            self.nvml.lib.nvmlDeviceGetPowerUsage(handle, ctypes.byref(power))
        )

        return GpuSnapshot(
            index=index,
            name=name,
            total_mem=mem.total,
            used_mem=mem.used,
            free_mem=mem.free,
            util_pct=float(util.gpu),
            temp_c=float(temp.value),
            power_w=float(power.value) / 1000.0,
        )

    def snapshots(self, indices: list[int]) -> list[GpuSnapshot]:
        return [self.snapshot(i) for i in indices]


# ---------------------------------------------------------------------------
# Expert Router (Python)
# ---------------------------------------------------------------------------

class ExpertRouterPython:
    """Router MoE — logica di instradamento layer ed esperti."""

    TOTAL_LAYERS = 40
    TOTAL_EXPERTS = 256
    ROUTED_PER_LAYER = 8
    SHARED_EXPERTS = 1

    def __init__(self, config: dict):
        self.config = config
        self.routes: list[ExpertRoute] = []
        self.re_route_count = 0
        self.current_layer = 0

    def compute_confidence(self, layer_id: int, target_gpu: int,
                           balance: BalanceState) -> float:
        gpu = balance.primary if target_gpu == self.config["primary_gpu"] else balance.secondary
        usable = float(gpu.usable_mem)
        headroom = (usable - float(gpu.used_mem)) / usable if usable > 0 else 0

        util_factor = 1.0 - gpu.util_pct / 100.0
        temp_factor = 1.0
        if gpu.temp_c > 70.0:
            temp_factor = max(0.5, 1.0 - (gpu.temp_c - 70.0) / 40.0)

        size_factor = 1.0
        if layer_id >= 20:
            size_factor = 1.2 if target_gpu == self.config["primary_gpu"] else 0.8

        confidence = (headroom * 0.4 + util_factor * 0.3
                      + temp_factor * 0.2 + size_factor * 0.1)
        return max(0.0, min(1.0, confidence))

    def should_migrate(self, layer_id: int, balance: BalanceState) -> bool:
        if balance.primary_load < self.config["vram_threshold"]:
            return False
        if layer_id < 3 or layer_id >= self.TOTAL_LAYERS - 2:
            return False
        secondary_headroom = 1.0 - balance.secondary_load
        return secondary_headroom > 0.20

    def route_layer(self, layer_id: int, balance: BalanceState) -> list[ExpertRoute]:
        self.current_layer = layer_id
        routes: list[ExpertRoute] = []

        target_gpu = self.config["primary_gpu"]
        if self.should_migrate(layer_id, balance):
            conf = self.compute_confidence(layer_id, self.config["secondary_gpu"], balance)
            if conf >= self.config["min_confidence"]:
                target_gpu = self.config["secondary_gpu"]
                self.re_route_count += 1

        base_expert = (layer_id * self.ROUTED_PER_LAYER) % self.TOTAL_EXPERTS
        for e in range(self.ROUTED_PER_LAYER):
            expert_id = (base_expert + e) % self.TOTAL_EXPERTS
            conf = self.compute_confidence(layer_id, target_gpu, balance)
            if conf >= self.config["min_confidence"]:
                routes.append(ExpertRoute(
                    layer_id=layer_id,
                    expert_id=expert_id,
                    target_gpu=target_gpu,
                    confidence=round(conf, 4),
                ))

        # Shared expert su primary
        routes.append(ExpertRoute(
            layer_id=layer_id,
            expert_id=self.TOTAL_EXPERTS,
            target_gpu=self.config["primary_gpu"],
            confidence=round(self.compute_confidence(
                layer_id, self.config["primary_gpu"], balance), 4),
            is_shared=True,
        ))

        return routes

    def route_all(self, balance: BalanceState) -> list[ExpertRoute]:
        self.routes = []
        for layer in range(self.TOTAL_LAYERS):
            self.routes.extend(self.route_layer(layer, balance))

        # Multimodal sulla secondary
        if self.config.get("enable_vision_on_secondary", True):
            self.routes.append(ExpertRoute(
                layer_id=-1, expert_id=-1,
                target_gpu=self.config["secondary_gpu"],
                confidence=1.0,
            ))
        if self.config.get("enable_embedding_on_secondary", True):
            self.routes.append(ExpertRoute(
                layer_id=-2, expert_id=-1,
                target_gpu=self.config["secondary_gpu"],
                confidence=1.0,
            ))

        return self.routes


# ---------------------------------------------------------------------------
# Monitor & Orchestrator
# ---------------------------------------------------------------------------

class MoERouter:
    """Orchestratore principale: monitora, bilancia, instrada."""

    def __init__(self, config: Optional[dict] = None):
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        nvml = NvmlLib.get_instance()
        self.reader = GpuReader(nvml)
        self.router = ExpertRouterPython(self.config)

        # Mappatura GPU
        gpu_map = self.reader.enumerate()
        self.gpu_indices = {
            GpuRole.PRIMARY: self.config["primary_gpu"],
            GpuRole.SECONDARY: self.config["secondary_gpu"],
        }

    def get_balance(self) -> BalanceState:
        """Cattura snapshot e calcola bilanciamento."""
        snapshots = self.reader.snapshots(
            list(self.gpu_indices.values())
        )
        primary = next(s for s in snapshots if s.index == self.config["primary_gpu"])
        secondary = next(s for s in snapshots if s.index == self.config["secondary_gpu"])

        primary.role = GpuRole.PRIMARY
        secondary.role = GpuRole.SECONDARY

        balance = BalanceState(
            primary=primary,
            secondary=secondary,
            primary_load=primary.load,
            secondary_load=secondary.load,
        )

        # Calcola memoria migrabile
        if balance.primary_load > 0.90 and balance.secondary_load < 0.50:
            headroom = 0.50 - balance.secondary_load
            balance.migratable_mem = int(balance.secondary.usable_mem * headroom)

        return balance

    def run_once(self) -> dict:
        """Esegue un ciclo completo: monitora -> bilancia -> instrada."""
        balance = self.get_balance()
        routes = self.router.route_all(balance)

        return {
            "timestamp": time.time(),
            "balance": {
                "primary": {
                    "name": balance.primary.name,
                    "used_gb": round(balance.primary.used_mem / 1024**3, 2),
                    "total_gb": round(balance.primary.total_mem / 1024**3, 2),
                    "load": round(balance.primary_load, 4),
                    "temp_c": balance.primary.temp_c,
                    "power_w": balance.primary.power_w,
                },
                "secondary": {
                    "name": balance.secondary.name,
                    "used_gb": round(balance.secondary.used_mem / 1024**3, 2),
                    "total_gb": round(balance.secondary.total_mem / 1024**3, 2),
                    "load": round(balance.secondary_load, 4),
                    "temp_c": balance.secondary.temp_c,
                    "power_w": balance.secondary.power_w,
                },
                "migratable_gb": round(balance.migratable_mem / 1024**3, 2),
            },
            "routing": {
                "total_routes": len(routes),
                "re_routed": self.router.re_route_count,
                "routes": [r.to_dict() for r in routes],
            },
        }

    def _monitor_loop(self):
        """Loop di monitoraggio in background."""
        interval = self.config["monitoring_interval_ms"] / 1000.0
        while not self._stop_event.is_set():
            try:
                result = self.run_once()
                logger.info(
                    "P%d %.1f%% | P%d %.1f%% | routes=%d | migratable=%.1fGB",
                    result["balance"]["primary"]["load"] * 100,
                    result["balance"]["secondary"]["load"] * 100,
                    result["routing"]["total_routes"],
                    result["balance"]["migratable_gb"],
                )
            except Exception as e:
                logger.error("Errore ciclo monitoraggio: %s", e)
            self._stop_event.wait(interval)

    def start(self):
        """Avvia il monitor in background."""
        if self.running:
            return
        self.running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._monitor_loop,
                                        daemon=True, name="moe-monitor")
        self._thread.start()
        logger.info("MoE Router avviato — intervallo=%dms",
                     self.config["monitoring_interval_ms"])

    def stop(self):
        """Ferma il monitor."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.running = False
        logger.info("MoE Router fermato")

    def status(self) -> str:
        """Stato testuale per logging/dashboard."""
        result = self.run_once()
        b = result["balance"]
        lines = [
            "=== MoE Expert Router Status ===",
            f"  Primary ({b['primary']['name']}): "
            f"{b['primary']['used_gb']}/{b['primary']['total_gb']} GB "
            f"({b['primary']['load']*100:.1f}%) "
            f"T={b['primary']['temp_c']:.0f}C P={b['primary']['power_w']:.1f}W",
            f"  Secondary ({b['secondary']['name']}): "
            f"{b['secondary']['used_gb']}/{b['secondary']['total_gb']} GB "
            f"({b['secondary']['load']*100:.1f}%) "
            f"T={b['secondary']['temp_c']:.0f}C P={b['secondary']['power_w']:.1f}W",
            f"  Migrabile: {b['migratable_gb']:.1f} GB",
            f"  Routing: {result['routing']['total_routes']} route, "
            f"{result['routing']['re_routed']} re-routed",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH) as f:
            user = json.load(f)
        return {**DEFAULT_CONFIG, **user}
    return {**DEFAULT_CONFIG}


def save_config(config: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="MoE Expert Router & VRAM Balancer")
    parser.add_argument("command", choices=["run", "status", "route", "balance"],
                        help="Comando da eseguire")
    parser.add_argument("--layer", type=int, default=None,
                        help="Layer specifico per routing (route)")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH,
                        help="Path config JSON")
    parser.add_argument("--daemon", action="store_true",
                        help="Esegui in modalità daemon")
    args = parser.parse_args()

    # Override config path
    global CONFIG_PATH
    CONFIG_PATH = args.config

    config = load_config()
    setup_logging(config.get("log_level", "INFO"), config.get("log_file"))

    router = MoERouter(config)

    if args.command == "run":
        logger.info("MoE Expert Router — avvio")
        logger.info("GPU: P40 (CUDA0) + RTX3050 (CUDA1)")
        logger.info("Modello: Qwen3.6-35B-A3B (40 layer, 256 esperti)")

        if args.daemon:
            router.start()
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
            finally:
                router.stop()
        else:
            # Singolo ciclo
            result = router.run_once()
            print(json.dumps(result, indent=2))

    elif args.command == "status":
        print(router.status())

    elif args.command == "balance":
        balance = router.get_balance()
        print(json.dumps({
            "primary": {
                "name": balance.primary.name,
                "load": round(balance.primary_load, 4),
                "temp_c": balance.primary.temp_c,
                "power_w": balance.primary.power_w,
            },
            "secondary": {
                "name": balance.secondary.name,
                "load": round(balance.secondary_load, 4),
                "temp_c": balance.secondary.temp_c,
                "power_w": balance.secondary.power_w,
            },
            "migratable_gb": round(balance.migratable_mem / 1024**3, 2),
        }, indent=2))

    elif args.command == "route":
        balance = router.get_balance()
        if args.layer is not None:
            routes = router.router.route_layer(args.layer, balance)
        else:
            routes = router.router.route_all(balance)
        print(json.dumps([r.to_dict() for r in routes], indent=2))


if __name__ == "__main__":
    main()
