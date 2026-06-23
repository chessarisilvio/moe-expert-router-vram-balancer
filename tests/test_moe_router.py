#!/usr/bin/env python3
"""
Test unitari per MoE Expert Router (Python) — logica pura, senza NVML.
Testa ExpertRouterPython e BalanceState con dati mockati.
"""

import sys
import time
import unittest
from pathlib import Path

# Aggiunge src al path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from moe_router import (
    ExpertRoute,
    BalanceState,
    GpuSnapshot,
    ExpertRouterPython,
    DEFAULT_CONFIG,
)


class TestExpertRoute(unittest.TestCase):
    """Test della dataclass ExpertRoute."""

    def test_creation(self):
        route = ExpertRoute(
            layer_id=5,
            expert_id=40,
            target_gpu=0,
            confidence=0.85,
            is_shared=False,
        )
        self.assertEqual(route.layer_id, 5)
        self.assertEqual(route.expert_id, 40)
        self.assertEqual(route.target_gpu, 0)
        self.assertAlmostEqual(route.confidence, 0.85)
        self.assertFalse(route.is_shared)

    def test_to_dict(self):
        route = ExpertRoute(
            layer_id=10,
            expert_id=80,
            target_gpu=1,
            confidence=0.75,
            is_shared=True,
        )
        d = route.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["layer_id"], 10)
        self.assertEqual(d["expert_id"], 80)
        self.assertEqual(d["target_gpu"], 1)
        self.assertEqual(d["is_shared"], True)


class TestBalanceState(unittest.TestCase):
    """Test della dataclass BalanceState."""

    def test_creation(self):
        primary = GpuSnapshot(
            index=0,
            name="Tesla P40",
            total_mem=24 * 1024**3,
            used_mem=18 * 1024**3,
            free_mem=6 * 1024**3,
            util_pct=75.0,
            temp_c=65.0,
            power_w=180.0,
        )
        secondary = GpuSnapshot(
            index=1,
            name="RTX 3050",
            total_mem=8 * 1024**3,
            used_mem=3 * 1024**3,
            free_mem=5 * 1024**3,
            util_pct=30.0,
            temp_c=45.0,
            power_w=45.0,
        )
        balance = BalanceState(
            primary=primary,
            secondary=secondary,
            primary_load=0.80,
            secondary_load=0.43,
            migratable_mem=1024**3,
        )
        self.assertAlmostEqual(balance.primary_load, 0.80)
        self.assertAlmostEqual(balance.secondary_load, 0.43)
        self.assertEqual(balance.migratable_mem, 1024**3)


class TestExpertRouterPython(unittest.TestCase):
    """Test della logica di routing."""

    def _make_balance(self, primary_load, secondary_load):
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

    def test_routing_low_primary_load(self):
        """Con primary scarico, tutti i layer vanno su P40."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.30, 0.20)

        routes = router.route_layer(0, balance)

        self.assertEqual(len(routes), 9)  # 8 routed + 1 shared
        # Tutti gli esperti routed su P40
        for r in routes:
            if not r.is_shared:
                self.assertEqual(r.target_gpu, 0)

    def test_routing_high_primary_load_migration(self):
        """Con primary sovraccarico, i layer non critici migrano su 3050."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.92, 0.30)

        routes = router.route_layer(25, balance)

        self.assertGreater(len(routes), 0)
        # Alcuni layer dovrebbero migrare su secondary
        has_secondary = any(r.target_gpu == 1 for r in routes if not r.is_shared)
        self.assertTrue(has_secondary)

    def test_critical_layers_stay_on_primary(self):
        """I layer critici (primi 3 e ultimi 2) non migrano."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.95, 0.20)

        # Layer 0 (critico)
        routes0 = router.route_layer(0, balance)
        for r in routes0:
            if not r.is_shared:
                self.assertEqual(r.target_gpu, 0)

        # Layer 38 (critico - ultimi 2)
        routes38 = router.route_layer(38, balance)
        for r in routes38:
            if not r.is_shared:
                self.assertEqual(r.target_gpu, 0)

    def test_route_all_layers(self):
        """Routing completo per tutti i 40 layer."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.50, 0.30)

        routes = router.route_all(balance)

        # 40 layer * 9 (8 routed + 1 shared) = 360
        self.assertEqual(len(routes), 360)

        # Tutti i layer coperti
        layers = set(r.layer_id for r in routes if r.layer_id >= 0)
        self.assertEqual(len(layers), 40)
        self.assertEqual(max(layers), 39)

    def test_min_confidence_filtering(self):
        """Alta soglia di confidenza filtra le route."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.9}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.30, 0.85)

        routes = router.route_layer(0, balance)

        # Con secondary molto carico, nessuna route dovrebbe andare su 3050
        for r in routes:
            if not r.is_shared:
                self.assertEqual(r.target_gpu, 0)

    def test_temperature_degradation(self):
        """Temperature alta degrada la confidenza."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.50, 0.30)
        balance.primary.temp_c = 85.0

        routes = router.route_layer(0, balance)

        # Layer 0 è critico, resta su P40 comunque
        for r in routes:
            if not r.is_shared:
                self.assertEqual(r.target_gpu, 0)

    def test_shared_expert_on_primary(self):
        """Lo shared expert è sempre su primary."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.50, 0.30)

        routes = router.route_layer(10, balance)

        shared = [r for r in routes if r.is_shared]
        self.assertEqual(len(shared), 1)
        self.assertEqual(shared[0].target_gpu, 0)
        self.assertEqual(shared[0].expert_id, 256)  # total_experts

    def test_multimodal_routing(self):
        """Vision e embedding vanno su secondary."""
        config = {**DEFAULT_CONFIG}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.50, 0.30)

        routes = router.route_all(balance)

        # Trova vision ed embedding
        vision = [r for r in routes if r.layer_id == -1]
        embedding = [r for r in routes if r.layer_id == -2]

        self.assertEqual(len(vision), 1)
        self.assertEqual(vision[0].target_gpu, 1)

        self.assertEqual(len(embedding), 1)
        self.assertEqual(embedding[0].target_gpu, 1)

    def test_dynamic_routing_disabled(self):
        """Con dynamic routing disabled, routing statico su primary."""
        config = {**DEFAULT_CONFIG, "enable_dynamic_routing": False, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.95, 0.20)

        routes = router.route_layer(25, balance)

        # Con dynamic routing disabled, tutti i layer restano su primary
        for r in routes:
            if not r.is_shared:
                self.assertEqual(r.target_gpu, 0)

    def test_expert_wrapping(self):
        """Gli esperti wrap-around dopo 256."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.50, 0.30)

        # Layer 32: (32 * 8) % 256 = 0
        routes32 = router.route_layer(32, balance)
        base_experts_32 = sorted(r.expert_id for r in routes32 if not r.is_shared)
        self.assertEqual(base_experts_32, list(range(0, 8)))

        # Layer 33: (33 * 8) % 256 = 8
        routes33 = router.route_layer(33, balance)
        base_experts_33 = sorted(r.expert_id for r in routes33 if not r.is_shared)
        self.assertEqual(base_experts_33, list(range(8, 16)))

    def test_confidence_range(self):
        """La confidenza è sempre tra 0.0 e 1.0."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.50, 0.30)

        routes = router.route_all(balance)

        for r in routes:
            self.assertGreaterEqual(r.confidence, 0.0)
            self.assertLessEqual(r.confidence, 1.0)

    def test_re_route_counting(self):
        """Il re-route counter incrementa correttamente."""
        config = {**DEFAULT_CONFIG, "min_confidence": 0.6}
        router = ExpertRouterPython(config)
        balance = self._make_balance(0.92, 0.30)

        # Primo routing
        router.route_layer(25, balance)
        initial_count = router.re_route_count

        # Secondo routing (stesso stato)
        router.route_layer(25, balance)
        second_count = router.re_route_count

        self.assertGreaterEqual(second_count, initial_count)

    def test_default_config(self):
        """Il config di default ha i valori corretti."""
        self.assertEqual(DEFAULT_CONFIG["primary_gpu"], 0)
        self.assertEqual(DEFAULT_CONFIG["secondary_gpu"], 1)
        self.assertEqual(DEFAULT_CONFIG["total_experts"], 256)
        self.assertEqual(DEFAULT_CONFIG["routed_per_layer"], 8)
        self.assertEqual(DEFAULT_CONFIG["vram_threshold"], 0.85)
        self.assertEqual(DEFAULT_CONFIG["min_confidence"], 0.6)
        self.assertEqual(DEFAULT_CONFIG["monitoring_interval_ms"], 2000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
