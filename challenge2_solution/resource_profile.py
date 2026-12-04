"""
Shared resource-profiling utilities for the Challenge 2 "lightweight AI"
benchmark: parameter counts, model size on disk, MAC-based FLOP estimates,
measured wall-clock inference latency, and an energy-per-inference ESTIMATE.

Energy note: no physical power measurement was taken (no target embedded
board was available). The energy figure is a standard order-of-magnitude
proxy: MACs x energy-per-MAC, using ~4.6 pJ/MAC for 32-bit floating point
compute, the commonly cited figure from Horowitz, "Computing's Energy
Problem (and what we can do about it)," ISSCC 2014 (45nm process). This is
useful for COMPARING architectures on the same scale, not as a claim about
real deployed hardware, which would typically use INT8 and a specific
accelerator with a very different, usually much lower, pJ/MAC figure.
"""
import time

import numpy as np

PJ_PER_MAC_FP32 = 4.6  # Horowitz, ISSCC 2014 (order-of-magnitude reference, 45nm fp32)


def energy_uj_per_inference(macs: int, pj_per_mac: float = PJ_PER_MAC_FP32) -> float:
    return macs * pj_per_mac / 1e6  # pJ -> microjoules


def measure_latency_ms(fn, n_warmup: int = 10, n_runs: int = 200) -> float:
    for _ in range(n_warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        fn()
    return 1000 * (time.perf_counter() - t0) / n_runs


def torch_model_size_bytes(state_dict) -> int:
    total = 0
    for t in state_dict.values():
        total += t.numel() * t.element_size()
    return total


def torch_count_params(state_dict) -> int:
    return sum(t.numel() for t in state_dict.values())
