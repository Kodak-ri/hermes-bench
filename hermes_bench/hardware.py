"""Hardware memory sampler interface, calibrated RTX 3060 Ti mock, and Linux/nvidia-smi sampler."""

from __future__ import annotations

import random
import shutil
import subprocess
import time
from typing import Dict, List, Optional

from hermes_bench.schemas import HardwareSummary, MemorySample


RTX_3060_TI_VRAM_MB = 8192.0
TARGET_SYSTEM_RAM_MB = 16384.0


HARDWARE_PRESETS: Dict[str, Dict[str, float]] = {
    "rtx3060ti_in_budget": {
        "base_vram_mb": 4650.0,
        "kv_vram_mb_per_1k": 34.5,  # ~6911 MB at 65536 tokens (fits 8192 MB)
        "base_ram_mb": 6800.0,
        "kv_ram_mb_per_1k": 67.0,   # ~11191 MB at 65536 tokens (fits 16384 MB)
        "vram_total_mb": RTX_3060_TI_VRAM_MB,
        "ram_total_mb": TARGET_SYSTEM_RAM_MB,
    },
    "rtx3060ti_vram_spillover": {
        "base_vram_mb": 5850.0,
        "kv_vram_mb_per_1k": 42.5,  # ~8635 MB at 65536 tokens (exceeds 8192 MB VRAM)
        "base_ram_mb": 10200.0,
        "kv_ram_mb_per_1k": 76.0,   # ~15181 MB at 65536 tokens
        "vram_total_mb": RTX_3060_TI_VRAM_MB,
        "ram_total_mb": TARGET_SYSTEM_RAM_MB,
    },
    "rtx3060ti_ram_spillover": {
        "base_vram_mb": 4800.0,
        "kv_vram_mb_per_1k": 35.0,  # ~7094 MB at 65536 tokens (fits VRAM)
        "base_ram_mb": 12400.0,
        "kv_ram_mb_per_1k": 78.0,   # ~17512 MB at 65536 tokens (exceeds 16384 MB RAM)
        "vram_total_mb": RTX_3060_TI_VRAM_MB,
        "ram_total_mb": TARGET_SYSTEM_RAM_MB,
    },
    "rtx3060ti_both_spillover": {
        "base_vram_mb": 6100.0,
        "kv_vram_mb_per_1k": 44.0,  # ~8984 MB at 65536 tokens (exceeds VRAM)
        "base_ram_mb": 12600.0,
        "kv_ram_mb_per_1k": 82.0,   # ~17974 MB at 65536 tokens (exceeds RAM)
        "vram_total_mb": RTX_3060_TI_VRAM_MB,
        "ram_total_mb": TARGET_SYSTEM_RAM_MB,
    },
}


def summarize_memory_samples(
    samples: List[MemorySample],
    *,
    target_vram_mb: float = RTX_3060_TI_VRAM_MB,
    target_ram_mb: float = TARGET_SYSTEM_RAM_MB,
    source: str = "mock",
) -> HardwareSummary:
    """Aggregate MemorySample observations into a HardwareSummary (fail-closed if empty)."""
    if not samples:
        return HardwareSummary(
            target_vram_mb=float(target_vram_mb),
            target_ram_mb=float(target_ram_mb),
            peak_vram_mb=0.0,
            peak_ram_mb=0.0,
            avg_vram_mb=0.0,
            avg_ram_mb=0.0,
            vram_within_budget=False,
            ram_within_budget=False,
            samples_count=0,
            source=source,
            samples=[],
        )

    peak_vram = max(s.vram_used_mb for s in samples)
    peak_ram = max(s.ram_used_mb for s in samples)
    avg_vram = sum(s.vram_used_mb for s in samples) / len(samples)
    avg_ram = sum(s.ram_used_mb for s in samples) / len(samples)

    return HardwareSummary(
        target_vram_mb=round(float(target_vram_mb), 2),
        target_ram_mb=round(float(target_ram_mb), 2),
        peak_vram_mb=round(peak_vram, 2),
        peak_ram_mb=round(peak_ram, 2),
        avg_vram_mb=round(avg_vram, 2),
        avg_ram_mb=round(avg_ram, 2),
        vram_within_budget=peak_vram <= float(target_vram_mb),
        ram_within_budget=peak_ram <= float(target_ram_mb),
        samples_count=len(samples),
        source=source,
        samples=list(samples),
    )


class MockHardwareSampler:
    """Deterministic hardware telemetry simulator calibrated for RTX 3060 Ti 8 GB + 16 GB RAM."""

    def __init__(
        self,
        *,
        preset: str = "rtx3060ti_in_budget",
        base_vram_mb: Optional[float] = None,
        kv_vram_mb_per_1k: Optional[float] = None,
        base_ram_mb: Optional[float] = None,
        kv_ram_mb_per_1k: Optional[float] = None,
        vram_total_mb: Optional[float] = None,
        ram_total_mb: Optional[float] = None,
        seed: int = 42,
        source: Optional[str] = None,
    ) -> None:
        if preset not in HARDWARE_PRESETS:
            raise ValueError(f"Unknown hardware preset '{preset}'. Valid: {sorted(HARDWARE_PRESETS)}")
        cfg = HARDWARE_PRESETS[preset]
        self.preset = preset
        self.base_vram_mb = float(cfg["base_vram_mb"] if base_vram_mb is None else base_vram_mb)
        self.kv_vram_mb_per_1k = float(cfg["kv_vram_mb_per_1k"] if kv_vram_mb_per_1k is None else kv_vram_mb_per_1k)
        self.base_ram_mb = float(cfg["base_ram_mb"] if base_ram_mb is None else base_ram_mb)
        self.kv_ram_mb_per_1k = float(cfg["kv_ram_mb_per_1k"] if kv_ram_mb_per_1k is None else kv_ram_mb_per_1k)
        self.vram_total_mb = float(cfg["vram_total_mb"] if vram_total_mb is None else vram_total_mb)
        self.ram_total_mb = float(cfg["ram_total_mb"] if ram_total_mb is None else ram_total_mb)
        self.seed = seed
        self.source = source or f"mock:{preset}"
        self._rng = random.Random(seed)
        self._samples: List[MemorySample] = []
        self._step_s = 0.0

    def reset(self) -> None:
        self._rng = random.Random(self.seed)
        self._samples.clear()
        self._step_s = 0.0

    def sample(self, context_tokens: int = 0) -> MemorySample:
        ctx = max(0, int(context_tokens))
        ctx_k = ctx / 1000.0
        # Slight deterministic micro-jitter (+/- 12 MB VRAM, +/- 24 MB RAM)
        vram_jitter = self._rng.uniform(-12.0, 12.0)
        ram_jitter = self._rng.uniform(-24.0, 24.0)

        vram_used = max(256.0, self.base_vram_mb + self.kv_vram_mb_per_1k * ctx_k + vram_jitter)
        ram_used = max(512.0, self.base_ram_mb + self.kv_ram_mb_per_1k * ctx_k + ram_jitter)

        self._step_s += 0.25
        obs = MemorySample(
            timestamp_s=round(self._step_s, 3),
            vram_used_mb=round(vram_used, 2),
            vram_total_mb=round(self.vram_total_mb, 2),
            ram_used_mb=round(ram_used, 2),
            ram_total_mb=round(self.ram_total_mb, 2),
            source=self.source,
            context_tokens=ctx,
        )
        self._samples.append(obs)
        return obs

    def summarize(
        self,
        target_vram_mb: float = RTX_3060_TI_VRAM_MB,
        target_ram_mb: float = TARGET_SYSTEM_RAM_MB,
    ) -> HardwareSummary:
        return summarize_memory_samples(
            self._samples,
            target_vram_mb=target_vram_mb,
            target_ram_mb=target_ram_mb,
            source=self.source,
        )


def _read_proc_meminfo() -> tuple[float, float]:
    """Return (ram_used_mb, ram_total_mb) from /proc/meminfo, or (0.0, 0.0) if unavailable."""
    try:
        mem_total_kb = 0.0
        mem_available_kb = 0.0
        mem_free_kb = 0.0
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    mem_total_kb = float(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_available_kb = float(line.split()[1])
                elif line.startswith("MemFree:"):
                    mem_free_kb = float(line.split()[1])
        if mem_total_kb <= 0.0:
            return (0.0, 0.0)
        avail_kb = mem_available_kb if mem_available_kb > 0.0 else mem_free_kb
        used_kb = max(0.0, mem_total_kb - avail_kb)
        return (round(used_kb / 1024.0, 2), round(mem_total_kb / 1024.0, 2))
    except OSError:
        return (0.0, 0.0)


def _query_nvidia_smi(timeout_s: float = 3.0) -> Optional[tuple[float, float]]:
    """Return (vram_used_mb, vram_total_mb) via nvidia-smi, or None if unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            return None
        first_line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
        if not first_line:
            return None
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2:
            return None
        return (round(float(parts[0]), 2), round(float(parts[1]), 2))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class SystemHardwareSampler:
    """Real host hardware sampler using /proc/meminfo and optional nvidia-smi with graceful fallback."""

    def __init__(self, *, gpu_timeout_s: float = 3.0) -> None:
        self._gpu_timeout_s = gpu_timeout_s
        self._samples: List[MemorySample] = []
        self._t0 = time.monotonic()
        self._has_nvidia_smi = shutil.which("nvidia-smi") is not None
        self.source = "system:nvidia-smi+procfs" if self._has_nvidia_smi else "system:procfs_no_gpu"

    def reset(self) -> None:
        self._samples.clear()
        self._t0 = time.monotonic()

    def sample(self, context_tokens: int = 0) -> MemorySample:
        ram_used, ram_total = _read_proc_meminfo()
        gpu_info = _query_nvidia_smi(timeout_s=self._gpu_timeout_s)
        if gpu_info is not None:
            vram_used, vram_total = gpu_info
            sample_source = "system:nvidia-smi+procfs"
        else:
            vram_used, vram_total = (0.0, 0.0)
            sample_source = "system:procfs_no_gpu"

        obs = MemorySample(
            timestamp_s=round(time.monotonic() - self._t0, 3),
            vram_used_mb=vram_used,
            vram_total_mb=vram_total,
            ram_used_mb=ram_used,
            ram_total_mb=ram_total,
            source=sample_source,
            context_tokens=max(0, int(context_tokens)),
        )
        self._samples.append(obs)
        return obs

    def summarize(
        self,
        target_vram_mb: float = RTX_3060_TI_VRAM_MB,
        target_ram_mb: float = TARGET_SYSTEM_RAM_MB,
    ) -> HardwareSummary:
        return summarize_memory_samples(
            self._samples,
            target_vram_mb=target_vram_mb,
            target_ram_mb=target_ram_mb,
            source=self.source,
        )
