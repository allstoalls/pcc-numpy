# CPU feature naming follows NumPy 2.4.4, numpy/_core/tests/test_cpu_features.py.
# Copyright (c) 2005-2025, NumPy Developers. See licenses/NUMPY.txt.
# SPDX-License-Identifier: BSD-3-Clause

"""Separate hardware capabilities from the kernels built into this wheel."""

import os
import platform


def features(flags, machine):
    flags = set(flags)
    aliases = {
        "SSE3": "PNI",
        "SSE41": "SSE4_1",
        "SSE42": "SSE4_2",
        "FMA3": "FMA",
        "LAHF": "LAHF_LM",
        "BMI": "BMI1",
        "LZCNT": "ABM",
        "AVX512VNNI": "AVX512_VNNI",
        "AVX512BITALG": "AVX512_BITALG",
        "AVX512VBMI2": "AVX512_VBMI2",
        "AVX512VPOPCNTDQ": "AVX512_VPOPCNTDQ",
        "AVX512FP16": "AVX512_FP16",
        "AVX512BF16": "AVX512_BF16",
    }
    if machine.lower() in ("aarch64", "arm64"):
        aliases.update(NEON="ASIMD", HALF="ASIMD", VFPV4="ASIMD")
    result = {
        k: aliases.get(k, k) in flags
        for k in "NEON ASIMD FPHP ASIMDHP ASIMDDP ASIMDFHM SVE LSX RVV VSX VSX2 VSX3 VX VXE VXE2".split()
    }
    levels = {
        "X86_V2": "SSE SSE2 SSE3 SSSE3 SSE41 SSE42 POPCNT LAHF CX16",
        "X86_V3": "AVX AVX2 FMA3 BMI BMI2 LZCNT F16C MOVBE",
        "X86_V4": "AVX512F AVX512CD AVX512BW AVX512DQ AVX512VL",
        "AVX512_ICL": "AVX512IFMA AVX512VBMI AVX512VNNI AVX512VBMI2 AVX512BITALG AVX512VPOPCNTDQ VAES VPCLMULQDQ GFNI",
        "AVX512_SPR": "AVX512FP16 AVX512BF16",
    }
    available = True
    for group, chars in levels.items():
        for name in chars.split():
            result[name] = aliases.get(name, name) in flags
            available = available and result[name]
        result[group] = available
    for suffix in ("HALF", "VFPV4"):
        result["NEON_" + ("FP16" if suffix == "HALF" else suffix)] = (
            result["NEON"] and aliases.get(suffix, suffix) in flags
        )
    return result


def detect():
    if os.environ.get("NPY_ENABLE_CPU_FEATURES") and os.environ.get(
        "NPY_DISABLE_CPU_FEATURES"
    ):
        raise ImportError(
            "Both NPY_DISABLE_CPU_FEATURES and NPY_ENABLE_CPU_FEATURES are set"
        )
    machine = platform.machine()
    flags = set()
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as stream:
            for line in stream:
                name, _, data = line.partition(":")
                if name.strip().lower() in ("flags", "features"):
                    flags.update(data.upper().split())
    except OSError:
        if machine.lower() in ("aarch64", "arm64"):
            flags.add("ASIMD")
    return features(flags, machine)
