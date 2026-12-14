#!/usr/bin/env python3
"""
C-ABI Header & Struct Layout Verification for Caraxes Exact Optimizer.

Without `--lib`: verifies ONLY C-ABI header declarations, status/phase enums, and 64-bit
`ctypes.sizeof` / field offsets (`caraxes_optim_config_t` = 16 B, `caraxes_ckpt_receipt_t` = 64 B).
No optimizer step or checkpoint evacuation is simulated in Python. Pass
`--lib /path/to/libcaraxes_exact_optim.so` to execute live C-ABI contract checks.
"""
import argparse
import ctypes
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "include" / "caraxes_exact_optim.h"

CARAXES_OPTIM_OK = 0
CARAXES_OPTIM_ERR_INVALID_ARG = -1
CARAXES_OPTIM_ERR_DEADLINE_EXCEEDED = -2
CARAXES_OPTIM_ERR_CHECKSUM_MISMATCH = -3
CARAXES_OPTIM_ERR_LICENSE = -4


class CaraxesOptimConfig(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("ups_window_ms", ctypes.c_uint32),
        ("nvml_power_cap_w", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class CaraxesCkptReceipt(ctypes.Structure):
    _fields_ = [
        ("param_count", ctypes.c_uint64),
        ("packed_bytes", ctypes.c_uint64),
        ("evac_time_us", ctypes.c_uint64),
        ("sha256_digest", ctypes.c_uint8 * 32),
        ("status_flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


def verify_header_and_alignment() -> dict:
    text = HEADER.read_text(encoding="utf-8")
    for fn_sym in (
        "caraxes_optim_create",
        "caraxes_optim_destroy",
        "caraxes_optim_estimate_bytes",
        "caraxes_optim_step_6bp",
        "caraxes_optim_set_nvml_phase",
        "caraxes_optim_evacuate_6bp",
        "caraxes_optim_restore_verify",
    ):
        assert re.search(rf"\b{fn_sym}\s*\(", text), f"Missing C-ABI function in header: {fn_sym}"
    for field_sym in ("ups_window_ms", "nvml_power_cap_w"):
        assert re.search(rf"\b{field_sym}\b", text), f"Missing struct field in header: {field_sym}"
    for enum_name, enum_val in (
        ("CARAXES_OPTIM_OK", 0),
        ("CARAXES_OPTIM_ERR_INVALID_ARG", -1),
        ("CARAXES_OPTIM_ERR_DEADLINE_EXCEEDED", -2),
        ("CARAXES_OPTIM_ERR_CHECKSUM_MISMATCH", -3),
        ("CARAXES_OPTIM_ERR_LICENSE", -4),
        ("CARAXES_NVML_PHASE_FULL_LOAD", 0),
        ("CARAXES_NVML_PHASE_POWER_CAP", 1),
        ("CARAXES_NVML_PHASE_LOCKED_CLOCK_HOLD", 2),
    ):
        assert re.search(rf"\b{enum_name}\s*=\s*{enum_val}\b", text), f"Enum mismatch in header: {enum_name}={enum_val}"

    assert ctypes.sizeof(CaraxesOptimConfig) == 16
    assert CaraxesOptimConfig.device_id.offset == 0
    assert CaraxesOptimConfig.ups_window_ms.offset == 4
    assert CaraxesOptimConfig.nvml_power_cap_w.offset == 8
    assert CaraxesOptimConfig.flags.offset == 12

    assert ctypes.sizeof(CaraxesCkptReceipt) == 64
    assert CaraxesCkptReceipt.param_count.offset == 0
    assert CaraxesCkptReceipt.packed_bytes.offset == 8
    assert CaraxesCkptReceipt.evac_time_us.offset == 16
    assert CaraxesCkptReceipt.sha256_digest.offset == 24
    assert CaraxesCkptReceipt.status_flags.offset == 56
    assert CaraxesCkptReceipt.reserved.offset == 60
    return {
        "header_symbols": "PASS",
        "sizeof_caraxes_optim_config_t": ctypes.sizeof(CaraxesOptimConfig),
        "sizeof_caraxes_ckpt_receipt_t": ctypes.sizeof(CaraxesCkptReceipt),
    }


def run_live_cdll_checks(lib_path: str) -> dict:
    lib = ctypes.CDLL(lib_path)
    lib.caraxes_optim_create.argtypes = [ctypes.POINTER(CaraxesOptimConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.caraxes_optim_create.restype = ctypes.c_int32
    lib.caraxes_optim_destroy.argtypes = [ctypes.c_void_p]
    lib.caraxes_optim_destroy.restype = None
    lib.caraxes_optim_estimate_bytes.argtypes = [ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
    lib.caraxes_optim_estimate_bytes.restype = ctypes.c_int32

    ctx = ctypes.c_void_p(0)
    assert lib.caraxes_optim_create(None, ctypes.byref(ctx)) == CARAXES_OPTIM_ERR_INVALID_ARG
    bad_cfg = CaraxesOptimConfig(-1, 30000, 300, 0)
    assert lib.caraxes_optim_create(ctypes.byref(bad_cfg), ctypes.byref(ctx)) == CARAXES_OPTIM_ERR_INVALID_ARG
    zero_win = CaraxesOptimConfig(0, 0, 300, 0)
    assert lib.caraxes_optim_create(ctypes.byref(zero_win), ctypes.byref(ctx)) == CARAXES_OPTIM_ERR_INVALID_ARG
    est_b = ctypes.c_uint64(0)
    assert lib.caraxes_optim_estimate_bytes(0, ctypes.byref(est_b)) == CARAXES_OPTIM_ERR_INVALID_ARG
    assert lib.caraxes_optim_estimate_bytes(1024, ctypes.byref(est_b)) == CARAXES_OPTIM_OK
    assert est_b.value == 6176
    return {"live_cdll_null_and_sizing_guards": "PASS"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Caraxes Exact Optimizer C-ABI header & live library checker.")
    ap.add_argument("--lib", default="", help="Path to compiled evaluation libcaraxes_exact_optim.so")
    args = ap.parse_args()

    rep = verify_header_and_alignment()
    if args.lib:
        rep.update(run_live_cdll_checks(args.lib))
        rep["mode"] = "live_cdll_contract"
    else:
        rep["mode"] = "header_and_abi_layout_only"
        rep["note"] = (
            "No optimizer step or checkpoint evacuation is simulated in Python. "
            "Pass --lib <compiled_binary> to run live C-ABI contract checks."
        )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
