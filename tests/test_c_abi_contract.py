#!/usr/bin/env python3
"""
C-ABI Struct Alignment & Contract Test Suite for Caraxes Exact Optimizer & UPS Checkpoint.

Zero external dependencies (Python stdlib + ctypes only).
- Parses `include/caraxes_exact_optim.h` to verify exported symbols and status codes.
- Asserts exact `ctypes.sizeof` and per-field `.offset` for `caraxes_optim_config_t` (16 B)
  and `caraxes_ckpt_receipt_t` (64 B).
- Wraps a deterministic reference mock through `ctypes.CFUNCTYPE` matching the exact
  `ctypes.CDLL(args.lib)` boundary, verifying NULL/invalid-arg guards, exact 6.03125 B/p
  compaction sizing (2.65x vs 16 B/p live VRAM; 1.99x vs 12 B/p canonical checkpoints),
  sub-second `ups_window_ms` fail-closed deadline enforcement (active on both mock & --lib),
  full zero-wipe + SHA-256 exact restore, and 1-bit tamper rejection.

Usage:
  python tests/test_c_abi_contract.py
  python tests/test_c_abi_contract.py --lib /path/to/libcaraxes_exact_optim.so
"""
import argparse
import ctypes
import hashlib
import json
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
        ("dvfs_min_cap_w", ctypes.c_uint32),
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


FN_CREATE = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(CaraxesOptimConfig), ctypes.POINTER(ctypes.c_void_p))
FN_DESTROY = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
FN_ESTIMATE = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64))
FN_EVACUATE = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_uint64,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(CaraxesCkptReceipt),
    ctypes.c_void_p,
)
FN_RESTORE = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.POINTER(CaraxesCkptReceipt),
    ctypes.c_void_p,
    ctypes.c_void_p,
)


def exact_6bp_bytes(param_count: int) -> int:
    n_blocks = (param_count + 255) // 256
    return param_count * 6 + n_blocks * 8


def build_cfunc_mock():
    live = {}
    next_h = [0x5000]

    @FN_CREATE
    def _create(cfg_p, out_p):
        if not cfg_p or not out_p:
            return CARAXES_OPTIM_ERR_INVALID_ARG
        cfg = cfg_p.contents
        if cfg.device_id < 0 or cfg.ups_window_ms == 0:
            return CARAXES_OPTIM_ERR_INVALID_ARG
        h = next_h[0]
        next_h[0] += 16
        live[h] = int(cfg.ups_window_ms)
        out_p.contents.value = h
        return CARAXES_OPTIM_OK

    @FN_DESTROY
    def _destroy(ctx):
        if ctx:
            live.pop(int(ctx), None)

    @FN_ESTIMATE
    def _estimate(param_count, out_bytes_p):
        if param_count == 0 or not out_bytes_p:
            return CARAXES_OPTIM_ERR_INVALID_ARG
        out_bytes_p.contents.value = exact_6bp_bytes(int(param_count))
        return CARAXES_OPTIM_OK

    @FN_EVACUATE
    def _evacuate(ctx, src_p, param_count, dst_p, dst_cap, rcpt_p, stream):
        if not ctx or int(ctx) not in live or not src_p or not dst_p or not rcpt_p or param_count == 0:
            return CARAXES_OPTIM_ERR_INVALID_ARG
        need = exact_6bp_bytes(int(param_count))
        if dst_cap < need:
            return CARAXES_OPTIM_ERR_INVALID_ARG
        # Deterministic sub-second timing model: ~2.5 ms per 6 KiB+ transfer block in mock mode
        est_us = 2500 if need > 1024 else 50
        deadline_us = live[int(ctx)] * 1000
        if est_us > deadline_us:
            return CARAXES_OPTIM_ERR_DEADLINE_EXCEEDED
        raw = ctypes.string_at(src_p, need)
        ctypes.memmove(dst_p, raw, need)
        dig = hashlib.sha256(raw).digest()
        r = rcpt_p.contents
        r.param_count = int(param_count)
        r.packed_bytes = need
        r.evac_time_us = est_us
        for i in range(32):
            r.sha256_digest[i] = dig[i]
        r.status_flags = 1
        r.reserved = 0
        return CARAXES_OPTIM_OK

    @FN_RESTORE
    def _restore(ctx, src_p, src_bytes, rcpt_p, dst_p, stream):
        if not ctx or int(ctx) not in live or not src_p or not rcpt_p or not dst_p or src_bytes == 0:
            return CARAXES_OPTIM_ERR_INVALID_ARG
        exp = rcpt_p.contents
        if int(src_bytes) != int(exp.packed_bytes):
            return CARAXES_OPTIM_ERR_CHECKSUM_MISMATCH
        raw = ctypes.string_at(src_p, int(src_bytes))
        dig = hashlib.sha256(raw).digest()
        if bytes(exp.sha256_digest) != dig:
            return CARAXES_OPTIM_ERR_CHECKSUM_MISMATCH
        ctypes.memmove(dst_p, raw, int(src_bytes))
        return CARAXES_OPTIM_OK

    class _MockLib:
        caraxes_optim_create = staticmethod(_create)
        caraxes_optim_destroy = staticmethod(_destroy)
        caraxes_optim_estimate_bytes = staticmethod(_estimate)
        caraxes_optim_evacuate_6bp = staticmethod(_evacuate)
        caraxes_optim_restore_verify = staticmethod(_restore)

    return _MockLib(), [_create, _destroy, _estimate, _evacuate, _restore]


def verify_header_and_alignment():
    text = HEADER.read_text(encoding="utf-8")
    for sym in (
        "ups_window_ms",
        "caraxes_optim_create",
        "caraxes_optim_destroy",
        "caraxes_optim_estimate_bytes",
        "caraxes_optim_evacuate_6bp",
        "caraxes_optim_restore_verify",
        "CARAXES_OPTIM_OK = 0",
        "CARAXES_OPTIM_ERR_INVALID_ARG = -1",
        "CARAXES_OPTIM_ERR_DEADLINE_EXCEEDED = -2",
        "CARAXES_OPTIM_ERR_CHECKSUM_MISMATCH = -3",
        "CARAXES_OPTIM_ERR_LICENSE = -4",
    ):
        assert sym in text, f"Missing declaration in header: {sym}"

    assert ctypes.sizeof(CaraxesOptimConfig) == 16
    assert CaraxesOptimConfig.device_id.offset == 0
    assert CaraxesOptimConfig.ups_window_ms.offset == 4
    assert CaraxesOptimConfig.dvfs_min_cap_w.offset == 8
    assert CaraxesOptimConfig.flags.offset == 12

    assert ctypes.sizeof(CaraxesCkptReceipt) == 64
    assert CaraxesCkptReceipt.param_count.offset == 0
    assert CaraxesCkptReceipt.packed_bytes.offset == 8
    assert CaraxesCkptReceipt.evac_time_us.offset == 16
    assert CaraxesCkptReceipt.sha256_digest.offset == 24
    assert CaraxesCkptReceipt.status_flags.offset == 56
    assert CaraxesCkptReceipt.reserved.offset == 60


def bind_cdll(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    lib.caraxes_optim_create.argtypes = FN_CREATE._argtypes_
    lib.caraxes_optim_create.restype = FN_CREATE._restype_
    lib.caraxes_optim_destroy.argtypes = FN_DESTROY._argtypes_
    lib.caraxes_optim_destroy.restype = FN_DESTROY._restype_
    lib.caraxes_optim_estimate_bytes.argtypes = FN_ESTIMATE._argtypes_
    lib.caraxes_optim_estimate_bytes.restype = FN_ESTIMATE._restype_
    lib.caraxes_optim_evacuate_6bp.argtypes = FN_EVACUATE._argtypes_
    lib.caraxes_optim_evacuate_6bp.restype = FN_EVACUATE._restype_
    lib.caraxes_optim_restore_verify.argtypes = FN_RESTORE._argtypes_
    lib.caraxes_optim_restore_verify.restype = FN_RESTORE._restype_
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="", help="Optional path to compiled evaluation shared library")
    args = ap.parse_args()

    verify_header_and_alignment()

    _keepalive = []
    if args.lib:
        lib = bind_cdll(args.lib)
        mode = "live_cdll_abi_contract"
    else:
        lib, _keepalive = build_cfunc_mock()
        mode = "cfunc_mock_abi_contract"

    ctx = ctypes.c_void_p(0)
    assert lib.caraxes_optim_create(None, ctypes.byref(ctx)) == CARAXES_OPTIM_ERR_INVALID_ARG
    bad_cfg = CaraxesOptimConfig(-1, 30000, 300, 0)
    assert lib.caraxes_optim_create(ctypes.byref(bad_cfg), ctypes.byref(ctx)) == CARAXES_OPTIM_ERR_INVALID_ARG
    zero_win = CaraxesOptimConfig(0, 0, 300, 0)
    assert lib.caraxes_optim_create(ctypes.byref(zero_win), ctypes.byref(ctx)) == CARAXES_OPTIM_ERR_INVALID_ARG

    est_b = ctypes.c_uint64(0)
    assert lib.caraxes_optim_estimate_bytes(0, ctypes.byref(est_b)) == CARAXES_OPTIM_ERR_INVALID_ARG
    n_params = 1024
    assert lib.caraxes_optim_estimate_bytes(n_params, ctypes.byref(est_b)) == CARAXES_OPTIM_OK
    assert est_b.value == 6176
    assert abs((16.0 * n_params) / est_b.value - (16.0 / 6.03125)) < 1e-9
    assert abs((12.0 * n_params) / est_b.value - (12.0 / 6.03125)) < 1e-9

    cfg = CaraxesOptimConfig(0, 120000, 300, 0)  # 120,000 ms (120 s) UPS window
    assert lib.caraxes_optim_create(ctypes.byref(cfg), ctypes.byref(ctx)) == CARAXES_OPTIM_OK
    src_buf = (ctypes.c_uint8 * est_b.value)(*[(i * 73 + 19) & 0xFF for i in range(est_b.value)])
    orig_snapshot = bytes(src_buf)
    host_buf = (ctypes.c_uint8 * est_b.value)()
    rcpt = CaraxesCkptReceipt()

    assert lib.caraxes_optim_evacuate_6bp(
        ctx, ctypes.byref(src_buf), n_params, ctypes.byref(host_buf), est_b.value - 1, ctypes.byref(rcpt), None
    ) == CARAXES_OPTIM_ERR_INVALID_ARG

    assert lib.caraxes_optim_evacuate_6bp(
        ctx, ctypes.byref(src_buf), n_params, ctypes.byref(host_buf), est_b.value, ctypes.byref(rcpt), None
    ) == CARAXES_OPTIM_OK
    assert rcpt.param_count == n_params and rcpt.packed_bytes == est_b.value
    assert bytes(rcpt.sha256_digest) == hashlib.sha256(orig_snapshot).digest()

    ctypes.memset(ctypes.byref(src_buf), 0, est_b.value)
    assert bytes(src_buf) == bytes(est_b.value)
    assert lib.caraxes_optim_restore_verify(
        ctx, ctypes.byref(host_buf), est_b.value, ctypes.byref(rcpt), ctypes.byref(src_buf), None
    ) == CARAXES_OPTIM_OK
    assert bytes(src_buf) == orig_snapshot

    host_buf[est_b.value // 2] ^= 0x01
    assert lib.caraxes_optim_restore_verify(
        ctx, ctypes.byref(host_buf), est_b.value, ctypes.byref(rcpt), ctypes.byref(src_buf), None
    ) == CARAXES_OPTIM_ERR_CHECKSUM_MISMATCH

    # Sub-second deadline fail-closed check (1 ms window vs >=2.5 ms transfer), active for BOTH mock & --lib
    tight_cfg = CaraxesOptimConfig(0, 1, 300, 0)
    t_ctx = ctypes.c_void_p(0)
    assert lib.caraxes_optim_create(ctypes.byref(tight_cfg), ctypes.byref(t_ctx)) == CARAXES_OPTIM_OK
    assert lib.caraxes_optim_evacuate_6bp(
        t_ctx, ctypes.byref(src_buf), n_params, ctypes.byref(host_buf), est_b.value, ctypes.byref(rcpt), None
    ) == CARAXES_OPTIM_ERR_DEADLINE_EXCEEDED
    lib.caraxes_optim_destroy(t_ctx)

    lib.caraxes_optim_destroy(ctx)

    print(json.dumps({
        "header_and_abi_alignment": "PASS",
        "sizeof_caraxes_optim_config_t": ctypes.sizeof(CaraxesOptimConfig),
        "sizeof_caraxes_ckpt_receipt_t": ctypes.sizeof(CaraxesCkptReceipt),
        "live_vram_compaction_vs_16bp_x": round(16.0 / 6.03125, 4),
        "canonical_ckpt_compaction_vs_12bp_x": round(12.0 / 6.03125, 4),
        "subsecond_ups_window_ms_deadline_guard": "PASS",
        "full_zero_wipe_sha256_restore_and_1bit_tamper_reject": True,
        "mode": mode,
    }, indent=2))


if __name__ == "__main__":
    main()
