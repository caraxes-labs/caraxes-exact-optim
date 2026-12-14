#!/usr/bin/env python3
"""
Local `os.fsync()` Throughput & 5B-Parameter FSDP Rank Sizing Probe (Pure Python Stdlib).

Measures sustained local `os.fsync()` write bandwidth on a 256 MiB temporary file and
computes apples-to-apples 5B-param FSDP rank memory footprints:
  - Live training with persistent 2 B/p BF16 grads: 8.03125 B/p vs 16 B/p (1.99x)
  - Persistent weights + optimizer states (no grads): 6.03125 B/p vs 14 B/p (2.32x)
  - Canonical checkpoints on disk/fabric: 6.03125 B/p vs 12 B/p (1.99x)
"""
import json
import os
import tempfile
import time
from pathlib import Path

GIB = float(1024 ** 3)
RANK_5B_LIVE_WITH_GRADS_STD16_GIB = 5.0e9 * 16.0 / GIB          # 74.51 GiB
RANK_5B_LIVE_WITH_GRADS_CAR8_GIB = 5.0e9 * 8.03125 / GIB        # 37.40 GiB (6.03125 + 2.0 B/p grad)
RANK_5B_PERSIST_NO_GRADS_STD14_GIB = 5.0e9 * 14.0 / GIB         # 65.19 GiB
RANK_5B_CANON_CKPT_STD12_GIB = 5.0e9 * 12.0 / GIB               # 55.88 GiB
RANK_5B_CARAXES_6BP_GIB = 5.0e9 * 6.03125 / GIB                 # 28.09 GiB


def main() -> None:
    probe_mib = 256
    probe_bytes = probe_mib * 1024 * 1024
    payload = os.urandom(1024 * 1024)
    with tempfile.TemporaryDirectory(prefix="caraxes_optim_probe_") as td:
        fp = Path(td) / "fsync_probe.dat"
        t0 = time.perf_counter()
        with open(fp, "wb") as f:
            for _ in range(probe_mib):
                f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        dt = time.perf_counter() - t0

    fsync_gbs = (probe_bytes / 1e9) / max(dt, 1e-6)
    canon12_s = (RANK_5B_CANON_CKPT_STD12_GIB * GIB / 1e9) / fsync_gbs
    caraxes_s = (RANK_5B_CARAXES_6BP_GIB * GIB / 1e9) / fsync_gbs

    print(json.dumps({
        "probe_fsync_mib": probe_mib,
        "measured_local_fsync_gbs": round(fsync_gbs, 3),
        "rank_5b_live_with_grads_std16_gib": round(RANK_5B_LIVE_WITH_GRADS_STD16_GIB, 2),
        "rank_5b_live_with_grads_caraxes8_gib": round(RANK_5B_LIVE_WITH_GRADS_CAR8_GIB, 2),
        "live_training_compaction_with_grads_x": round(16.0 / 8.03125, 4),
        "persistent_weight_state_compaction_no_grads_x": round(14.0 / 6.03125, 4),
        "rank_5b_canonical_ckpt_std12_gib": round(RANK_5B_CANON_CKPT_STD12_GIB, 2),
        "rank_5b_caraxes_6bp_gib": round(RANK_5B_CARAXES_6BP_GIB, 2),
        "canonical_ckpt_compaction_vs_12bp_x": round(12.0 / 6.03125, 4),
        "local_disk_canon12_ckpt_s": round(canon12_s, 2),
        "local_disk_caraxes_6bp_s": round(caraxes_s, 2),
    }, indent=2))


if __name__ == "__main__":
    main()
