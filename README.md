# Caraxes Exact Optimizer (`6.03125 B/p`), `1.99x` Canonical Checkpoints (`2.65x` Live VRAM) & Two-Phase Hardware DVFS

**Overflow-immune lossless-FP32-master optimizer (`Qwen2.5-14B` full-parameter training live on 1x 95 GiB Blackwell at `+21.0%` vs `bitsandbytes`, `99.98%` active weights at `LR = 5e-6`, `0` Inf at `|g| = 1e25`), `2.65x` live VRAM compaction (`16 -> 6.03 B/p`), `1.99x` canonical checkpoint compaction (`12 -> 6.03 B/p`), and live Two-Phase Hardware NVML/DVFS (`+31.0% TFLOPS/W` at `100%` continuous compute / `0%` SW PWM; `-91.24%` socket power at `180 MHz`).**

![Caraxes Exact Optimizer & Hardware DVFS Benchmark](charts/exact_optim_dvfs_benchmark.png)

## 1. Real Multi-Step Full-Parameter LLM Benchmarks (`Qwen2.5-14B` & `Qwen2.5-7B`)

Executed in isolated subprocesses on 1x physical `NVIDIA RTX PRO 6000 Blackwell` (`94.97 GiB`, full-parameter training of **100% of model weights**, NOT LoRA, using `ExactChunkedLinearCE`; see [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)):

| Optimizer Arm | `Qwen/Qwen2.5-14B` Full-Param Single-GPU VRAM / Speed | `Qwen/Qwen2.5-7B` `LR = 5e-6` Active Weights | `\|g\| = 1e25` Spike (`Inf` %) | Honest Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch BF16 AdamW** (`16 B/p`) | **OOM** (crashes at `94.97 GiB`) | `5.35%` moved (`3,159 tok/s` on 7B) | `100.0%` Inf | Standard `16 B/p` ceiling; stalls on low-LR BF16 tail |
| **`bitsandbytes` 8-bit AdamW** | `83.03 GiB` / `1,024.9 tok/s` (`loss -> 0.01009`) | `5.04%` moved (`2,654 tok/s` on 7B) | `100.0%` Inf (`g^2` in FP32) | Dynamic quantile LUT overhead (`-21%` slower on 14B) & `g^2` overflow |
| **`FlashOptim` AdamW (24-bit default)** | **`75.16 GiB` / `1,428.5 tok/s`** (`loss -> 0.00815`) | `84.61%` moved (`3,262 tok/s` on 7B) | N/A (24-bit master) | Fastest at high LR; **freezes `15.39%` weights at `LR = 5e-6`** in default 24-bit mode |
| **`FlashOptim` AdamW (`master_weight_bits=32`, spec)** | Not separately timed *(spec: `6 B/p` states / `8 B/p` w/ grads)* | Restores 32-bit master precision | Standard `g^2` (no `hypot`) | Supported upstream via flag; lacks `hypot` overflow immunity, Weyl-QMC moment SR, and C-ABI UPS SHA-256 evacuation |
| **Caraxes `6.03125 B/p`** | **`87.63 GiB` / `1,239.6 tok/s` (`+21.0%` vs `bnb`, `loss -> 0.00967`)** | **`99.98%` active** (`3,002 tok/s` on 7B) | **`0.0%` (`0` Inf)** | Always-on 32-bit lossless master + `hypot` overflow immunity + Weyl-QMC SR + `3.331 ms / 256M` + SHA-256 UPS C-ABI |

> **Why Peak VRAM on `Qwen2.5-14B` is `87.63 GiB` vs `FlashOptim (24-bit)` `75.16 GiB`:** Caraxes runs with an always-on full 32-bit split master (`4.0 B/p` vs FlashOptim's `3.0 B/p` default 24-bit master, accounting for `+14.8 GB` on 14.8B parameters) plus allocator headroom for `lm_head` chunked loss. The trade-off buys zero low-LR freeze (`99.98%`), `0` `Inf` at `|g| = 1e25` via `hypot`, unbiased 999-readback Weyl-QMC stochastic rounding, and deterministic sub-second SHA-256 checkpoint evacuation.

## 2. Live 1,000-Step Quantized-Moment Readback Convergence

To directly test multi-step quantized `(m, sqrt(v))` VRAM readbacks (not just Step 1), the hardened 0-spill CUDA kernel executed **1,000 closed-loop steps (`999` quantized VRAM dequantizations)** on an ill-conditioned `kappa = 10,000` problem (`N = 262,144`, `1,024` mixed-scale blocks of 256) against an exact FP32 AdamW oracle:

- **Noiseless (`kappa = 10,000`, 1,000 steps):** Loss `1.4825 -> 2.40e-7` vs `2.38e-7` (FP32); **`rel_l2 = 2.86e-5`** (`4.11x` tighter than RNE `1.18e-4`, proving zero systematic bias drift).
- **Stochastic (`noise_std = 0.05`, 1,000 steps):** Loss `4.69e-6` vs `4.71e-6` (FP32); **`rel_l2 = 6.98e-4`** (`4.49x` tighter than RNE `3.13e-3`).
- **Low-LR `LR = 5e-6` (1,000 steps):** Caraxes **`100.0%` active weights (`rel_l2 = 6.68e-7` vs FP32)** vs **`0.0%`** naive BF16.
- **Cold `256M`-param Throughput (`>= 304 MiB` L2 flush):** **`3.331 ms` (`1,133.3 GB/s` physical RW = `71.0%` of `1,597 GB/s` GDDR7)**, `0 B` register spills.

## 3. Live Two-Phase Hardware NVML/DVFS (`+31.0% TFLOPS/W`, `-91.24%` Hold) & 3-Tier GB200 NVL72 Evacuation

Recorded live across **`1,410` hardware NVML samples** on `NVIDIA RTX PRO 6000 Blackwell` (`VBIOS minLimit = 300 W`, `set_cap_allowed = true`, `locked_clocks_allowed = true`):

> **Strict VRAM vs Checkpoint Accounting:** Standard mixed-precision AdamW consumes **`16 B/p` in live GPU VRAM** (`2B` BF16 weights + `2B` BF16 grads + `12B` FP32 master/`m`/`v` = `74.51 GiB` per 5B rank -> **`2.65x` live VRAM compaction** vs Caraxes `6.03125 B/p` = `28.09 GiB`). Canonical checkpoints written to PCIe/network/disk omit grads and BF16 duplicates and weigh **`12 B/p`** (`55.88 GiB` per 5B rank -> **`1.99x` canonical checkpoint compaction**). The table below benchmarks evacuation strictly against the honest **`12 B/p` (`55.88 GiB`) canonical checkpoint baseline**.

| Control Phase / Storage Tier | Measured Telemetry | Operational Impact (`ERCOT NOGRR 245 / 282`) |
| :--- | :--- | :--- |
| **Full Load Baseline (`600 W` cap)** | `599.93 W @ 2,189 MHz` (`406.81 TFLOPS` = **`0.678 TFLOPS/W`**) | Reference peak training state |
| **Phase 1: Continuous Hardware DVFS (`300 W`, `100%` compute / `0%` SW PWM)** | **`299.95 W @ 1,432 MHz`** (`-757 MHz`), **`266.43 TFLOPS` (`0.888 TFLOPS/W`)** | **Graceful degradation: `-50.0%` MW while retaining `65.5%` compute (`+31.0% TFLOPS/W`, zero software PWM pulsing)** |
| **Phase 2: Locked-Clock Deep Hold (`180 MHz` lock)** | **`52.53 W @ 180 MHz`** (`max = 180 MHz`, **`-91.24%` total shed**) | Eliminates idle boost spikes (`0` spikes to `2,422 MHz`); extends UPS runway nearly 2x vs `101.7 W` |
| **Tier 1: PCIe Gen5 D2H (`56.41 GB/s` live `16 GiB` DMA)** | **`0.53 s`** (`28.09 GiB`) vs **`1.06 s`** (`55.88 GiB` canonical 12 B/p) | `1.99x` faster checkpoint drain (`2.65x` lower live VRAM on thin-storage GB200 NVL72 trays) |
| **Tier 2: Diskless GB200 NVL72 Storm (`1.0 GB/s/rank` anal.)** | **`30.2 s`** (`28.09 GiB`) vs **`60.0 s`** (`55.88 GiB` canonical 12 B/p) | Cuts shared-fabric Lustre/WEKA storm evacuation in half (`~30 s` vs `60 s` UPS boundary) |
| **Tier 3: Throttled Cloud VM `os.fsync()` (`0.33 GB/s` meas.)** | **`90.97 s`** vs **`180.99 s`** (`12 B/p`); full `16.0 GiB` zero-wipe SHA-256 = `EXACT` | Explicitly throttled VM disk (not local NVMe); verifies real `os.fsync()` & `1.99x` checkpoint scaling |

> **Honest Scope (TRL 3-4):** Software Two-Phase DVFS and `1.99x` checkpoint compaction strictly **pair with** certified datacenter UPS, STATCOM, and BESS hardware (zero hardware elimination claimed). Multi-rack deployments pair continuous BMC/DCGM slew with rack-level phase dithering.

## Reproduce Local Overflow & Canonical `12 B/p` vs `6.03 B/p` `os.fsync()` Limits (3 Seconds)

```bash
python benchmarks/reproduce_baseline_pain.py

# Verify C-ABI struct alignment (sizeof + field offsets), sub-second ups_window_ms deadline,
# and SHA-256 tamper rejection (pure Python ctypes):
python tests/test_c_abi_contract.py
```

## Public Evaluation Interface & Signed Receipt Provenance

- C-ABI GPU interface header: [`include/caraxes_exact_optim.h`](include/caraxes_exact_optim.h)
- C-ABI alignment & `CFUNCTYPE` contract test suite: [`tests/test_c_abi_contract.py`](tests/test_c_abi_contract.py)
- Sanitized Blackwell telemetry receipt: [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)
- Full 64-char SHA-256 anchors of the raw signed Blackwell JSON artifacts (provided unredacted in the evaluation data room):
  - Two-Phase DVFS + 1,000-step readback (`e35cb554110f9e4a`): `54c8da5db25d3ecb8174dd138c28ae951228f0ac21611265f4d04b522f42f37d`
  - Real `Qwen2.5-14B` / `7B` 4-way fine-tuning (`2fe328cf8aa8981b`): `9b28990fc1718d6478ebabdb9fe3eb51d0ce9018e90b4884b605b7f57382aa0c`
  - Unified multi-module Blackwell PCIe DMA & `16 GiB` SHA-256 restore (`44f9e2435549fcda`): `e627d831df3a4b67c8c7f8de9231045121cd1323baacf0218f3bccce66fe1b20`

## Cluster Pilot & Security Audit Model

Proprietary CUDA core. For hyperscale and frontier-lab pilots, **source-available CUDA security audit and reproducible builds inside your security perimeter** are supported (no blind `dlopen()` of opaque binaries with NVML privileges is required). Contact `caraxeslabs@protonmail.com` for cluster evaluation builds and the complete `lake build` / `z3` formal verification bundle.

## Formal Verification (Module Scope)

Covered by **1 dedicated Lean 4 theorem** *(disjoint module slice of the 45-theorem Lean 4.36.0 / 22-scope Z3 5.5.0 Caraxes core suite; `0 sorry`, `0 axiom`, `0 admit`, `0 native_decide`, `0` warnings)* plus live 100% streaming `SHA-256` verification:

| Verified Black-Box Invariant | Formal Engine | Explicit Boundary Assumptions |
| :--- | :--- | :--- |
| **Exact packed-state word-alignment boundary for `6.03125 B/param` checkpoint compaction** | Lean 4.36.0 (1 theorem) | 256-parameter block alignment; finite FP32/BF16 weights |

## License

Proprietary evaluation materials. See [`LICENSE`](LICENSE).
