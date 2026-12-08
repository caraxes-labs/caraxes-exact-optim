# Caraxes Exact Optimizer (`6.03125 B/p`) & Phase-Aware NVML Control

Lossless-FP32-master optimizer (`6.03125 B/p`: `2.65x` live VRAM compaction vs `16 B/p` mixed-precision AdamW, `1.99x` canonical checkpoint compaction vs `12 B/p`), overflow-immune `sqrt(v)` update (`0` `Inf` at `|g| = 1e25`), and phase-aware NVML power/clock capping (`+31.0% TFLOPS/W` at `300 W` cap; `52.53 W` at `180 MHz` locked clock).

![Caraxes Exact Optimizer & NVML Power Benchmark](charts/exact_optim_dvfs_benchmark.png)

## 1. Full-Parameter LLM Fine-Tuning (`Qwen2.5-14B` & `Qwen2.5-7B`)

Executed in isolated subprocesses on 1x physical `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`, full-parameter training of 100% of weights using `ExactChunkedLinearCE`; see [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)):

| Optimizer Arm | `Qwen/Qwen2.5-14B` Single-GPU VRAM / Speed | `Qwen/Qwen2.5-7B` `LR = 5e-6` Active Weights | `\|g\| = 1e25` Spike (`Inf` %) | Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch BF16 AdamW** (`16 B/p`) | **OOM** (exceeds `94.97 GiB`) | `5.35%` moved (`3,159 tok/s` on 7B) | `100.0%` Inf | Standard `16 B/p` ceiling; stalls on low-LR BF16 tail |
| **`bitsandbytes` 8-bit AdamW** | `83.03 GiB` / `1,024.9 tok/s` (`loss -> 0.01009`) | `5.04%` moved (`2,654 tok/s` on 7B) | `100.0%` Inf (`g^2` in FP32) | Quantile LUT overhead (`-21%` vs Caraxes on 14B) & `g^2` overflow |
| **`FlashOptim` AdamW (24-bit default)** | **`75.16 GiB` / `1,428.5 tok/s`** (`loss -> 0.00815`) | `84.61%` moved (`3,262 tok/s` on 7B) | N/A (24-bit master) | Fastest at high LR; stalls `15.39%` weights at `LR = 5e-6` in 24-bit default |
| **`FlashOptim` AdamW (`master_weight_bits=32`, spec)** | Not separately timed *(spec: `6 B/p` states / `8 B/p` w/ grads)* | Restores 32-bit master precision | Standard `g^2` (no `hypot`) | Supported upstream via flag; lacks `hypot` overflow immunity, Weyl-QMC moment SR, and C-ABI SHA-256 evacuation |
| **Caraxes `6.03125 B/p`** | **`87.63 GiB` / `1,239.6 tok/s` (`+21.0%` vs `bnb`, `loss -> 0.00967`)** | **`99.98%` active** (`3,002 tok/s` on 7B) | **`0.0%` (`0` Inf)** | Always-on 32-bit split master (`+14.8 GB` vs 24-bit FlashOptim on 14.8B) + `hypot` immunity + Weyl-QMC SR + `3.331 ms / 256M` |

## 2. 1,000-Step Quantized-Moment Readback Convergence

To test multi-step quantized `(m, sqrt(v))` VRAM readbacks (not just Step 1), the 0-spill CUDA kernel ran **1,000 closed-loop steps (`999` quantized VRAM dequantizations)** on an ill-conditioned `kappa = 10,000` quadratic (`N = 262,144`, `1,024` mixed-scale blocks of 256) vs an FP32 AdamW oracle:

- **Noiseless (`kappa = 10,000`, 1,000 steps):** Loss `1.4825 -> 2.40e-7` vs `2.38e-7` (FP32); **`rel_l2 = 2.86e-5`** (`4.11x` tighter than RNE `1.18e-4`).
- **Stochastic (`noise_std = 0.05`, 1,000 steps):** Loss `4.69e-6` vs `4.71e-6` (FP32); **`rel_l2 = 6.98e-4`** (`4.49x` tighter than RNE `3.13e-3`).
- **Low-LR `LR = 5e-6` (1,000 steps):** Caraxes **`100.0%` active (`rel_l2 = 6.68e-7`)** vs `0.0%` naive BF16.
- **Cold `256M`-param Throughput (`>= 304 MiB` L2 flush):** **`3.331 ms` (`1,133.3 GB/s` physical RW = `71.0%` of `1,597 GB/s` GDDR7)**, `0 B` spills.

## 3. Phase-Aware NVML Power/Clock Control & Checkpoint Compaction

Recorded across **`1,410` NVML telemetry samples** on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`VBIOS minLimit = 300 W`). Control uses standard NVML power caps and locked graphics clocks (the programmatic API equivalent of `nvidia-smi -pl` and `nvidia-smi -lgc`, synchronized to training and checkpoint-evacuation phases; no custom hardware V/f controller is claimed).

**VRAM vs Canonical Checkpoint Accounting:** Mixed-precision AdamW uses `16 B/p` in live VRAM (`74.51 GiB` per 5B rank -> `2.65x` live VRAM compaction vs `6.03125 B/p` = `28.09 GiB`). Canonical checkpoints omit grads and BF16 duplicates (`12 B/p` = `55.88 GiB` per 5B rank -> **`1.99x` canonical checkpoint compaction**).

### Measured Single-GPU Telemetry

| Control Phase / Measured Storage Tier | Measured Telemetry | Operational Effect |
| :--- | :--- | :--- |
| **Full Load Baseline (`600 W` NVML cap)** | `599.93 W @ 2,189 MHz` (`406.81 TFLOPS` = `0.678 TFLOPS/W`) | Reference peak training load |
| **Phase 1: NVML `300 W` Cap (`100%` compute / `0%` SW PWM)** | **`299.95 W @ 1,432 MHz`** (`-757 MHz`), **`266.43 TFLOPS` (`0.888 TFLOPS/W`)** | `-50.0%` power while retaining `65.5%` compute (`+31.0% TFLOPS/W`, continuous compute) |
| **Phase 2: NVML Locked Clock (`180 MHz`)** | **`52.53 W @ 180 MHz`** (`max = 180 MHz`, `-91.24%` vs `600 W`) | Eliminates idle boost spikes (`0` spikes to `2,422 MHz`) during hold |
| **Measured PCIe Gen5 D2H (`56.41 GB/s`, `16 GiB` DMA)** | **`0.53 s`** (`28.09 GiB`) vs `1.06 s` (`55.88 GiB` canonical 12 B/p) | `1.99x` faster checkpoint drain |
| **Measured Throttled Cloud VM `os.fsync()` (`0.33 GB/s`)** | **`90.97 s`** vs `180.99 s` (`12 B/p`); `16.0 GiB` zero-wipe SHA-256 = `EXACT` | Explicitly throttled VM disk (not local NVMe); verifies end-to-end `os.fsync()` restore |

### Analytical Multi-Node Projection (Not Measured on GB200)

At a modeled `1.0 GB/s/rank` shared-fabric write bandwidth during a cluster-wide checkpoint storm on diskless trays, `1.99x` canonical compaction projects to `~30.2 s` (`28.09 GiB`) vs `~60.0 s` (`55.88 GiB`). Software power capping and checkpoint compaction strictly pair with certified datacenter UPS/STATCOM/BESS hardware.

## Local Reproduction & C-ABI Header Checks

```bash
python benchmarks/reproduce_baseline_pain.py

# Verify C-ABI declarations and 64-bit struct layout (header/layout only without --lib):
python tests/test_c_abi_contract.py
```

## Public Interfaces & SHA-256 Receipt Anchors

- C-ABI header: [`include/caraxes_exact_optim.h`](include/caraxes_exact_optim.h)
- Header/layout & live `--lib` contract checker: [`tests/test_c_abi_contract.py`](tests/test_c_abi_contract.py)
- Sanitized Blackwell telemetry: [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)
- Raw Blackwell log SHA-256 anchors (unredacted logs available during pilot evaluation):
  - NVML power/clock + 1,000-step readback (`e35cb554110f9e4a`): `54c8da5db25d3ecb8174dd138c28ae951228f0ac21611265f4d04b522f42f37d`
  - `Qwen2.5-14B` / `7B` 4-way fine-tuning (`2fe328cf8aa8981b`): `9b28990fc1718d6478ebabdb9fe3eb51d0ce9018e90b4884b605b7f57382aa0c`
  - Unified Blackwell PCIe DMA & `16 GiB` SHA-256 restore (`44f9e2435549fcda`): `e627d831df3a4b67c8c7f8de9231045121cd1323baacf0218f3bccce66fe1b20`

## Formal Verification Scope

Covered by **1 Lean 4.36.0 theorem** (`0 sorry`, `0 axiom`) verifying the `6.03125 B/param` 256-parameter block word-alignment formula, plus live `16 GiB` streaming SHA-256 restore verification.

## Evaluation & License

Proprietary CUDA core. Source-available security audits and reproducible builds inside the customer's perimeter are supported (no blind `dlopen()` with NVML privileges required). Contact `caraxeslabs@protonmail.com`. See [`LICENSE`](LICENSE).
