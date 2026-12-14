# Caraxes Exact Optimizer (`6.03125 B/p`) & Phase-Aware NVML Control

Lossless-32-bit-master AdamW (`6.03125 B/p` persistent weights + states: `1.99x` live training compaction with `2 B/p` grads vs `16 B/p` mixed-precision AdamW, `2.32x` persistent without grads vs `14 B/p`, `1.99x` canonical checkpoint compaction vs `12 B/p`), `hypotf` `sqrt(v)` update avoiding intermediate `g^2` FP32 `Inf` traps at `|g| = 1e25`, and phase-aware NVML power/clock control (`+31.0% TFLOPS/W` at `300 W` cap; `52.53 W` at `180 MHz` lock).

![Caraxes Exact Optimizer & NVML Power Benchmark](charts/exact_optim_nvml_benchmark.png)

## 1. Full-Parameter LLM Fine-Tuning (`Qwen2.5-14B` & `Qwen2.5-7B`)

### 1a. Single-GPU Blackwell (`NVIDIA RTX PRO 6000 Server Edition`, `sm_120`, `94.97 GiB`)

Isolated-subprocess throughput, peak VRAM, and `LR = 5e-6` weight-activation runs (100% of weights updated on fixed batches using `ExactChunkedLinearCE`; multi-thousand-step real-corpus validation NLL remains pending; see [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json)):

| Optimizer Arm | `Qwen/Qwen2.5-14B` Single-GPU VRAM / Speed | `Qwen/Qwen2.5-7B` `LR = 5e-6` Active Weights | Unclipped `\|g\| = 1e25` Spike (`g^2` Trap) | Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch BF16 AdamW** (`16 B/p` mixed-prec) | **OOM** (exceeds `94.97 GiB`) | `5.35%` moved (`3,159 tok/s` on 7B) | `exp_avg_sq`: `100%` Inf | Standard `16 B/p` ceiling; stalls on low-LR BF16 tail |
| **`bitsandbytes` 8-bit AdamW** | `83.03 GiB` / `1,024.9 tok/s` | `5.04%` moved (`2,654 tok/s` on 7B) | `absmax2`: `100%` Inf -> Step-2 `100%` NaN | Quantile LUT overhead (`-21%` vs Caraxes on 14B) & `g^2` overflow |
| **`FlashOptim` AdamW (`24-bit` default)** | **`75.16 GiB` / `1,428.5 tok/s`** | `84.61%` moved (`3,262 tok/s` on 7B) | Step-2 `100%` NaN/Inf *(measured A100)* | Fastest at high LR; stalls `15.39%` weights at `LR = 5e-6` in 24-bit default |
| **`FlashOptim` AdamW (`master_weight_bits=32`)** | Not timed on `14B` Blackwell *(measured live on `7B` A100 below)* | Not timed on `sm_120` *(measured live on `7B` A100 below: `99.21%`)* | Step-2 `100%` NaN/Inf *(measured A100)* | Restores 32-bit master precision; still hits Step-2 `NaN/Inf` under unclipped `1e25` spike |
| **Caraxes `6.03125 B/p`** (`8.03125 B/p` w/ grads) | **`87.63 GiB` / `1,239.6 tok/s` (`+20.95%` vs `bnb`)** | **`99.98%` active** (`3,002 tok/s` on 7B) | **`0.0%` Inf / `0.0%` NaN** | Always-on 32-bit split master (`+12.47 GiB` vs 24-bit FlashOptim on 14B) + `hypotf` + Weyl-QMC SR + C-ABI SHA-256 evacuation |

*Harness difference note (Table 1a vs Table 1b):* Active-weight fractions on `Qwen2.5-7B` differ between Table 1a (`sm_120`: `84.61%` FlashOptim 24-bit, `5.35%` BF16) and Table 1b (`sm_80`: `9.49%` FlashOptim 24-bit, `1.16%` BF16) because the two suites used different step counts, batch sizes, and gradient magnitudes (longer fixed-batch run on 95 GiB Blackwell vs 8-step `batch=2, seq=512` synthetic-token probe on 80 GiB A100).

### 1b. Cross-Architecture 5-Arm Evaluation (`NVIDIA A100-SXM4-80GB`, `sm_80`, `Qwen/Qwen2.5-7B`)

Isolated-subprocess 8-step synthetic-token throughput, peak VRAM, and `LR = 5e-6` activation benchmark on full-parameter `Qwen/Qwen2.5-7B` (`7,615,616,512` params, `batch = 2, seq = 512`, gradient checkpointing; `flashoptim 0.1.4`, `bitsandbytes 0.51.0`, `PyTorch 2.14.1+cu130`), plus a 2-step unclipped `|g_1| = 1e25 -> g_2 = 1.0` numerical-trap check (`N = 4.19M`, `lr = 1e-2`; see [`benchmarks/a100_sm80_5arm_receipt.json`](benchmarks/a100_sm80_5arm_receipt.json)):

| Optimizer Arm (`A100-SXM4-80GB`) | `Qwen2.5-7B` Peak VRAM / Speed | `LR=5e-6` 8-Step Loss (Synthetic Batch) | `LR=5e-6` Master Active (BF16 Visible) | Unclipped `\|g_1\|=1e25` -> Step 2 Numerical State |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch BF16 AdamW** | `71.40 GiB` / `1,907.7 tok/s` | `10.5889` *(stalled)* | `1.16%` (`1.16%`) | `exp_avg_sq: 100% Inf` (weights permanently frozen at `delta = 0`) |
| **`bitsandbytes 0.51.0` 8-bit** | `43.18 GiB` / `1,671.9 tok/s` | `10.5889` *(stalled)* | `1.17%` (`1.17%`) | `absmax2: 100% Inf` -> **`100.0%` weights `NaN/Inf`** on Step 2 |
| **`FlashOptim 0.1.4` (`24-bit` default)** | `51.44 GiB` / `2,247.0 tok/s` | `9.4498` | `9.49%` (`4.90%`) | **`100.0%` weights `NaN/Inf`** on Step 2 |
| **`FlashOptim 0.1.4` (`master_weight_bits=32`)** | `58.05 GiB` / **`2,239.5 tok/s`** | `11.4885 -> 9.4493` | `99.21%` (`4.92%`) | **`100.0%` weights `NaN/Inf`** on Step 2 |
| **Caraxes `6.03125 B/p` (`sm_80`, nearest-split)** | **`57.38 GiB`** / `2,184.3 tok/s` (`+30.6%` vs `bnb`) | `11.4885 -> 9.4574` | **`100.0%`** (`4.90%`) | **`0.0%` state Inf, `0.0%` weight NaN/Inf** *(finite across Steps 1-2)* |

- **Trade-off vs open-source `FlashOptim 32-bit`:** On `Qwen2.5-7B`, `FlashOptim (32-bit)` is `2.5%` faster (`2,239.5` vs `2,184.3 tok/s`) with slightly lower 8-step synthetic loss (`9.4493` vs `9.4574`), while Caraxes uses `0.67 GiB` less peak VRAM (`57.38` vs `58.05 GiB`), keeps `100.0%` master updates active at `LR = 5e-6`, adds Weyl-QMC stochastic rounding on quantized moments + C-ABI SHA-256 checkpoint evacuation, and avoids intermediate `g^2` FP32 `Inf/NaN` traps.
- **Unclipped spike caveat:** Standard production pipelines pair AdamW with `clip_grad_norm_`; even when `hypotf` prevents `Inf/NaN` state corruption on an unclipped `|g_1| = 1e25` spike, standard `beta2 = 0.999` EMA decay keeps `sqrt(v)` elevated for many subsequent steps unless clipped or reset.
- Cold `256M`-param `Caraxes 6.03125 B/p` step on `A100-SXM4` (`320 MiB` L2 flush): `5.032 ms` (`750.2 GB/s` physical RW, `0 B` spill).

## 2. 1,000-Step Quantized-Moment Readback Convergence

To test multi-step quantized `(m, sqrt(v))` VRAM readbacks (not just Step 1), the 0-spill Blackwell CUDA kernel ran **1,000 closed-loop steps (`999` quantized VRAM dequantizations)** on an ill-conditioned `kappa = 10,000` quadratic (`N = 262,144`, `1,024` mixed-scale blocks of 256) vs an FP32 AdamW oracle:

- **Noiseless (`kappa = 10,000`, 1,000 steps):** Loss `1.4825 -> 2.40e-7` vs `2.38e-7` (FP32); **`rel_l2 = 2.86e-5`** (`4.11x` tighter than RNE `1.18e-4`).
- **Stochastic (`noise_std = 0.05`, 1,000 steps):** Loss `4.69e-6` vs `4.71e-6` (FP32); **`rel_l2 = 6.98e-4`** (`4.49x` tighter than RNE `3.13e-3`).
- **Low-LR `LR = 5e-6` (1,000 steps):** Caraxes **`100.0%` active (`rel_l2 = 6.68e-7`)** vs `0.0%` naive BF16.
- **Cold `256M`-param Throughput (`sm_120`, `>= 304 MiB` L2 flush):** **`3.331 ms` (`1,133.3 GB/s` physical RW = `71.0%` of `1,597 GB/s` GDDR7)**, `0 B` spills.

## 3. Phase-Aware NVML Power/Clock Control & Checkpoint Compaction

Recorded across **`1,410` NVML telemetry samples** on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`VBIOS minLimit = 300 W`). Control uses standard NVML power caps and locked graphics clocks (the programmatic API equivalent of `nvidia-smi -pl` and `nvidia-smi -lgc`, synchronized to training and checkpoint-evacuation phases; no custom hardware V/f controller is claimed).

**Apples-to-Apples Footprint Accounting (5B-Param FSDP Rank):**
- **Live training with persistent `2 B/p` BF16 gradients:** Standard mixed-precision AdamW holds `16 B/p` (`74.51 GiB`) vs Caraxes `8.03125 B/p` (`6.03125 B/p` weights+states + `2 B/p` grads = `37.40 GiB` -> **`1.99x`**; matches `Qwen2.5-7B` A100 peak VRAM: `7.62B * 8.03125 B = 56.96 GiB`, measured `57.38 GiB`).
- **Persistent weights + optimizer states (excluding gradients):** `14 B/p` (`65.19 GiB`) vs `6.03125 B/p` (`28.09 GiB` -> **`2.32x`**).
- **Canonical checkpoints on disk/fabric:** `12 B/p` (`55.88 GiB`) vs `6.03125 B/p` (`28.09 GiB` -> **`1.99x`**).

### Measured Single-GPU Telemetry

| Control Phase / Measured Storage Tier | Measured Telemetry | Operational Effect |
| :--- | :--- | :--- |
| **Full Load Baseline (`600 W` NVML cap)** | `599.93 W @ 2,189 MHz` (`406.81 TFLOPS` = `0.678 TFLOPS/W`) | Reference peak training load |
| **Phase 1: NVML `300 W` Cap (`100%` compute / `0%` SW PWM)** | **`299.95 W @ 1,432 MHz`** (`-757 MHz`), **`266.43 TFLOPS` (`0.888 TFLOPS/W`)** | `-50.0%` power while retaining `65.5%` compute (`+31.0% TFLOPS/W`, continuous compute) |
| **Phase 2: NVML Locked Clock (`180 MHz`)** | **`52.53 W @ 180 MHz`** (`max = 180 MHz`, `-91.24%` vs `600 W`) | Eliminates idle boost spikes (`0` spikes to `2,422 MHz`) during hold |
| **Measured PCIe Gen5 D2H (`56.41 GB/s`, `16 GiB` DMA)** | **`0.53 s`** (`28.09 GiB`) vs `1.06 s` (`55.88 GiB` canonical 12 B/p) | `1.99x` faster 5B-rank checkpoint drain *(scaled from measured `56.41 GB/s` 16 GiB DMA)* |
| **Measured Throttled Cloud VM `os.fsync()` (`0.33 GB/s`)** | **`90.97 s`** vs `180.99 s` (`12 B/p`); `16.0 GiB` zero-wipe SHA-256 = `EXACT` | `1.99x` faster 5B-rank drain *(scaled from measured `0.33 GB/s` throttled VM `os.fsync()`, not NVMe)* |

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
- Sanitized telemetry: [`benchmarks/blackwell_receipt.json`](benchmarks/blackwell_receipt.json), [`benchmarks/a100_sm80_5arm_receipt.json`](benchmarks/a100_sm80_5arm_receipt.json)
- Raw hardware log SHA-256 anchors (unredacted logs available during pilot evaluation):
  - Blackwell NVML power/clock + 1,000-step readback (`e35cb554110f9e4a`): `54c8da5db25d3ecb8174dd138c28ae951228f0ac21611265f4d04b522f42f37d`
  - Blackwell `Qwen2.5-14B` / `7B` 4-way run (`2fe328cf8aa8981b`): `9b28990fc1718d6478ebabdb9fe3eb51d0ce9018e90b4884b605b7f57382aa0c`
  - Blackwell PCIe DMA & `16 GiB` SHA-256 restore (`44f9e2435549fcda`): `e627d831df3a4b67c8c7f8de9231045121cd1323baacf0218f3bccce66fe1b20`
  - A100 `sm_80` 5-arm `Qwen2.5-7B` & `256M` cold step: `eb2e82962b229913d3dbe5cb4b9179fd2fa9cc309f47c25eeefb061faa65d9a9`
  - A100 `sm_80` nearest-split vs `FlashOptim 32-bit` & `|g|=1e25` check: `fdd9f716c7f9134e4927b5f86f912bb2ec8504e04d6deb060fdcf387b213763d`

## Errata

- 2026-12-14 accounting errata: Earlier summaries divided `16 B/p` (which includes persistent `2 B/p` BF16 gradients) by `6.03125 B/p` (weights + optimizer states only) to report `2.65x` live VRAM compaction. Corrected to apples-to-apples ratios: **`1.99x`** live training with gradients (`8.03125` vs `16 B/p`), **`2.32x`** persistent weights+states without gradients (`6.03125` vs `14 B/p`), and **`1.99x`** canonical checkpoints (`6.03125` vs `12 B/p`).

## Formal Verification Scope

Covered by **1 Lean 4.36.0 theorem** (`0 sorry`, `0 axiom`) verifying the `6.03125 B/param` 256-parameter block word-alignment formula, plus live `16 GiB` streaming SHA-256 restore verification.

## Evaluation & License

Proprietary CUDA core. Source-available security audits and reproducible builds inside the customer's perimeter are supported (no blind `dlopen()` with NVML privileges required). Contact `caraxeslabs@protonmail.com`. See [`LICENSE`](LICENSE).
