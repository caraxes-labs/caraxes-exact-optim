#ifndef CARAXES_EXACT_OPTIM_H
#define CARAXES_EXACT_OPTIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle to Caraxes 6.03125 B/p optimizer & checkpoint runtime (proprietary CUDA core). */
typedef struct caraxes_optim_ctx caraxes_optim_ctx_t;

typedef enum {
    CARAXES_OPTIM_OK = 0,
    CARAXES_OPTIM_ERR_INVALID_ARG = -1,
    CARAXES_OPTIM_ERR_DEADLINE_EXCEEDED = -2,
    CARAXES_OPTIM_ERR_CHECKSUM_MISMATCH = -3,
    CARAXES_OPTIM_ERR_LICENSE = -4
} caraxes_optim_status_t;

typedef struct {
    int32_t device_id;
    uint32_t ups_window_ms;   /* Sub-second UPS / checkpoint evacuation deadline in milliseconds. */
    uint32_t dvfs_min_cap_w;  /* Hardware NVML power cap floor in watts (e.g., 300 W). */
    uint32_t flags;
} caraxes_optim_config_t;

typedef struct {
    uint64_t param_count;
    uint64_t packed_bytes;
    uint64_t evac_time_us;
    uint8_t sha256_digest[32];
    uint32_t status_flags;
    uint32_t reserved;
} caraxes_ckpt_receipt_t;

/* Lifecycle */
caraxes_optim_status_t caraxes_optim_create(
    const caraxes_optim_config_t *cfg,
    caraxes_optim_ctx_t **out_ctx
);
void caraxes_optim_destroy(caraxes_optim_ctx_t *ctx);

/*
 * Computes exact compacted optimizer state footprint for 6.03125 B/param
 * (193/32 B/param = 4 B lossless FP32 split master + 2.03125 B quantized moments):
 *   - 2.65x smaller than standard 16 B/param live mixed-precision AdamW VRAM (weights+grads+states)
 *   - 1.99x smaller than canonical 12 B/param AdamW checkpoints (FP32 master + m + v on disk/fabric)
 */
caraxes_optim_status_t caraxes_optim_estimate_bytes(
    uint64_t param_count,
    uint64_t *out_packed_bytes
);

/*
 * Evacuates compacted 6.03125 B/param GPU optimizer state to pinned host / durable storage
 * within the configured `ups_window_ms` deadline (fails closed with
 * CARAXES_OPTIM_ERR_DEADLINE_EXCEEDED if elapsed or projected time exceeds `ups_window_ms`)
 * and emits a 64-byte SHA-256 receipt.
 */
caraxes_optim_status_t caraxes_optim_evacuate_6bp(
    caraxes_optim_ctx_t *ctx,
    const void *d_packed_state,
    uint64_t param_count,
    void *h_pinned_dest,
    size_t dest_capacity_bytes,
    caraxes_ckpt_receipt_t *out_receipt,
    void *cuda_stream
);

/*
 * Restores GPU optimizer state from durable buffer and verifies exact 100% SHA-256
 * integrity (fails closed with CARAXES_OPTIM_ERR_CHECKSUM_MISMATCH on any 1-bit tamper).
 */
caraxes_optim_status_t caraxes_optim_restore_verify(
    caraxes_optim_ctx_t *ctx,
    const void *h_source_buf,
    size_t source_bytes,
    const caraxes_ckpt_receipt_t *expected_receipt,
    void *d_dest_state,
    void *cuda_stream
);

#ifdef __cplusplus
}
#endif

#endif /* CARAXES_EXACT_OPTIM_H */
