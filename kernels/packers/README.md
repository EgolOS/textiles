# Coupled Weight-Format Packers (`kernels/packers/`)

Phase 2 workspace for canonical weight-layout packers paired 1:1 with quantized
and pre-tiled kernel modules in `kernels/`.

## Planned Format Modules

Each packer module owns a versioned binary tensor layout, a converter function,
and an offline CPU/GPU numerical self-test:

- `bf16_n16` — Pre-tiled `n16` BF16 weights for `64x128` WMMA prefill (`hy41-flash`, `nemochonk`).
- `q4_0` — Block-32 4-bit symmetric/affine packing for `T=1`/`T<=4`/`WMMA16` decode.
- `q4_k` / `q6_k` — Superblock-256 K-quant layouts (`deepseek-v41-flash`, `apertus-1-5-*`).
- `fp8_blk` — E4M3FN block-128 and 32x32 scale layouts (`hy41-flash`, `deepseek-v41-flash`).
- `lds12_ht5` — 12-bit Viterbi Gaussian codebook + shared `su128`/`su64` WHT signs + L2-optimal F32 row scales (plus HIP Viterbi encoder from `hy41-flash/packing/ht12_viterbi_hip.hip`).
- `vq12_vq13` — Split-13 / 1MAD13 & VQ12 `40x1024 clpr=4` layouts (`deepseek-v41-flash`).

A program that adopts a quantized kernel module imports both the matching
packer from here (during offline weight prep) and the `.loom` template via
`tools/sync-kernels.py`.
