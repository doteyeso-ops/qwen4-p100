# Patch series

Two layers. Apply in order.

## 1. `base/` — the dense sm_60 bit-plane LUT series (Q5_K, Q6_K, Q4_K, Q3_K)

Nine patches against llama.cpp at commit `67107ac` (the November 2026 tree this was built on):

```
0001  bit-plane LUT GEMV for Q5_K on sm_60
0002  batch the sm_60 LUT table build to cut block barriers 4x
0003  fuse the sm_60 LUT partial reduction into the matvec kernel
0004  extend the LUT GEMV to Q6_K
0005  run the Q5_K gate/up LUT pair from one launch
0006  extend the LUT GEMV to Q4_K
0007  repack the LUT planes in place, without a second copy     <- what makes it free on a full card
0008  diff the LUT against the rebuilt source, not the planes
0009  adapt the series to the current tree
```

Build with the sm_60-only preset — a multi-arch build silently keeps the upstream kernels:

```bash
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
      -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 12
```

The solver requires **CUDA 12.x** (CUDA 13 cannot compile `sm_60`) and a driver on the 580 branch.

## 2. `0001-ggml-cuda-moe-lut-q4k-sm60.patch` — the expert-aware (MoE) variant

Applies on top of `base/` **after patch 0009** (its parent commit is `01abc09`, which is
`67107ac` + base 0001–0009 reordered as the branch `q3k-lut`). Adds:

- `q4k_lut_repack_moe_kernel` — repacks every expert slice in place at its own channel stride
- `q4k_lut_moe_mv_kernel` — the dense matvec with the destination column as a grid dimension,
  slice base from `ids[channel_dst]`, per-column reduction scratch
- `ggml_cuda_q4k_lut_mul_mat_id` + dispatch in `ggml_cuda_mul_mat_vec_q` for `ids != nullptr`

Gated to cc 600, Q4_K, one destination token, contiguous src0, `ne00 % 256 == 0`, `ne01 >= 1024`,
no fusion (gate/up and shared-expert paths fall back), kill switch `GGML_CUDA_NO_SM60_LUT_Q4K_MOE`.

Measured on Qwen4-35B-A3B UD-IQ4_XS at `--n-cpu-moe 14`: decode 29.51 → **32.94 tok/s** (+11.6%),
perplexity 5.0777 in both arms, byte-identical completion at temp 0, per-tensor `nbad=0` at ~1e-6.

### What it does not cover

- IQ2_S experts (the gate/up tensors in this quant) — different plane layout, not implemented.
- `ncols_dst > 1` (speculative verify / batch decode) — falls back to stock.
- Fused gate/up and shared-expert dispatches — fall back to stock.
- At `--n-cpu-moe 12` the staging buffer does not fit on a 16 GiB card, so the win appears at 14.

### Verification

```bash
GGML_CUDA_SM60_LUT_CHECK=1 llama-bench -m model.gguf -ngl 99 --n-cpu-moe 14 \
  -ot per_layer_token_embd=CPU -p 32 -n 8 -r 1 -b 512 -ub 512
```
prints per-dispatch `maxabs / nbad` against the stock kernel. The publish gate we used is
`scripts/verify-model.sh` (perplexity vs 5.0777 plus a 4-task suite).
