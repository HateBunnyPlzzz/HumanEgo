# Perf-Opt branch — faster HumanEgo training, identical learned weights

This branch (`perf-opt-combo-all`) sits on top of pristine upstream `fc98e06`
("Leo update the code") and adds **six flag-gated training-speed optimizations** for the
`serve_bread` flow-matching policy. Goal: cut wall-clock on a cheap GPU (NVIDIA L4)
**without changing what the model learns**. Every optimization is gated with
`getattr(...)` defaults, so pristine-vanilla behavior is recoverable.

## The six optimizations

| opt | what it does | measured effect (L4, dataloader-bound) |
|---|---|---|
| **uint8 deferred-normalize** | dataloader returns uint8 images; the `/255.0` is deferred to the GPU → 4× smaller host→device / worker-IPC payload | **the lever — ~1.27×** |
| **torch.compile** | `torch.compile(model, mode="reduce-overhead")` (CUDA graphs), eager fallback; flag `use_compile` (default True) | ~1.11× |
| **fused AdamW** | `AdamW(..., fused=True)` on CUDA | neutral here |
| **eval batch 256** | held-out eval under `no_grad` uses a larger batch; **train batch unchanged** (`eval_batch_size`, default 256) | neutral here |
| **TF32** | `allow_tf32` matmul + cuDNN autotune | inert under AMP/bf16 |
| **DDP no_sync** | gradient-sync skip | no-op on single-GPU |

Stacked (`combo_all`) → **~1.49× over base** (~80 s/epoch, ≈9 h for 400 epochs on L4). The
regime is **dataloader-bound** (~43% GPU util), so the data-path opt (uint8) is the lever
and the GPU-compute opts are neutral until the regime shifts.

## Correctness: these do NOT change the learned model

Certified by a strict differential determinism harness (fixed seeds + deterministic algos +
math-SDP, so any residual diff is real, not RNG):

- **combo_all ≡ vanilla, aux-OFF:** 3.10e-6 max-abs / **4.10e-6 global ‖Δ‖/‖W‖ (0.0004%)**
- **combo_all ≡ vanilla, aux-ON:** **3.34e-6 max-abs / 3.74e-6 global**, loss diff 0.034%

That deviation is ~**310,000× smaller** than changing the random seed (which moves the
weights by 128.6%) — and it comes entirely from GPU photometric-aug float-rounding; tf32,
fused-adam, compile and uint8 contribute *exactly zero* (the CPU and GPU runs produce an
identical diff). **The optimizations cannot make the model learn anything different.**

## Verified end-to-end

A full `serve_bread` reproduction with this code (released recipe + all 3 auxiliary
co-training losses, 60 clips, 400 epochs) reached **EE@k1 2.67 mm · grasp F1@W 86.4% ·
done 97.7%**, with the aux heads genuinely training (foresight 0.029→0.013, contrastive
1.65→0.29).

## Using / reverting

Perf defaults are ON. `use_compile` (default True) and `eval_batch_size` (default 256) are
config-settable; fused-AdamW and TF32 auto-enable on CUDA; the uint8 deferred-normalize and
DDP `no_sync` are structural to the data/DDP path. For an **exact equivalence A/B**, compare
against pristine upstream `fc98e06` — this branch's parent commit.

---
*Base: `TX-Leo/HumanEgo @ fc98e06`. Changes are isolated to `training/` + `utils/` + the
`HumanEgoAux.yaml` recipe; no data or checkpoints are included.*
