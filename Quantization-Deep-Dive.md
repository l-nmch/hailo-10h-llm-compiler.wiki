# Quantization deep dive

Why the recipe in [`pipeline/s4_optimize_kvcache.py`](../blob/main/pipeline/s4_optimize_kvcache.py)
looks the way it does, what each choice buys, and what cannot be verified
without hardware. The fix-level summary lives in
`docs/findings/quantization-recipe.md`; this page adds context and method.

## Where the recipe came from

Not from first principles — from **differential comparison**. We compiled
the same model with our recipe and read (at recipe level) how an official
production LLM is quantized, then moved our recipe line-by-line toward the
official one while re-testing argmax correctness on silicon. Three deltas
mattered:

1. `pre_quantization_optimization(ew_add_fusing, policy=disabled)` — the
   official recipes disable it; we had it silently enabled by default.
2. No `bias_correction`, no `adaround` — we had added them; official
   recipes use neither. **Later superseded**: `bias_correction` alone
   (not combined with `adaround`/`finetune`) turned out to measurably
   *improve* cosine over this argmax-correctness baseline — see the
   ablation table in `quantization-recipe.md`. It's back in the recipe,
   with `use_saitama=True`/`device=cuda` set directly on the
   `bias_correction` directive (the global calibration setting alone
   isn't enough — it silently falls back to CPU otherwise).
3. `optimization_level=0` — higher levels silently re-enable 1 and 2, and
   on at least one graph shape hit a hard crash instead of a silent
   change (`AccelerasInitializationError`, missing activation histogram
   on a softmax `reduce_sum` — see `sdk-behavior-notes.md` in the main
   repo). Another reason this is load-bearing, not a style preference.

The combination produced the project's first exactly-correct next-token
argmax on real hardware. Everything else in the recipe is plumbing around
this core.

## What each line does

| Line | Purpose | If you drop it |
|---|---|---|
| `ew_add_fusing disabled` | keeps residual adds as explicit ops in BOTH duplicated scopes | conv inputs misalign during graph duplication → broken tbt scope |
| `set_kv_cache_global_params(P, C)` | creates the prefill/tbt duplication + on-device cache geometry | no KV-cache groups at all |
| `multiproc_policy=disabled` | deterministic single-process optimization | nondeterministic resource contention |
| `calibration(batch_size=1, calibset_size=N, use_saitama=True, device=cuda)` | activation-range collection on GPU via the PyTorch engine | CPU-only speed, or CUDA-only engine failure |
| `flavor(compression_level=4, optimization_level=0)` | aggressive INT4 without implicit accuracy stages | hidden adaround/bias_correction return |
| `input_layer1 a16_w16` | embeddings stay 16-bit — the host reads them back as uint16 codes | runtime wire contract breaks |
| convs `a8_w4` | INT8 activations × INT4 weights, standard for edge LLM | memory blow-up |

Conv selection excludes kernels that are >90% zeros and convs whose
narrowest input is one head wide or less — RoPE-scale helpers and dead
kernels don't benefit from INT4 and can break placement.

## Calibration design

- 32 samples built from a small pool of domain-matched sentences,
  deterministically permuted (`default_rng(0)`) so runs are reproducible.
- Each sample padded/truncated to exactly `SEQ` tokens; mask = plain
  causal, tiled over heads (matching what the graph now expects post-surgery).
- **Raw integer positions** into the four RoPE inputs — NOT precomputed
  cos/sin. DFC's conversion mechanism derives cos/sin itself during
  calibration; that software emulation never executes on-chip. Feeding
  precomputed cos/sin would calibrate ranges for values the device never
  sees.

## Compute engines: TensorFlow vs PyTorch ("saitama")

DFC's default optimizer backend is TensorFlow-based and effectively
CUDA-only. `use_saitama=True` routes optimization through DFC's PyTorch
backend, which:

- makes AMD GPUs usable end-to-end (our validated path runs on gfx906-class
  cards via a community ROCm base image);
- sidesteps several TF-era code paths entirely;
- has its own quirks: `weight_group_size` is unsupported there (SDK bug),
  hence its absence from the recipe.

## Environment traps (all baked into the Docker images)

| Trap | Symptom | Fix |
|---|---|---|
| NumPy ≥2 promotion semantics | `create_hw_params()` float64≠float32 failure | `NPY_PROMOTION_STATE=legacy` set BEFORE numpy import |
| `CUDA_VISIBLE_DEVICES` unset | toolchain sets it to "99" internally → no GPU visible | always pass `-e CUDA_VISIBLE_DEVICES=<id>` (same name works on ROCm) |
| uncapped optimize memory | workstation OOM | `docker run --memory=24g` on 32 GB hosts |
| torch replaced by dependency resolution | ROCm/CUDA mismatch chaos | install platform torch FIRST, then wheel with `--no-deps`, then remaining deps |

## Unexploited: Layer Noise Analysis

DFC ships a `Layer Noise Analysis` checker (source class `HailoQuantAnalyzer`)
that infers the model both natively and quantized and reports per-layer
SNR. It's read-only diagnostics — it computes statistics into a work
directory and does not write back into the model, so enabling it cannot
change the resulting `.Q.HAR`. Never run on this project; worth doing
before the next round on the cache-read issue, in case one layer is a
disproportionate noise contributor. See
[docs/status.md](../blob/main/docs/status.md) "What would move the needle
next".

## What you cannot verify locally

The quantized emulator (`SDK_QUANTIZED`) is structurally broken on
KV-cache graphs — two independent SDK bugs, reproducible even on official
HARs. Consequences:

- no post-quantization cosine on the compile machine;
- steps 4–6 are validated **only** on hardware;
- budget your iteration loop accordingly: compile (~minutes) + deploy +
  probe, not emulator round-trips.

The hardware-side validation methodology (per-position cosine vs float32)
is described in [[Host-Side-Input-Construction]] and automated by
[`manual_prefill_tbt_test.py`](../blob/main/runtime/diagnostics/manual_prefill_tbt_test.py).
