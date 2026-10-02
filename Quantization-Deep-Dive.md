# Quantization deep dive

Why the default recipe in [`pipeline/s4_optimize_kvcache.py`](../blob/main/pipeline/s4_optimize_kvcache.py)
(also shipped as [`recipes/default.alls`](../blob/main/recipes/default.alls))
looks the way it does, what each choice buys, why it breaks on larger
general-purpose models, what Hailo's own LLM recipe does instead, and what
cannot be verified without hardware. The fix-level summary lives in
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
   recipes use neither. `bias_correction` later came back as the default
   (with `use_saitama=True`/`device=cuda` set directly on its directive —
   the global calibration setting alone silently falls back to CPU). An
   on-chip A/B on TinyStories-25M then measured **no gain** from it
   (Pearson vs HF 0.982 with, 0.983 without, same top-1), and it is the
   stage that runs out of GPU memory first on larger models:
   `--no-bias-correction` is a safe fallback.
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

## Recipes are files

Step 4 can load its whole quantization script from a `.alls` file:
`--recipe ../recipes/<name>.alls` (`--print-recipe` prints the resolved
script and exits). [`recipes/`](../blob/main/recipes) ships three:

| Recipe | What it is |
|---|---|
| `default.alls` | the table above |
| `hailo-qwen2-1.5b-instruct.alls` | Hailo's own recipe, unmodified — the reference (its layer names only fit Hailo's Qwen2 graph) |
| `hailo-llm.alls` | the same recipe with **role placeholders**, so it applies to any checkpoint |

Placeholders (`{residual_adds}`, `{swiglu_mults}`, `{down_proj}`,
`{up_proj}`, `{o_proj}`, `{qk_matmuls}`, `{lm_head}`, `{final_slice}`,
`{block_convs}`, `{scope}`, `{calibset_size}`, …) are resolved by step 4
against the graph. Step 4 always forces `set_kv_cache_global_params` to
the run's sizes. The full list is in `recipes/README.md`.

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
- has its own quirks: `weight_group_size` is unsupported there combined
  with `bias_correction` (SDK bug), hence its absence from the default
  recipe;
- shares the GPU with TensorFlow inside the same process. TensorFlow keeps
  the memory it grew into during the earlier phases, and on a 0.5B
  checkpoint saitama's bias correction then ran out of a 15 GB GPU.
  `--no-bias-correction` avoids the stage; `--no-saitama` keeps everything
  on TensorFlow; `--calib-batch-size` stays at 1 (the minimum) by default.

## Environment traps (all baked into the Docker images)

| Trap | Symptom | Fix |
|---|---|---|
| NumPy ≥2 promotion semantics | `create_hw_params()` float64≠float32 failure | `NPY_PROMOTION_STATE=legacy` set BEFORE numpy import |
| `CUDA_VISIBLE_DEVICES` unset | toolchain sets it to "99" internally → no GPU visible | always pass `-e CUDA_VISIBLE_DEVICES=<id>` (same name works on ROCm) |
| uncapped optimize memory | workstation OOM | `docker run --memory=24g` on 32 GB hosts |
| torch replaced by dependency resolution | ROCm/CUDA mismatch chaos | install platform torch FIRST, then wheel with `--no-deps`, then remaining deps |

## Not used yet: Layer Noise Analysis

DFC ships a `Layer Noise Analysis` checker (source class `HailoQuantAnalyzer`)
that infers the model both natively and quantized and reports per-layer
SNR. It's read-only diagnostics — it computes statistics into a work
directory and does not write back into the model, so enabling it cannot
change the resulting `.Q.HAR`. Never run on this project; worth doing
before the next round on the cache-read issue, in case one layer is a
disproportionate noise contributor. See
[docs/status.md](../blob/main/docs/status.md) "What would move the needle
next".

## Why bigger general-purpose models break: massive activations

Every checkpoint coherent on the chip so far was tiny and trained on
narrow data (TinyStories-style); every larger one was not. It looked like
a `hidden`-size threshold until NanoLM-25M-Instruct (`hidden` 312, a
small general-purpose chat model) broke too. Measured on its prefill
(Pearson of the logits vs HF):

| | Pearson | HF's top token |
|---|---|---|
| float emulation | 0.98 | correct |
| quantized emulation | 0.42 | rank 1432 |
| chip | 0.52 | rank 134 |

The chip runs the quantized model faithfully — **the quantized model is
itself wrong**. (Emulating a KV-cache graph's prefill works once the SDK's
cache op is made to pass a host-managed cache through; inside quantized
graphs the softmax is already decomposed per head, so Finding 11's
softmax bug does not apply there.)

Layer by layer, the quantized residual stream follows HF up to layer 6
(correlation ≥ 0.96), then collapses (0.85, 0.62, … 0.35 at layer 11).
The HF residual stream explains why: a couple of channels carry **massive
activations**, growing to ~600 — about 100× the median. Comparing every
operation's quantized output against its float output points at the
operations that lose the most precision:

- the **SwiGLU product** (8-bit; values up to ~760 for a median of 0.1) —
  it feeds the down projection that writes the massive channels;
- the softmax's per-head **`reduce_max`** (8-bit);
- the **RMSNorm square** (16-bit, but values up to ~15 000).

Keeping only the residual adds in 16 bits changes nothing measurable. The
fix has to cover the whole chain that produces the outliers.

## Hailo's LLM recipe, operation by operation

Hailo's recipe for its own Qwen2-1.5B (`hidden` 1536) targets exactly
those operations; the default recipe treats none of them.

| Problem | Hailo's recipe |
|---|---|
| SwiGLU product | `a16_w16` |
| down projection | `a16_w4_a16` (16-bit input and output) |
| residual adds, final slice | `a16_w16` |
| outlier channels in general | `quarot` (rotates the residual stream so outliers spread over all channels) |
| RMSNorm square | `layer_norm_decomposition` with `token_equalization` |
| softmax range | `smart_softmax_stats`, mask fused into the softmax |
| QKᵀ matmul | `matmul_correction(zp_comp_block_3)` |
| weights | `a8_w4` with `weight_group_size=128`, `compression_level=0`, no `bias_correction` |

## What Hailo's recipe does to the graph

Three of its commands change more than precision — each one cost a failed
run to discover:

- **`llm_modifications` renames layers.** It moves the last-position slice
  before the final norm (`moved_<slice>`) and **splits the lm_head conv**
  into `<conv>_d0..d3` (`conv_splits`, default 4), each with its own
  output. This is how Hailo's lm_head gets split — not the `defuse()`
  model-script command. Precision lines must name the new layers, and the
  split only applies to a single lm_head conv.
- **`set_input_mask_to_softmax()` makes the mask multiplicative.** It
  removes the mask's `ew_add` and multiplies the scores and the
  exponentials by the mask inside the softmax. The mask must therefore be
  **1 (allowed) / 0 (blocked)** in calibration — the additive 0/-100 mask
  produces NaN statistics (`SVD did not converge`, `pre_act_factor are not
  positive`). On the wire nothing changes: the host already sends uint8
  255/0.
- **`quarot` rotates from the input on.** The embedding input expects
  rotated embeddings. The DFC rotates the embedding table it stores in the
  HEF accordingly (the hardware-optimized table equals `wte @ R`, `R` a
  symmetric Hadamard-type matrix), so hailo-ollama needs no change — but a
  host-side probe feeding raw `wte` rows must rotate them first.

## Measured on TinyStories-25M

On the chip, Pearson of the logits vs HF and HF top-1 agreement over the
prefill and 15 decode steps:

| Recipe | Pearson | Top-1 |
|---|---|---|
| default | 0.982 | 13/16 |
| Hailo's, without fused mask, `quarot`, norm decomposition, `smart_softmax_stats` | 0.985 | 15/16 |
| … + fused softmax mask | 0.945 | 9/16 |
| … + `quarot` | 0.983 | 14/16 |
| … + norm decomposition | 0.985 | 15/16 |
| … + `smart_softmax_stats` | 0.985 | 15/16 |
| Hailo's, full (`hailo-llm.alls`, rotated embeddings) | 0.936 | 7/16 |

(“… +” = the reduced form plus that one feature.) TinyStories has no
massive activations, so the gain is small, but the picture is clear: of the
four advanced features, **only the fused softmax mask costs accuracy** —
and only when attention spans several cached tokens. Why it does on our
graphs and not in Hailo's own model is open.

Two SDK limits met when applying the recipe to NanoLM-25M:

- `weight_group_size=128` needs conv input widths that are multiples of 128;
  with `hidden` 312 and an MLP of 1092 nothing qualifies (step 4 drops a
  recipe line whose placeholder matches no layer, with a warning).
- `a16_w4_a16` on a down projection can fail while creating hardware
  parameters: the 16-bit conv is split into high and low sub-convs, and the
  shift search for the low one takes the `log2` of a ratio that turns
  negative when that sub-conv's input statistics do not straddle zero
  (NaN, then `arange: cannot compute length` in the next residual add).
  `a16_w16` on the same layer passes.

## What you cannot verify locally

The quantized emulator (`SDK_QUANTIZED`) is structurally broken on
KV-cache graphs — two independent SDK bugs, reproducible even on official
HARs (the prefill can still be emulated with a host-managed cache, see
above, but not with every recipe: `matmul_correction` breaks the SDK's
per-scope emulation). Consequences:

- no post-quantization cosine on the compile machine;
- steps 4–6 are validated **only** on hardware;
- budget your iteration loop accordingly: compile (~minutes) + deploy +
  probe, not emulator round-trips.

The hardware-side validation methodology (per-position cosine vs float32)
is described in [[Host-Side-Input-Construction]] and automated by
[`manual_prefill_tbt_test.py`](../blob/main/runtime/diagnostics/manual_prefill_tbt_test.py).
