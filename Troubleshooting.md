# Troubleshooting

Symptom → cause → fix, for every failure mode we have personally hit.
If you hit a new one, add it here.

## Compile side (DFC)

| Symptom | Cause | Fix |
|---|---|---|
| `UnsupportedShuffleLayerError` at parse | exporter emitted `repeat_interleave`/`Expand` (native torch shuffles) | matmul-trick reimplementation — see `pipeline/s1_export_onnx.py` |
| Parse fails on custom normalization | op pattern unsupported by the parser | QK-Norm (Qwen3-style) is now supported — see [[Porting-Another-Model]]; other non-standard normalization still needs exporter work |
| "Unknown layer" when loading a HAR | internal acceleras layers not Keras-registered in your process | import `pipeline/config.py` and call `register_acceleras_layers()` first |
| lm_head / big matmul: "Agent infeasible" placement failure | logits computed for all positions → effective batch too large | slice to last position before the projection (`x[:, -1:, :]`) |
| `"Input tiles must be trivial for MAC EWAdd"` | tried `input_tiles` to broadcast the mask | eliminate the broadcast instead — wire mask consumers directly to `input_layer2` |
| Conv input misalignment in `__prefill`/`__tbt` after optimize | `ew_add_fusing` default-on fuses residual adds before duplication | `pre_quantization_optimization(ew_add_fusing, policy=disabled)` |
| `create_hw_params()` float64≠float32 error | NumPy ≥2 promotion semantics | set `NPY_PROMOTION_STATE=legacy` **before** numpy import |
| Quantization runs on CPU despite GPU present | toolchain hides GPUs when `CUDA_VISIBLE_DEVICES` is unset | pass `-e CUDA_VISIBLE_DEVICES=<id>` explicitly (same var name on ROCm) |
| Compile fails with paths errors in non-release installs | SDK paths singleton points at missing build dir | `patch_sdk_paths()` from `pipeline/s6_compile_hef.py` |
| Optimizer memory blows up the machine | optimize is RAM-hungry | cap the container (`--memory=24g`); never run uncapped optimize on small hosts |
| `torch.OutOfMemoryError` during "Bias Correction on Saitama" on a larger model | TensorFlow keeps the GPU memory it grew into earlier in the same process; saitama runs out | `--no-bias-correction` (no measured gain anyway) or `--no-saitama` ([[Quantization-Deep-Dive]]) |
| Step 6 silent for about an hour per network group before `bucket_0` | the compiler's automatic spatial-reshape search | skipped by default since step 6 sets `enable_auto_spatial_reshapes=False` |
| `SVD did not converge` (smart_softmax_stats) or `pre_act_factor are not positive` (equalization) with Hailo's recipe | `set_input_mask_to_softmax()` makes the mask multiplicative; an additive 0/-100 calibration mask yields NaN statistics | calibrate with a 1/0 mask (step 4 does it when the recipe fuses the mask) |
| `Layer <scope>/convN not found in model` with `llm_modifications` | it renames the final slice (`moved_*`) and splits the lm_head (`*_d0..d3`) | name the new layers (`hailo-llm.alls` placeholders do it) |
| `RuntimeWarning: invalid value encountered in log2` in `hailo_conv_a16_mercury`, then `arange: cannot compute length` | `a16_w4_a16` conv whose low sub-conv input statistics do not straddle zero | use `a16_w16` on that layer ([[Quantization-Deep-Dive]]) |

## Runtime contract

| Symptom | Cause | Fix |
|---|---|---|
| `genai.LLM` refuses the HEF outright | body-only HEF: no embedded resources | attach embeddings/theta/tokenizer/hailo-config (`pipeline/s3_surgery_and_resources.py`) |
| Loads but prefill length behaves wrong (length-dependent weirdness) | config key `prefill_input_tokens_size` silently ignored (default 96 used) | key must be `prefill_input_tokens_count`; audit with `hef_audit.py`, hot-patch if needed |
| Nonsense token ids regardless of prompt | graph has no `lm_head` — runtime argmaxes raw output over hidden dims | append explicit lm_head matmul (finding 1) |
| Output shape/format mismatch at load | full-sequence logits `[1, seq, vocab]` FCR | single output `[1,1,vocab]` NHWC via last-position slice |
| Same prompt, different results between host-driven and server-driven runs | BOS/prepend divergence between tokenizers | pin ids explicitly; dump server-side ids and assert equality ([[Runtime-Pitfalls]]) |
| `genai.LLM()`/hailo-ollama loads but is unstable or fails with a HEF that passes every structural check | the HEF exposes a third (base-scope) network group — three networks on the chip instead of two degrade runtime reliability | recompile without it (the default); keep `model_basescope.hef` (`s6_compile_hef.py --include-base-scope`) for out-of-runtime diagnostics only ([[Anatomy-of-an-LLM-HEF]]) |

## Device / host

| Symptom | Cause | Fix |
|---|---|---|
| Session accept fails with interrupt/ioctl error after a while | host-side EINTR issue on long-lived processes | retry in a fresh process (`runtime/genai_generate.py` does this) |
| Device unreachable, stuck in low-power state | degraded PCIe state | FULL POWER CYCLE of the host. Do not loop software rescan/probe — it can wedge the whole system |
| OOM loading a multi-GB HEF on a small board | whole-file reads | bounded seek+read per resource (`hef_audit.py` shows how) |
| hailo-ollama doesn't see the new model | manifests are scanned at startup only | restart `hailo-ollama serve` after registering |

## Generation quality

| Symptom | Meaning | Where to go |
|---|---|---|
| Incoherent beyond 1–2 generated tokens, prefill exact | KV-cache layout mismatch between `__prefill` and `__tbt` — HEF compiled without the cache layout conversions (old pipeline, or the notebooks) | [[KV-Cache-Memory-Layout]] |
| Coherent via `kv_greedy.py` but different/odd via hailo-ollama | server-side tokenizer quirks: missing BOS, per-token detokenization | [[Runtime-Pitfalls]] |
| Words glued together without spaces in hailo-ollama | decoder `Strip` step in the embedded tokenizer (removed by step 3 of the current pipeline) | [[Runtime-Pitfalls]] |
| Incoherent even in base-scope (no cache) generation, larger checkpoint | quantization of massive activations in 8 bits (the former "`hidden`-size threshold") | [[Quantization-Deep-Dive]] |
| Host-side probe gives near-garbage on a HEF quantized with `quarot`, hailo-ollama fine | `quarot` expects rotated embeddings; the HEF's own table is rotated, raw `wte` rows are not | feed `wte @ R` (`R` stored in the quantized HAR's modification params) |
| Real words but wrong language/domain | wrong embedded tokenizer or wrong embedding table attached | [[Anatomy-of-an-LLM-HEF]] checklist |
