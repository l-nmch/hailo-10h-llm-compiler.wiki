# Pipeline walkthrough

The six steps between a Hugging Face checkpoint and a servable HEF — what
each one actually does to your graph, and why the gates are where they are.
Scripts: [`pipeline/`](../tree/main/pipeline); fix-level evidence:
[`docs/findings/`](../tree/main/docs/findings).

```
HF checkpoint ──s1──► ONNX ──s2──► parsed HAR ──s3──► resources HAR
      ──s4──► quantized HAR ──s5──► convfixed HAR ──s6──► model.hef
```

All scripts read/write `$DFC_WORKDIR` only; every step re-runs
independently. Shared constants live in `pipeline/config.py`; pass
`--model <hf-id>` to step 1 to derive them from a checkpoint instead of
the validated TinyStories default — steps 2-6 pick the result up
automatically from `$DFC_WORKDIR/run_config.json` (see
[[Porting-Another-Model]] §1).

## s1 — Export with contract fixes baked in

Rebuilds the model with "matmul tricks" (RoPE rotate-half, GQA repeat,
head tiling as constant-matrix multiplies) because native shuffle ops break
the DFC parser. Two structural fixes land here:

- explicit `lm_head` matmul (the runtime argmaxes raw output — finding 1);
- last-position slice before it (`x[:, -1:, :]`) → `[1,1,vocab]`, which is
  both the wire contract AND what makes the huge matmul placeable
  (finding 2).

**Gate:** cosine > 0.999 vs float32 HF, checked twice (PyTorch
reimplementation, then ONNX via onnxruntime). Also persists reference
tensors + tokenizer for later steps.

## s2 — Parse to HAR

Translates ONNX with `hw_arch="hailo10h"`. Input declarations matter and
are contractual: mask declared head-tiled `[1,1,SEQ,NHEAD*SEQ]`, RoPE
inputs untiled at this stage (step 3 widens them), embeddings NHWC.

**Gate:** cosine > 0.999 in SDK_NATIVE simulation. Note this simulates the
*math*, not the *runtime* — findings 3–5 don't show up here yet.

## s3 — Surgery + resources (the runtime-contract step)

Two JSON-graph surgeries on the `.hn` inside the HAR:

1. **RoPE**: delete the parser's duplication convs; declare inputs at
   final asymmetric K/Q widths; reconnect consumers (finding 3).
2. **Mask**: delete slice intermediates; wire mask consumers directly to
   `input_layer2`; neutralize repeat/tile params (finding 4).

Then attaches the four embedded resources ([[Anatomy-of-an-LLM-HEF]]),
including the config with the correct `prefill_input_tokens_count` key
(finding 5) and the theta table with per-group tile counts.

**Gates:** post-surgery cosine > 0.999; deleted layers verified absent.

## s4 — Quantize with KV-cache duplication

The recipe page has line-by-line rationale ([[Quantization-Deep-Dive]]);
headline of the default: `ew_add_fusing` disabled, `bias_correction` on
(no measured gain, `--no-bias-correction` to drop it), no adaround/
finetune/weight_group_size, `optimization_level=0`, embeddings a16_w16,
convs a8_w4, raw positions into RoPE calibration inputs.
`--recipe ../recipes/<name>.alls` loads another recipe instead (e.g.
Hailo's LLM recipe, `hailo-llm.alls`). This is also where
`set_kv_cache_global_params` duplicates the graph into `__prefill`/`__tbt`.

**Gate:** completion only. The quantized emulator is structurally broken on
KV-cache graphs — no cosine exists past this point until hardware.

## s5 — Conv repair safety net

Reorders any multi-input conv whose `input` list disagrees with its
declared widths. With the standard recipe it reports **zero repairs** —
kept because its historical failure mode (ew_add_fusing misalignment) is
exactly the kind of thing that silently returns when someone tweaks the
recipe.

## s6 — Compile

Declares the two network groups by exact name and compiles
(`compiler_optimization_level=0`). It also routes every KV-cache input and
output of both groups through an explicit `tf_rgb` ↔ `hailo_rgb` format
conversion, so the cache ring shared by `__prefill` and `__tbt` is
token-major — without it, multi-token generation degrades
([[KV-Cache-Memory-Layout]]). It also skips the compiler's automatic
spatial-reshape search (`allocator_param(enable_auto_spatial_reshapes=False)`):
on deep models that single-threaded search cost about an hour per network
group and inserted nothing (`--auto-spatial-reshapes` restores it; main
repo Finding 17). Includes a host-side paths workaround for non-release
SDK installs.

Optional: `--include-base-scope` also exposes the unduplicated base scope
as a third network group and writes the result to `model_basescope.hef`
instead of `model.hef` — that is what
`runtime/diagnostics/generate_base_scope.py` needs for cache-free greedy
generation. **Diagnostics only**: a three-group HEF tends to break
hailo-ollama / `genai.LLM()` (see [[Anatomy-of-an-LLM-HEF]]).

**Gate:** HEF bytes out; verify offline with `hef_audit.py` +
`hailortcli parse-hef` before shipping to the device.

## After the pipeline

Device-side bring-up and first contact: [[Setup-and-Bring-Up]], then the
validation order in [[Porting-Another-Model]] §4.
