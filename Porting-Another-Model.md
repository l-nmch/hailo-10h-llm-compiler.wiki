# Porting another model

Step-by-step guide for bringing a new LLaMA2-style checkpoint through the
pipeline. Read [[Pipeline-Walkthrough]] first; this page is the
model-specific checklist around it.

## 0. Eligibility screen

The step-1 exporter implements exactly this block:

- RMSNorm (eps from config)
- RoPE positional encoding
- SwiGLU MLP (`gate`/`up`/`down`)
- Grouped-query attention **or** full MHA (set `NKVHEAD = NHEAD`)
- Tied or untied embeddings — both work; `lm_head.weight` resolves to the
  right values either way and gets baked in as its own independent tensor
- q/k/v projection biases, if the architecture declares them (Qwen2-style
  models do; LLaMA/Qwen3-style ones don't) — read when present, zero
  tensors otherwise, so `forward()` stays an unconditional add either way
- Sliding-window attention (Mistral-style, uniform across all layers) —
  needs **zero exporter changes**: this pipeline's mask is entirely
  host-computed, fed identically to every layer as raw additive data,
  so the exported graph has no structural dependency on masking policy
  at all. Verified end to end (compile, hailo-ollama, live `genai`
  response) on `Locutusque/TinyMistral-248M`. Gemma-2/3's per-layer
  *alternating* local/global pattern is a different, harder problem
  (different layers need different mask content simultaneously) and
  remains unattempted — see `sliding-window-attention.md`. That same
  checkpoint's **base-scope (no-cache) generation degenerates** to
  constant token repetition on hardware (float32 HF, same prompt, is
  coherent). Directly isolated by forcing the same lm_head-splitting
  surgery onto the always-coherent TinyStories baseline — still fully
  coherent there, clearing the surgery as the cause. Reproduced on two
  more independent checkpoints (`SmolLM2-135M`, `Felladrin/Llama-160M-
  Chat-v1`) with the identical failure signature — the Felladrin test
  (`NREP=1`, pure MHA) also refuted an earlier GQA-ratio hypothesis.
  Cross-referencing against older hardware data
  (`sdk-native-cosine-drift.md`, never previously merged into this
  table) turned up a 6-layer checkpoint that already degrades — the same
  depth as a coherent one — ruling `NLAYERS` out too. `hidden` size
  separated every coherent checkpoint (`hidden≤288`) from every degraded
  one (`hidden≥576`) across 8 checkpoints — **but it was a confound**:
  NanoLM-25M-Instruct (`hidden` 312) degrades as well, and there the chip
  faithfully runs a quantized model that is itself wrong. The cause is
  quantizing *massive activations* in 8 bits (the coherent checkpoints are
  all narrow-domain TinyStories-style models without them); Hailo's own
  LLM recipe targets exactly those operations — see
  [[Quantization-Deep-Dive]].

**QK-Norm (Qwen3-style) is supported.** `s1_export_onnx.py`'s `GQALayer`
detects `self_attn.q_norm`/`k_norm` submodules and applies per-head
RMSNorm right after projection, before RoPE — matching Qwen3's
`q_norm(q_proj(x))` ordering. Implemented with a matmul-only
segment-sum trick (`make_head_seg_matrix`), not reshape/view — a first
attempt using `.view()` to reshape into heads crashed the DFC parser
(`ValueError: width is not in list`), a self-inflicted issue from the
new reshape ops, not from Qwen3's architecture itself. Verified on
`yujiepan/qwen3-tiny-random` (2 layers, hidden=64, GQA 2Q/1KV heads):
step 1 cosine 0.999667, parses cleanly, step 2 `SDK_NATIVE` cosine
0.999206, quantizes cleanly at step 4. **Needs `transformers>=5` for
`Qwen3ForCausalLM` support** — the `dfc-gfx906` image ships an older pin
(4.46.3); `pip install -U transformers huggingface_hub tokenizers
safetensors` inside the container works and doesn't need a permanent
image rebuild for testing.

**`head_dim` is now read explicitly when the checkpoint declares one**,
instead of always assuming `hidden/nhead` — Qwen3 sets `head_dim`
independently (e.g. 0.6B: `hidden=1024`, `nhead=16` → 64, but
`head_dim=128` explicit). Every downstream RoPE/GQA/QK-Norm matrix
already builds off `config.HD`, so this was a one-line fix in
`config.load()`. Verified end to end through step 4 (quantization) on two
real checkpoints: `Qwen/Qwen3-0.6B` (28 layers, cosine 0.974 at step 1)
and `tabularisai/Qwen3-0.3B-distil` (14 layers, cosine 0.992) — both
`head_dim=128 != hidden/nhead`.

**Large-vocabulary `lm_head` used to be the real blocker for the Qwen
family — now fixed.** Not QK-Norm, `head_dim`, or q/k/v biases, all
proven correct above. Every real Qwen2/2.5/3 checkpoint shares Qwen's
~152K-token tokenizer regardless of model size; this pipeline's
`lm_head` export used to be one monolithic `[HIDDEN, VOCAB]` matmul,
which fails placement (`Agent infeasible`) at that width, independent
of model depth/hidden. An official Hailo `Qwen2.5-1.5B-Instruct.hef`
doesn't use one output tensor either — it shards the vocabulary into
four separate ~38K-wide output convs, concatenated host-side (no
on-chip merge at all).

Three independently-built fixes were tried and all hit the same
DFC-internal post-fuser bug: it crashes unconditionally once the
split's shared ancestor (the final RMSNorm) fans out to ≥3 independent
successors. A **fourth fix works**: give each shard its own private
copy of the short slice/normalization chain leading up to the split
point (`_duplicate_chain_for_shard()` in `s3_surgery_and_resources.py`,
run pre-quantization), so the *original* shared ancestor's fan-out
never exceeds 1 no matter how many shards exist downstream. Verified
end to end on `Qwen2.5-0.5B-Instruct` (24 layers, `VOCAB=151936`):
compiles, registers with hailo-ollama, and serves a live `genai`
response — the first real Qwen-family checkpoint to clear every wall in
this pipeline. See `large-vocab-lm-head-sharding.md` for the full
investigation.

**A separate, downstream numeric issue was found once this checkpoint
could actually run**: real-hardware prefill cosine 0.858 with a wrong
argmax (every smaller checkpoint validated so far showed ≈0.998-1.0
exact). Isolated via a low-level test to be neither a tokenizer/BOS
desync nor the `__tbt` cache-read bug — root cause not yet found. See
`large-checkpoint-prefill-drift.md`.

Quantizing a real (non-toy) Qwen3 checkpoint also needs more RAM than
this pipeline's smaller validated checkpoints — each layer effectively
becomes three during `optimize()` (base + `__prefill` + `__tbt` scope
duplication happens *inside* the KV-cache directive, not before), so
peak transient memory scales with `NLAYERS × 3`, independent of the
final artifact's on-disk size. `Qwen/Qwen3-0.6B` (28 layers) needed more
than 56 GB and was not pursued further; `tabularisai/Qwen3-0.3B-distil`
(14 layers, same `hidden`/`head_dim`) quantized cleanly under the same
recipe — if testing a real Qwen3 checkpoint, prefer fewer layers over
more, independent of the vocab-sharding fix above.

**A separate wall was also found (and made moot) on a real 24-layer
checkpoint** while investigating the lm_head problem via the
now-abandoned `defuse()` path: step 6 failed compilation of `__tbt`
with a deterministic context-partition topology error. Never
reproduced with the fix that actually landed (the pre-quantization
surgery above) — kept documented in `large-body-multicontext-topology.md`
in case a future large-scale checkpoint hits something similar.

If `s2_parse_har.py` dies on an op pattern for some other non-standard
attention normalization, the architecture is out of scope until the
exporter grows that specific support.

**Tied embeddings are no longer a blocker.** Verified end to end on
`nickypro/tinyllama-15M` (tied, 6 layers, MHA): step 1 cosine 0.999998,
step 2 (`SDK_NATIVE`) 0.998064 — a known benign drift for this model's
scale (see `sdk-native-cosine-drift.md`), needs `--cosine-min 0.99` — and
a full HEF compiles cleanly through step 6. `HuggingFaceTB/SmolLM2-135M`
**now compiles cleanly too** (30 layers, `NREP=3`, `VOCAB=49152`
needing lm_head sharding) — the older "30-layer memory wall" (see
"`Memory units capacity exceeded`" in `sdk-behavior-notes.md`) no
longer reproduces with this project's current recipe/memory discipline.
Its base-scope generation degenerates on hardware, though — see the
GQA-ratio note below (`tinymistral-base-scope-degenerate.md`).
`google/gemma-3-270m` still fails, for reasons independent of tying.
Gemma-3 used to fail on two more independent axes beyond
tying — `head_dim` explicitly unequal to `hidden_size /
num_attention_heads` (now fixed, see the eligibility screen above) and
its alternating sliding-window/global attention every few layers. The
alternating pattern remains genuinely unsupported (see the eligibility
screen's sliding-window note): unlike Mistral's uniform window, Gemma
needs different mask *content* simultaneously wired to different layer
groups, which this pipeline's single shared mask input can't express
without a redesign. `google/gemma-3-270m` is also gated on Hugging
Face, unlike the Mistral checkpoint used to validate uniform windowing.

**Fused-QKV architectures (GPT-2/OPT-style).** The parser rejects a native
fused `c_attn`-style attention block (one Conv1D/Linear projecting to
`3 × hidden`, then split) — attempts to parse it needed repeated
simplification retries and still never produced a HAR. Splitting the
fused projection into three independent Q/K/V matmuls before export (one
matmul per projection, mirroring the LLaMA2-style separate-projection
shape this pipeline already targets) parsed cleanly on the first attempt,
no retry needed. If your model fuses QKV, split it at export time rather
than trying to get the parser to recognize the fused pattern.

**Qwen2-family checkpoints** hit two parse-time blockers distinct from
Qwen3's (now-solved) QK-Norm story above: `onnxsim` fails outright on the
large externally-stored ONNX export (`RuntimeError: model with IR version
>= 3 must specify opset_import for ONNX`), and — past that — the parser's
normalization-conversion pass crashes with a broadcast-shape mismatch
between a per-vocabulary-size and a per-hidden-size tensor. Neither was
resolved; treat Qwen2 as blocked at parse for reasons unrelated to
QK-Norm (Qwen2 doesn't even use it — this is a separate, still-open
blocker).

Also check: tokenizer has a BOS/EOS you can pin; hidden size divisible by
head count; context geometry fits your `SEQ`.

## 1. Point step 1 at your checkpoint

`pipeline/config.py`'s `load()` derives `HIDDEN`, `NHEAD`, `NKVHEAD`, `HD`,
`ROPE_THETA`, `RMS_EPS`, `VOCAB`, and `BOS`/`EOS`/`PAD_TOKEN_ID` straight
from `transformers.AutoConfig`/the tokenizer — pass `--model <hf-id>` to
`s1_export_onnx.py` and steps 2-6 pick the resolved values up automatically
from `$DFC_WORKDIR/run_config.json`, no manual edits to `config.py` needed
for these.

What's *not* derivable from the checkpoint — still yours to choose, via
flags on step 1:

| Flag | Watch out |
|---|---|
| `--seq` / `--prefill-size` | pipeline requires `CACHE_SIZE == SEQ` (enforced automatically: `--seq` sets both); `--prefill-size` is your prompt block length |
| `--calibset-size` | quantization calibration sample count |
| `--net-scope` | defaults to a slug of `--model`; groups derive as `<scope>__prefill/__tbt` |

`load()` warns (doesn't hard-fail) if the checkpoint's HF config class
isn't in the known-eligible family (Llama/Mistral/Qwen2-style) — the real
test is still whether steps 1/2 actually parse, per the eligibility screen
above.

## 2. Run with gates

Each step asserts its own gate; do not bypass failures:

| Step | Gate |
|---|---|
| s1 export | cosine > 0.999 vs float32 HF (reimplementation AND ONNX) |
| s2 parse | cosine > 0.999 in SDK_NATIVE |
| s3 surgery | cosine > 0.999 post-surgery, conv/slice removals verified absent |
| s4 quantize | completes; NO emulator check possible ([[Quantization-Deep-Dive]]) |
| s5 fix | reports 0 repairs expected with the standard recipe |
| s6 compile | HEF produced; verify groups with `hailortcli parse-hef` |

**If s2 fails and s1 passed exactly**: check the checkpoint's `hidden_size`
before assuming a bug. `SDK_NATIVE`-vs-PyTorch cosine has been observed to
degrade with model scale, independent of GQA/MHA choice — a `hidden=768`
model landing around 0.97-0.98 is a known, tracked pattern with an
evidence table in the repo's `docs/findings/sdk-native-cosine-drift.md`
(open issue), not necessarily your exporter. `--cosine-min` on step 1
exists for this — but check the pattern fits before reaching for it; a
small/shallow model still failing is more likely a real bug.

If a gate fails at s1–s3, it's your exporter/constants. At s4+, suspect the
recipe before your graph.

## 3. Tokenizer due diligence

Before blaming the model for bad generations:

1. confirm BOS prepend behavior of the checkpoint's tokenizer and write it
   down ([[Runtime-Pitfalls]]);
2. run step 1 with `--workdir` fresh so the embedded `tokenizer.json` is
   copied from THIS checkpoint;
3. after registration, compare server-side token ids against yours once.

## 4. First hardware contact

Order matters — cheapest signal first:

```bash
hef_audit.py model.hef                    # structure + embedded resources
generate_base_scope.py --hef … --wte …    # coherent? model+quant are fine
manual_prefill_tbt_test.py --reference …  # localize prefill vs tbt
genai_generate.py --hef … --prompt "…"    # full runtime path
register_hailo_ollama.py … && hailo-ollama, then generate via its REST API using <family>:<tag> as the model name
```

`generate_base_scope.py`'s `--net-scope` and architecture flags
(`--hidden`/`--vocab`/`--n-heads`/...) default to the TinyStories
checkpoint's values — pass the ones your `--model` resolved to (check
`run_config.json` in your workdir), not the defaults, for any other model.

Interpretation table: prefill exact + tbt degraded → check the HEF was
compiled with the KV-cache layout conversions ([[KV-Cache-Memory-Layout]]),
then run `kv_greedy.py --mask-mode self`; base scope already incoherent → recheck
s1 constants and calibration domain (step 4 sentences are TinyStories-flavored
— swap them for YOUR domain).

## 5. Calibration domain and quantization recipe knobs

`s4_optimize_kvcache.py` ships with a generic-domain default sentence pool
(deliberately varied topic/length/register, not narrative-only) — pass
`--calib-text-file <path>` (one sentence per line) to override it for a
checkpoint whose real domain genuinely differs (code, medical, another
language). **Domain match matters less than pool diversity**: swapping
domain alone, tested on a checkpoint that already generalizes well, did
not fix a coherence problem that turned out to be quantization-precision
related instead (see `docs/findings/sdk-native-cosine-drift.md`) — don't
assume calibration text is the fix before checking the recipe knobs below.

Every other quantization choice in this project's validated recipe
(`docs/findings/quantization-recipe.md`) is also a flag, not a hardcoded
line to edit by hand:

| Flag | Default | Effect |
|---|---|---|
| `--recipe <file>.alls` | built-in default | load the whole recipe from a file ([[Quantization-Deep-Dive]]); the flags below are then ignored; `--print-recipe` shows the resolved script |
| `--bias-correction` / `--no-bias-correction` | on | on-chip A/B on TinyStories-25M: no measurable gain; drop it when it runs out of GPU memory |
| `--no-saitama` | off | keep calibration and bias correction on TensorFlow (avoids TensorFlow/PyTorch GPU-memory contention) |
| `--calib-batch-size` | `1` | calibration batch; 1 is the lowest GPU memory |
| `--adaround` | off | mild net negative combined with bias_correction |
| `--finetune` | off | **catastrophic** combined with bias_correction (cosine -0.72) — only for re-investigating that finding |
| `--layer-noise-analysis` | off | read-only diagnostic checker; directive syntax unverified in this project, may need fixing |
| `--conv-precision` | `a8_w4` | INT8 activations / INT4 weights |
| `--compression-level` | `4` | `model_optimization_flavor` |
| `--optimization-level` | `0` | **keep at 0** — anything higher silently re-enables adaround/finetune regardless of the flags above |
| `--calibset-size` | from step 1 (usually 32) | calibration sample count, independent of `--seq`/`--prefill-size` |

Change one knob at a time and keep `--cosine-min`'s gate honest — a
config combination that "fixes" coherence by accident, with no hardware
evidence, is not a validated finding.

## Model-size considerations

Validated end-to-end at 25M params. Scaling up changes nothing structural,
but budget: calibration memory (cap the container), compile time, and HEF
size vs your host RAM discipline ([[Runtime-Pitfalls]]). Compile time is
driven by the graph, not the parameter count: on Qwen2.5-0.5B-Instruct the
lm_head alone (151 936 × 896) took about 2 h 55 of the 5 h 26 of placement
across both groups, the 24 decoder layers the rest. Accuracy is the other
budget: general-purpose models carry massive activations that the default
recipe quantizes poorly ([[Quantization-Deep-Dive]]).
