# Investigation chronicle

The story of this project, told as a sequence of phases — what we tried,
what failed, what each failure taught. No dates by policy; the phases are
ordered. If you are about to attempt something similar, this page is the
map of the mines.

**Ground rules that never changed:** the chip runs AS-IS (no firmware
modification, ever); everything runs in containers; every claim must be
backed by a number (cosine, argmatch, byte-exact comparison); document
findings the moment they happen, not at the end of the day — undocumented
discoveries have cost us entire sessions.

## Phase 1 — Proving the flow exists

The Hailo-10H ships with official LLM HEFs and a runtime (`genai.LLM`,
hailo-ollama), but no documented path for compiling your own model. First
milestone: confirm the LLM compilation branch is reachable at all. It was —
the Dataflow Compiler exposes it through a KV-cache parameter set
(`set_kv_cache_global_params`), which duplicates any graph into
`__prefill`/`__tbt` scopes wired to an on-device cache. Validated on a toy
model end-to-end.

**Lesson:** the flow exists and is drivable from the public Python API.
The hard part is not invoking it; it is satisfying the runtime contract on
the other side.

## Phase 2 — The contract wall

First real model: loading succeeded, generation timed out or misbehaved.
This began the long contract investigation:

- HEFs without embedded resources are rejected outright ("body-only") —
  the runtime expects embeddings, tokenizer, RoPE table and a JSON config
  **inside** the file ([[Anatomy-of-an-LLM-HEF]]).
- Attaching those resources made a self-made HEF load for the first time —
  breakthrough moment, immediately followed by the next wall.
- Load-timeout era: systematic elimination (file size? PCIe throughput?
  session handling?) using official models as controls — an official 1.7 GB
  model loads in seconds, so size and bus were innocent. The eventual
  resolution came from closing *contract* gaps one by one; no single
  silver bullet, which is itself the lesson.

**Lessons:** silent fallback defaults make configuration bugs look like
performance bugs; official models are the only trustworthy control group;
read the public runtime sources before hypothesizing.

## Phase 3 — Shrinking the loop

Big models mean slow iterations. Two pivots to smaller architectures kept
the full pipeline green while cutting cycle time drastically, ending on a
25M-parameter TinyStories model — chosen deliberately because it generates
real English, making "is it coherent?" a human-readable metric instead of a
cosine. This one decision accelerated every later discovery.

Alongside: quantization moved to GPUs — including AMD cards, by routing the
optimizer through its PyTorch engine instead of the CUDA-bound TensorFlow
default ([[Quantization-Deep-Dive]]).

**Lesson:** pick a testbed whose failures you can *read*.

## Phase 4 — The five bugs

The model loaded, generated, and produced word salad. Deep-diving the
public runtime sources turned up five independent contract violations,
each individually sufficient to wreck output (full write-ups:
`docs/findings/index.md`):

1. missing `lm_head` — the runtime argmaxes raw HEF output;
2. wrong output shape — one token per run, last position only;
3. RoPE inputs asymmetrically tiled K≠Q — declared widths didn't match
   runtime buffers, doubled by redundant on-chip duplication convs;
4. mask broadcast semantics — repeat-vs-tile, fixed by eliminating the
   broadcast entirely;
5. config key `prefill_input_tokens_count` vs `_size` — silently ignored,
   hardcoded default used.

Fixing all five produced the project's first real English words on
hardware. Celebration was brief.

## Phase 5 — The quality war

Words were real; sentences were not. Two control experiments fenced the
problem to a single mechanism:

- base scope, cache bypassed → **coherent text**, cosine 0.99: the model
  is sound;
- official model through the same stack → coherent stories: the stack is
  sound.

Recipe-level comparison with an official production recipe then yielded
the quantization deltas ([[Quantization-Deep-Dive]]) and — for the first
time — an exactly-correct next-token argmax on silicon after prefill.
A tokenizer/BOS divergence explained some host-vs-server discordance
([[Runtime-Pitfalls]]).

What remained was the read-back: cache writes looked near-perfect, cache
reads came back ~30% structurally zeroed — until phase 7.

**Meta-lesson:** the bug that survives is always behind the newest layer
you haven't probed yet. Inputs: probed. Outputs: probed. Writes: probed.
Reads: guilty until proven innocent.

## Phase 6 — Engineering for repeatability

Parallel track, running through all phases: turning one-off victories into
reproducible artifacts — the audit tooling (offline HEF inspection),
hot-patching (config fixes without recompiles), subprocess-isolated
generation (surviving the interrupt issue, [[Runtime-Pitfalls]]), the
Docker toolchain images (NVIDIA + AMD), and finally this repository and
wiki, so the next person starts at phase 4 knowledge instead of phase 1.

## Phase 7 — The read-back, solved

The breakthrough came from reading a *compile* script, not a runtime log.
An official quantized LLM archive (downloadable from a URL cited in the
DFC's own LoRA tutorial notebook) carries Hailo's graph and compile
scripts. Diffing its KV-cache structure against ours showed two things:
official graphs cache K/V un-expanded (GQA done inside the matmul), and
their compile script wraps **every** cache edge in an explicit
`tf_rgb` ↔ `hailo_rgb` format conversion.

The un-expanded cache alone did not fix anything. A new probe
(`kv_greedy.py`) then separated the two halves of a tbt step: masking the
whole cache gave cosine 0.9975 vs float32, reading it gave ~0.85 — the
graph was right, the *cache content as read* was not. Probing one cache
entry at a time showed each entry holding a mix of several tokens: a
layout mismatch between the group that writes the ring (`__prefill`) and
the one that reads it (`__tbt`). Adding the official-style conversions to
both groups made KV-cache generation match float32 token for token; two
server-side tokenizer quirks (no BOS, per-token detokenization eating
spaces) were the last step to coherent hailo-ollama output. Full story:
[[KV-Cache-Memory-Layout]].

The old "~30% zeroed columns" turned out to be the not-yet-written ring
entries viewed through the same mix-up — a real observation, read the
wrong way for a long time.

**Meta-lesson:** when your artifact and a working one differ, diff *every*
artifact the working one ships with — the compile script held the answer
the runtime never would have printed.

## Phase 8 — It was the quantization all along

With generation fixed, larger models stayed incoherent, and a
`hidden`-size threshold looked like the explanation — until a 25M chat
model with `hidden` 312 broke as well. Emulating its quantized prefill
showed the chip was faithful to a quantized model that was itself wrong;
layer-by-layer and operation-by-operation comparisons then pinned the loss
on massive activations quantized in 8 bits (the SwiGLU product above
all). Hailo's own LLM recipe, compared line by line, treats exactly those
operations — the same "diff the working artifact" lesson as phase 7,
applied to the quantization script this time. Applying it to our graphs
surfaced three behaviors no documentation states (layer renames by
`llm_modifications`, the multiplicative fused mask, `quarot` rotating the
embedding table), each found by reading the SDK after a failed run.
Recipes became loadable `.alls` files along the way.

In parallel, profiling the compiler's silent hour on deep models found a
spatial-reshape search that never inserted anything; skipping it cut a
SmolLM2 `__tbt` placement from 1 h 22 to 15 minutes with identical
placement decisions.

## What we would do differently

- Read the public runtime sources on day one, not week three.
- Build the hardware probe harness (manual inputs, reference NPZ) BEFORE
  the first compile, not after the third dead end.
- Small readable testbed from the start.
- Write everything down immediately — the times we skipped this, we paid
  double.
- Before trying another model, measure where the current one loses
  accuracy — in emulation, operation by operation. Compiling models one
  after the other explained nothing.
