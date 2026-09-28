# KV-cache memory layout — why multi-token generation was broken, and the fix

**Status: fixed.** A checkpoint compiled by this pipeline now generates long,
coherent text through hailo-ollama. The canonical write-up, with every
number, is [`docs/findings/tbt-cache-read.md`](../blob/main/docs/findings/tbt-cache-read.md);
this page tells the story and the mental model.

## The symptom everyone hit

Prefill exact, base-scope generation coherent, yet every token after the
first one — i.e. everything genai / hailo-ollama produce through `__tbt` —
came out as real words in no particular order.

## How it was cornered

Three measurements, all with
[`runtime/diagnostics/kv_greedy.py`](../blob/main/runtime/diagnostics/kv_greedy.py),
which drives `__prefill` + `__tbt` exactly like the genai server:

| Measurement (cosine vs float32 HF) | Result | Meaning |
|---|---|---|
| Prefill | ≈ 0.999 | prefill is fine |
| tbt step with the whole cache masked (token sees only itself) | **0.9975** | the `__tbt` graph computes correctly |
| tbt step reading the cache | **~0.85** | what `__tbt` *reads from the cache* is wrong |

Then:

- cache quantization parameters are identical in both groups — not a scale
  problem;
- the mask convention matches the public HailoRT source — not a mask
  problem;
- probing the cache one entry at a time showed each entry holding a
  **mixture of several tokens** — a layout problem.

The long-standing "~30% of columns come back zeroed" observation turned out
to be the not-yet-written ring entries seen through that same mix-up:
82 × 23 = 1886 zeros vs 7 empty entries × 272 = 1904.

## The mental model

- HailoRT keeps each KV-cache as a **ring of one-token entries**
  (`cache_manager.cpp` in the public HailoRT repo), **shared** by the
  `__prefill` and `__tbt` groups, and rotates it by one entry per generated
  token.
- That only works if the cache sits in memory **token-major**: one token's
  features contiguous per entry.
- The compiler does not enforce that on its own. On our graphs it left the
  prefill cache edges in the core's native layout and gave the tbt read side
  a different transform — writer and reader disagreed, and every rotation
  shuffled tokens together.
- Hailo's own LLM compile scripts avoid this by declaring an explicit
  `format_conversion` on **every** cache edge: `tf_rgb_to_hailo_rgb` after
  each cache input, `hailo_rgb_to_tf_rgb` before each cache output, in both
  groups.

## The fix

`pipeline/s6_compile_hef.py` generates those conversions for every layer
with `io_type == "cache"` in both network groups (32 lines for a 4-layer
model). Adding them to `__prefill` only made things *worse* — both groups
must agree.

Two server-side tokenizer quirks had to go too before hailo-ollama matched
host-driven runs (both handled in step 3, see [[Runtime-Pitfalls]]):
the server never applies the tokenizer's post-processor (so BOS goes into
the chat template), and it detokenizes one token at a time (so the LLaMA
decoder's leading-space `Strip` must be dropped).

## Proof

TinyStories-25M, default pipeline (128-token cache), through hailo-ollama,
greedy:

> *"Once upon a time, there was a little dog named Max."* → *"Max loved to
> play with his toys and run around the yard. He would run and jump in the
> yard, making a big mess. One day, Max saw a big ball in the yard. He
> wanted to get it, but he was too small to reach it…"*

With the optional un-expanded cache (below), KV-cache greedy generation
matches float32 Hugging Face token for token (8/8).

## Optional: the un-expanded cache

Official graphs cache K/V **un-expanded** and let the attention matmul do
the GQA repetition (`input_tiles`); this pipeline caches the expanded K/V.
DFC's `llm_modifications` pass can un-expand it, but only matches a very
specific chain, and `input_tiles` has *repeat* (not tile) semantics — the
details and the working export trick are at the end of the finding page.
Not integrated yet: it requires disabling the float32 fidelity gates.

## What it did NOT turn out to be

For the record — each was tested: tokenizer/BOS drift (a real bug, fixed
separately, didn't fix tbt), cache-offset bookkeeping, state leakage between
sessions, the quantization recipe, cache quantization scales, the mask
convention, and the un-expanded-vs-expanded cache topology on its own.
