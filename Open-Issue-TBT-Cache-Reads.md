# Open issue — token-by-token cache reads return truncated tensors

**Status: OPEN.** This is the single blocker between the current state
("everything compiles and runs, prefill is exact") and useful multi-token
generation. This page is the complete evidence chain; reproduce anything
with the diagnostics toolkit.

## TL;DR

| Aspect | State |
|---|---|
| Prefill on hardware | ✅ numerically exact (cosine ≈ 1.0 vs float32, per position) |
| Base-scope generation (cache bypassed) | ✅ coherent English, cosine 0.99 |
| K/V tensors **written** to cache | ✅ near-perfect (cosines ≥ 0.99) |
| Cache **read-back** in `__tbt` | ❌ truncated: ~30% of columns structurally zeroed |
| Multi-token text via genai / hailo-ollama | ❌ real words, no coherence |

## Why we are confident it is the read-back

Four independent controls fence the problem in:

1. **Model control** — driving the base scope (no KV-cache) with hand-built
   inputs gives coherent greedy text AND cosine 0.99 vs float32. Weights,
   RoPE, GQA, embeddings, lm_head, INT4 quantization: all sound.
2. **Stack control** — an official KV-cache model served through the same
   genai/hailo-ollama stack generates long coherent stories. DFC, the
   cache mechanism in general, drivers, server: all sound.
3. **Write-side probe** — tapping what our `__tbt` scope *writes* into the
   cache shows near-perfect values. The compute half of token-by-token
   attention works.
4. **Read-side probe** — reading back through the duplicated graph returns
   the same column-pattern of zeros every run: deterministic, structural,
   reproducible across processes and restarts.

A deterministic zeroing pattern that survives restarts points at an
addressing/layout disagreement (which slice each read consumes), not at
noise or marginal hardware.

## Eliminated hypotheses

Each was actually tested, not just suspected:

- **Tokenizer/BOS drift** — a real bug existed here and was fixed (see
  [[Runtime-Pitfalls]]); fixing it did not change tbt behavior.
- **Cache-offset bookkeeping driven wrong by us** — manual
  `update_cache_offset` sequences with verified mask/usage conventions
  ([Host-Side-Input-Construction]) reproduce the identical truncation.
- **State leakage between attempts** — fresh processes, fresh sessions:
  same pattern.
- **Quantization recipe** — same recipe yields exact prefill and correct
  cache writes; implausible as the cause of reads-only corruption.

## Current best hypothesis

The duplicated `__tbt` instance consumes cache slices with widths/slots
that disagree with how the cache was written — i.e. a declaration-level
issue in the duplication, cousin of the RoPE-width and mask-layout bugs
already fixed (those lived at input boundaries; this one plausibly lives at
the cache boundary).

## Next experiments, in order

1. Diff cache-boundary layer declarations (`input_shapes` of every consumer
   of cached K/V) between our compiled graph and an official LLM HEF, at
   the same depth as the earlier input-boundary comparison.
2. Map the zeroed columns to physical cache slots: do they track
   `mask_cache_usage` boundaries, block structure, or fixed offsets?
3. Try non-default `prefill_size` / `cache_size` combinations (the current
   pipeline assumes `cache_size == SEQ`; that assumption is load-bearing
   and untested).
4. Cross-check on a second device to retire the hardware question for good.

## Reproduce

```bash
python runtime/diagnostics/hef_audit.py workdir/model.hef --out-dir audit/
python runtime/diagnostics/generate_base_scope.py \
    --hef workdir/model.hef --wte workdir/wte.npy          # control 1
python runtime/diagnostics/manual_prefill_tbt_test.py \
    --hef workdir/model.hef --reference refs.npz            # localize
```

Building `refs.npz`: snippet in
[`runtime/diagnostics/README.md`](../blob/main/runtime/diagnostics/README.md).

## If you crack it

Open a PR with the minimal fix, plus a paragraph here documenting what did
NOT work — negative results are half the value of this page.
