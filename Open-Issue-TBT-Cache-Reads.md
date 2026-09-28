# Token-by-token cache reads (resolved)

**Status: resolved.** This page used to track the project's main open
issue — degraded multi-token generation through the KV-cache path. The
cause was a KV-cache memory-layout mismatch between the `__prefill` and
`__tbt` network groups, fixed at compile time.

- Story and mental model: [[KV-Cache-Memory-Layout]]
- Canonical write-up with every number:
  [`docs/findings/tbt-cache-read.md`](../blob/main/docs/findings/tbt-cache-read.md)

The old evidence chain (the "~30% zeroed columns" observation, the eliminated
hypotheses) is preserved and re-interpreted in both.
