# Encoder models (BERT/MiniLM) — out of main scope

Everything else in this wiki covers causal, autoregressive, KV-cache LLMs.
This page is the exception: a validated side-path for compiling
**encoder-only** models — BERT-style, producing a fixed-size embedding
per input rather than generating tokens.

## Why this exists

An encoder shares almost nothing structurally with the
`__prefill`/`__tbt` contract in [[Anatomy-of-an-LLM-HEF]] — no KV-cache,
no autoregressive loop, a single forward pass per input. But it goes
through the same Dataflow Compiler, hits its own DFC bug along the way,
and the fix is non-obvious enough to be worth recording rather than
re-discovering.

## Source model and prior art

Base checkpoint:
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
(Apache-2.0). The ONNX export cut point used here reproduces the one used
by [`cstr/all-MiniLM-L6-v2-hailo10h`](https://huggingface.co/cstr/all-MiniLM-L6-v2-hailo10h)
on Hugging Face — a third-party Hailo-10H compile of this same model, and
independent confirmation that DFC 5.3.0 is usable outside Hailo for
non-LLM compiles too. The bug and fix below come from DFC's own optimizer
code, not from anything specific to this checkpoint — any similar
encoder-only model should hit the same wall.

## Attribution

The core workaround is adapted, under its MIT license, from
[ruvnet/RuVector](https://github.com/ruvnet/RuVector)
(`crates/ruvector-hailo-cluster/deploy/compile-encoder-hef.py`), which
first compiled `all-MiniLM-L6-v2` to a working Hailo-8 HEF. Reproduced
here against DFC 5.3.0 / `hailo10h` — only the `hw_arch` string differs;
the SDK codepath that hits the bug is shared across Hailo-8 and
Hailo-10H.

## The bug and the fix

DFC's `_decompose_layer_norm` optimization pass does an internal Keras
JSON serialize/deserialize round-trip, which `KeyError`s on any custom
`acceleras` layer class that isn't registered as Keras-serializable
(e.g. `ElementwiseAddDirectOp`). The fix, applied *before* importing
`ClientRunner`:

1. Walk every module under `hailo_model_optimization.acceleras` and
   register every `keras.layers.Layer` subclass with
   `keras.saving.register_keras_serializable()`.
2. `model_optimization_config(globals, multiproc_policy=disabled)` — the
   optimizer's calibration step otherwise runs in a spawned subprocess
   that never inherits the monkey-patched registrations, and the same
   crash resurfaces there.
3. Drop the `attention_mask` input from the graph entirely. Run full
   (unmasked) attention over padded positions on-chip; apply the real
   mask host-side during mean-pooling of the output embeddings.
   Calibration data is shaped `[batch, 1, seq, hidden]` (NCHW) — DFC's HN
   treats non-image inputs as 4D with an implicit channel dimension of 1.

Full recipe and result details:
[docs/findings/encoder-model-keras-registration.md](../blob/main/docs/findings/encoder-model-keras-registration.md).

## Should you use this?

Only if you specifically need an embedding/encoder model on-device. The
rest of this project's tooling (six-step pipeline, `hef_audit.py`, the
genai/hailo-ollama runtime path) assumes a causal decoder and does not
apply — an encoder HEF is driven directly via the low-level `InferModel`
API, the same way [[Host-Side-Input-Construction]] describes for
diagnostics, not through `genai.LLM()`.
