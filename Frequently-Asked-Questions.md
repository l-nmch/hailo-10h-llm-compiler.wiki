# Frequently Asked Questions

## Can I compile MY model?

If it is **LLaMA2-style** (RMSNorm, SwiGLU, RoPE, optional GQA, tied or
untied embeddings) or **Qwen3-style** (the same, plus QK-Norm) — yes: pass
`--model <hf-id>` to step 1, which derives the architecture constants
automatically; see [[Porting-Another-Model]] for the eligibility screen
and known exceptions.

If it uses sliding-window attention, non-RoPE positions, or some other
non-standard normalization we haven't seen yet — expect parser/exporter
work first. [[Porting-Another-Model]] documents the specific architecture
families still blocked and why.

## Do I need a GPU?

For iteration speed, yes — quantization drops from hours to ~30 seconds.
NVIDIA (CUDA) and AMD (ROCm, via the PyTorch optimizer engine) are both
supported; CPU-only works but is painful.

## Why INT4? Why are embeddings special?

INT4 weights match what official edge-LLM recipes ship and what fits the
memory budget of the part. Embeddings are deliberately kept at a16_w16
because the runtime reads them host-side as uint16 codes — that is a wire
contract, not a compression choice. See [[Anatomy-of-an-LLM-HEF]].

## Can I skip the graph surgery (step 3)?

No — unless your model graph happens to declare inputs at exactly the
widths the runtime writes (it won't). The surgery fixes real mismatches
between declared and actual runtime layouts: RoPE widths, mask broadcast,
config keys. Each is documented with evidence in `docs/findings/`.

## Why does my generation fall apart after a few tokens?

It shouldn't anymore. This was the project's long-standing blocker — a
KV-cache memory-layout mismatch between the `__prefill` and `__tbt`
groups — and `s6_compile_hef.py` now fixes it at compile time
([[KV-Cache-Memory-Layout]]). If you still see it: make sure your HEF was
compiled with the current pipeline (the notebooks lag behind), and check the
tokenizer quirks in [[Runtime-Pitfalls]]. On larger general-purpose
checkpoints, degradation that also shows up in base-scope generation is a
separate, still-open problem: quantizing their massive activations in 8
bits ([[Quantization-Deep-Dive]]).

## Can I redistribute compiled HEFs?

The HEF contains *your* model's weights plus toolchain-produced
instructions. Redistributing your own compiled HEF is between you, your
model's license (check the Hugging Face license of the checkpoint!) and
Hailo's toolchain terms. This repository itself redistributes neither
models nor toolchain components.

## Does this work on other Hailo parts?

The pipeline targets the Hailo-10H (`hw_arch="hailo10h"`) and its
LLM-capable firmware/runtime. Nothing here has been tried on other parts;
the genai LLM flow is specific to parts that ship it.

## One session or one process per attempt?

Both patterns are implemented, for different reasons: a single reused
session (what hailo-ollama does) is the efficient default; a subprocess
per attempt is the robustness fallback that survives a known host-side
interrupt issue. Trade-offs in [[Runtime-Pitfalls]].

## How do I look inside a HEF?

[`runtime/diagnostics/hef_audit.py`](../blob/main/runtime/diagnostics/hef_audit.py)
— network groups, I/O shapes/formats, and decoded embedded resources,
without loading the file into RAM. Works on official HEFs too.

## Where are the dates/changelogs?

Deliberately absent — the repository and wiki are evergreen by policy
(no dates, no timelines). See CONTRIBUTING.md.
