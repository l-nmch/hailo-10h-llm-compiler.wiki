# hailo-10h-llm-compiler — Wiki

Compile **your own** LLM for the Hailo-10H and serve it with hailo-ollama.
This wiki carries the knowledge that surrounds the code in the main
repository: how the pieces fit, why they are the way they are, what broke
along the way, and what is still broken.

> **Status: research preview.** The full compile pipeline works, generalized
> to accept `--model <hf-id>` (any checkpoint that passes the eligibility
> screen in [[Porting-Another-Model]] — validated on LLaMA2, Qwen2/2.5,
> Qwen3, and Mistral architectures, 15M–500M parameters), and prefill
> inference is numerically faithful on hardware for the small, original
> TinyStories checkpoint. Two open issues remain: degraded multi-token
> generation through the KV-cache path
> ([[Open-Issue-TBT-Cache-Reads]]), and a separate real-hardware fidelity
> gap on deeper/larger-hidden checkpoints (`NLAYERS ≥ 12`) affecting both
> prefill and cache-free base-scope generation — see
> `tinymistral-base-scope-degenerate.md` in the main repo's
> `docs/findings/` for the investigation so far.

## What you can do with this project today

1. **Compile** a Hugging Face checkpoint — the original small TinyStories
   default, or any checkpoint of your own that passes the eligibility
   screen (LLaMA2-shaped attention: RMSNorm + RoPE + SwiGLU MLP +
   GQA-or-MHA) — into a self-contained HEF using the six-step pipeline in
   [`pipeline/`](../tree/main/pipeline) of the main repository. Start with
   [[Pipeline-Walkthrough]] for the default checkpoint, or
   [[Porting-Another-Model]] for `--model <hf-id>`.
2. **Run it** three ways: hailo-ollama (server), the `genai.LLM` Python
   API, or a raw base-scope greedy loop — coherent on hardware for small
   (≤4-layer) checkpoints, degraded on deeper ones (see the status note
   above). See [[Setup-and-Bring-Up]].
3. **Debug** anything that misbehaves with the diagnostics toolkit — start
   from [[Troubleshooting]].
4. **Attack an open issue** — the KV-cache read bug
   ([[Open-Issue-TBT-Cache-Reads]]) or the depth/hidden-scale fidelity gap
   (see the main repo's `docs/findings/tinymistral-base-scope-degenerate.md`).

## Reading orders

**I want to compile a model**
→ [[Setup-and-Bring-Up]] → [[Pipeline-Walkthrough]] →
[[Porting-Another-Model]]

**Something broke**
→ [[Troubleshooting]] → [[Runtime-Pitfalls]] → relevant page from the
sidebar

**I want to understand the system**
→ [[Anatomy-of-an-LLM-HEF]] → [[Host-Side-Input-Construction]] →
[[Quantization-Deep-Dive]] → [[Investigation-Chronicle]]

**I want an embedding/encoder model, not a causal LLM**
→ [[Encoder-Models]] — a validated side-path, out of this project's main
scope

## Where the authoritative material lives

This wiki is explanatory. The canonical artifacts are in the main
repository:

| Material | Location |
|---|---|
| Runnable scripts | [`pipeline/`](../tree/main/pipeline), [`runtime/`](../tree/main/runtime) |
| Finding write-ups (fix-level detail) | [`docs/findings/`](../tree/main/docs/findings) |
| Terminology reference | [`docs/terminology.md`](../blob/main/docs/terminology.md) |
| Honest current state | [`docs/status.md`](../blob/main/docs/status.md) |
| External links | [`docs/references.md`](../blob/main/docs/references.md) |
| Ground rules + working patterns for picking this up | [`CLAUDE.md`](../blob/main/CLAUDE.md) |
| Playbooks (writing a finding, preflight checks, device-level debugging) | [`.claude/skills/`](../tree/main/.claude/skills) |

## Contributing to the wiki

Same rules as the repository ([CONTRIBUTING.md](../blob/main/CONTRIBUTING.md)):
no proprietary material, no dates or timelines, findings need evidence,
and negative results are welcome — see [[Investigation-Chronicle]] for how
much they taught us.
