# Glossary

Quick definitions. The full reference with shapes and conventions is
[`docs/terminology.md`](../blob/main/docs/terminology.md) in the repository.

| Term | One-liner |
|---|---|
| **HAR** | Hailo Archive — tarball of graph JSON (`.hn`) + metadata; the DFC's working format between stages |
| **HEF** | Hailo Executable Format — compiled binary the device runs; for LLMs, self-contained ([[Anatomy-of-an-LLM-HEF]]) |
| **`.hn`** | The graph inside a HAR: layers as JSON; surgery = editing it |
| **CCW** | Control-command words — compiled instruction stream inside a HEF context |
| **Scope** | Named subgraph; here one base scope per model |
| **Network group** | Schedulable unit in a HEF; LLMs declare `<scope>__prefill` and `<scope>__tbt` |
| **`__prefill` / `__tbt`** | Duplicated graph instances: whole prompt at once / one token per run |
| **KV-cache** | On-device key/value storage written by prefill and tbt runs |
| **a8_w4 / a16_w16** | Activation/weight bit-width pairs; embeddings stay 16-bit by contract |
| **flavor** | DFC compression/accuracy bundle; `optimization_level=0` avoids hidden accuracy stages |
| **ew_add_fusing** | Pre-quantization residual-add fusion; must be disabled for KV-cache graphs |
| **saitama** | DFC's PyTorch optimizer backend (`use_saitama=True`) — GPU-vendor-neutral path |
| **calibset** | Calibration sample set; feeds activation-range collection |
| **conversion_type** | DFC mechanism deriving cos/sin from raw positions during calibration |
| **HailoRT** | User-space runtime + `hailortcli`; talks PCIe to the device |
| **genai.LLM** | High-level LLM API: tokenization, mask/RoPE construction, cache bookkeeping, sampling |
| **InferModel** | Low-level API beneath genai — you supply every input buffer (diagnostics use this) |
| **hailo-ollama** | Ollama-compatible HTTP server over genai; content-addressed model store + manifests |
| **matmul tricks** | Expressing shuffle ops (RoPE rotate-half, GQA repeat, tiling) as constant-matrix multiplies so the parser accepts them |
| **offset zero point** | HEF internal base that resource offsets are relative to ([[Anatomy-of-an-LLM-HEF]]) |
| **recipe** | The DFC model script (`.alls`) step 4 quantizes with; loadable from `recipes/` with `--recipe` |
| **massive activations** | A few residual-stream channels ~100× larger than the rest, typical of general-purpose LLMs; 8-bit quantization of the ops around them destroys precision |
| **QuaRot** | Rotation of the residual stream that spreads outlier channels; in the DFC, `quarot` also rotates the embedding table stored in the HEF |
| **llm_modifications** | DFC pre-quantization pass for LLM graphs; among other things moves the final slice and splits the lm_head into `_d0.._d3` |
