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
- **Untied** embeddings (`tie_word_embeddings=False`) — the pipeline
  asserts this; a tied model needs an exporter change (share or duplicate
  the matrix deliberately)

Known-blocked at parse: architectures with QK-Norm or other non-standard
normalization inside attention. If `s2_parse_har.py` dies on an op pattern,
the architecture is out of scope until the exporter grows that support.

**Fused-QKV architectures (GPT-2/OPT-style).** The parser rejects a native
fused `c_attn`-style attention block (one Conv1D/Linear projecting to
`3 × hidden`, then split) — attempts to parse it needed repeated
simplification retries and still never produced a HAR. Splitting the
fused projection into three independent Q/K/V matmuls before export (one
matmul per projection, mirroring the LLaMA2-style separate-projection
shape this pipeline already targets) parsed cleanly on the first attempt,
no retry needed. If your model fuses QKV, split it at export time rather
than trying to get the parser to recognize the fused pattern.

**Qwen2-family checkpoints** hit two parse-time blockers distinct from the
QK-Norm story above: `onnxsim` fails outright on the large
externally-stored ONNX export (`RuntimeError: model with IR version >= 3
must specify opset_import for ONNX`), and — past that — the parser's
normalization-conversion pass crashes with a broadcast-shape mismatch
between a per-vocabulary-size and a per-hidden-size tensor. Neither was
resolved; treat Qwen2 as blocked at parse for a different reason than
Qwen3's QK-Norm.

Also check: tokenizer has a BOS/EOS you can pin; hidden size divisible by
head count; context geometry fits your `SEQ`.

## 1. Fill in `pipeline/config.py`

Every constant lives there. The ones people forget:

| Constant | Watch out |
|---|---|
| `NHEAD`, `NKVHEAD`, `HD` | must satisfy `HD = HIDDEN / NHEAD`; K/Q widths derive from these — wrong values pass compile and fail silently at runtime |
| `ROPE_THETA` | read it from the checkpoint config, don't guess |
| `RMS_EPS` | idem |
| `SEQ`, `PREFILL_SIZE`, `CACHE_SIZE` | pipeline requires `CACHE_SIZE == SEQ`; `PREFILL_SIZE` is your prompt block length |
| `VOCAB` | assert against the real embedding shape (step 1 does) |
| `NET_SCOPE` | any identifier; groups derive as `<scope>__prefill/__tbt` |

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

Interpretation table: prefill exact + tbt degraded → cache-read territory
([[Open-Issue-TBT-Cache-Reads]]); base scope already incoherent → recheck
s1 constants and calibration domain (step 4 sentences are TinyStories-flavored
— swap them for YOUR domain).

## 5. Calibration domain

`s4_optimize_kvcache.py` ships with a small sentence pool matched to the
reference model. For any other model, replace the pool with ~8 sentences
typical of its training domain, keeping: deterministic permutation,
padding to `SEQ`, raw positions into RoPE inputs.

## Model-size considerations

Validated end-to-end at 25M params. Scaling up changes nothing structural,
but budget: calibration memory (cap the container), compile time (the
monolithic lm_head dominates placement search), and HEF size vs your host
RAM discipline ([[Runtime-Pitfalls]]).
