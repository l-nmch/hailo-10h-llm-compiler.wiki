# HEF contract — evidence ledger

[[Anatomy-of-an-LLM-HEF]] describes the contract our pipeline implements.
This page is the underlying **evidence**: exact source citations from the
public HailoRT runtime, plus a corpus-wide empirical comparison across
seven official text-LLM HEFs. Keep the two apart — the anatomy page tells
you what to build, this page tells you how we know.

Every citation below is `file:line` against `hailo-ai/hailort` (public,
MIT-licensed) tagged `v5.3.0`, reproducible by cloning that tag. Three
evidence classes are used, never mixed:

- **MANDATORY** — an exact runtime code path that fails explicitly if the
  property is missing/wrong.
- **CONVENTION** — observed identically on N of M audited official HEFs,
  with no enforcing code found.
- **MODEL-DEPENDENT** — varies along an identified architectural axis
  (GQA vs MHA, QK-Norm, etc).

Anything without enough evidence is marked **OPEN QUESTION** rather than
guessed.

## Mandatory, proven by code

### The `__prefill` name suffix

At least one network group's name must end in `__prefill` (or
`<lora_name>__prefill` for a LoRA adapter). `llm_inference_manager.cpp`
iterates `hef.get_network_groups_names()` and `CHECK`s that one matches
the suffix, `HAILO_INTERNAL_FAILURE` otherwise. The suffix itself comes
from `llm_server.cpp`: `"__prefill"` by default, or `lora_name +
"__prefill"`.

### `__tbt` is optional, not mandatory — never tested

Contrary to this project's working assumption so far: `llm_server.cpp`
creates the `__tbt` inference manager without propagating failure if it's
absent, and `pre_process.cpp` explicitly allows an empty inputs map for
the tbt model. **Every HEF we've built or audited has had both groups —
this has never actually been tested empirically.** Worth trying: compile
or truncate a HEF with `__prefill` only and see if `genai.LLM()` still
loads (base-scope-only serving, if it worked, would sidestep the whole
cache-read investigation).

### `hailo-config.json` — exactly one required top-level field

`eos_token_id` (integer) is the only field the server hard-requires
(`CHECK(hailo_config_json.contains("eos_token_id"), ...)`). Everything
else — `chat_template`, `stop_token_id`, `default_generation_params.*`,
`pre_process_params.*`, `input_layers_names_suffixes.*` — is read
conditionally with hardcoded defaults if absent: `kv_cache_size=2048`,
`num_attention_heads=12`, `num_key_value_heads=2`,
`prefill_input_tokens_count=96`. A silent default is indistinguishable
from a working config — always set these explicitly.

### Six inputs identified by name suffix, not position

Each non-empty network group must expose six logical inputs — embeddings,
attention_mask, pe_q_cos, pe_q_sin, pe_k_cos, pe_k_sin — matched by
vstream name **suffix**. Defaults are `input_layer1..6` respectively, but
redefinable via `hailo-config.json`'s `input_layers_names_suffixes`.
`pre_process.cpp`'s `validate_inputs_names` hard-fails if a configured
suffix matches no vstream.

**This position is NOT fixed across models — verified on the corpus, see
below.** Never assume "3rd input = Q cos" — that's only true when
`input_layers_names_suffixes` is absent, i.e. the model uses the default
ordering. A self-compiled HEF must either match the default ordering or
declare its mapping explicitly.

### `embeddings` vstream must be exactly `UINT16`

`pre_process.cpp` checks the format type of the vstream mapped to
`embeddings` and fails on anything else.

### `attention_mask` must carry a single quantization scale

`llm_server.cpp` requires exactly one `quant_info` entry on the vstream
mapped to `attention_mask` — no per-channel/per-group quantization on
this specific input.

### Uniform output frame size per network group

All output vstreams within one network group must share the same frame
byte size — implicit in the host-side logic that concatenates outputs
into one contiguous buffer.

### All four external resources are mandatory

`hailo-config.json`, `rope_theta_data.bin`, `tokenizer.json`,
`embeddings.bin` are each fetched via `TRY(hef.get_external_resources(...))`
— any one missing fails HEF creation. Exact resource names come from
`common/genai/constants.hpp`.

### `embeddings.bin` size must divide exactly by `2 × features`

`features` here is read from the `embeddings` vstream itself (from the
HEF, not from `hailo-config.json`). The server derives `vocab_size` as
`byte_size / (2 × features)` — vocab size is never checked independently,
only that the division is exact.

### KV-cache is unconditionally requested by the client

`set_enable_kv_cache(true)` is called unconditionally on the inferred
model — implying the network group must have been compiled with DFC's
`set_kv_cache_global_params`, or this presumably fails downstream
(unverified — no HEF without KV-cache support has been tried against this
path).

## Runtime behavior, not structural, but load-bearing

### The KV-cache is a device-exclusive resource — one model at a time

`genai.LLM()` sends an `LLM_Acquire_KV_Cache` RPC at creation. If the
cache is already held by another loaded model on the same device, the
create fails immediately, independent of the HEF's own structure
(`libhailort/src/genai/llm/llm.cpp`, `CHECK_SUCCESS(acquire_status,
"Failed to acquire KV-Cache. KV-Cache is already in use by another
model.")`). This confirms in code what was previously only an empirical
rule in this project ([[Runtime-Pitfalls]] session-handling section):
opening multiple `VDevice`/`LLM()` instances in parallel — or per retry
attempt — isn't just suboptimal, it's structurally guaranteed to fail
while a prior session still holds the cache.

## Corpus-empirical findings (7 official text-LLM HEFs audited)

### Exactly two network groups, never a third in production

All seven official HEFs declare exactly `<scope>__prefill` and
`<scope>__tbt` — no more. The official compile recipe (`.alls` extracted
from an official production `.q.har`) contains exactly two
`network_group()` calls. The compiler *permits* a third — the KV-cache
duplication leaves an undupped base-scope body in the graph, exposable as
its own group (`<scope> = network_group([<scope>])`), useful for
cache-free greedy generation as a diagnostic/fallback path — but a
three-group HEF tends to load fine in `genai.LLM()` and then misbehave at
runtime. Keep the base-scope variant strictly for out-of-runtime
diagnostics (raw `InferModel`), never ship it through genai/hailo-ollama.

### LoRA HEFs have no `base_model` group at all

One corpus HEF exposes only adapter-named pairs
(`huggingface_lora_adapter__{prefill,tbt}`,
`lora_adapter_news__{prefill,tbt}`) — no base model group whatsoever.
Confirms the suffix-matching rule in its most general form: it's the
suffix that matters, never a fixed prefix, and a single HEF file can
contain several independently-addressable "models".

### Input-role-to-layer mapping varies by model — four different arrangements on seven HEFs

| Corpus group | pe_q_cos | pe_q_sin | pe_k_cos | pe_k_sin |
|---|---|---|---|---|
| No `input_layers_names_suffixes` key (default ordering) | `input_layer3` | `input_layer4` | `input_layer5` | `input_layer6` |
| One model | `input_layer3` | `input_layer5` | `input_layer4` | `input_layer6` |
| One model (LoRA) | `input_layer4` | `input_layer6` | `input_layer3` | `input_layer5` |
| One model | `input_layer4` | `input_layer3` | `input_layer6` | `input_layer5` |

This is why any tool that inspects a HEF's inputs must read
`input_layers_names_suffixes` rather than assume position.

### Cross-model property table

| Property | Universality across the 7-HEF corpus |
|---|---|
| # prefill inputs / # outputs | 6 / 4 — universal, all seven |
| `eos_token_id` present | universal, all seven (confirms the MANDATORY finding above) |
| `stop_token_id` present | present on all seven, but optional per code (CONVENTION not MANDATORY) |
| Effective `kv_cache_size` | 2048 on all seven (explicit or via hardcoded default) — matches the "Context Length" figure in Hailo's public model catalog |
| Output frame size | uniform per group (confirms MANDATORY finding above); one architecturally-different model (non-Qwen) has a different absolute size, still internally uniform |
| `input_layers_names_suffixes` present | only on models whose layer ordering diverges from the default (see mapping table above) |
| `num_attention_heads`/`num_key_value_heads` | defaults (12/2) on most; explicit and different on architecturally distinct models |
| `model_name` field matches the actual model | inconsistent on more than half the corpus — Hailo-side labeling noise, harmless since the runtime never reads this field for logic (only `eos_token_id` is load-bearing, see above) |
| RoPE input dtype | `UINT8` on all but one model, which uses `UINT16` — model-dependent |

### One corpus HEF looks like a VLM build byproduct, not a dedicated text compile

One official "text" HEF in the catalog carries VLM-style network group
names, a mask input shape 12× smaller than every sibling model, and
attention-head-count fields that don't correspond to any plausible
dense-LLM configuration for its stated parameter count. Working
hypothesis: Hailo reuses a vision-language model's LLM backbone for the
"text-only" catalog entry rather than compiling a dedicated variant. This
model's fields should not be trusted as a template for a from-scratch
compile — cross-check against the other six instead.

## Open questions

- `__tbt`-optional (see above) has no corpus example either way — the
  entire official catalog ships both groups. Needs a direct test: compile
  or truncate a HEF to `__prefill`-only and attempt `genai.LLM()`.
- Which parts of this contract are automatically satisfied by using DFC's
  documented KV-cache API (`set_kv_cache_global_params`,
  `add_external_resources`) versus requiring manual intervention (like
  this project's own duplicated-conv-input fix,
  [rope-input-widths.md](../blob/main/docs/findings/rope-input-widths.md))
  remains only partially mapped.
- Dynamic, on-device confirmation of `genai.LLM()` creation time and
  `generate_all()` behavior across the full seven-model corpus, as a
  known-good baseline to compare our own HEFs against, has not been done
  systematically.

## Method

Static structural audit via
[`hef_audit.py`](../blob/main/runtime/diagnostics/hef_audit.py), run
against seven official Hailo-10H text-LLM HEFs downloaded from Hailo's
public model catalog. No official HEF, `.alls` recipe, or `.hn` graph is
reproduced here — every claim above is either a source citation (public
MIT-licensed HailoRT) or a structural property described in prose.
