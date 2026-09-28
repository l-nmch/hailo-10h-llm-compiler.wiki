# Anatomy of an LLM HEF

What a Hailo-10H LLM HEF must contain for the genai runtime (and therefore
hailo-ollama) to accept and serve it. This is the contract we reverse-
documented; every item below is enforced by some part of
[`pipeline/`](../tree/main/pipeline). For the underlying evidence — exact
HailoRT source citations and a corpus-wide comparison across seven
official HEFs — see [[HEF-Contract-Evidence]].

A "plain" vision-style HEF is rejected by `genai.LLM`. An **LLM HEF is
self-contained**: it embeds everything the server needs to tokenize,
position, configure and sample — nothing is loaded from the host except
the prompt text.

## 1. Two network groups

The compile script must declare exactly:

```
<scope>__prefill = network_group([<scope>__prefill])
<scope>__tbt     = network_group([<scope>__tbt])
```

| Group | Role | Runs |
|---|---|---|
| `<scope>__prefill` | whole prompt block at once | once per prompt (here 32 positions) |
| `<scope>__tbt` | one token per run | once per generated token |

Both are full copies of the model graph, wired to a shared on-device
KV-cache created by DFC from `set_kv_cache_global_params(prefill_size,
cache_size)`. HailoRT manages that cache as a ring of one-token entries
shared by both groups, so its memory layout must be token-major in both —
which the compile step enforces explicitly ([[KV-Cache-Memory-Layout]]).

**Why exactly two.** The official compile recipe declares only these two
groups: the `.alls` extracted from the official
`qwen2_1.5b_instruct.q.har` contains just these two `network_group()`
calls, and every official HEF audited shows the same shape. The KV-cache
duplication also leaves an *unduplicated* base scope in the graph, and
nothing stops you from exposing it as a third group
(`<scope> = network_group([<scope>])`) — `s6_compile_hef.py
--include-base-scope` does exactly that and writes a separate
`model_basescope.hef`. Such a HEF enables cache-free greedy generation by
full-prefix recomputation (`runtime/diagnostics/generate_base_scope.py`),
which is invaluable as a control test and as a coherent fallback for short
texts. But **this variant tends to break hailo-ollama and `genai.LLM()`**:
three simultaneous networks on the chip instead of two degrade runtime
reliability. Keep it strictly for out-of-runtime diagnostics — never deploy
a base-scope HEF through the genai stack.

## 2. The six-input contract

Every group exposes exactly these inputs (names are suffix-matched by the
server via `input_layers_names_suffixes` in the embedded config):

| Input | Content | Wire format | Declared shape |
|---|---|---|---|
| `input_layer1` | token embedding codes | uint16 raw | `[1, seq, hidden]` |
| `input_layer2` | additive attention mask, head-tiled | uint8 raw | `[1, rows, n_heads*cache_size]` |
| `input_layer3` | RoPE cos, K heads (tiled ×n_kv_heads) | float32 | `[1, seq, theta_size*n_kv_heads]` |
| `input_layer4` | RoPE cos, Q heads (tiled ×n_heads) | float32 | `[1, seq, theta_size*n_heads]` |
| `input_layer5` / `6` | same as 3 / 4 but sin | float32 | idem |

Two subtleties that cost us weeks — both documented as findings:

- K and Q widths genuinely differ ([[Host-Side-Input-Construction]] explains why);
- the mask arrives already head-tiled: the graph must NOT broadcast it again.

Output side: exactly one prediction tensor per run, `[1, 1, vocab]`,
NHWC order. The server argmaxes it directly — there is no separate vocab
projection in the runtime.

## 3. Embedded external resources

Four named resources live inside the HEF (inspect any HEF with
[`runtime/diagnostics/hef_audit.py`](../blob/main/runtime/diagnostics/hef_audit.py)):

### `embeddings.bin`
The embedding table, quantized to the input layer's a16_w16 parameters:
uint16 codes, `code = round(float_value / scale + zero_point)`, clipped to
`[0, 65535]`. Size is exactly `vocab × hidden × 2` bytes.

### `rope_theta_data.bin`
The inverse-frequency vector as little-endian float32: `head_dim/2`
exponentials (`1/theta^(2i/head_dim)`) concatenated twice (cos half + sin
half). For head_dim=16 this is 16 floats = 64 bytes. The device computes
cos/sin from raw positions using this table — no cos/sin tensors are ever
uploaded.

### `tokenizer.json`
The standard Hugging Face fast-tokenizer JSON, byte-for-byte the model's
own. A lookalike from the same family is NOT good enough — vocabulary or
BOS mismatches shift every position (see [[Runtime-Pitfalls]]).

### `hailo-config.json`
The generation contract. Keys actually read by the server (verified against
the public HailoRT sources):

```jsonc
{
  "model_name": "<scope>",
  "stop_token_id": [2],
  "eos_token_id": 2,
  "default_generation_params": {
    "max_new_tokens": 64,
    "temperature": 0.7, "top_p": 0.9, "top_k": 50,
    "repetition_penalty": 1.1, "do_sample": true
  },
  "chat_template": "<s>{% for message in messages %}…{% endfor %}",
  "pre_process_params": {
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "kv_cache_size": 128,
    "prefill_input_tokens_count": 32
  },
  "input_layers_names_suffixes": {
    "embeddings": "input_layer1", "attention_mask": "input_layer2",
    "pe_k_cos": "input_layer3", "pe_q_cos": "input_layer4",
    "pe_k_sin": "input_layer5", "pe_q_sin": "input_layer6"
  }
}
```

Trap of the year: the prefill key is `prefill_input_tokens_count`. A `_size`
variant is silently ignored and the server falls back to its hardcoded
default (96). Silent defaults are indistinguishable from working config.

## 4. What binds inputs to resources

`add_external_resources` in the pipeline maps each special input to a role
and attaches weights:

```python
"input_layers_mapping": {layer: "embedding"|"cos"|"sin"},
"weights": {
  embeddings_input: {"embed": wte},
  rope_inputs: {"theta": theta_table,
                "tile": [1, 1, n_heads_or_kv_heads],   # per-group replication
                "factor": [1.0]},
}
```

## 5. Quick contract checklist

Before shipping a HEF to genai/hailo-ollama:

- [ ] two groups named `<scope>__prefill` / `<scope>__tbt`
- [ ] six inputs with correct shapes/formats (see table above)
- [ ] single output `[1,1,vocab]` NHWC
- [ ] four external resources present with the exact names
- [ ] `prefill_input_tokens_count` (not `_size`) set to your actual prefill length
- [ ] `kv_cache_size` equals your cache geometry
- [ ] tokenizer.json is the model's own file
- [ ] `hailortcli parse-hef` reports both groups without warnings

All of the above is checkable offline with
[hef_audit.py](../blob/main/runtime/diagnostics/hef_audit.py); the config
can even be fixed post-compile with
[hotpatch_hailo_config.py](../blob/main/runtime/diagnostics/hotpatch_hailo_config.py).
