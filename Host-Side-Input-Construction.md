# Host-side input construction

How the server builds the six inputs of an LLM HEF at run time — reproduced
by hand in [`runtime/diagnostics/runtime_inputs.py`](../blob/main/runtime/diagnostics/runtime_inputs.py)
so you can drive the network groups yourself. Understanding this page is
prerequisite for debugging anything below genai.

Throughout: `SEQ`/`cache_size` = total cache slots (24 here), `prefill` =
prompt block length (16 here), `n_heads` = query heads, `n_kv_heads` = KV
heads, `head_dim` = per-head width.

## Embeddings (`input_layer1`)

Float rows are quantized to uint16 codes with the input layer's
quantization parameters (read them from your HAR):

```
code = clip(round(float_value / scale + zero_point), 0, 65535)
```

The device dequantizes on-die; you never send floats for this input.

## The attention mask (`input_layer2`) — build it in two blocks

Columns always span the whole cache (`cache_size`). Rows depend on what
this run feeds:

- `block1_rows = layer_input_tokens_size - mask_cache_usage`
  tokens whose entire context is already cached → **everything allowed**;
- `block2_rows = mask_cache_usage`
  tokens being written to (or just written into) the cache → three zones.

### Prefill run (rows=16, usage already =16)

Note the trap below — usage is ALREADY 16 when the prefill mask is built:

```
            col 0 … 7        col 8 … 23
row 0       blocked          allowed (sees cols ≤ its position)
 ⋮           blocked          ↘ causal lower-triangle
row 15      blocked          allowed
```

i.e. the first `cache_size - prefill` columns are unused slots (blocked),
and the remaining `prefill × prefill` region is a standard causal triangle.
This is then tiled across all `n_heads` heads (ABCABC, not AABBCC).

### Token-by-token run k (rows=1, usage = prefill + k)

One row, three zones over 24 columns:

```
[ unused: 8-k blocked ][ freshly-written cache: 15+k allowed ][ self: 1 allowed ]
```

The "freshly written" zone grows by one each step until it fills the cache.

### The ordering gotcha

Inside the server's pre-processing, `update_cache_from_embeddings()` runs
**before** `prepare_attention_mask_input()`. Consequence:

| Run | `mask_cache_usage` when the mask is built |
|---|---|
| prefill | `prefill` (not 0!) |
| tbt step k | `prefill + k` (not `prefill + k - 1`) |

Getting this off by one produces masks that look plausible and compute
garbage. Both diagnostics scripts encode this explicitly with comments.

## RoPE tables (`input_layer3-6`)

Positions are plain integers. Host side, cos/sin are computed from the
theta vector (same content as the embedded `rope_theta_data.bin`):

```
theta[i] = theta_base^(−…)  — head_dim/2 inverse frequencies, doubled
angles[p, i] = p * theta[i]
cos/sin = tile(cos/sin row of positions, n_kv_heads or n_heads)
```

Why four inputs and asymmetric widths: K inputs are tiled ×n_kv_heads,
Q inputs ×n_heads. With GQA (8 KV heads vs 16 Q heads) that yields K=128
wide and Q=256 wide buffers — the graph must declare exactly these widths
(finding: rope-input-widths in `docs/findings/`).

For the base scope trick used by
[`generate_base_scope.py`](../blob/main/runtime/diagnostics/generate_base_scope.py):
right-align real tokens inside the SEQ window, feed padded rows position 0
and real rows their true positions, and mark everything outside the real
range as fully-allowed block-1 mask rows. Padding rows are then ignored by
causality.

## Putting it together (tbt example)

```python
embeds   = encode_embeddings_uint16(embed_row[None, None], scale, zp)
mask     = encode_mask_uint8(build_mask(rows=1, usage=prefill + k))
cos_k, sin_k = build_rope([prefill + k - 1], n_kv_heads)   # K inputs
cos_q, sin_q = build_rope([prefill + k - 1], n_heads)      # Q inputs
# bind by name suffix, update_cache_offset(1), run.
```

## Validation methodology

Build the same inputs for a float32 Hugging Face reference run and compare
activations layer-by-layer (cosine). This is exactly what
[`manual_prefill_tbt_test.py`](../blob/main/runtime/diagnostics/manual_prefill_tbt_test.py)
automates. For multi-token checks through the real cache path,
[`kv_greedy.py`](../blob/main/runtime/diagnostics/kv_greedy.py) chains
prefill and tbt steps exactly like the server — the probe that cornered the
KV-cache layout bug ([[KV-Cache-Memory-Layout]]).
