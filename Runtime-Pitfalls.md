# Runtime pitfalls

Behavior-level knowledge about the device runtime stack that is not written
down anywhere official. No internals are reproduced here — these are
operational observations and how to live with them.

## The interrupt/session failure

Long-lived processes driving LLM sessions can hit a host-side failure
around session establishment (surfaces as an interrupt/ioctl error). It is
environmental — not model-, driver-version-, or graph-specific in our
experience — and a retry in a **fresh process** succeeds.

Two mitigations, both shipped:

- **Subprocess per attempt** ([`genai_generate.py`](../blob/main/runtime/genai_generate.py)):
  parent enforces a hard timeout and exponential backoff. Cost: device
  re-open per attempt. This is the debugging/CI-friendly pattern.
- **One persistent session** (what hailo-ollama does): open VDevice+LLM
  once, `clear_context()` between generations. Fastest, but a session that
  trips the failure stays wedged.

Rule of thumb: persistent session for serving, subprocess isolation for
anything unattended.

## Degraded device state

If the device drops into an unreachable low-power state (failed firmware
load, PCIe surprise):

- **Recover with a full power cycle of the host. Nothing else.**
- Do NOT loop software rescan / power-state pokes / driver unbind. We
  wedged entire systems that way; each repeated probe made recovery harder.

## Small-host memory discipline

Multi-GB HEFs must never be slurped into RAM on memory-constrained hosts.
Two patterns that work everywhere:

- bounded `seek + read` of just the resource you need (see
  [`hef_audit.py`](../blob/main/runtime/diagnostics/hef_audit.py), which
  parses the HEF's public-format header to find offsets);
- structural queries through path-mode APIs, which HailoRT streams
  efficiently.

## Tokenizer identity and the BOS trap

The embedded `tokenizer.json` must be byte-identical to the model's own,
and every component must agree on whether a BOS token is prepended. A
one-token prefix disagreement shifts all positions, masks and cache slots
— symptoms look like "model quality" bugs but are bookkeeping bugs.

When comparing host-driven vs server-driven runs: dump the server's
effective token ids first (its logs include them) and assert equality with
yours before drawing any model-level conclusion.

## hailo-ollama operational notes

- Manifests are scanned **at startup only** — restart the server after
  registering a model.
- The model store is content-addressed by the HEF's sha256; the manifest
  just points at the hash. Re-registering identical bytes is a no-op.
- Generation parameters (temperature/top-p/stop tokens) come from the
  HEF's embedded `hailo-config.json`, not from client requests — tune them
  at compile time (or hot-patch, see
  [`hotpatch_hailo_config.py`](../blob/main/runtime/diagnostics/hotpatch_hailo_config.py)).

## Version alignment

Keep driver, HailoRT and server packages from the **same software-suite
drop**. Mixed versions load fine and then fail in confusing ways (session
errors, cache misbehavior). When reporting issues anywhere, include all
three versions.
