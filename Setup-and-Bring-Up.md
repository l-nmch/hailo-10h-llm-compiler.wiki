# Setup and bring-up

Condensed setup map. Detailed, canonical instructions live in the
repository: toolchain images in
[`docker/README.md`](../blob/main/docker/README.md), device host in
[`docs/device-setup.md`](../blob/main/docs/device-setup.md). This page is
the overview and the order of operations.

## Two machines' worth of roles (often one machine)

| Role | Needs | Runs |
|---|---|---|
| **Compile host** | Docker + an NVIDIA or AMD GPU | the six pipeline steps in a toolchain container |
| **Device host** | Hailo-10H + driver + HailoRT (+ hailo-ollama) | registration, serving, diagnostics |

Both roles on one machine is fine.

## Compile host, in four commands

```bash
# wheel obtained from the Hailo Developer Zone (free account) — see docker/README.md
cp hailo_dataflow_compiler-*.whl docker/
docker build -f docker/Dockerfile.nvidia -t dfc-nvidia:5.3.0 docker/   # or Dockerfile.amd
docker run --rm -it --gpus all --memory=24g \
    -v "$PWD":/repo -v "$PWD/workdir":/workdir -e CUDA_VISIBLE_DEVICES=0 dfc-nvidia:5.3.0 bash
```

Then, in the container: `python /repo/pipeline/s1..s6` — see
[[Pipeline-Walkthrough]]. AMD run needs the extra passthrough flags from
docker/README.md (`/dev/kfd`, `/dev/dri`, groups).

## Device host, in order

1. PCIe driver (GPL module from the suite or meta-hailo) → `lspci` shows
   the device;
2. firmware sanity: `hailortcli fw-control identify`;
3. HailoRT user space → `hailortcli scan` lists it;
4. genai python bindings importable;
5. hailo-ollama installed → `hailo-ollama serve`.

Version rule: driver + HailoRT + server from the same suite drop
([[Runtime-Pitfalls]]).

## First end-to-end run

```bash
scp workdir/model.hef device:/tmp/                     # however you transfer
python runtime/register_hailo_ollama.py --hef /tmp/model.hef \
    --family mymodel --tag v1
# restart hailo-ollama serve, then:
curl -s -H 'Content-Type: application/json' http://localhost:8000/api/generate \
    -d '{"model":"mymodel:v1","prompt":"Once upon a time","stream":false}'
```

If anything refuses to work: [[Troubleshooting]] first,
[[Runtime-Pitfalls]] for device-side weirdness.

## Memory discipline

Compile container: cap it. Small boards: never slurp HEFs into RAM.
Degraded device: power cycle, don't probe. All three expanded in
[[Runtime-Pitfalls]].
