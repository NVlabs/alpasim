# Cosmos3 Sim-Auto

Cosmos3-Nano-Sim-Auto generates RGB from recorded seed images and rasterized
map and actor controls. Each replica serves one rollout through AlpaSim's
`WorldModelService`. Cosmos Framework and FlashDreams/Ludus run in separate
Python environments inside one image, connected by a private Unix socket.
The launcher assigns their GPUs, writes per-process logs, and stops the group
if a child exits.

Check the shared [scene, camera, and driver requirements](../VIDEO_MODEL.md)
before launching. The controls use the OmniDreams palette, while the released
Sim-Auto training recipe uses WSM4. Image quality and control adherence with
this palette need separate validation. Camera IDs must match the checkpoint's
physical view mapping.

## Build and run

From the AlpaSim repository root, build the image. The Dockerfile pins both
upstream environments, compiles AlpaSim's wire schema, and applies the block
preview patch used by the 100 ms mode.

```bash
docker build -f src/cosmos3_sim_auto/Dockerfile -t cosmos3-sim-auto:local .
```

For CUDA 12.8, add `--build-arg CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`,
`--build-arg COSMOS_CUDA_GROUP=cu128`, and `--build-arg FLASHDREAMS_CUDA_GROUP=cuda12`.
Run `bash data/auto-init.sh` and select **Cosmos3 Sim-Auto** to download the full
[checkpoint](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Auto) at revision
`bea7452062866fdd8eebe4c38f305d02baed3699` into `data/renderers/cosmos3_sim_auto/`.
Set `HF_TOKEN` for gated assets. Offline runs also need Cosmos Framework's
auxiliary weights in the mounted Hugging Face cache.

```bash
uv run alpasim_wizard deploy=local topology=1gpu \
  driver=alpamayo1_5_1cam renderer=cosmos3_sim_auto \
  defines.cosmos3_sim_auto_checkpoint="$PWD/data/renderers/cosmos3_sim_auto" \
  'scenes.suite_ids=[public_2601_video_model]' wizard.log_dir=./cosmos-rollouts
```

Wizard places the generator and Ludus on the assigned GPU. Logs are under
`cosmos3/<renderer-port>/` in the run directory. Set
`defines.cosmos3_sim_auto_resolution=720p` to change both from 480p.

## Cadence

| Preset | Initial frames | Frames per tick | Control tick |
| --- | ---: | ---: | ---: |
| `cosmos3_sim_auto` | 1 | 12 | 399,996 µs |
| `cosmos3_sim_auto_requery_100ms` | 1 | 3 | 99,999 µs |

The managed renderer selects native chunking. Set
`chunking=cosmos3_sim_auto_requery_100ms` for 100 ms replanning. Both presets
generate at 30 Hz and use a 2,033,313 µs ground-truth warm-up. Use a policy
replanning interval that is an integer multiple of the control tick.

Native sampling advances the transformer and causal VAE caches once per
12-frame block. The 100 ms mode redraws that block on each three-frame tick.
It forecasts the missing controls from the latest two executed rig and actor
poses, holding a newly observed actor at its only pose. Fully delivered latents
stay fixed, and the latent spanning the delivery boundary blends its old and
new values equally. Each partial tick restores the VAE state at the committed
block boundary. The fourth tick commits the complete block to both caches.
This requires the [preview patch](../../src/cosmos3_sim_auto/cosmos-framework-block-preview.patch)
baked into the image. The initial frame primes the caches before this cycle.

```mermaid
flowchart LR
    A["3 executed + 9 forecast"] --> B["6 executed + 6 forecast"]
    B --> C["9 executed + 3 forecast"] --> D["12 executed → commit"]
```

<details>
<summary>Forecast and anchoring alternatives</summary>

```mermaid
flowchart TD
    T["Incomplete block"] --> F["Forecast tail → resample latents"]
    T --> A["Repeat last control → anchor latents"]
    T --> C["Forecast tail → anchor latents · selected"]
```

</details>

## Split GPU evaluation

Start the image once per node and connect AlpaGym with
`alpasim.wizard_args.renderer=cosmos3_sim_auto_external`. These measured
placements use one 480p front camera. Each topology sets the simulator cadence.

| Node | Topology | Generator / Ludus placement | Policy workers · calls / claim batch per worker |
| --- | --- | --- | --- |
| 8 H100 | `8gpu_cosmos3_sim_auto` | 2 generators per GPU on 2–7 / 6 Ludus per GPU on 0–1 | 2 on GPUs 0–1 · 6 / 6 |
| 8 H100 | `8gpu_cosmos3_sim_auto_requery_100ms` | 1 pair per GPU | 8 · 1 / 2 |
| 4 GB300 | `4gpu_cosmos3_sim_auto` | 3 pairs per GPU | 4 · 3 / 2 |
| 4 GB300 | `4gpu_cosmos3_sim_auto_requery_100ms` | 2 pairs per GPU | 4 · 2 / 1 |

For rollout-only evaluation, set `cosmos.launch.policy_replicas=0` and match
`cosmos.launch.rollout_replicas`, `execution.slurm.topology.workers_per_gpu`,
`cosmos.rollout.max_concurrent_simulate_calls_per_worker`, and
`cosmos.rollout.batch_size` to the table. Set
`alpasim.wizard_args.control_timestep_us` and `policy.inference.replan_interval_us`
to the selected control tick, and disable MPS for Sim-Auto. Give the launcher
its full CPU budget because AlpaGym derives child-step CPU requests from it.
The measured runs used 128 CPUs on H100 nodes and 111 on GB300 nodes.

For the 8-H100 native placement, expose the generator ports with host networking.

```bash
docker run --rm --gpus all --network host \
  -v /absolute/path/to/checkpoint:/mnt/checkpoint:ro \
  -v /absolute/path/to/renderer-logs:/mnt/output \
  -v /absolute/path/to/hf-cache:/root/.cache/huggingface -e HF_TOKEN \
  -e TORCH_EXTENSIONS_DIR=/mnt/output/torch-extensions \
  cosmos3-sim-auto:local --ports $(seq 16150 2 16172) \
  --generator-gpus 2 3 4 5 6 7 --ludus-gpus 0 1 \
  --checkpoint /mnt/checkpoint --output-dir /mnt/output
```

GPU slots index the allocation's visible devices and repeat in port order.
For the other placements, give both GPU lists all node slots in ascending
order. Re-query uses eight ports, 16150 through 16164 in steps of two, and
`--cadence requery`. On Slurm, pass the same arguments to
`/opt/cosmos/bin/python -m cosmos3_sim_auto.launch` using the node's container
runner. For a custom server placement, set
`'wizard.external_services.renderer=[host:port,...]'`.

## Adapter checks

The image build checks both entrypoints. Install `pytest` in each environment
and run `python -m pytest src/cosmos3_sim_auto/tests/test_server.py` in Cosmos
and `python -m pytest src/cosmos3_sim_auto/tests/test_ludus_server.py` in Ludus.
Both need the repository's `src` on `PYTHONPATH` and AlpaSim's generated wire
bindings available.
