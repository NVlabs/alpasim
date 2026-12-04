# OmniDreams

Run OmniDreams through a Wizard-managed FlashDreams container or an external
server. Both recipes below use one front-wide camera and the 8-frame preset.
See the shared [scene, camera, and driver requirements](../VIDEO_MODEL.md).
The managed recipe needs about 48 GB VRAM with VaVAM or 96 GB with Alpamayo 1.5.

## Wizard-managed FlashDreams

Build both images from your [FlashDreams](https://github.com/NVIDIA/flashdreams)
checkout, using the Docker context that will run AlpaSim.

```bash
cd ../flashdreams
docker build -t flashdreams-base:local -f docker/Dockerfile .
docker build -t flashdreams-alpasim:local -f docker/Dockerfile.alpasim .
```

Launch AlpaSim with the single-camera Alpamayo driver.

```bash
cd ../alpasim
uv run alpasim_wizard deploy=managed_flashdreams topology=1gpu \
  driver=alpamayo1_5_1cam +chunking=8frame \
  wizard.log_dir=$PWD/outputs/managed-flashdreams-run
```

For VaVAM, use `driver=vavam_video_model`. This rectifies the recorded FTheta
frames to VaVAM's pinhole view. `driver=vavam` requests pinhole renders from NuRec.

Wizard uses the local `flashdreams-alpasim:local` image and mounts persistent
caches. Override their host paths with `defines.hf_cache`, `defines.torch_cache`,
and `defines.flashdreams_cache`. `HF_TOKEN` is passed through from the host.
The first run downloads model weights. Set
`+runtime.endpoints.startup_timeout_s=600` or higher if needed.
If a download returns 401/403, run `uv run --project src/wizard hf auth login`
and check access to the named asset.

## External FlashDreams server

Start the server from a FlashDreams checkout.

```bash
uv run --package flashdreams-omnidreams torchrun \
  --standalone --nnodes=1 --nproc_per_node=1 \
  -m omnidreams.grpc.server \
  --pipeline_config_name omnidreams-sv-2steps-chunk2-loc6-lightvae-lighttae-perf \
  --host 0.0.0.0 --port 50051 --output_format jpeg --jpeg_quality 90
```

From the AlpaSim checkout, connect to the server's reachable IP address.

```bash
uv run alpasim_wizard deploy=external_video_model topology=1gpu \
  driver=alpamayo1_5_1cam +chunking=8frame \
  'wizard.external_services.renderer=["<flashdreams-ip>:50051"]' \
  wizard.log_dir=$PWD/outputs/video-model-run
```
