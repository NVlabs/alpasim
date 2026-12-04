# Video Model Renderer

AlpaSim runs OmniDreams and Cosmos3 Sim-Auto through the same `renderer`
endpoint as [NuRec](https://docs.nvidia.com/nurec/). Both video models use
`runtime.renderer.kind=video_model`. Choose a setup below, then use this guide
for shared scene, camera, and timing requirements.

## Choose a renderer

| Renderer | Services | Native timing |
| --- | --- | --- |
| [OmniDreams](renderers/omnidreams.md) | FlashDreams, managed by the Wizard or launched externally | 8-frame preset at 30 Hz, about 267 ms |
| [Cosmos3 Sim-Auto](renderers/cosmos3_sim_auto.md) | Wizard-managed Cosmos Framework and Ludus, or external replicas | 12-frame preset at 30 Hz, about 400 ms, with an optional 100 ms re-query preset |

## How It Works

A video-model renderer opens a session for each rollout and generates video in chunks.
Both renderers receive pose updates and return timestamped RGB through the same RPCs.

```mermaid
flowchart LR
    S["AlpaSim runtime: ego and actor trajectories"] --> RPC["WorldModelService"]
    RPC --> O["OmniDreams: FlashDreams"]
    RPC --> C["Cosmos3 Sim-Auto adapter"]
    O --> L1["Ludus raster → OmniDreams generator"]
    C --> L2["Ludus control service → rolling Cosmos sampler"]
    L1 --> D["Timestamped RGB → driving policy"]
    L2 --> D
    D --> S
```

At session start, AlpaSim sends the static conditioning for the scene.

- HD map parquet data extracted from the selected USDZ artifact.
- Recorded first-frame JPEGs from the USDZ, one per requested camera.
- Camera intrinsics and rig-to-camera calibration parsed from the USDZ.
- Positive and negative text prompts from `runtime.renderer.video_model_config`.

The server rasterizes the HD map and actor cuboids from the requested camera
poses and generates RGB conditioned on those renders, the calibration, the
prompt, and the recorded first image. Static actor tracks are included.

![Camera frame with HD map conditioning render overlaid](/docs/assets/images/frame-with-hdmap-render-overlaid.png)

The seed image, camera calibration, and HD map must agree. Overriding a camera
pose while retaining its recorded seed can misalign generated video.

During rollout, the runtime samples ego and actor trajectories at the model's
frame rate, requests chunks, and schedules returned RGB at the corresponding
simulation timestamps. Policies receive these frames as image observations.
Optional HD map debug frames expose the controls used for generation.

Chunk size is configured with presets such as `+chunking=8frame`. The preset
keeps the video-model settings and simulation timing aligned. `chunk_frames`
is the number of frames delivered per regular request, and
`first_chunk_frames` sets the initial request size. The
`runtime.simulation_config.control_timestep_us` must match the duration of a
regular request.

## Scene Data

For 26.01, the UUID-pinned `public_2601_video_model` suite contains 729
artifacts with video-model conditioning. The 26.04 release includes conditioning
across the 1,606-scene `public_2604` suite. Select a suite in the Wizard.

```bash
# Recommended 26.01 subset
scenes.suite_ids=[public_2601_video_model]

# Broader 26.04 suite
scenes.suite_ids=[public_2604]
```

Each selected artifact provides a timestamped front-wide JPEG, parseable
front-wide FTheta calibration, and the ClipGT map parquets used for video-model
conditioning.

Each seed JPEG must match its camera's recorded exposure timestamp. The
earliest selected seed must match the rollout's render timestamp; other views
may follow by at most one model frame period (33,333 microseconds at 30 Hz).
Offset starts require matching recorded seed images. Missing seeds or excessive
camera skew reject the scene before the renderer session opens.

See [Scene Data](../data/scenes/README.md) for the exact scene list
and cache-refresh guidance. If necessary, the wizard downloads selected USDZ
artifacts into the configured scene cache.

Set `HF_TOKEN` as described in [ONBOARDING.md](ONBOARDING.md) before running if
the scene is not already cached.

## Driver And Timing Notes

The video-model session obtains its camera rig and calibration from the
recorded USDZ seed frames. Prefer a driver preset that matches the generated
view count instead of injecting `+cameras=...` by hand.

VaVAM uses a single latest image (`context_length=1`), so no image-history
subsampling is needed. Its video-model preset rectifies recorded FTheta frames
in the driver; its NuRec preset receives pinhole frames directly.

Alpamayo uses a four-frame image history at 10 Hz. The video model emits frames
at 30 Hz, so Alpamayo video-model runs should use driver-side subsampling. The
`driver=alpamayo1_5_1cam` preset sets:

```bash
driver.inference.subsample_factor=3
```

This keeps the renderer forwarding all frames while the driver cache selects
the policy's expected input cadence.

## HDMap Debug Frames

To request HDMap debug frames from the video model server, use Hydra's `+`
syntax because these fields are optional in the deploy preset:

```bash
+runtime.renderer.video_model_config.return_hdmap_frames=true
```
