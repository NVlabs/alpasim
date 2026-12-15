# Alpasim driver

## Actuation output

Models return `TrajectoryPrediction` for waypoints or `ActuationPrediction` for timed actuator commands.
An actuation model gives each command a microsecond offset from the start of the driver call and chooses its own output horizon.
It can use `prediction_input.vehicle_model_params` for the session's vehicle calibration.
For example, a model can return a constant command for two seconds.

```python
from alpasim_driver.models import ActuationCommand, ActuationPrediction

return ActuationPrediction(
    commands=[
        ActuationCommand(
            time_offset_us=offset_us,
            acceleration_mps2=1.0,
            front_steering_angle_rad=0.05,
        )
        for offset_us in (0, 2_000_000)
    ]
)
```

Choose a horizon that covers at least the interval between driver calls. With planner delay,
extend the sequence through the end of every step that might still use
this response. For example, with 100 ms calls and 50 ms delay, a response issued at
0 ms must cover through 200 ms. The controller interpolates between the supplied
timestamps. The runtime raises an error if the selected sequence runs out. These are
front road-wheel angles and longitudinal acceleration setpoints. Vehicle actuator
lags remain active, and MPC constraints are not applied. The driver receives the optional plant calibration at session startup; it is `None` when the scene supplies none, even though the controller then falls back to its default vehicle.

## Alpamayo 2 Edge

`driver=alpamayo2_edge` uses six cameras, 22 sampled images over two seconds,
20 ego poses, and turn-by-turn text. It returns 64 poses at 10 Hz, retaining the
checkpoint's body-yaw rotations. The preset uses CPU image decoding, SDPA,
eager inference, and a 2.2-second warmup.

All drivers share Transformers 5.17 and the standard simulator image. The
Alpamayo SDKs, including [NVlabs/alpamayo2-edge](https://github.com/NVlabs/alpamayo2-edge),
track upstream `main`; Alpamayo 1, 1.5, and 2 need [local compatibility patches](/third_party/alpamayo-transformers5/README.md).
Local setup and Docker builds apply these patches after installing the SDKs.
After a manual `uv sync`, run the patch command documented there.
The [Alpamayo tutorial](/docs/TUTORIAL.md#alpamayo) shows how to download
weights and run Edge.
Model weights are downloaded separately.

Download weights on the host before launching:

```bash
./data/auto-init.sh  # Select A2 Edge; deselect VaVAM-B if it is not needed.
```

For a direct download:

```bash
uv run hf download nvidia/Alpamayo2-Edge
```

These commands download the complete checkpoint, including weights, tokenizer,
processor, and configuration files, into the Hugging Face cache. The wizard
mounts that cache into the driver container; `HF_HOME` selects a different host
cache directory. The checkpoint is public, so no token is needed.

For an offline checkpoint, add `--local-dir data/drivers/Alpamayo2-Edge` to the
direct download command, then run with
`driver.model.checkpoint_path=/mnt/drivers/Alpamayo2-Edge`.
Remote deployments use the same simulator image through `defines.base_image`.
